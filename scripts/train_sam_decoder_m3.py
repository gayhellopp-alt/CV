"""Step 3: Controlled SAM ViT-B Mask Decoder (m=3) fine-tuning from cached FP16 embeddings.

Supports 5 strictly controlled modes sharing identical initial weights, seed, optimizer, LR schedule,
and update step budget:
  - jitter_gt_no_empty  (Row 5a: Standard jittered GT positive boxes ONLY, no empty negative boxes)
  - jitter_gt_matched   (Row 5b: Jittered GT boxes with empty-box ratio matched to real_pred)
  - jitter_gt_paired    (Row 5c: Pure paired-instance geometric jitter control)
  - real_pred           (Row 6: Real SINet-V2 predicted boxes, ordinary BCE+Dice+IoU loss)
  - real_pred_boundary  (Row 7: Real SINet-V2 predicted boxes + boundary-weighted BCE+Dice+IoU)

Strictly validates on train_cal (400 imgs inside meta_train) — NEVER touches meta_dev or meta_test!
"""
from __future__ import annotations
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from segment_anything import sam_model_registry
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map
from src.metrics_and_matching import extract_gt_instances, mask_dice
from src.sam_utils import (
    SAM_TRANSFORM,
    boundary_iou,
    compute_sam_m3_box_loss,
    decode_boxes_from_cached_embedding,
    get_valid_256_shape,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_box_field_for_mode(mode: str) -> str:
    if mode in ("jitter_gt_matched", "jitter_gt_no_empty"):
        return "jitter_gt_boxes"
    if mode == "jitter_gt_paired":
        return "jitter_paired_boxes"
    if mode in ("real_pred", "real_pred_boundary"):
        return "real_pred_boxes"
    raise ValueError(f"Unknown training mode: {mode}")


@torch.no_grad()
def evaluate_on_cal(sam_model, cal_rows: List[Dict], device: str) -> Dict[str, float]:
    """Evaluate current m=3 mask decoder on train_cal using REAL SINet-V2 predicted boxes."""
    sam_model.eval()
    dices = []
    bious = []
    for row in cal_rows:
        gt_union = load_binary_gt(row["gt"])
        h, w = row["h"], row["w"]
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = [b["box"] for b in row["real_pred_boxes"]]
        pred_mask, _, _ = decode_boxes_from_cached_embedding(
            sam_model, emb, (h, w), boxes, multimask_output=True
        )
        dices.append(mask_dice(pred_mask, gt_union))
        bious.append(boundary_iou(pred_mask, gt_union, 0.02))
    return {
        "cal_dice": float(np.mean(dices)) if dices else 0.0,
        "cal_biou": float(np.mean(bious)) if bious else 0.0,
        "n_cal": len(cal_rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["jitter_gt_no_empty", "jitter_gt_matched", "jitter_gt_paired", "real_pred", "real_pred_boundary"],
    )
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--boundary_weight", type=float, default=3.0)
    parser.add_argument("--iou_loss_weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    cache_root = Path(args.cache_root)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "sam_m3_runs" / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((cache_root / "prompts_meta_train.json").read_text(encoding="utf-8"))
    fit_rows = [r for r in manifest if r["subsplit"] == "train_fit"]
    cal_rows = [r for r in manifest if r["subsplit"] == "train_cal"]
    box_field = get_box_field_for_mode(args.mode)
    use_boundary = args.mode == "real_pred_boundary"
    allowed_statuses = ("single_instance",) if args.mode == "jitter_gt_no_empty" else ("single_instance", "empty")

    # Count training prompt statuses cleanly before starting
    st_cnt = Counter()
    for r in fit_rows:
        for b in r.get(box_field, []):
            st_cnt[b["status"]] += 1
    print(f"[TRAIN] Mode={args.mode} | fit_imgs={len(fit_rows)}, cal_imgs={len(cal_rows)} | box_field={box_field}")
    print(f"        Box statuses on train_fit: {dict(st_cnt)} | allowed_statuses={allowed_statuses}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device)

    # Freeze image encoder & prompt encoder; train ONLY mask_decoder (m=3)
    for p in sam.image_encoder.parameters():
        p.requires_grad = False
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True
    sam.image_encoder.eval()
    sam.prompt_encoder.eval()

    trainable_params = [p for p in sam.mask_decoder.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"        Trainable MaskDecoder params: {n_trainable:,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(fit_rows) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Epoch 0 frozen reference on train_cal
    ep0_cal = evaluate_on_cal(sam, cal_rows, device)
    print(f"  [Epoch 00 Frozen] cal_dice={ep0_cal['cal_dice']:.4f} | cal_biou={ep0_cal['cal_biou']:.4f}")

    best_cal_dice = -1.0
    best_epoch = 0
    history = [{"epoch": 0, **ep0_cal}]
    image_pe = sam.prompt_encoder.get_dense_pe()
    global_step = 0

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        sam.mask_decoder.train()
        sam.image_encoder.eval()
        sam.prompt_encoder.eval()

        order = list(range(len(fit_rows)))
        random.Random(args.seed + ep).shuffle(order)

        ep_loss_sum = 0.0
        ep_valid_imgs = 0
        ep_boxes_used = 0
        ep_boxes_skipped = 0

        for b_start in tqdm(range(0, len(order), args.batch_size), desc=f"{args.mode} Ep {ep:02d}/{args.epochs}", leave=False):
            batch_idxs = order[b_start : b_start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)

            # Determine valid images in this batch first so gradient scaling is exact
            valid_items = []
            for idx in batch_idxs:
                row = fit_rows[idx]
                all_b = row.get(box_field, [])
                usable = [b for b in all_b if b["status"] in allowed_statuses]
                ep_boxes_skipped += len(all_b) - len(usable)
                if usable:
                    valid_items.append((row, usable))

            if not valid_items:
                # Still advance scheduler to keep exact equal step schedule across all modes
                scheduler.step()
                global_step += 1
                continue

            denom_imgs = float(len(valid_items))
            batch_loss_val = 0.0

            for row, usable in valid_items:
                h, w = row["h"], row["w"]
                h256, w256 = get_valid_256_shape(h, w)
                emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
                emb = emb.unsqueeze(0).to(device=device, dtype=torch.float32)

                # Load GT instances only if at least one single_instance box exists
                need_inst = any(b["status"] == "single_instance" for b in usable)
                if need_inst:
                    inst_map = load_instance_map(row["inst"])
                    if inst_map.shape[:2] != (h, w):
                        inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
                    gt_instances = extract_gt_instances(inst_map, min_pixels=16)
                else:
                    gt_instances = []

                boxes_list = [b["box"] for b in usable]
                boxes_t = torch.tensor(boxes_list, dtype=torch.float32, device=device)
                transformed_boxes = SAM_TRANSFORM.apply_boxes_torch(boxes_t, (h, w))

                with torch.no_grad():
                    sparse_e, dense_e = sam.prompt_encoder(points=None, boxes=transformed_boxes, masks=None)
                low_res_masks, iou_preds = sam.mask_decoder(
                    image_embeddings=emb,
                    image_pe=image_pe,
                    sparse_prompt_embeddings=sparse_e,
                    dense_prompt_embeddings=dense_e,
                    multimask_output=True,
                )

                # Slice exact unpadded valid region (N_b, 3, h256, w256)
                low_res_valid = low_res_masks[:, :, :h256, :w256]

                img_loss = torch.tensor(0.0, device=device)
                n_used_here = 0
                for bi, b_meta in enumerate(usable):
                    is_empty = b_meta["status"] == "empty"
                    if is_empty:
                        tgt_256 = torch.zeros((1, 1, h256, w256), dtype=torch.float32, device=device)
                    else:
                        g_idx = b_meta["gt_idx"]
                        if g_idx < 0 or g_idx >= len(gt_instances):
                            continue
                        g_u8 = gt_instances[g_idx].astype(np.uint8)
                        g_rs = cv2.resize(g_u8, (w256, h256), interpolation=cv2.INTER_NEAREST)
                        tgt_256 = torch.from_numpy(g_rs).float().to(device).view(1, 1, h256, w256)

                    b_loss = compute_sam_m3_box_loss(
                        low_res_valid[bi : bi + 1],
                        iou_preds[bi : bi + 1],
                        tgt_256,
                        is_empty=is_empty,
                        use_boundary_weight=use_boundary,
                        boundary_weight=args.boundary_weight,
                        iou_loss_weight=args.iou_loss_weight,
                    )
                    img_loss = img_loss + b_loss
                    n_used_here += 1

                if n_used_here > 0:
                    img_loss = img_loss / float(n_used_here)
                    (img_loss / denom_imgs).backward()
                    batch_loss_val += float(img_loss.item()) / denom_imgs
                    ep_valid_imgs += 1
                    ep_boxes_used += n_used_here

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            ep_loss_sum += batch_loss_val

        cal_res = evaluate_on_cal(sam, cal_rows, device)
        ep_sec = time.time() - ep_t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device == "cuda" else 0.0
        mean_loss = ep_loss_sum / max(1, steps_per_epoch)

        rec_ep = {
            "epoch": ep,
            "train_loss": round(mean_loss, 5),
            "cal_dice": round(cal_res["cal_dice"], 5),
            "cal_biou": round(cal_res["cal_biou"], 5),
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "boxes_used": ep_boxes_used,
            "boxes_skipped": ep_boxes_skipped,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        }
        history.append(rec_ep)

        tag = ""
        if cal_res["cal_dice"] > best_cal_dice:
            best_cal_dice = cal_res["cal_dice"]
            best_epoch = ep
            torch.save(sam.mask_decoder.state_dict(), out_dir / "best_decoder.pth")
            tag = " [BEST]"

        print(
            f"  Ep {ep:02d}/{args.epochs} | loss={mean_loss:.4f} | cal_dice={cal_res['cal_dice']:.4f} | "
            f"cal_biou={cal_res['cal_biou']:.4f} | time={ep_sec:.1f}s | peak_vram={peak_mb:.0f}MB{tag}"
        )

    torch.save(sam.mask_decoder.state_dict(), out_dir / "last_decoder.pth")
    total_sec = time.time() - t_start
    meta_out = {
        "mode": args.mode,
        "box_field": box_field,
        "allowed_statuses": list(allowed_statuses),
        "use_boundary_weight": use_boundary,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "total_steps": global_step,
        "lr": args.lr,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_cal_dice": round(best_cal_dice, 5),
        "total_elapsed_sec": round(total_sec, 1),
        "box_status_counts_train_fit": dict(st_cnt),
        "history": history,
    }
    (out_dir / "train_log.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[DONE] {args.mode} finished in {total_sec/60:.1f} min | best_epoch={best_epoch} (cal_dice={best_cal_dice:.4f}) -> {out_dir}")


if __name__ == "__main__":
    main()

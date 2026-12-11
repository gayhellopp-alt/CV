"""P1: Controlled SAM ViT-B Mask Decoder (m=3) fine-tuning with:
  1) real_pred_softmask         : Real SINet-V2 boxes + native SAM 256x256 SINet soft-mask prompt (mask_decoder + mask_downscaling)
  2) mixed_pred_jitter          : 50/50 mix of real_pred + strictly train_fit-only jitter_gt_matched boxes (box-only)
  3) mixed_pred_jitter_softmask : 50/50 mix of real_pred + (jitter_gt positive boxes + real empty boxes) + SINet soft-mask prompt
  4) jitter_gt_matched_clean    : Strictly train_fit-only empty-size-pool jitter_gt_matched (for clean multi-seed P2 parity)

Strictly matches baseline training protocol:
  - Identical SAM ViT-B initial weights, pure FP32, AdamW (lr=5e-5, wd=1e-4), cosine schedule (5% warmup -> 0.05x),
    grad clip 1.0, batch_size=8, 15 epochs (3,945 optimizer steps), canonical 5-class box attribution & m=3 loss.
  - Strictly trains on train_fit (2,100 imgs) and selects best checkpoint on train_cal (400 imgs).
  - NEVER touches meta_dev, meta_test, or COD10K!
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
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.adaptive_fallback import build_box_soft_mask_input, decode_per_box_from_cached_embedding
from src.datasets import load_binary_gt, load_instance_map
from src.metrics_and_matching import assign_box_training_target, extract_gt_instances, mask_dice
from src.sam_utils import (
    SAM_TRANSFORM,
    boundary_iou,
    compute_sam_m3_box_loss,
    get_valid_256_shape,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jitter_box_xyxy(
    box: np.ndarray,
    h: int,
    w: int,
    rng: random.Random,
    shift_frac: float = 0.12,
    scale_range: Tuple[float, float] = (0.85, 1.15),
) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx = 0.5 * (x1 + x2) + rng.uniform(-shift_frac, shift_frac) * bw
    cy = 0.5 * (y1 + y2) + rng.uniform(-shift_frac, shift_frac) * bh
    nw = bw * rng.uniform(scale_range[0], scale_range[1])
    nh = bh * rng.uniform(scale_range[0], scale_range[1])
    nx1 = max(0.0, min(w - 2.0, cx - 0.5 * nw))
    ny1 = max(0.0, min(h - 2.0, cy - 0.5 * nh))
    nx2 = max(nx1 + 1.0, min(w - 1.0, cx + 0.5 * nw))
    ny2 = max(ny1 + 1.0, min(h - 1.0, cy + 0.5 * nh))
    return [round(nx1, 2), round(ny1, 2), round(nx2, 2), round(ny2, 2)]


def sample_random_empty_box(
    gt_union: np.ndarray,
    size_pool_norm: List[Tuple[float, float]],
    rng: random.Random,
    max_tries: int = 80,
) -> List[float] | None:
    h, w = gt_union.shape
    for _ in range(max_tries):
        rw, rh = rng.choice(size_pool_norm) if size_pool_norm else (rng.uniform(0.06, 0.25), rng.uniform(0.06, 0.25))
        bw = max(8, min(w - 2, int(round(rw * w))))
        bh = max(8, min(h - 2, int(round(rh * h))))
        x1 = rng.randint(0, max(0, w - bw - 1))
        y1 = rng.randint(0, max(0, h - bh - 1))
        x2 = min(w - 1, x1 + bw)
        y2 = min(h - 1, y1 + bh)
        if int(gt_union[y1 : y2 + 1, x1 : x2 + 1].sum()) == 0:
            return [float(x1), float(y1), float(x2), float(y2)]
    return None


def build_or_load_clean_train_fit_jitter(
    fit_rows: List[Dict],
    cache_path: Path,
    seed: int = 20261204,
) -> Dict[str, Dict[str, List[Dict]]]:
    """Construct strictly train_fit-only jittered GT boxes (ZERO train_cal empty-box size prior!).

    Produces per-image:
      - 'jitter_clean_matched': jittered GT positive boxes + synthetic empty boxes sampled strictly from
        train_fit's 662 empty-box normalized sizes (matching real_pred empty ratio).
      - 'jitter_pos_plus_real_empty': jittered GT positive boxes + the image's real SINet empty boxes
        (ensures hard-negative high-SINet-prob empty boxes for soft-mask joint training!).
    """
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"[CLEAN-JITTER] Building strictly train_fit-only jitter boxes (N={len(fit_rows)})...", flush=True)
    rng_j = random.Random(seed)

    # 1) Collect empty-box normalized sizes STRICTLY from train_fit ONLY!
    fit_empty_sizes: List[Tuple[float, float]] = []
    fit_real_pos = 0
    fit_real_empty = 0
    for row in fit_rows:
        h, w = row["h"], row["w"]
        for b in row["real_pred_boxes"]:
            if b["status"] == "single_instance":
                fit_real_pos += 1
            elif b["status"] == "empty":
                fit_real_empty += 1
                bx = b["box"]
                fit_empty_sizes.append((max(1.0, bx[2] - bx[0]) / float(w), max(1.0, bx[3] - bx[1]) / float(h)))

    out_map: Dict[str, Dict[str, List[Dict]]] = {}
    fit_jitter_pos = 0
    for row in tqdm(fit_rows, desc="Building train_fit-only jitter", leave=False):
        gt_union = load_binary_gt(row["gt"])
        h, w = row["h"], row["w"]
        inst_map = load_instance_map(row["inst"])
        if inst_map.shape[:2] != (h, w):
            inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
        gt_instances = extract_gt_instances(inst_map, min_pixels=16)

        j_pos = []
        for g_box in row["gt_boxes"]:
            jb = jitter_box_xyxy(np.array(g_box), h, w, rng_j)
            attr = assign_box_training_target(jb, gt_instances, gt_union)
            j_pos.append({
                "box": jb,
                "status": attr["status"],
                "gt_idx": int(attr["gt_idx"]),
                "dominant_share": round(float(attr["dominant_share"]), 4),
            })
        fit_jitter_pos += sum(1 for b in j_pos if b["status"] == "single_instance")
        real_empties = [dict(b) for b in row["real_pred_boxes"] if b["status"] == "empty"]
        out_map[row["id"]] = {
            "jitter_clean_matched": list(j_pos),
            "jitter_pos_plus_real_empty": list(j_pos) + real_empties,
        }

    # 2) Sample matched ratio of synthetic empty boxes using ONLY fit_empty_sizes (662 real train_fit empty boxes)
    target_empty_ratio = float(fit_real_empty) / max(1.0, float(fit_real_pos))
    target_n_empty = int(round(fit_jitter_pos * target_empty_ratio))
    order = list(range(len(fit_rows)))
    rng_j.shuffle(order)
    added = 0
    ptr = 0
    attempts = 0
    while added < target_n_empty and attempts < target_n_empty * 10:
        attempts += 1
        row = fit_rows[order[ptr % len(order)]]
        ptr += 1
        gt_union = load_binary_gt(row["gt"])
        eb = sample_random_empty_box(gt_union, fit_empty_sizes, rng_j)
        if eb is not None:
            out_map[row["id"]]["jitter_clean_matched"].append({
                "box": [round(v, 2) for v in eb],
                "status": "empty",
                "gt_idx": -1,
                "dominant_share": 0.0,
            })
            added += 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_map, indent=2), encoding="utf-8")
    print(
        f"[CLEAN-JITTER SAVED] pool_size={len(fit_empty_sizes)} (train_fit ONLY) | "
        f"pos={fit_jitter_pos}, synth_empty={added} -> {cache_path}",
        flush=True,
    )
    return out_map


@torch.no_grad()
def evaluate_on_cal(
    sam_model,
    cal_rows: List[Dict],
    use_soft_mask: bool,
    soft_mask_scale: float,
) -> Dict[str, float]:
    """Evaluate current decoder on train_cal (400 imgs) using real SINet-V2 boxes (+ soft mask if enabled)."""
    sam_model.eval()
    dices, bious = [], []
    sev_cnt = 0
    emp_zero = 0
    emp_tot = 0
    for row in cal_rows:
        gt_union = load_binary_gt(row["gt"])
        h, w = row["h"], row["w"]
        sinet_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        sinet_prob = (
            np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
            if use_soft_mask
            else None
        )
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = [b["box"] for b in row["real_pred_boxes"]]
        bmasks, _, _ = decode_per_box_from_cached_embedding(
            sam_model,
            emb,
            (h, w),
            boxes,
            multimask_output=True,
            sinet_prob=sinet_prob,
            soft_mask_scale=soft_mask_scale,
        )
        pred_mask = bmasks.any(axis=0) if len(boxes) > 0 else np.zeros((h, w), dtype=bool)
        d_m = mask_dice(pred_mask, gt_union)
        d_s = mask_dice(sinet_bin, gt_union)
        dices.append(d_m)
        bious.append(boundary_iou(pred_mask, gt_union, 0.02))
        if d_m - d_s <= -0.10:
            sev_cnt += 1
        for bm, mb in zip(row["real_pred_boxes"], bmasks):
            if bm["status"] == "empty":
                emp_tot += 1
                if int(mb.sum()) == 0:
                    emp_zero += 1
    return {
        "cal_dice": float(np.mean(dices)) if dices else 0.0,
        "cal_biou": float(np.mean(bious)) if bious else 0.0,
        "cal_sev": int(sev_cnt),
        "cal_emp_zero_rate": round(float(emp_zero) / max(1, emp_tot), 4),
        "cal_emp_zero": int(emp_zero),
        "cal_emp_tot": int(emp_tot),
        "n_cal": len(cal_rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "real_pred_softmask",
            "mixed_pred_jitter",
            "mixed_pred_jitter_softmask",
            "jitter_gt_matched_clean",
        ],
    )
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--iou_loss_weight", type=float, default=0.5)
    parser.add_argument("--soft_mask_scale", type=float, default=10.0)
    parser.add_argument("--freeze_mask_downscaling", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    cache_root = Path(args.cache_root)
    use_soft_mask = args.mode in ("real_pred_softmask", "mixed_pred_jitter_softmask")
    need_clean_jitter = args.mode in ("mixed_pred_jitter", "mixed_pred_jitter_softmask", "jitter_gt_matched_clean")

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "sam_m3_runs_p1" / f"{args.mode}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((cache_root / "prompts_meta_train.json").read_text(encoding="utf-8"))
    fit_rows = [r for r in manifest if r["subsplit"] == "train_fit"]
    cal_rows = [r for r in manifest if r["subsplit"] == "train_cal"]

    clean_jitter_map = None
    if need_clean_jitter:
        clean_jitter_map = build_or_load_clean_train_fit_jitter(
            fit_rows, cache_root / "prompts_train_fit_clean_jitter.json", seed=20261204
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device)

    for p in sam.image_encoder.parameters():
        p.requires_grad = False
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True

    train_mask_downscaling = use_soft_mask and (not args.freeze_mask_downscaling)
    if train_mask_downscaling:
        for p in sam.prompt_encoder.mask_downscaling.parameters():
            p.requires_grad = True

    sam.image_encoder.eval()
    sam.prompt_encoder.eval()

    trainable_params = [p for p in sam.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_md = sum(p.numel() for p in sam.prompt_encoder.mask_downscaling.parameters() if p.requires_grad)
    print(
        f"[P1 TRAIN] Mode={args.mode} | seed={args.seed} | use_soft_mask={use_soft_mask} (scale={args.soft_mask_scale}) | "
        f"trainable={n_trainable:,} (mask_downscaling={n_md:,}) | lr={args.lr}",
        flush=True,
    )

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

    ep0_cal = evaluate_on_cal(sam, cal_rows, use_soft_mask=use_soft_mask, soft_mask_scale=args.soft_mask_scale)
    print(
        f"  [Epoch 00 Frozen] cal_dice={ep0_cal['cal_dice']:.5f} | cal_biou={ep0_cal['cal_biou']:.5f} | "
        f"cal_sev={ep0_cal['cal_sev']} | emp_zero={ep0_cal['cal_emp_zero']}/{ep0_cal['cal_emp_tot']}",
        flush=True,
    )

    best_cal_dice = -1.0
    best_epoch = 0
    history = [{"epoch": 0, **ep0_cal}]
    image_pe = sam.prompt_encoder.get_dense_pe()
    global_step = 0
    allowed_statuses = ("single_instance", "empty")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        sam.mask_decoder.train()
        sam.image_encoder.eval()
        if train_mask_downscaling:
            sam.prompt_encoder.mask_downscaling.train()
        else:
            sam.prompt_encoder.eval()

        order = list(range(len(fit_rows)))
        rng_ep = random.Random(args.seed + ep)
        rng_ep.shuffle(order)

        ep_loss_sum = 0.0
        ep_valid_imgs = 0
        ep_boxes_used = 0
        ep_boxes_skipped = 0
        src_counts = Counter()

        for b_start in tqdm(range(0, len(order), args.batch_size), desc=f"{args.mode} Ep {ep:02d}/{args.epochs}", leave=False):
            batch_idxs = order[b_start : b_start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)

            valid_items = []
            for idx in batch_idxs:
                row = fit_rows[idx]
                if args.mode == "real_pred_softmask":
                    all_b = row["real_pred_boxes"]
                    src_counts["real_pred"] += 1
                elif args.mode == "jitter_gt_matched_clean":
                    all_b = clean_jitter_map[row["id"]]["jitter_clean_matched"]
                    src_counts["jitter_clean"] += 1
                elif args.mode == "mixed_pred_jitter":
                    if rng_ep.random() < 0.5:
                        all_b = row["real_pred_boxes"]
                        src_counts["real_pred"] += 1
                    else:
                        all_b = clean_jitter_map[row["id"]]["jitter_clean_matched"]
                        src_counts["jitter_clean"] += 1
                elif args.mode == "mixed_pred_jitter_softmask":
                    if rng_ep.random() < 0.5:
                        all_b = row["real_pred_boxes"]
                        src_counts["real_pred"] += 1
                    else:
                        all_b = clean_jitter_map[row["id"]]["jitter_pos_plus_real_empty"]
                        src_counts["jitter_pos_real_empty"] += 1
                else:
                    raise ValueError(args.mode)

                usable = [b for b in all_b if b["status"] in allowed_statuses]
                ep_boxes_skipped += len(all_b) - len(usable)
                if usable:
                    valid_items.append((row, usable))

            if not valid_items:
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

                if use_soft_mask:
                    sinet_prob = np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
                    m_np = build_box_soft_mask_input(sinet_prob, boxes_list, (h, w), logit_scale=args.soft_mask_scale)
                    mask_in = torch.from_numpy(m_np).to(device=device, dtype=torch.float32)
                    if train_mask_downscaling:
                        with torch.no_grad():
                            sparse_e, _ = sam.prompt_encoder(points=None, boxes=transformed_boxes, masks=None)
                        dense_e = sam.prompt_encoder._embed_masks(mask_in)
                    else:
                        with torch.no_grad():
                            sparse_e, dense_e = sam.prompt_encoder(points=None, boxes=transformed_boxes, masks=mask_in)
                else:
                    with torch.no_grad():
                        sparse_e, dense_e = sam.prompt_encoder(points=None, boxes=transformed_boxes, masks=None)

                low_res_masks, iou_preds = sam.mask_decoder(
                    image_embeddings=emb,
                    image_pe=image_pe,
                    sparse_prompt_embeddings=sparse_e,
                    dense_prompt_embeddings=dense_e,
                    multimask_output=True,
                )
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
                        use_boundary_weight=False,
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

        cal_res = evaluate_on_cal(sam, cal_rows, use_soft_mask=use_soft_mask, soft_mask_scale=args.soft_mask_scale)
        ep_sec = time.time() - ep_t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device == "cuda" else 0.0
        mean_loss = ep_loss_sum / max(1, steps_per_epoch)

        rec_ep = {
            "epoch": ep,
            "train_loss": round(mean_loss, 5),
            "cal_dice": round(cal_res["cal_dice"], 5),
            "cal_biou": round(cal_res["cal_biou"], 5),
            "cal_sev": cal_res["cal_sev"],
            "cal_emp_zero_rate": cal_res["cal_emp_zero_rate"],
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "boxes_used": ep_boxes_used,
            "boxes_skipped": ep_boxes_skipped,
            "src_counts": dict(src_counts),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        }
        history.append(rec_ep)

        tag = ""
        if cal_res["cal_dice"] > best_cal_dice:
            best_cal_dice = cal_res["cal_dice"]
            best_epoch = ep
            torch.save(sam.mask_decoder.state_dict(), out_dir / "best_decoder.pth")
            if train_mask_downscaling:
                torch.save(sam.prompt_encoder.mask_downscaling.state_dict(), out_dir / "best_mask_downscaling.pth")
            tag = " [BEST]"

        print(
            f"  Ep {ep:02d}/{args.epochs} | loss={mean_loss:.4f} | cal_dice={cal_res['cal_dice']:.5f} | "
            f"cal_biou={cal_res['cal_biou']:.5f} | cal_sev={cal_res['cal_sev']:2d} | "
            f"emp0={cal_res['cal_emp_zero']}/{cal_res['cal_emp_tot']} | time={ep_sec:.1f}s | vram={peak_mb:.0f}MB{tag}",
            flush=True,
        )

    torch.save(sam.mask_decoder.state_dict(), out_dir / "last_decoder.pth")
    if train_mask_downscaling:
        torch.save(sam.prompt_encoder.mask_downscaling.state_dict(), out_dir / "last_mask_downscaling.pth")

    total_sec = time.time() - t_start
    meta_out = {
        "mode": args.mode,
        "use_soft_mask": use_soft_mask,
        "soft_mask_scale": args.soft_mask_scale,
        "train_mask_downscaling": train_mask_downscaling,
        "trainable_params": n_trainable,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "total_steps": global_step,
        "lr": args.lr,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_cal_dice": round(best_cal_dice, 5),
        "total_elapsed_sec": round(total_sec, 1),
        "history": history,
    }
    (out_dir / "train_log.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[DONE] {args.mode} (seed={args.seed}) finished in {total_sec/60:.1f} min | best_epoch={best_epoch} (cal_dice={best_cal_dice:.5f}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

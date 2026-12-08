"""Step 1+2 pipeline: Generate official upstream SINet-V2 masks, multi-component boxes,
canonical box-to-instance attribution (empty/fg_unassigned/single_instance/ambiguous_multi),
empty-matched & paired jittered-GT controls, and cached FP16 SAM ViT-B image embeddings.

Strictly defaults to meta_train + meta_dev ONLY (never touches meta_test unless explicitly requested).
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map, load_rgb_image, make_or_load_nc4k_splits
from src.metrics_and_matching import assign_box_training_target, extract_connected_components, extract_gt_instances
from src.model_wrapper import SINetV2Wrapper
from src.sam_utils import mask_to_box_xyxy


def make_or_load_train_subsplit(
    meta_train_records: List[Dict[str, str]],
    subsplit_path: Path,
    n_cal: int = 400,
    seed: int = 20261204,
) -> Dict[str, List[str]]:
    """Deterministically split NC4K-meta-train (2,500) into train_fit (2,100) + train_cal (400)."""
    if subsplit_path.exists():
        return json.loads(subsplit_path.read_text(encoding="utf-8"))
    ids = [r["id"] for r in meta_train_records]
    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    cal_ids = sorted(shuffled[:n_cal])
    fit_ids = sorted(shuffled[n_cal:])
    out = {"train_fit": fit_ids, "train_cal": cal_ids}
    subsplit_path.parent.mkdir(parents=True, exist_ok=True)
    subsplit_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def jitter_box_xyxy(
    box: np.ndarray,
    h: int,
    w: int,
    rng: random.Random,
    shift_frac: float = 0.12,
    scale_range: Tuple[float, float] = (0.85, 1.15),
) -> List[float]:
    """Randomly jitter a GT box by center shift & width/height scale, clamped inside image."""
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
    """Sample a box whose interior strictly contains ZERO semantic GT foreground pixels."""
    h, w = gt_union.shape
    for _ in range(max_tries):
        if size_pool_norm:
            rw, rh = rng.choice(size_pool_norm)
        else:
            rw = rng.uniform(0.06, 0.25)
            rh = rng.uniform(0.06, 0.25)
        bw = max(8, min(w - 2, int(round(rw * w))))
        bh = max(8, min(h - 2, int(round(rh * h))))
        x1 = rng.randint(0, max(0, w - bw - 1))
        y1 = rng.randint(0, max(0, h - bh - 1))
        x2 = min(w - 1, x1 + bw)
        y2 = min(h - 1, y1 + bh)
        if int(gt_union[y1 : y2 + 1, x1 : x2 + 1].sum()) == 0:
            return [float(x1), float(y1), float(x2), float(y2)]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc4k_root", type=str, default=str(ROOT / "data" / "NC4K"))
    parser.add_argument("--split_json", type=str, default=str(ROOT / "data" / "nc4k_splits.json"))
    parser.add_argument("--subsplit_json", type=str, default=str(ROOT / "data" / "nc4k_train_subsplit.json"))
    parser.add_argument("--sinet_weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--splits", type=str, default="meta_train,meta_dev", help="Comma-separated splits to prepare")
    parser.add_argument("--max_per_split", type=int, default=0, help=">0 for fast smoke testing (shuffled deterministically)")
    parser.add_argument("--enc_fp16", action="store_true", help="Encode SAM ViT-B in FP16 (default FP32 for exact parity)")
    parser.add_argument("--max_boxes", type=int, default=8)
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    emb_dir = cache_root / "sam_emb"
    sinet_dir = cache_root / "sinet_preds"
    emb_dir.mkdir(parents=True, exist_ok=True)
    sinet_dir.mkdir(parents=True, exist_ok=True)

    splits = make_or_load_nc4k_splits(Path(args.nc4k_root), Path(args.split_json))
    subsplit = make_or_load_train_subsplit(splits["meta_train"], Path(args.subsplit_json), n_cal=400, seed=20261204)
    fit_id_set = set(subsplit["train_fit"])
    cal_id_set = set(subsplit["train_cal"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sinet = SINetV2Wrapper(args.sinet_weights, device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    predictor = SamPredictor(sam)

    target_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    summary = {}
    t_all = time.time()

    for sp_name in target_splits:
        recs = list(splits[sp_name])
        if args.max_per_split > 0:
            # Deterministic random subset (NOT filename-sorted prefix!)
            r_sub = random.Random(42 if sp_name == "meta_dev" else 43)
            if sp_name == "meta_train":
                # Guarantee both train_fit and train_cal images appear in smoke test
                fit_recs = [r for r in recs if r["id"] in fit_id_set]
                cal_recs = [r for r in recs if r["id"] in cal_id_set]
                r_sub.shuffle(fit_recs)
                r_sub.shuffle(cal_recs)
                n_cal_s = max(8, args.max_per_split // 5)
                n_fit_s = max(16, args.max_per_split - n_cal_s)
                recs = fit_recs[:n_fit_s] + cal_recs[:n_cal_s]
            else:
                r_sub.shuffle(recs)
                recs = recs[: args.max_per_split]

        print(f"\n[PREP] Split '{sp_name}': {len(recs)} images (enc_fp16={args.enc_fp16})")
        t_sp = time.time()
        manifest_rows = []
        status_counts = Counter()
        empty_box_sizes_norm: List[Tuple[float, float]] = []
        n_cached_new = 0

        with torch.inference_mode():
            for rec in tqdm(recs, desc=f"Caching {sp_name}"):
                img_id = rec["id"]
                rgb = load_rgb_image(rec["img"])
                gt_union = load_binary_gt(rec["gt"])
                h, w = gt_union.shape
                inst_map = load_instance_map(rec["inst"])
                if inst_map.shape[:2] != (h, w):
                    inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
                gt_instances = extract_gt_instances(inst_map, min_pixels=16)

                # 1) Official upstream SINet-V2 inference & mask caching
                bin_path = sinet_dir / f"{img_id}_bin.png"
                prob_path = sinet_dir / f"{img_id}_prob.png"
                if bin_path.exists() and prob_path.exists():
                    sinet_bin = np.asarray(Image.open(bin_path).convert("L")) > 127
                else:
                    inp = sinet_tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
                    s_logit = sinet.predict_logits(inp)
                    s_prob = torch.sigmoid(F.interpolate(s_logit, size=(h, w), mode="bilinear", align_corners=False)[0, 0])
                    s_mm = ((s_prob - s_prob.min()) / (s_prob.max() - s_prob.min() + 1e-8)).cpu().numpy()
                    sinet_bin = s_mm >= 0.5
                    Image.fromarray((sinet_bin.astype(np.uint8) * 255)).save(bin_path)
                    Image.fromarray(np.clip(np.round(s_mm * 255.0), 0, 255).astype(np.uint8)).save(prob_path)

                # 2) Multi-component predicted boxes & canonical attribution
                pred_comps = extract_connected_components(sinet_bin, min_area_ratio=0.0005, min_pixels=32)
                pred_comps.sort(key=lambda c: int(c.sum()), reverse=True)
                pred_comps = pred_comps[: args.max_boxes]

                real_boxes_meta = []
                for comp in pred_comps:
                    box = mask_to_box_xyxy(comp)
                    attr = assign_box_training_target(box, gt_instances, gt_union)
                    st = attr["status"]
                    status_counts[st] += 1
                    if st == "empty":
                        bw_n = max(1.0, float(box[2] - box[0])) / float(w)
                        bh_n = max(1.0, float(box[3] - box[1])) / float(h)
                        empty_box_sizes_norm.append((bw_n, bh_n))
                    real_boxes_meta.append({
                        "box": [round(float(v), 2) for v in box],
                        "status": st,
                        "gt_idx": int(attr["gt_idx"]),
                        "dominant_share": round(float(attr["dominant_share"]), 4),
                    })

                gt_boxes = [[round(float(v), 2) for v in mask_to_box_xyxy(g)] for g in gt_instances]

                # 3) SAM ViT-B FP16 embedding cache
                emb_path = emb_dir / f"{img_id}.pt"
                if not emb_path.exists():
                    if args.enc_fp16:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                            predictor.set_image(rgb)
                    else:
                        predictor.set_image(rgb)
                    emb = predictor.get_image_embedding().squeeze(0).half().cpu()  # (256, 64, 64)
                    torch.save(emb, emb_path)
                    n_cached_new += 1

                sub_tag = "train_fit" if img_id in fit_id_set else ("train_cal" if img_id in cal_id_set else sp_name)
                manifest_rows.append({
                    "id": img_id,
                    "subsplit": sub_tag,
                    "img": rec["img"],
                    "gt": rec["gt"],
                    "inst": rec["inst"],
                    "sinet_bin": str(bin_path),
                    "sinet_prob": str(prob_path),
                    "sam_emb": str(emb_path),
                    "h": h,
                    "w": w,
                    "n_gt": len(gt_instances),
                    "gt_boxes": gt_boxes,
                    "real_pred_boxes": real_boxes_meta,
                })

        # 4) For meta_train: build empty-matched jittered-GT boxes AND paired-instance jittered-GT boxes
        if sp_name == "meta_train":
            rng_j = random.Random(20261204)
            # First create jittered GT boxes for every GT instance and compute empirical empty ratio on train_fit
            fit_real_pos = 0
            fit_real_empty = 0
            fit_jitter_pos = 0
            for row in manifest_rows:
                gt_union = load_binary_gt(row["gt"])
                h, w = row["h"], row["w"]
                inst_map = load_instance_map(row["inst"])
                if inst_map.shape[:2] != (h, w):
                    inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
                gt_instances = extract_gt_instances(inst_map, min_pixels=16)

                # (a) Standard Jittered-GT per GT instance (using exact same canonical attribution rule!)
                j_boxes = []
                for g_box in row["gt_boxes"]:
                    jb = jitter_box_xyxy(np.array(g_box), h, w, rng_j)
                    attr = assign_box_training_target(jb, gt_instances, gt_union)
                    j_boxes.append({
                        "box": jb,
                        "status": attr["status"],
                        "gt_idx": int(attr["gt_idx"]),
                        "dominant_share": round(float(attr["dominant_share"]), 4),
                    })
                row["jitter_gt_boxes"] = j_boxes

                # (b) Paired-instance geometric jitter control: exact same single_instance gt_idx + exact same empty boxes
                paired_boxes = []
                for rb in row["real_pred_boxes"]:
                    if rb["status"] == "single_instance" and 0 <= rb["gt_idx"] < len(row["gt_boxes"]):
                        jb = jitter_box_xyxy(np.array(row["gt_boxes"][rb["gt_idx"]]), h, w, rng_j)
                        attr = assign_box_training_target(jb, gt_instances, gt_union)
                        paired_boxes.append({
                            "box": jb,
                            "status": attr["status"],
                            "gt_idx": int(attr["gt_idx"]),
                            "dominant_share": round(float(attr["dominant_share"]), 4),
                        })
                    elif rb["status"] == "empty":
                        paired_boxes.append(dict(rb))
                row["jitter_paired_boxes"] = paired_boxes

                if row["subsplit"] == "train_fit":
                    fit_real_pos += sum(1 for b in row["real_pred_boxes"] if b["status"] == "single_instance")
                    fit_real_empty += sum(1 for b in row["real_pred_boxes"] if b["status"] == "empty")
                    fit_jitter_pos += sum(1 for b in j_boxes if b["status"] == "single_instance")

            # Match empty-box ratio in jitter_gt_boxes on train_fit exactly to real_pred_boxes!
            target_empty_ratio = float(fit_real_empty) / max(1.0, float(fit_real_pos))
            target_n_empty = int(round(fit_jitter_pos * target_empty_ratio))
            fit_rows = [r for r in manifest_rows if r["subsplit"] == "train_fit"]
            added_empty = 0
            if fit_rows and target_n_empty > 0:
                # Cycle over shuffled fit_rows to distribute empty boxes evenly
                order = list(range(len(fit_rows)))
                rng_j.shuffle(order)
                ptr = 0
                attempts = 0
                while added_empty < target_n_empty and attempts < target_n_empty * 10:
                    attempts += 1
                    row = fit_rows[order[ptr % len(order)]]
                    ptr += 1
                    gt_union = load_binary_gt(row["gt"])
                    eb = sample_random_empty_box(gt_union, empty_box_sizes_norm, rng_j)
                    if eb is not None:
                        row["jitter_gt_boxes"].append({
                            "box": [round(v, 2) for v in eb],
                            "status": "empty",
                            "gt_idx": -1,
                            "dominant_share": 0.0,
                        })
                        added_empty += 1
            print(
                f"  [Matched Empty Ratio on train_fit] real_pred: pos={fit_real_pos}, empty={fit_real_empty} "
                f"({100*fit_real_empty/max(1,fit_real_pos+fit_real_empty):.1f}%) | "
                f"jitter_gt_matched: pos={fit_jitter_pos}, empty={added_empty} "
                f"({100*added_empty/max(1,fit_jitter_pos+added_empty):.1f}%)"
            )

        out_manifest = cache_root / f"prompts_{sp_name}.json"
        out_manifest.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
        elapsed = time.time() - t_sp
        summary[sp_name] = {
            "n_images": len(manifest_rows),
            "new_embeddings_cached": n_cached_new,
            "elapsed_sec": round(elapsed, 1),
            "real_box_status_counts": dict(status_counts),
        }
        print(f"  [SAVED] {out_manifest} ({elapsed:.1f}s) | real box statuses: {dict(status_counts)}")

    summary["total_elapsed_sec"] = round(time.time() - t_all, 1)
    (cache_root / "cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Cache preparation finished in {summary['total_elapsed_sec']:.1f}s -> {cache_root}")


if __name__ == "__main__":
    main()

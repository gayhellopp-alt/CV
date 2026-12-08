"""Lever 2B quick feasibility check: Fixed 3x3 grid vs Dynamic Peak-Centered Crop at Masked Residual Peak."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map, load_rgb_image, make_or_load_nc4k_splits
from src.metrics_and_matching import (
    evaluate_local_window,
    extract_connected_components,
    extract_gt_instances,
    instance_coverages,
    mask_dice,
)
from src.model_wrapper import SINetV2Wrapper, logits_to_prob_raw
from src.windows import build_global_and_crop_batch, get_centered_window, get_grid_windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc4k_root", type=str, default=str(ROOT / "data" / "NC4K"))
    parser.add_argument("--weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--split_json", type=str, default=str(ROOT / "data" / "nc4k_splits.json"))
    parser.add_argument("--max_images", type=int, default=600)
    parser.add_argument("--out_path", type=str, default=str(ROOT / "results" / "day12_dev" / "lever2b_dynamic_crop.txt"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = SINetV2Wrapper(args.weights, device=device)
    splits = make_or_load_nc4k_splits(Path(args.nc4k_root), Path(args.split_json))
    records = splits["meta_dev"][: args.max_images]

    kernel_dil = np.ones((15, 15), np.uint8)
    tot_m0 = tot_m01 = 0

    grid_stats = {"rec0": 0, "rec01": 0, "fp": 0, "dd": []}
    dyn_stats = {"rec0": 0, "rec01": 0, "fp": 0, "dd": []}
    dyn_oracle_stats = {"rec0": 0, "rec01": 0, "fp": 0, "dd": []}  # dynamic crop centered on missed GT center!

    with torch.no_grad():
        for rec in tqdm(records, desc="Testing 3x3 Grid vs Dynamic Centered Crop"):
            rgb = load_rgb_image(rec["img"])
            gt_union = load_binary_gt(rec["gt"])
            h, w = gt_union.shape
            if rec["inst"]:
                inst_map = load_instance_map(rec["inst"])
                if inst_map.shape[:2] != (h, w):
                    inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
                gt_instances = extract_gt_instances(inst_map)
            else:
                gt_instances = []
            if not gt_instances:
                gt_instances = extract_connected_components(gt_union, min_area_ratio=0.0, min_pixels=16)

            grid_wins = get_grid_windows(h, w, grid_n=3, win_frac=0.5)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0

            # Global pass first
            batch_g = build_global_and_crop_batch(img_t, [], input_size=352)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                g_logit = wrapper.predict_logits(batch_g)
            g_logit_hw = F.interpolate(g_logit.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            prob_raw_hw = logits_to_prob_raw(g_logit_hw).cpu().numpy()
            m0 = prob_raw_hw >= 0.5
            base_dice = mask_dice(m0, gt_union)
            covs_0 = instance_coverages(m0, gt_instances)

            missed01_ids = [j for j, c in enumerate(covs_0) if c < 0.1]
            tot_m0 += sum(1 for c in covs_0 if c == 0.0)
            tot_m01 += len(missed01_ids)

            m0_dil = cv2.dilate(m0.astype(np.uint8), kernel_dil, iterations=1).astype(bool)
            residual_prob = prob_raw_hw * np.logical_not(m0_dil).astype(np.float32)

            # 1) Best 3x3 grid window by Masked-ResPeak-Max
            grid_k = int(np.argmax([float(residual_prob[y1:y2, x1:x2].max()) for (y1, x1, y2, x2) in grid_wins]))
            win_grid = grid_wins[grid_k]

            # 2) Dynamic centered crop around argmax pixel of residual_prob (smoothed lightly 9x9 to avoid 1-px noise)
            res_smooth = cv2.GaussianBlur(residual_prob, (9, 9), 0)
            flat_idx = int(np.argmax(res_smooth))
            cy, cx = divmod(flat_idx, w)
            win_dyn = get_centered_window(cy, cx, h, w, win_frac=0.5)

            # 3) Oracle dynamic centered crop on missed GT centroid (tests how much 3x3 grid truncation hurts!)
            crops_to_run = [win_grid, win_dyn]
            has_gt_dyn = False
            if missed01_ids:
                # Pick largest missed GT instance
                j_miss = max(missed01_ids, key=lambda j: int(gt_instances[j].sum()))
                ys, xs = np.where(gt_instances[j_miss])
                win_gt_dyn = get_centered_window(float(ys.mean()), float(xs.mean()), h, w, win_frac=0.5)
                crops_to_run.append(win_gt_dyn)
                has_gt_dyn = True

            batch_c = build_global_and_crop_batch(img_t, crops_to_run, input_size=352)[1:]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                c_logits = wrapper.predict_logits(batch_c).float()

            def eval_one(logit_i, wb):
                y1, x1, y2, x2 = wb
                p = torch.sigmoid(
                    F.interpolate(logit_i.unsqueeze(0), size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)[0, 0]
                ).cpu().numpy()
                full_b = np.zeros((h, w), dtype=bool)
                full_b[y1:y2, x1:x2] = p >= 0.5
                return evaluate_local_window(full_b, m0, gt_instances, gt_union, covs_0, wb, base_dice, "iop_dedup")

            ev_g = eval_one(c_logits[0], win_grid)
            ev_d = eval_one(c_logits[1], win_dyn)
            for st, ev in [(grid_stats, ev_g), (dyn_stats, ev_d)]:
                st["rec0"] += ev.recovered_strict0
                st["rec01"] += ev.recovered_lt01
                st["fp"] += ev.new_fp
                st["dd"].append(ev.delta_dice)

            if has_gt_dyn:
                ev_o = eval_one(c_logits[2], crops_to_run[2])
                dyn_oracle_stats["rec0"] += ev_o.recovered_strict0
                dyn_oracle_stats["rec01"] += ev_o.recovered_lt01
                dyn_oracle_stats["fp"] += ev_o.new_fp
                dyn_oracle_stats["dd"].append(ev_o.delta_dice)
            else:
                dyn_oracle_stats["dd"].append(0.0)

    n = len(records)
    lines = [
        "=" * 90,
        f"LEVER 2B CHECK: FIXED 3x3 GRID vs DYNAMIC PEAK-CENTERED CROP (NC4K-dev, N={n})",
        f"Total Missed: c=0: {tot_m0}, c<0.1: {tot_m01}",
        "=" * 90,
        f"  Fixed 3x3 Grid (Masked-ResPeak):   Rec(c=0)={grid_stats['rec0']:3d} ({100*grid_stats['rec0']/max(1,tot_m0):5.1f}%) | "
        f"Rec(c<0.1)={grid_stats['rec01']:3d} ({100*grid_stats['rec01']/max(1,tot_m01):5.1f}%) | NewFP/img={grid_stats['fp']/n:.3f} | dDice={np.mean(grid_stats['dd']):+.4f}",
        f"  Dynamic Peak-Centered (ResPeak):   Rec(c=0)={dyn_stats['rec0']:3d} ({100*dyn_stats['rec0']/max(1,tot_m0):5.1f}%) | "
        f"Rec(c<0.1)={dyn_stats['rec01']:3d} ({100*dyn_stats['rec01']/max(1,tot_m01):5.1f}%) | NewFP/img={dyn_stats['fp']/n:.3f} | dDice={np.mean(dyn_stats['dd']):+.4f}",
        f"  Dynamic Oracle (GT-centroid crop): Rec(c=0)={dyn_oracle_stats['rec0']:3d} ({100*dyn_oracle_stats['rec0']/max(1,tot_m0):5.1f}%) | "
        f"Rec(c<0.1)={dyn_oracle_stats['rec01']:3d} ({100*dyn_oracle_stats['rec01']/max(1,tot_m01):5.1f}%) | NewFP/img={dyn_oracle_stats['fp']/n:.3f} | dDice={np.mean(dyn_oracle_stats['dd']):+.4f}",
    ]
    text = "\n".join(lines)
    print(text)
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()

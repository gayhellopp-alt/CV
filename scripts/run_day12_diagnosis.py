"""Day 1-2 comprehensive diagnosis, attribution baselines, and feature caching on unseen NC4K-dev."""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple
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
    extract_gt_instances,
    instance_coverages,
    mask_dice,
)
from src.model_wrapper import SINetV2Wrapper, logits_to_prob_minmax, logits_to_prob_raw
from src.windows import build_global_and_crop_batch, get_grid_windows, normalize_resized_image


def pool_window_feature(
    feat_map: torch.Tensor,
    win_box_norm: Tuple[float, float, float, float],
    weight_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average + Max pool a (C, Hf, Wf) feature map over normalized box (y1, x1, y2, x2)."""
    c, hf, wf = feat_map.shape
    y1 = max(0, min(hf - 1, int(math.floor(win_box_norm[0] * hf))))
    x1 = max(0, min(wf - 1, int(math.floor(win_box_norm[1] * wf))))
    y2 = max(y1 + 1, min(hf, int(math.ceil(win_box_norm[2] * hf))))
    x2 = max(x1 + 1, min(wf, int(math.ceil(win_box_norm[3] * wf))))
    sub = feat_map[:, y1:y2, x1:x2]
    if weight_map is not None:
        w_sub = weight_map[:, y1:y2, x1:x2]
        denom = w_sub.sum().clamp(min=1e-6)
        avg_p = (sub * w_sub).sum(dim=(1, 2)) / denom
        max_p = (sub * (w_sub > 0.5).float()).amax(dim=(1, 2))
    else:
        avg_p = sub.mean(dim=(1, 2))
        max_p = sub.amax(dim=(1, 2))
    return torch.cat([avg_p, max_p], dim=0)


def compute_image_grad_energy(rgb: np.ndarray) -> np.ndarray:
    """Simple Sobel gradient magnitude map in [0, 1] for texture clutter baseline."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return mag


def evaluate_global_variant(
    prob_full: np.ndarray,
    gt_instances: List[np.ndarray],
    gt_union: np.ndarray,
    m0_covs: List[float],
    thresh: float = 0.5,
) -> Dict[str, float]:
    """Evaluate a global alternative (e.g. TTA-352, HiRes-480/512) on overall Dice and missed recovery."""
    pred_bin = prob_full >= thresh
    dice = mask_dice(pred_bin, gt_union)
    mae = float(np.abs(prob_full - gt_union.astype(np.float32)).mean())

    # Check how many Base-352 missed instances are now covered (IoU >= 0.5 on instance, or coverage >= 0.5)
    # Use the exact same connected-component 1-to-1 matching against GT instances
    from src.metrics_and_matching import extract_connected_components, mask_iou
    from scipy.optimize import linear_sum_assignment

    comps = extract_connected_components(pred_bin)
    rec0 = 0
    rec01 = 0
    fp_cnt = 0
    if comps and gt_instances:
        iou_mat = np.zeros((len(comps), len(gt_instances)), dtype=np.float32)
        for i, p in enumerate(comps):
            for j, g in enumerate(gt_instances):
                iou_mat[i, j] = mask_iou(p, g)
        r_ind, c_ind = linear_sum_assignment(-iou_mat)
        matched_p = set()
        for r, c in zip(r_ind, c_ind):
            if iou_mat[r, c] >= 0.5:
                matched_p.add(r)
                if m0_covs[c] == 0.0:
                    rec0 += 1
                if m0_covs[c] < 0.1:
                    rec01 += 1
        fp_cnt = len(comps) - len(matched_p)
    else:
        fp_cnt = len(comps)

    return {
        "dice": dice,
        "mae": mae,
        "rec_strict0": rec0,
        "rec_lt01": rec01,
        "total_fp_comps": fp_cnt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc4k_root", type=str, default=str(ROOT / "data" / "NC4K"))
    parser.add_argument("--weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--split_json", type=str, default=str(ROOT / "data" / "nc4k_splits.json"))
    parser.add_argument("--split_name", type=str, default="meta_dev")
    parser.add_argument("--max_images", type=int, default=600)
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "day12_dev"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_or_load_nc4k_splits(Path(args.nc4k_root), Path(args.split_json))
    records = splits[args.split_name][: args.max_images]
    print(f"[INFO] Loaded {len(records)} images from NC4K split '{args.split_name}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = SINetV2Wrapper(args.weights, device=device)

    # Storage for summary & cache
    raw_thresholds = [0.3, 0.5, 0.7, 0.85]
    empty_win_stats = {
        "minmax_0.5": {"empty_total": 0, "triggered": 0, "fp_pix_ratio_sum": 0.0},
    }
    for th in raw_thresholds:
        empty_win_stats[f"raw_{th}"] = {"empty_total": 0, "triggered": 0, "fp_pix_ratio_sum": 0.0}

    per_image_records = []
    cached_feats = {
        "ids": [],
        "x2_rfb": [],
        "x3_rfb": [],
        "x4_rfb": [],
        "x2_rfb_sup": [],
        "x3_rfb_sup": [],
        "x4_rfb_sup": [],
        "stats": [],          # (N, 9, 10) hand-crafted scalar stats per window
        "y_rec0": [],         # (N, 9) int recovered strict0
        "y_rec01": [],        # (N, 9) int recovered lt01
        "y_new_fp": [],       # (N, 9) int new FP (iop_dedup, raw 0.5)
        "y_delta_dice": [],   # (N, 9) float delta dice
        "has_missed0": [],    # (N,) bool
        "has_missed01": [],   # (N,) bool
        "is_multi_obj": [],   # (N,) bool
    }

    t0 = time.time()
    kernel_dil = np.ones((15, 15), np.uint8)

    with torch.no_grad():
        for rec in tqdm(records, desc="Diagnosing NC4K-dev"):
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
                # Fallback to GT connected components if instance map missing/empty
                from src.metrics_and_matching import extract_connected_components
                gt_instances = extract_connected_components(gt_union, min_area_ratio=0.0, min_pixels=16)

            windows = get_grid_windows(h, w, grid_n=3, win_frac=0.5)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0

            # 1) Global + 9 windows in ONE batched forward (FP16)
            batch_352 = build_global_and_crop_batch(img_t, windows, input_size=352)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits_all, feats_all = wrapper.forward_full(batch_352, return_backbone=False)
                # 2) TTA hflip (352)
                global_flip = torch.flip(batch_352[0:1], dims=[3])
                logits_flip = torch.flip(wrapper.predict_logits(global_flip), dims=[3])
                # 3) Equal-compute HiRes global 480 and 512
                img_480 = normalize_resized_image(img_t, 480)
                logits_480 = wrapper.predict_logits(img_480)
                img_512 = normalize_resized_image(img_t, 512)
                logits_512 = wrapper.predict_logits(img_512)

            logits_all = logits_all.float()
            logits_global = logits_all[0, 0]  # (352, 352)

            # Upsample global maps to (h, w)
            global_logit_hw = F.interpolate(
                logits_all[0:1], size=(h, w), mode="bilinear", align_corners=False
            )[0, 0]
            prob_raw_hw = logits_to_prob_raw(global_logit_hw).cpu().numpy()
            prob_mm_hw = logits_to_prob_minmax(global_logit_hw).cpu().numpy()

            # TTA, 480, 512 raw probs
            tta_logit_hw = F.interpolate(
                0.5 * (logits_all[0:1] + logits_flip.float()), size=(h, w), mode="bilinear", align_corners=False
            )[0, 0]
            prob_tta_hw = torch.sigmoid(tta_logit_hw).cpu().numpy()
            prob_480_hw = torch.sigmoid(
                F.interpolate(logits_480.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            ).cpu().numpy()
            prob_512_hw = torch.sigmoid(
                F.interpolate(logits_512.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            ).cpu().numpy()

            # Primary baseline protocol: raw sigmoid >= 0.5
            m0 = prob_raw_hw >= 0.5
            base_dice = mask_dice(m0, gt_union)
            base_mae = float(np.abs(prob_raw_hw - gt_union.astype(np.float32)).mean())

            m0_mm = prob_mm_hw >= 0.5
            base_mm_dice = mask_dice(m0_mm, gt_union)
            base_mm_mae = float(np.abs(prob_mm_hw - gt_union.astype(np.float32)).mean())

            covs_0 = instance_coverages(m0, gt_instances)
            covs_0_mm = instance_coverages(m0_mm, gt_instances)

            n_inst = len(gt_instances)
            is_multi = n_inst >= 2
            missed0_ids = [j for j, c in enumerate(covs_0) if c == 0.0]
            missed01_ids = [j for j, c in enumerate(covs_0) if c < 0.1]
            # Secondary missed in multi-object scene: at least one instance found (c >= 0.1) AND at least one missed
            found_any = any(c >= 0.1 for c in covs_0)
            sec_missed0_ids = missed0_ids if (is_multi and found_any) else []
            sec_missed01_ids = missed01_ids if (is_multi and found_any) else []

            # Evaluate global controls
            eval_base = evaluate_global_variant(prob_raw_hw, gt_instances, gt_union, covs_0, 0.5)
            eval_tta = evaluate_global_variant(prob_tta_hw, gt_instances, gt_union, covs_0, 0.5)
            eval_480 = evaluate_global_variant(prob_480_hw, gt_instances, gt_union, covs_0, 0.5)
            eval_512 = evaluate_global_variant(prob_512_hw, gt_instances, gt_union, covs_0, 0.5)

            # Prepare heuristic maps on global output
            m0_dil = cv2.dilate(m0.astype(np.uint8), kernel_dil, iterations=1).astype(bool)
            outside_m0 = np.logical_not(m0_dil)
            residual_prob = prob_raw_hw * outside_m0.astype(np.float32)

            p_clip = np.clip(prob_raw_hw, 1e-6, 1.0 - 1e-6)
            entropy_map = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
            grad_map = compute_image_grad_energy(rgb)

            # Coarse S_g prob for scalar stats
            sg_prob_hw = torch.sigmoid(
                F.interpolate(feats_all["S_g_pred"][0:1].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            ).cpu().numpy()
            sg_res_prob = sg_prob_hw * outside_m0.astype(np.float32)

            # Extract global feature maps (index 0) and suppression mask (1 - M_0) at feature resolutions
            m0_t = torch.from_numpy(m0_dil.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)  # (1,1,h,w)
            sup_x2 = 1.0 - F.interpolate(m0_t, size=feats_all["x2_rfb"].shape[2:], mode="area")[0]
            sup_x3 = 1.0 - F.interpolate(m0_t, size=feats_all["x3_rfb"].shape[2:], mode="area")[0]
            sup_x4 = 1.0 - F.interpolate(m0_t, size=feats_all["x4_rfb"].shape[2:], mode="area")[0]

            f_x2 = feats_all["x2_rfb"][0].float()
            f_x3 = feats_all["x3_rfb"][0].float()
            f_x4 = feats_all["x4_rfb"][0].float()

            w_x2_list, w_x3_list, w_x4_list = [], [], []
            w_x2s_list, w_x3s_list, w_x4s_list = [], [], []
            w_stats_list = []
            win_evals_iop_05 = []
            win_evals_naive_05 = []
            win_evals_iop_07 = []

            global_max_p = float(prob_raw_hw.max())
            global_fg_ratio = float(m0.mean())

            for k, win_box in enumerate(windows):
                y1, x1, y2, x2 = win_box
                wh, ww = y2 - y1, x2 - x1

                # Upsample window k logit back to (wh, ww)
                w_logit = F.interpolate(
                    logits_all[k + 1 : k + 2], size=(wh, ww), mode="bilinear", align_corners=False
                )[0, 0]
                w_prob_raw = logits_to_prob_raw(w_logit).cpu().numpy()
                w_prob_mm = logits_to_prob_minmax(w_logit).cpu().numpy()

                # Empty-window hallucination audit across protocols
                gt_in_win = bool(gt_union[y1:y2, x1:x2].any())
                if not gt_in_win:
                    from src.metrics_and_matching import extract_connected_components
                    # minmax 0.5
                    empty_win_stats["minmax_0.5"]["empty_total"] += 1
                    b_mm = w_prob_mm >= 0.5
                    if len(extract_connected_components(b_mm)) > 0:
                        empty_win_stats["minmax_0.5"]["triggered"] += 1
                    empty_win_stats["minmax_0.5"]["fp_pix_ratio_sum"] += float(b_mm.mean())

                    for th in raw_thresholds:
                        key = f"raw_{th}"
                        empty_win_stats[key]["empty_total"] += 1
                        b_raw = w_prob_raw >= th
                        if len(extract_connected_components(b_raw)) > 0:
                            empty_win_stats[key]["triggered"] += 1
                        empty_win_stats[key]["fp_pix_ratio_sum"] += float(b_raw.mean())

                # Map binary predictions to full image canvas
                local_bin_05 = np.zeros((h, w), dtype=bool)
                local_bin_05[y1:y2, x1:x2] = w_prob_raw >= 0.5

                local_bin_07 = np.zeros((h, w), dtype=bool)
                local_bin_07[y1:y2, x1:x2] = w_prob_raw >= 0.7

                ev_iop_05 = evaluate_local_window(
                    local_bin_05, m0, gt_instances, gt_union, covs_0, win_box, base_dice, dedup_mode="iop_dedup"
                )
                ev_naive_05 = evaluate_local_window(
                    local_bin_05, m0, gt_instances, gt_union, covs_0, win_box, base_dice, dedup_mode="naive_union"
                )
                ev_iop_07 = evaluate_local_window(
                    local_bin_07, m0, gt_instances, gt_union, covs_0, win_box, base_dice, dedup_mode="iop_dedup"
                )

                win_evals_iop_05.append(ev_iop_05)
                win_evals_naive_05.append(ev_naive_05)
                win_evals_iop_07.append(ev_iop_07)

                # Heuristic scores & scalar stats for window k
                res_patch = residual_prob[y1:y2, x1:x2]
                sg_res_patch = sg_res_prob[y1:y2, x1:x2]
                ent_patch = entropy_map[y1:y2, x1:x2]
                ent_out_patch = ent_patch * outside_m0[y1:y2, x1:x2].astype(np.float32)
                m0_overlap = float(m0[y1:y2, x1:x2].mean())
                grad_mean = float(grad_map[y1:y2, x1:x2].mean())

                flat_res = res_patch.ravel()
                top_k_n = max(1, int(0.01 * flat_res.size))
                top1pct_res = float(np.partition(flat_res, -top_k_n)[-top_k_n:].mean())

                stats_vec = [
                    float(res_patch.max()),          # 0: max masked residual prob
                    top1pct_res,                     # 1: top-1% masked residual prob
                    float(res_patch.mean()),         # 2: mean masked residual prob
                    float(sg_res_patch.max()),       # 3: max coarse S_g masked residual prob
                    float(ent_patch.mean()),         # 4: naive mean entropy (includes M_0 edge)
                    float(ent_out_patch.mean()),     # 5: outside-M_0 mean entropy
                    m0_overlap,                      # 6: M_0 overlap fraction in window
                    grad_mean,                       # 7: texture/edge energy in window
                    global_max_p,                    # 8: global max prob
                    global_fg_ratio,                 # 9: global M_0 foreground ratio
                ]
                w_stats_list.append(stats_vec)

                # Feature pooling (unmasked & foreground-suppressed)
                box_norm = (y1 / h, x1 / w, y2 / h, x2 / w)
                w_x2_list.append(pool_window_feature(f_x2, box_norm, None).half().cpu())
                w_x3_list.append(pool_window_feature(f_x3, box_norm, None).half().cpu())
                w_x4_list.append(pool_window_feature(f_x4, box_norm, None).half().cpu())
                w_x2s_list.append(pool_window_feature(f_x2, box_norm, sup_x2).half().cpu())
                w_x3s_list.append(pool_window_feature(f_x3, box_norm, sup_x3).half().cpu())
                w_x4s_list.append(pool_window_feature(f_x4, box_norm, sup_x4).half().cpu())

            # Pack per-image summary
            def pack_win_list(ev_list):
                return [
                    {
                        "rec0": e.recovered_strict0,
                        "rec01": e.recovered_lt01,
                        "rec0_ids": e.recovered_strict0_ids,
                        "rec01_ids": e.recovered_lt01_ids,
                        "new_fp": e.new_fp,
                        "suppressed": e.suppressed_dups,
                        "delta_dice": round(e.delta_dice, 6),
                        "merged_dice": round(e.merged_dice, 6),
                        "is_empty": e.is_empty_gt_window,
                        "empty_trig": e.empty_win_triggered,
                    }
                    for e in ev_list
                ]

            per_image_records.append(
                {
                    "id": rec["id"],
                    "h": h,
                    "w": w,
                    "n_inst": n_inst,
                    "is_multi": is_multi,
                    "base_dice": round(base_dice, 6),
                    "base_mae": round(base_mae, 6),
                    "base_mm_dice": round(base_mm_dice, 6),
                    "base_mm_mae": round(base_mm_mae, 6),
                    "covs_0": [round(c, 5) for c in covs_0],
                    "covs_0_mm": [round(c, 5) for c in covs_0_mm],
                    "missed0_ids": missed0_ids,
                    "missed01_ids": missed01_ids,
                    "sec_missed0_ids": sec_missed0_ids,
                    "sec_missed01_ids": sec_missed01_ids,
                    "eval_base": eval_base,
                    "eval_tta": eval_tta,
                    "eval_480": eval_480,
                    "eval_512": eval_512,
                    "stats": w_stats_list,
                    "win_iop_05": pack_win_list(win_evals_iop_05),
                    "win_naive_05": pack_win_list(win_evals_naive_05),
                    "win_iop_07": pack_win_list(win_evals_iop_07),
                }
            )

            cached_feats["ids"].append(rec["id"])
            cached_feats["x2_rfb"].append(torch.stack(w_x2_list, dim=0))
            cached_feats["x3_rfb"].append(torch.stack(w_x3_list, dim=0))
            cached_feats["x4_rfb"].append(torch.stack(w_x4_list, dim=0))
            cached_feats["x2_rfb_sup"].append(torch.stack(w_x2s_list, dim=0))
            cached_feats["x3_rfb_sup"].append(torch.stack(w_x3s_list, dim=0))
            cached_feats["x4_rfb_sup"].append(torch.stack(w_x4s_list, dim=0))
            cached_feats["stats"].append(torch.tensor(w_stats_list, dtype=torch.float32))
            cached_feats["y_rec0"].append(torch.tensor([e.recovered_strict0 for e in win_evals_iop_05], dtype=torch.int16))
            cached_feats["y_rec01"].append(torch.tensor([e.recovered_lt01 for e in win_evals_iop_05], dtype=torch.int16))
            cached_feats["y_new_fp"].append(torch.tensor([e.new_fp for e in win_evals_iop_05], dtype=torch.int16))
            cached_feats["y_delta_dice"].append(torch.tensor([e.delta_dice for e in win_evals_iop_05], dtype=torch.float32))
            cached_feats["has_missed0"].append(len(missed0_ids) > 0)
            cached_feats["has_missed01"].append(len(missed01_ids) > 0)
            cached_feats["is_multi_obj"].append(is_multi)

    elapsed = time.time() - t0
    print(f"\n[DONE] Processed {len(records)} images in {elapsed:.1f}s ({elapsed/len(records):.3f}s/img)")

    # Stack and save feature cache
    save_cache = {
        "ids": cached_feats["ids"],
        "x2_rfb": torch.stack(cached_feats["x2_rfb"], dim=0),
        "x3_rfb": torch.stack(cached_feats["x3_rfb"], dim=0),
        "x4_rfb": torch.stack(cached_feats["x4_rfb"], dim=0),
        "x2_rfb_sup": torch.stack(cached_feats["x2_rfb_sup"], dim=0),
        "x3_rfb_sup": torch.stack(cached_feats["x3_rfb_sup"], dim=0),
        "x4_rfb_sup": torch.stack(cached_feats["x4_rfb_sup"], dim=0),
        "stats": torch.stack(cached_feats["stats"], dim=0),
        "y_rec0": torch.stack(cached_feats["y_rec0"], dim=0),
        "y_rec01": torch.stack(cached_feats["y_rec01"], dim=0),
        "y_new_fp": torch.stack(cached_feats["y_new_fp"], dim=0),
        "y_delta_dice": torch.stack(cached_feats["y_delta_dice"], dim=0),
        "has_missed0": torch.tensor(cached_feats["has_missed0"], dtype=torch.bool),
        "has_missed01": torch.tensor(cached_feats["has_missed01"], dtype=torch.bool),
        "is_multi_obj": torch.tensor(cached_feats["is_multi_obj"], dtype=torch.bool),
    }
    torch.save(save_cache, out_dir / "dev_feature_cache.pt")
    with open(out_dir / "dev_per_image.json", "w", encoding="utf-8") as f:
        json.dump(per_image_records, f, ensure_ascii=False)
    with open(out_dir / "empty_window_stats.json", "w", encoding="utf-8") as f:
        json.dump(empty_win_stats, f, ensure_ascii=False, indent=2)

    # Print rich summary tables immediately
    summarize_results(per_image_records, empty_win_stats, out_dir / "summary_report.txt")


def summarize_results(records: List[Dict], empty_stats: Dict, report_path: Path) -> None:
    lines: List[str] = []
    n = len(records)
    total_inst = sum(r["n_inst"] for r in records)
    n_single_imgs = sum(1 for r in records if not r["is_multi"])
    n_multi_imgs = sum(1 for r in records if r["is_multi"])

    tot_m0 = sum(len(r["missed0_ids"]) for r in records)
    tot_m01 = sum(len(r["missed01_ids"]) for r in records)
    single_m0 = sum(len(r["missed0_ids"]) for r in records if not r["is_multi"])
    single_m01 = sum(len(r["missed01_ids"]) for r in records if not r["is_multi"])
    multi_m0 = sum(len(r["missed0_ids"]) for r in records if r["is_multi"])
    multi_m01 = sum(len(r["missed01_ids"]) for r in records if r["is_multi"])
    sec_m0 = sum(len(r["sec_missed0_ids"]) for r in records)
    sec_m01 = sum(len(r["sec_missed01_ids"]) for r in records)

    lines.append("=" * 84)
    lines.append(f"DAY 1-2 UNSEEN NC4K-DEV DIAGNOSIS SUMMARY (N = {n} images, {total_inst} instances)")
    lines.append("=" * 84)
    lines.append(f"Single-object imgs: {n_single_imgs} ({100*n_single_imgs/n:.1f}%) | Multi-object imgs: {n_multi_imgs} ({100*n_multi_imgs/n:.1f}%)")
    lines.append(f"Base-352 (raw sigmoid>=0.5): Dice = {np.mean([r['base_dice'] for r in records]):.4f}, MAE = {np.mean([r['base_mae'] for r in records]):.4f}")
    lines.append(f"Base-352 (official minmax>=0.5): Dice = {np.mean([r['base_mm_dice'] for r in records]):.4f}, MAE = {np.mean([r['base_mm_mae'] for r in records]):.4f}")
    lines.append("")
    lines.append("[1] NATURAL FIRST-ROUND MISSES (Base-352 raw sigmoid >= 0.5)")
    lines.append(f"  All instances:        c=0: {tot_m0:4d}/{total_inst} ({100*tot_m0/total_inst:.2f}%) | c<0.1: {tot_m01:4d}/{total_inst} ({100*tot_m01/total_inst:.2f}%)")
    lines.append(f"  Single-object imgs:   c=0: {single_m0:4d} | c<0.1: {single_m01:4d}")
    lines.append(f"  Multi-object imgs:    c=0: {multi_m0:4d} | c<0.1: {multi_m01:4d} (of which secondary miss when >=1 found: c=0: {sec_m0}, c<0.1: {sec_m01})")

    lines.append("")
    lines.append("[2] LEVER 1 DIAGNOSTIC: PURE-BACKGROUND EMPTY WINDOW HALLUCINATION")
    for k, v in empty_stats.items():
        et = max(1, v["empty_total"])
        lines.append(f"  {k:12s} | Empty windows: {et:4d} | Triggered FPR: {100*v['triggered']/et:6.2f}% | Mean FP pixel ratio: {100*v['fp_pix_ratio_sum']/et:6.2f}%")

    lines.append("")
    lines.append("[3] GLOBAL EQUAL-COMPUTE ATTRIBUTION BASELINES (vs Base-352 raw >= 0.5)")
    for label, key in [
        ("Base-352 (1x)", "eval_base"),
        ("TTA-352 hflip (2x)", "eval_tta"),
        ("HiRes-480 (1.86x)", "eval_480"),
        ("HiRes-512 (2.11x)", "eval_512"),
    ]:
        d = np.mean([r[key]["dice"] for r in records])
        dd = d - np.mean([r["base_dice"] for r in records])
        mae = np.mean([r[key]["mae"] for r in records])
        r0 = sum(r[key]["rec_strict0"] for r in records)
        r01 = sum(r[key]["rec_lt01"] for r in records)
        fp = np.mean([r[key]["total_fp_comps"] for r in records])
        lines.append(
            f"  {label:20s} | Rec(c=0): {r0:3d}/{tot_m0} ({100*r0/max(1,tot_m0):5.1f}%) | "
            f"Rec(c<0.1): {r01:3d}/{tot_m01} ({100*r01/max(1,tot_m01):5.1f}%) | "
            f"Dice: {d:.4f} ({dd:+.4f}) | MAE: {mae:.4f} | FP/img: {fp:.3f}"
        )

    def eval_window_policy(name: str, win_key: str, selector_fn) -> str:
        r0_tot = r01_tot = r0_sec = r01_sec = 0
        pos_imgs_0 = pos_imgs_01 = 0
        fp_tot = 0
        dd_list = []
        calls = 0
        for r in records:
            idx = selector_fn(r)
            if idx is None:
                dd_list.append(0.0)
                continue
            calls += 1
            w_ev = r[win_key][idx]
            r0_tot += w_ev["rec0"]
            r01_tot += w_ev["rec01"]
            if w_ev["rec0"] > 0:
                pos_imgs_0 += 1
            if w_ev["rec01"] > 0:
                pos_imgs_01 += 1
            sec0_set = set(r["sec_missed0_ids"])
            sec01_set = set(r["sec_missed01_ids"])
            r0_sec += sum(1 for x in w_ev["rec0_ids"] if x in sec0_set)
            r01_sec += sum(1 for x in w_ev["rec01_ids"] if x in sec01_set)
            fp_tot += w_ev["new_fp"]
            dd_list.append(w_ev["delta_dice"])
        mean_dd = float(np.mean(dd_list))
        return (
            f"  {name:30s} | Call: {100*calls/n:5.1f}% | "
            f"Rec(c=0): {r0_tot:3d}/{tot_m0} ({100*r0_tot/max(1,tot_m0):5.1f}%, {pos_imgs_0} imgs) | "
            f"Rec(c<0.1): {r01_tot:3d}/{tot_m01} ({100*r01_tot/max(1,tot_m01):5.1f}%, {pos_imgs_01} imgs) | "
            f"SecRec(c<0.1): {r01_sec:2d}/{sec_m01} | NewFP/img: {fp_tot/n:.3f} | dDice: {mean_dd:+.4f}"
        )

    # Random-1 averaged over 20 seeds
    def eval_random_policy(win_key: str) -> str:
        rng = np.random.default_rng(42)
        r0s, r01s, fps, dds = [], [], [], []
        for _ in range(20):
            r0_t = r01_t = fp_t = 0
            dd_l = []
            for r in records:
                idx = int(rng.integers(0, 9))
                w_ev = r[win_key][idx]
                r0_t += w_ev["rec0"]
                r01_t += w_ev["rec01"]
                fp_t += w_ev["new_fp"]
                dd_l.append(w_ev["delta_dice"])
            r0s.append(r0_t)
            r01s.append(r01_t)
            fps.append(fp_t / n)
            dds.append(float(np.mean(dd_l)))
        return (
            f"  {'Random-1 (20-seed mean±sd)':30s} | Call: 100.0% | "
            f"Rec(c=0): {np.mean(r0s):5.1f}±{np.std(r0s):3.1f} ({100*np.mean(r0s)/max(1,tot_m0):5.1f}%) | "
            f"Rec(c<0.1): {np.mean(r01s):5.1f}±{np.std(r01s):3.1f} ({100*np.mean(r01s)/max(1,tot_m01):5.1f}%) | "
            f"NewFP/img: {np.mean(fps):.3f} | dDice: {np.mean(dds):+.4f}"
        )

    def oracle1_selector(r, win_key):
        # Best window maximizing rec01, then rec0, then lowest new_fp, then delta_dice
        best_i = max(
            range(9),
            key=lambda i: (
                r[win_key][i]["rec01"],
                r[win_key][i]["rec0"],
                -r[win_key][i]["new_fp"],
                r[win_key][i]["delta_dice"],
            ),
        )
        # For pure upper bound including optimal skip when no window recovers anything:
        return best_i

    def oracle1_skip_selector(r, win_key):
        best_i = oracle1_selector(r, win_key)
        if r[win_key][best_i]["rec01"] > 0:
            return best_i
        return None

    for title, wk in [
        ("[4A] 1-WINDOW POLICIES (raw sigmoid >= 0.5 + IoP DEDUP — PRIMARY)", "win_iop_05"),
        ("[4B] LEVER 3 ABLATION: NAIVE UNION DEDUP (raw sigmoid >= 0.5)", "win_naive_05"),
        ("[4C] STRICTER THRESHOLD CHECK: raw sigmoid >= 0.7 + IoP DEDUP", "win_iop_07"),
    ]:
        lines.append("")
        lines.append(title)
        lines.append(eval_random_policy(wk))
        lines.append(eval_window_policy("Center-1", wk, lambda r: 4))
        lines.append(eval_window_policy("Naive-Entropy-1 (trap check)", wk, lambda r: int(np.argmax([s[4] for s in r["stats"]]))))
        lines.append(eval_window_policy("Masked-Entropy-1 (outside M0)", wk, lambda r: int(np.argmax([s[5] for s in r["stats"]]))))
        lines.append(eval_window_policy("Masked-ResPeak-Max-1", wk, lambda r: int(np.argmax([s[0] for s in r["stats"]]))))
        lines.append(eval_window_policy("Masked-ResPeak-Top1%-1", wk, lambda r: int(np.argmax([s[1] for s in r["stats"]]))))
        lines.append(eval_window_policy("Masked-SgPeak-1 (coarse)", wk, lambda r: int(np.argmax([s[3] for s in r["stats"]]))))
        lines.append(eval_window_policy("Oracle-1 (forced 1 win)", wk, lambda r, k=wk: oracle1_selector(r, k)))
        lines.append(eval_window_policy("Oracle-1 (with ideal skip)", wk, lambda r, k=wk: oracle1_skip_selector(r, k)))

        # Oracle-9 union upper bound
        o9_0 = sum(len(set().union(*[set(w["rec0_ids"]) for w in r[wk]])) for r in records)
        o9_01 = sum(len(set().union(*[set(w["rec01_ids"]) for w in r[wk]])) for r in records)
        lines.append(
            f"  {'Oracle-9 (all 9 windows union)':30s} | Call: 900.0% | "
            f"Rec(c=0): {o9_0:3d}/{tot_m0} ({100*o9_0/max(1,tot_m0):5.1f}%) | "
            f"Rec(c<0.1): {o9_01:3d}/{tot_m01} ({100*o9_01/max(1,tot_m01):5.1f}%)"
        )

    # Call-rate Pareto sweep for Masked-ResPeak-Max-1 (raw 0.5 + IoP)
    lines.append("")
    lines.append("[5] SKIP-THRESHOLD PARETO CURVE: Masked-ResPeak-Max (raw>=0.5 + IoP)")
    max_scores = [max(s[0] for s in r["stats"]) for r in records]
    for target_r in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        tau = float(np.quantile(max_scores, 1.0 - target_r)) if target_r < 1.0 else -1.0
        lines.append(
            eval_window_policy(
                f"ResPeak-Max (r≈{target_r:.1f}, τ={tau:.3f})",
                "win_iop_05",
                lambda r, t=tau: (int(np.argmax([s[0] for s in r["stats"]])) if max(s[0] for s in r["stats"]) > t else None),
            )
        )

    text = "\n".join(lines)
    print(text)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[SAVED] Full diagnosis report -> {report_path}")


if __name__ == "__main__":
    main()

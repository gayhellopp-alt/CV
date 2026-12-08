"""End-to-end 600-image verification of tonight's discoveries on unseen NC4K-meta-dev:
1. Pre-Sigmoid Logit-Energy Anti-Hallucination Gate (unwrapping sigmoid saturation!) + IoP dedup.
2. Full 5-fold OOF evaluation of 10d Physics-Stats Selector + Skip Gate + Logit-Energy Gate.
3. Dynamic Peak-Centered / GT-Centroid Crop vs Fixed 3x3 Grid comparison.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map, load_rgb_image, make_or_load_nc4k_splits
from src.metrics_and_matching import (
    evaluate_local_window,
    extract_connected_components,
    extract_gt_instances,
    filter_local_candidates,
    instance_coverages,
    mask_dice,
    mask_iou,
)
from src.model_wrapper import SINetV2Wrapper
from src.windows import build_global_and_crop_batch, get_centered_window, get_grid_windows


def eval_window_with_logit_gate(
    rl_hw: np.ndarray,
    m0: np.ndarray,
    gt_instances,
    gt_union: np.ndarray,
    covs_0,
    win_box,
    base_dice: float,
    mean_logit_th: float = 0.0,
    max_logit_th: float = 0.0,
    bin_logit_th: float = 0.0,
):
    """Decoupled binarization (rl >= bin_logit_th) + IoP dedup + Pre-Sigmoid Component Logit Gate."""
    h, w = m0.shape
    y1, x1, y2, x2 = win_box
    local_bin_full = np.zeros((h, w), dtype=bool)
    local_bin_full[y1:y2, x1:x2] = rl_hw >= bin_logit_th

    # First run IoP dedup on crisp binarized components
    kept_raw, _, num_sup = filter_local_candidates(local_bin_full, m0, win_box, mode="iop_dedup")

    # Now apply decoupled Pre-Sigmoid Logit-Energy Gate to each kept component
    accepted = []
    for p in kept_raw:
        sub_p = p[y1:y2, x1:x2]
        if not sub_p.any():
            continue
        vals = rl_hw[sub_p]
        if float(vals.mean()) >= mean_logit_th and float(vals.max()) >= max_logit_th:
            accepted.append(p)

    # Check empty window trigger after gate
    is_empty = not bool(gt_union[y1:y2, x1:x2].any())
    # For pure empty-window audit: check if any raw component passes logit gate (independent of m0)
    raw_comps = extract_connected_components(local_bin_full)
    empty_trig = False
    if is_empty:
        for rc in raw_comps:
            sub_r = rc[y1:y2, x1:x2]
            if sub_r.any():
                rv = rl_hw[sub_r]
                if float(rv.mean()) >= mean_logit_th and float(rv.max()) >= max_logit_th:
                    empty_trig = True
                    break

    acc_union = np.zeros((h, w), dtype=bool)
    for p in accepted:
        acc_union |= p
    merged_mask = np.logical_or(m0, acc_union)
    merged_dice = mask_dice(merged_mask, gt_union)
    delta_dice = merged_dice - base_dice

    # 1-to-1 Hungarian matching
    rec0_ids, rec01_ids = [], []
    new_fp = 0
    if accepted and gt_instances:
        from scipy.optimize import linear_sum_assignment
        iou_mat = np.zeros((len(accepted), len(gt_instances)), dtype=np.float32)
        for i, p in enumerate(accepted):
            for j, g in enumerate(gt_instances):
                iou_mat[i, j] = mask_iou(p, g)
        r_ind, c_ind = linear_sum_assignment(-iou_mat)
        matched_p = set()
        for r, c in zip(r_ind, c_ind):
            if iou_mat[r, c] >= 0.5:
                matched_p.add(r)
                if covs_0[c] == 0.0:
                    rec0_ids.append(int(c))
                if covs_0[c] < 0.1:
                    rec01_ids.append(int(c))
        new_fp = len(accepted) - len(matched_p)
    else:
        new_fp = len(accepted)

    return {
        "rec0": len(rec0_ids),
        "rec01": len(rec01_ids),
        "rec0_ids": rec0_ids,
        "rec01_ids": rec01_ids,
        "new_fp": new_fp,
        "delta_dice": delta_dice,
        "is_empty": is_empty,
        "empty_trig": empty_trig,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = SINetV2Wrapper(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth", device=device)
    splits = make_or_load_nc4k_splits(ROOT / "data" / "NC4K", ROOT / "data" / "nc4k_splits.json")
    records = splits["meta_dev"][:600]

    cache = torch.load(ROOT / "results" / "day12_dev" / "dev_feature_cache.pt", map_location="cpu", weights_only=False)
    with open(ROOT / "results" / "day12_dev" / "dev_per_image.json", "r", encoding="utf-8") as f:
        dev_meta = json.load(f)

    # Pre-compute 5-fold leak-free OOF scores for 10d Physics-Stats Selector
    X_stats = cache["stats"].float().numpy()  # (600, 9, 10)
    y_rec01 = (cache["y_rec01"].numpy() > 0).astype(np.int32)
    img_has_pos = (y_rec01.sum(axis=1) > 0).astype(np.int32)
    oof_stats_scores = np.zeros((len(records), 9), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(np.zeros(len(records)), img_has_pos):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_stats[tr_idx].reshape(-1, 10))
        X_va = sc.transform(X_stats[va_idx].reshape(-1, 10))
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(X_tr, y_rec01[tr_idx].ravel())
        oof_stats_scores[va_idx] = clf.predict_proba(X_va)[:, 1].reshape(len(va_idx), 9)

    # Logit gate configurations to evaluate cleanly on all 600 images:
    gate_cfgs = [
        ("NoGate (mean>=0, max>=0)", 0.0, 0.0),
        ("Gate-Mild (mean>=3.0, max>=8.0)", 3.0, 8.0),
        ("Gate-Med  (mean>=4.0, max>=11.0)", 4.0, 11.0),
        ("Gate-High (mean>=4.5, max>=13.0)", 4.5, 13.0),
    ]

    # Store per-gate, per-image, per-window results
    all_win_res = {name: [] for name, _, _ in gate_cfgs}
    empty_counts = {name: [0, 0] for name, _, _ in gate_cfgs}  # [triggered, total]

    # Also test Dynamic GT-Centroid Crop (on missed images) vs 3x3 Oracle-1
    dyn_gt_rec0 = {name: 0 for name, _, _ in gate_cfgs}
    dyn_gt_rec01 = {name: 0 for name, _, _ in gate_cfgs}

    tot_m0 = tot_m01 = sec_m01 = 0
    t0 = time.time()

    with torch.no_grad():
        for idx_img, rec in enumerate(tqdm(records, desc="Verifying Pre-Sigmoid Logit Gate (600 imgs)")):
            rgb = load_rgb_image(rec["img"])
            gt_union = load_binary_gt(rec["gt"])
            h, w = gt_union.shape
            inst_map = load_instance_map(rec["inst"])
            if inst_map.shape[:2] != (h, w):
                inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_instances = extract_gt_instances(inst_map) or extract_connected_components(gt_union, 0.0, 16)
            windows = get_grid_windows(h, w, 3, 0.5)

            img_t = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().to(device) / 255.0
            batch = build_global_and_crop_batch(img_t, windows, 352)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits_all = wrapper.predict_logits(batch)
            logits_all = logits_all.float()

            g_logit = F.interpolate(logits_all[0:1], size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            m0 = g_logit >= 0.0
            base_dice = mask_dice(m0, gt_union)
            covs_0 = instance_coverages(m0, gt_instances)

            missed01_ids = [j for j, c in enumerate(covs_0) if c < 0.1]
            tot_m0 += sum(1 for c in covs_0 if c == 0.0)
            tot_m01 += len(missed01_ids)
            if len(gt_instances) >= 2 and any(c >= 0.1 for c in covs_0):
                sec_m01 += len(missed01_ids)

            # Evaluate all 9 windows under each gate config
            for name, m_th, x_th in gate_cfgs:
                all_win_res[name].append([])

            for k, wb in enumerate(windows):
                y1, x1, y2, x2 = wb
                rl = F.interpolate(
                    logits_all[k + 1 : k + 2], size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False
                )[0, 0].cpu().numpy()
                for name, m_th, x_th in gate_cfgs:
                    ev = eval_window_with_logit_gate(rl, m0, gt_instances, gt_union, covs_0, wb, base_dice, m_th, x_th)
                    all_win_res[name][-1].append(ev)
                    if ev["is_empty"]:
                        empty_counts[name][1] += 1
                        if ev["empty_trig"]:
                            empty_counts[name][0] += 1

            # Dynamic GT-centroid crop test on images with missed instances (checks 3x3 truncation loss!)
            if missed01_ids:
                j_miss = max(missed01_ids, key=lambda j: int(gt_instances[j].sum()))
                ys, xs = np.where(gt_instances[j_miss])
                wb_dyn = get_centered_window(float(ys.mean()), float(xs.mean()), h, w, 0.5)
                b_dyn = build_global_and_crop_batch(img_t, [wb_dyn], 352)[1:]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    l_dyn = wrapper.predict_logits(b_dyn).float()
                y1, x1, y2, x2 = wb_dyn
                rl_dyn = F.interpolate(l_dyn, size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                for name, m_th, x_th in gate_cfgs:
                    ev_d = eval_window_with_logit_gate(rl_dyn, m0, gt_instances, gt_union, covs_0, wb_dyn, base_dice, m_th, x_th)
                    dyn_gt_rec0[name] += ev_d["rec0"]
                    dyn_gt_rec01[name] += ev_d["rec01"]

    n = len(records)
    rng = np.random.default_rng(42)
    rand_ks = rng.integers(0, 9, size=n)
    respeak_ks = np.argmax(X_stats[:, :, 0], axis=1)
    stats10_ks = np.argmax(oof_stats_scores, axis=1)
    stats10_max = oof_stats_scores.max(axis=1)

    lines = []
    lines.append("=" * 102)
    lines.append(f"END-TO-END VERIFICATION: PRE-SIGMOID LOGIT GATE + IoP DEDUP + 10d OOF SELECTOR (NC4K-dev, N={n})")
    lines.append(f"Elapsed: {time.time()-t0:.1f}s | Missed c=0: {tot_m0}, Missed c<0.1: {tot_m01}, Multi-Obj Secondary(c<0.1): {sec_m01}")
    lines.append("=" * 102)

    for name, m_th, x_th in gate_cfgs:
        et, en = empty_counts[name]
        lines.append("")
        lines.append(f">>> {name} | Pure-Background Empty-Window FPR: {et}/{en} ({100*et/max(1,en):.2f}%)")
        w_data = all_win_res[name]

        def report_pol(pol_name, idx_list):
            r0 = r01 = fp = calls = 0
            dds = []
            for i in range(n):
                k = idx_list[i]
                if k is None:
                    dds.append(0.0)
                    continue
                calls += 1
                ev = w_data[i][k]
                r0 += ev["rec0"]
                r01 += ev["rec01"]
                fp += ev["new_fp"]
                dds.append(ev["delta_dice"])
            lines.append(
                f"  {pol_name:32s} | Call:{100*calls/n:5.1f}% | Rec(c=0):{r0:2d}/{tot_m0} ({100*r0/max(1,tot_m0):5.1f}%) | "
                f"Rec(c<0.1):{r01:2d}/{tot_m01} ({100*r01/max(1,tot_m01):5.1f}%) | NewFP/img:{fp/n:.3f} | dDice:{np.mean(dds):+.4f}"
            )

        report_pol("Random-1", rand_ks)
        report_pol("Masked-ResPeak-Max-1", respeak_ks)
        report_pol("10d-PhysicsStats-OOF (r=1.0)", stats10_ks)
        for target_r in [0.5, 0.3, 0.2]:
            tau = float(np.quantile(stats10_max, 1.0 - target_r))
            sel = [int(stats10_ks[i]) if stats10_max[i] > tau else None for i in range(n)]
            report_pol(f"10d-PhysicsStats-OOF (r={target_r:.1f})", sel)

        o1_ks = [
            max(range(9), key=lambda k: (w_data[i][k]["rec01"], w_data[i][k]["rec0"], -w_data[i][k]["new_fp"], w_data[i][k]["delta_dice"]))
            for i in range(n)
        ]
        o1_skip_ks = [o1_ks[i] if w_data[i][o1_ks[i]]["rec01"] > 0 else None for i in range(n)]
        report_pol("Oracle-1 (3x3 Grid, forced)", o1_ks)
        report_pol("Oracle-1 (3x3 Grid, ideal skip)", o1_skip_ks)
        lines.append(
            f"  {'Dynamic-Oracle (GT-centroid)':32s} | Rec(c=0):{dyn_gt_rec0[name]:2d}/{tot_m0} ({100*dyn_gt_rec0[name]/max(1,tot_m0):5.1f}%) | "
            f"Rec(c<0.1):{dyn_gt_rec01[name]:2d}/{tot_m01} ({100*dyn_gt_rec01[name]/max(1,tot_m01):5.1f}%)"
        )

    text = "\n".join(lines)
    print(text)
    out_p = ROOT / "results" / "day12_dev" / "end_to_end_logit_gate_report.txt"
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()

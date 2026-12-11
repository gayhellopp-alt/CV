"""P2 Unified One-Shot Locked Blind Evaluation across all 4 Public COD Benchmarks:
  1. NC4K-meta-test   (N=1,021, with official instance maps)
  2. COD10K-test      (Clean N=2,024 & Full N=2,026, zero-shot cross-dataset + superclass/size breakdowns)
  3. CAMO-test        (N=250, zero-shot cross-dataset)
  4. CHAMELEON        (N=76, zero-shot cross-dataset)

STRICT ANTI-LEAKAGE PROTOCOL:
  - All checkpoints were trained ONLY on NC4K train_fit (2,100) and selected ONLY on train_cal (400).
  - All fallback policies were locked ONLY on train_cal (400) and validated on meta_dev (600).
  - ZERO adaptation, checkpoint re-selection, or threshold tuning on ANY blind benchmark!

PERFORMANCE DESIGN:
  - Outer loop over images (each SAM embedding, GT, SINet mask, CC extraction loaded ONCE per image).
  - Prompt encoder outputs shared across all box-only models (1x/image) and soft-mask inputs built ONCE/image.
  - Exact py_sod_metrics memoized per image across identical masks (SINet / NoFB / unique partial box fusions).
  - Per-benchmark checkpointing & full per-image .npz output for downstream analysis & plotting.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from py_sod_metrics import Emeasure, MAE, Smeasure, WeightedFmeasure
from scipy.stats import wilcoxon
from segment_anything import sam_model_registry
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.adaptive_fallback import (
    FallbackPolicy,
    apply_policy_to_sample,
    build_box_soft_mask_input,
    extract_sinet_top_components,
    precompute_box_metrics,
)
from src.datasets import load_binary_gt, load_instance_map
from src.metrics_and_matching import (
    evaluate_final_mask_delivery,
    extract_connected_components,
    extract_gt_instances,
    mask_dice,
    mask_iou,
)
from src.sam_utils import SAM_TRANSFORM, boundary_f1, boundary_iou


def compute_cod_scalars(pred_u8: np.ndarray, gt_u8: np.ndarray) -> Tuple[float, float, float, float]:
    sm, em, wfm, mae_m = Smeasure(), Emeasure(), WeightedFmeasure(), MAE()
    sm.step(pred=pred_u8, gt=gt_u8)
    em.step(pred=pred_u8, gt=gt_u8)
    wfm.step(pred=pred_u8, gt=gt_u8)
    mae_m.step(pred=pred_u8, gt=gt_u8)
    return (
        float(sm.sms[-1]),
        float(np.mean(em.changeable_ems[-1])),
        float(wfm.weighted_fms[-1]),
        float(mae_m.maes[-1]),
    )


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def paired_stat_test(arr_a: np.ndarray, arr_b: np.ndarray, seed: int = 42) -> Dict[str, object]:
    diff = np.asarray(arr_a, dtype=np.float64) - np.asarray(arr_b, dtype=np.float64)
    ci_lo, ci_hi = paired_bootstrap_ci(diff, n_boot=2000, seed=seed)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 5:
        try:
            _, p_val = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0
    else:
        p_val = 1.0
    return {
        "mean_diff": round(float(diff.mean()), 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "wilcoxon_p": p_val,
        "n_pos": int((diff > 1e-12).sum()),
        "n_neg": int((diff < -1e-12).sum()),
        "n_tie": int((np.abs(diff) <= 1e-12).sum()),
    }


def size_bucket(af: float) -> str:
    if af < 0.02:
        return "Small(<2%)"
    if af < 0.15:
        return "Medium(2-15%)"
    return "Large(>=15%)"


def build_locked_policies() -> Dict[str, FallbackPolicy]:
    return {
        "NoFB": FallbackPolicy("nofb"),
        "ImgFixed(0.70)": FallbackPolicy("img_fixed", tau_fixed=0.70),
        "P0_AncBoxArea_QE": FallbackPolicy("box_area_bin", tau_s=0.30, tau_m=0.70, tau_l=0.70, q_empty=0.15),
        "P0_AncImgArea": FallbackPolicy("img_area_bin", tau_s=0.35, tau_m=0.70, tau_l=0.70),
        "ImgExpGate(0.35/0.70,r1.50)": FallbackPolicy("img_exp_gate", tau_fixed=0.35, tau_exp=0.70, rho_exp=1.50),
    }


def build_model_registry(root: Path) -> List[Dict]:
    r_base = root / "results" / "sam_m3_runs"
    r_p1 = root / "results" / "sam_m3_runs_p1"
    r_p2 = root / "results" / "sam_m3_runs_p2"
    specs = [
        {"name": "Frozen_BoxOnly", "group": "Frozen_BoxOnly", "seed": 0, "soft_mask": False, "dir": None},
        {"name": "Frozen_SoftMask", "group": "Frozen_SoftMask", "seed": 0, "soft_mask": True, "dir": None},
        {"name": "jitter_gt_matched_orig_s42", "group": "jitter_gt_matched_orig", "seed": 42, "soft_mask": False, "dir": r_base / "jitter_gt_matched"},
        # Group 1: jitter_gt_no_empty (3 seeds)
        {"name": "jitter_gt_no_empty_s42", "group": "jitter_gt_no_empty", "seed": 42, "soft_mask": False, "dir": r_base / "jitter_gt_no_empty"},
        {"name": "jitter_gt_no_empty_s43", "group": "jitter_gt_no_empty", "seed": 43, "soft_mask": False, "dir": r_p2 / "jitter_gt_no_empty_s43"},
        {"name": "jitter_gt_no_empty_s44", "group": "jitter_gt_no_empty", "seed": 44, "soft_mask": False, "dir": r_p2 / "jitter_gt_no_empty_s44"},
        # Group 2: jitter_gt_matched_clean (3 seeds, strictly train_fit-only empty size pool)
        {"name": "jitter_gt_matched_clean_s42", "group": "jitter_gt_matched_clean", "seed": 42, "soft_mask": False, "dir": r_p2 / "jitter_gt_matched_clean_s42"},
        {"name": "jitter_gt_matched_clean_s43", "group": "jitter_gt_matched_clean", "seed": 43, "soft_mask": False, "dir": r_p2 / "jitter_gt_matched_clean_s43"},
        {"name": "jitter_gt_matched_clean_s44", "group": "jitter_gt_matched_clean", "seed": 44, "soft_mask": False, "dir": r_p2 / "jitter_gt_matched_clean_s44"},
        # Group 3: real_pred (3 seeds)
        {"name": "real_pred_s42", "group": "real_pred", "seed": 42, "soft_mask": False, "dir": r_base / "real_pred"},
        {"name": "real_pred_s43", "group": "real_pred", "seed": 43, "soft_mask": False, "dir": r_p2 / "real_pred_s43"},
        {"name": "real_pred_s44", "group": "real_pred", "seed": 44, "soft_mask": False, "dir": r_p2 / "real_pred_s44"},
        # Group 4: real_pred_softmask (3 seeds)
        {"name": "real_pred_softmask_s42", "group": "real_pred_softmask", "seed": 42, "soft_mask": True, "dir": r_p1 / "real_pred_softmask_s42"},
        {"name": "real_pred_softmask_s43", "group": "real_pred_softmask", "seed": 43, "soft_mask": True, "dir": r_p2 / "real_pred_softmask_s43"},
        {"name": "real_pred_softmask_s44", "group": "real_pred_softmask", "seed": 44, "soft_mask": True, "dir": r_p2 / "real_pred_softmask_s44"},
        # Group 5: mixed_pred_jitter_softmask (3 seeds)
        {"name": "mixed_pred_jitter_softmask_s42", "group": "mixed_pred_jitter_softmask", "seed": 42, "soft_mask": True, "dir": r_p1 / "mixed_pred_jitter_softmask_s42"},
        {"name": "mixed_pred_jitter_softmask_s43", "group": "mixed_pred_jitter_softmask", "seed": 43, "soft_mask": True, "dir": r_p2 / "mixed_pred_jitter_softmask_s43"},
        {"name": "mixed_pred_jitter_softmask_s44", "group": "mixed_pred_jitter_softmask", "seed": 44, "soft_mask": True, "dir": r_p2 / "mixed_pred_jitter_softmask_s44"},
    ]
    return specs


def preload_decoders(sam_base, model_specs: List[Dict], device: str) -> List[Dict]:
    """Preload lightweight mask_decoder (+ mask_downscaling for soft-mask models) onto GPU once."""
    loaded = []
    for sp in model_specs:
        rdir = sp["dir"]
        if rdir is not None and not (rdir / "best_decoder.pth").exists():
            raise FileNotFoundError(f"Missing checkpoint for {sp['name']}: {rdir / 'best_decoder.pth'}")

        dec = copy.deepcopy(sam_base.mask_decoder).to(device).eval()
        md = copy.deepcopy(sam_base.prompt_encoder.mask_downscaling).to(device).eval() if sp["soft_mask"] else None
        if rdir is not None:
            dec.load_state_dict(torch.load(rdir / "best_decoder.pth", map_location=device, weights_only=True))
            if sp["soft_mask"] and (rdir / "best_mask_downscaling.pth").exists():
                md.load_state_dict(torch.load(rdir / "best_mask_downscaling.pth", map_location=device, weights_only=True))
        for p in dec.parameters():
            p.requires_grad = False
        if md is not None:
            for p in md.parameters():
                p.requires_grad = False
        loaded.append({**sp, "decoder": dec, "mask_downscaling": md})
    return loaded


def summarize_from_arrays(
    rec: Dict[str, np.ndarray],
    meta_rows: List[Dict],
    sinet_dice: np.ndarray,
    mask_idx: np.ndarray,
    policy_name: str,
) -> Dict:
    idx = np.where(mask_idx)[0]
    d = rec["dice"][idx]
    ds = sinet_dice[idx]
    dd = d - ds
    ci_lo, ci_hi = paired_bootstrap_ci(dd, n_boot=2000, seed=42)

    by_size = {}
    afs = np.array([meta_rows[i]["gt_af"] for i in idx], dtype=np.float64)
    for bname, cond in [
        ("Small(<2%)", afs < 0.02),
        ("Medium(2-15%)", (afs >= 0.02) & (afs < 0.15)),
        ("Large(>=15%)", afs >= 0.15),
    ]:
        if cond.any():
            by_size[bname] = {
                "n": int(cond.sum()),
                "dice": round(float(d[cond].mean()), 5),
                "delta_dice_vs_sinet": round(float(dd[cond].mean()), 5),
                "biou": round(float(rec["biou"][idx][cond].mean()), 5),
                "n_severe_deg": int((dd[cond] <= -0.10).sum()),
            }
        else:
            by_size[bname] = {"n": 0, "dice": 0.0, "delta_dice_vs_sinet": 0.0, "biou": 0.0, "n_severe_deg": 0}

    is_multi = np.array([meta_rows[i]["is_multi"] for i in idx], dtype=bool)
    if is_multi.any():
        multi_obj = {
            "n_imgs": int(is_multi.sum()),
            "dice": round(float(d[is_multi].mean()), 5),
            "delta_dice_vs_sinet": round(float(dd[is_multi].mean()), 5),
            "biou": round(float(rec["biou"][idx][is_multi].mean()), 5),
            "bf1": round(float(rec["bf1"][idx][is_multi].mean()), 5),
            "n_severe_deg": int((dd[is_multi] <= -0.10).sum()),
            "net_tp": int(rec["net_tp"][idx][is_multi].sum()),
            "final_fp_delta": int(rec["fp_delta"][idx][is_multi].sum()),
        }
    else:
        multi_obj = {"n_imgs": 0, "dice": 0.0, "delta_dice_vs_sinet": 0.0, "biou": 0.0, "bf1": 0.0, "n_severe_deg": 0, "net_tp": 0, "final_fp_delta": 0}

    by_super = {}
    if meta_rows and "superclass" in meta_rows[0]:
        supers = [meta_rows[i]["superclass"] for i in idx]
        for sc in sorted(set(supers)):
            cm = np.array([s == sc for s in supers], dtype=bool)
            by_super[sc] = {
                "n": int(cm.sum()),
                "dice": round(float(d[cm].mean()), 5),
                "delta_dice_vs_sinet": round(float(dd[cm].mean()), 5),
                "biou": round(float(rec["biou"][idx][cm].mean()), 5),
                "n_severe_deg": int((dd[cm] <= -0.10).sum()),
            }

    n_sev = int((dd <= -0.10).sum())
    out = {
        "policy": policy_name,
        "n_imgs": int(len(idx)),
        "dice": round(float(d.mean()), 5),
        "delta_dice_vs_sinet": round(float(dd.mean()), 5),
        "ci95_vs_sinet": [round(ci_lo, 5), round(ci_hi, 5)],
        "iou": round(float(rec["iou"][idx].mean()), 5),
        "biou": round(float(rec["biou"][idx].mean()), 5),
        "bf1": round(float(rec["bf1"][idx].mean()), 5),
        "S_alpha": round(float(rec["sa"][idx].mean()), 5),
        "mean_E_phi": round(float(rec["me"][idx].mean()), 5),
        "wF_beta": round(float(rec["wf"][idx].mean()), 5),
        "MAE": round(float(rec["mae"][idx].mean()), 5),
        "n_improved": int((dd > 1e-4).sum()),
        "n_degraded": int((dd < -1e-4).sum()),
        "n_severe_deg": n_sev,
        "sev_rate_pct": round(100.0 * n_sev / max(1, len(idx)), 3),
        "img_reverted": int(rec["img_rev"][idx].sum()),
        "img_partial": int(rec["img_part"][idx].sum()),
        "boxes_empty_pt": int(rec["empty_pt"][idx].sum()),
        "net_tp": int(rec["net_tp"][idx].sum()),
        "final_fp_delta": int(rec["fp_delta"][idx].sum()),
        "multi_obj": multi_obj,
        "by_gt_size": by_size,
    }
    if by_super:
        out["by_superclass"] = by_super
    return out


def aggregate_multiseed_and_tests(
    per_img_store: Dict[str, Dict[str, np.ndarray]],
    summaries: Dict[str, Dict],
    model_specs: List[Dict],
    policies: Dict[str, FallbackPolicy],
    mask_idx: np.ndarray,
    sinet_dice: np.ndarray,
) -> Tuple[Dict, Dict]:
    """Compute 3-seed mean ± std summaries and paired significance tests (on 3-seed avg & s42)."""
    idx = np.where(mask_idx)[0]
    groups = defaultdict(list)
    for sp in model_specs:
        groups[sp["group"]].append(sp["name"])

    group_agg = {}
    group_avg_dice: Dict[str, np.ndarray] = {}
    group_avg_biou: Dict[str, np.ndarray] = {}

    for gname, mnames in groups.items():
        for pname in policies.keys():
            gkey = f"{gname}__{pname}"
            sub_sums = [summaries[f"{m}__{pname}"] for m in mnames if f"{m}__{pname}" in summaries]
            if not sub_sums:
                continue
            n_seeds = len(sub_sums)
            agg = {"n_seeds": n_seeds, "seeds": mnames, "policy": pname, "n_imgs": sub_sums[0]["n_imgs"]}
            for field in ["dice", "delta_dice_vs_sinet", "iou", "biou", "bf1", "S_alpha", "mean_E_phi", "wF_beta", "MAE", "n_severe_deg", "sev_rate_pct", "net_tp", "final_fp_delta"]:
                vals = np.array([s[field] for s in sub_sums], dtype=np.float64)
                agg[f"{field}_mean"] = round(float(vals.mean()), 5)
                agg[f"{field}_std"] = round(float(vals.std(ddof=1)), 5) if n_seeds > 1 else 0.0
            sm_vals = np.array([s["by_gt_size"]["Small(<2%)"]["dice"] for s in sub_sums], dtype=np.float64)
            mo_vals = np.array([s["multi_obj"]["dice"] for s in sub_sums], dtype=np.float64)
            agg["small_dice_mean"] = round(float(sm_vals.mean()), 5)
            agg["small_dice_std"] = round(float(sm_vals.std(ddof=1)), 5) if n_seeds > 1 else 0.0
            agg["multi_dice_mean"] = round(float(mo_vals.mean()), 5)
            agg["multi_dice_std"] = round(float(mo_vals.std(ddof=1)), 5) if n_seeds > 1 else 0.0
            group_agg[gkey] = agg

            # Per-image 3-seed mean for paired significance tests
            d_stack = np.stack([per_img_store[f"{m}__{pname}"]["dice"][idx] for m in mnames], axis=0)
            b_stack = np.stack([per_img_store[f"{m}__{pname}"]["biou"][idx] for m in mnames], axis=0)
            group_avg_dice[gkey] = d_stack.mean(axis=0)
            group_avg_biou[gkey] = b_stack.mean(axis=0)

    group_avg_dice["1_SINet_V2"] = sinet_dice[idx]
    group_avg_biou["1_SINet_V2"] = per_img_store["1_SINet_V2"]["biou"][idx]

    pair_specs = [
        ("Frozen_SoftMask vs Frozen_BoxOnly (NoFB)", "Frozen_SoftMask__NoFB", "Frozen_BoxOnly__NoFB"),
        ("Frozen_SoftMask vs Frozen_BoxOnly (P0_Box)", "Frozen_SoftMask__P0_AncBoxArea_QE", "Frozen_BoxOnly__P0_AncBoxArea_QE"),
        ("real_pred_softmask vs Frozen_SoftMask (NoFB)", "real_pred_softmask__NoFB", "Frozen_SoftMask__NoFB"),
        ("real_pred_softmask vs real_pred (NoFB)", "real_pred_softmask__NoFB", "real_pred__NoFB"),
        ("real_pred_softmask vs real_pred (P0_Box)", "real_pred_softmask__P0_AncBoxArea_QE", "real_pred__P0_AncBoxArea_QE"),
        ("real_pred_softmask vs real_pred (ImgExpGate)", "real_pred_softmask__ImgExpGate(0.35/0.70,r1.50)", "real_pred__ImgExpGate(0.35/0.70,r1.50)"),
        ("mixed_SM vs real_pred (NoFB)", "mixed_pred_jitter_softmask__NoFB", "real_pred__NoFB"),
        ("mixed_SM vs real_pred (P0_Box)", "mixed_pred_jitter_softmask__P0_AncBoxArea_QE", "real_pred__P0_AncBoxArea_QE"),
        ("mixed_SM vs real_pred (ImgExpGate)", "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)", "real_pred__ImgExpGate(0.35/0.70,r1.50)"),
        ("mixed_SM vs real_pred_softmask (NoFB)", "mixed_pred_jitter_softmask__NoFB", "real_pred_softmask__NoFB"),
        ("mixed_SM vs real_pred_softmask (ImgExpGate)", "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)", "real_pred_softmask__ImgExpGate(0.35/0.70,r1.50)"),
        ("real_pred P0_Box vs ImgFixed(0.70)", "real_pred__P0_AncBoxArea_QE", "real_pred__ImgFixed(0.70)"),
        ("mixed_SM ImgExpGate vs ImgFixed(0.70)", "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)", "mixed_pred_jitter_softmask__ImgFixed(0.70)"),
        ("mixed_SM ImgExpGate vs Frozen_BoxOnly ImgFixed(0.70)", "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)", "Frozen_BoxOnly__ImgFixed(0.70)"),
        ("real_pred_softmask P0_Box vs Frozen_BoxOnly ImgFixed(0.70)", "real_pred_softmask__P0_AncBoxArea_QE", "Frozen_BoxOnly__ImgFixed(0.70)"),
        ("mixed_SM NoFB vs SINet-V2", "mixed_pred_jitter_softmask__NoFB", "1_SINet_V2"),
        ("real_pred_softmask NoFB vs SINet-V2", "real_pred_softmask__NoFB", "1_SINet_V2"),
        ("jitter_clean vs jitter_no_empty (NoFB)", "jitter_gt_matched_clean__NoFB", "jitter_gt_no_empty__NoFB"),
        ("jitter_clean vs jitter_no_empty (P0_Box)", "jitter_gt_matched_clean__P0_AncBoxArea_QE", "jitter_gt_no_empty__P0_AncBoxArea_QE"),
    ]
    pairwise = {}
    for lbl, ka, kb in pair_specs:
        if ka in group_avg_dice and kb in group_avg_dice:
            pairwise[lbl] = {
                "dice": paired_stat_test(group_avg_dice[ka], group_avg_dice[kb]),
                "biou": paired_stat_test(group_avg_biou[ka], group_avg_biou[kb]),
            }
    return group_agg, pairwise


def format_benchmark_report(
    bench_title: str,
    sinet_sum: Dict,
    group_agg: Dict,
    pairwise: Dict,
    policies: Dict[str, FallbackPolicy],
) -> str:
    lines = []
    lines.append("=" * 178)
    lines.append(f"P2 LOCKED BLIND BENCHMARK: {bench_title} (N={sinet_sum['n_imgs']})")
    lines.append("=" * 178)
    lines.append(
        f"{'Group / Policy':56s} | {'Dice (±std)':>14s} {'dSINet':>8s} | {'BIoU (±std)':>14s} {'BF1':>6s} | "
        f"{'Sa':>6s} {'mE':>6s} {'wF':>6s} {'MAE':>6s} | {'Sev(%)':>10s} | {'SmD':>6s} {'MoD':>6s} | {'netTP':>6s} {'dFP':>6s}"
    )
    lines.append("-" * 178)
    lines.append(
        f"{'1_SINet_V2':56s} | {sinet_sum['dice']:6.4f}         {'+0.0000':>8s} | {sinet_sum['biou']:6.4f}         {sinet_sum['bf1']:6.4f} | "
        f"{sinet_sum['S_alpha']:6.4f} {sinet_sum['mean_E_phi']:6.4f} {sinet_sum['wF_beta']:6.4f} {sinet_sum['MAE']:6.4f} | "
        f"{'0.0 (0.00)':>10s} | {sinet_sum['by_gt_size']['Small(<2%)']['dice']:6.4f} {sinet_sum['multi_obj']['dice']:6.4f} | {'+0.0':>6s} {'+0.0':>6s}"
    )
    group_order = [
        "Frozen_BoxOnly",
        "Frozen_SoftMask",
        "jitter_gt_no_empty",
        "jitter_gt_matched_orig",
        "jitter_gt_matched_clean",
        "real_pred",
        "real_pred_softmask",
        "mixed_pred_jitter_softmask",
    ]
    for gname in group_order:
        for pname in policies.keys():
            gk = f"{gname}__{pname}"
            if gk not in group_agg:
                continue
            a = group_agg[gk]
            d_str = f"{a['dice_mean']:.4f}±{a['dice_std']:.4f}" if a["n_seeds"] > 1 else f"{a['dice_mean']:.4f}       "
            b_str = f"{a['biou_mean']:.4f}±{a['biou_std']:.4f}" if a["n_seeds"] > 1 else f"{a['biou_mean']:.4f}       "
            sev_str = f"{a['n_severe_deg_mean']:4.1f}({a['sev_rate_pct_mean']:4.2f})"
            lines.append(
                f"{gk:56s} | {d_str:>14s} {a['delta_dice_vs_sinet_mean']:+8.4f} | {b_str:>14s} {a['bf1_mean']:6.4f} | "
                f"{a['S_alpha_mean']:6.4f} {a['mean_E_phi_mean']:6.4f} {a['wF_beta_mean']:6.4f} {a['MAE_mean']:6.4f} | "
                f"{sev_str:>10s} | {a['small_dice_mean']:6.4f} {a['multi_dice_mean']:6.4f} | {a['net_tp_mean']:+6.1f} {a['final_fp_delta_mean']:+6.1f}"
            )
    lines.append("\n[PAIRED SIGNIFICANCE TESTS (3-seed per-image mean, Bootstrap 95% CI + Wilcoxon)]")
    for lbl, st in pairwise.items():
        ds, bs = st["dice"], st["biou"]
        lines.append(
            f"  {lbl}\n"
            f"    Dice={ds['mean_diff']:+.5f} CI95={ds['ci95']} p={ds['wilcoxon_p']:.3e} (+{ds['n_pos']}/-{ds['n_neg']})\n"
            f"    BIoU={bs['mean_diff']:+.5f} CI95={bs['ci95']} p={bs['wilcoxon_p']:.3e}"
        )
    return "\n".join(lines)


@torch.no_grad()
def evaluate_benchmark(
    bench_name: str,
    manifest_path: Path,
    sam_base,
    loaded_models: List[Dict],
    policies: Dict[str, FallbackPolicy],
    out_dir: Path,
    device: str,
    soft_mask_scale: float = 10.0,
    has_instance_map: bool = False,
    has_overlap_flag: bool = False,
    force: bool = False,
) -> Dict:
    summary_path = out_dir / f"{bench_name}_summary.json"
    npz_path = out_dir / f"{bench_name}_per_image.npz"
    if (not force) and summary_path.exists() and npz_path.exists():
        print(f"[SKIP] Reusing completed {bench_name} evaluation at {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    t0 = time.time()
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_imgs = len(rows)
    print(f"\n[BLIND EVAL] Starting {bench_name} (N={n_imgs}, models={len(loaded_models)}, policies={len(policies)})", flush=True)

    # Allocate compact per-image metric arrays
    all_keys = ["1_SINet_V2"] + [f"{m['name']}__{pn}" for m in loaded_models for pn in policies.keys()]
    store: Dict[str, Dict[str, np.ndarray]] = {}
    for k in all_keys:
        store[k] = {
            "dice": np.zeros(n_imgs, dtype=np.float64),
            "iou": np.zeros(n_imgs, dtype=np.float64),
            "biou": np.zeros(n_imgs, dtype=np.float64),
            "bf1": np.zeros(n_imgs, dtype=np.float64),
            "sa": np.zeros(n_imgs, dtype=np.float64),
            "me": np.zeros(n_imgs, dtype=np.float64),
            "wf": np.zeros(n_imgs, dtype=np.float64),
            "mae": np.zeros(n_imgs, dtype=np.float64),
            "img_rev": np.zeros(n_imgs, dtype=np.int16),
            "img_part": np.zeros(n_imgs, dtype=np.int16),
            "empty_pt": np.zeros(n_imgs, dtype=np.int16),
            "net_tp": np.zeros(n_imgs, dtype=np.int16),
            "fp_delta": np.zeros(n_imgs, dtype=np.int16),
        }

    meta_rows: List[Dict] = []
    image_pe = sam_base.prompt_encoder.get_dense_pe()
    mask_thresh = sam_base.mask_threshold

    def _eval_one_model_cpu(
        m_name: str,
        box_masks: np.ndarray,
        box_probs: np.ndarray,
        box_pred_ious: np.ndarray,
        h: int,
        w: int,
        gt: np.ndarray,
        gt_u8: np.ndarray,
        gt_insts: List[np.ndarray],
        sinet_bin: np.ndarray,
        sinet_prob: np.ndarray,
        sinet_af: float,
        comps: List[np.ndarray],
        s_tuple: Tuple,
    ) -> List[Tuple[str, Tuple, Dict[str, int]]]:
        sam_union_bin = box_masks.any(axis=0)
        sam_union_prob = box_probs.max(axis=0)
        iou_img = mask_iou(sam_union_bin, sinet_bin)
        box_feats = precompute_box_metrics(comps, box_masks, box_pred_ious, h, w)

        nf_dice = mask_dice(sam_union_bin, gt)
        nf_iou = mask_iou(sam_union_bin, gt)
        nf_biou = boundary_iou(sam_union_bin, gt, 0.02)
        nf_bf1 = boundary_f1(sam_union_bin, gt, 0.01)
        nf_u8 = np.clip(np.round(sam_union_prob * 255.0), 0, 255).astype(np.uint8)
        nf_sa, nf_me, nf_wf, nf_mae = compute_cod_scalars(nf_u8, gt_u8)
        nf_deliv = evaluate_final_mask_delivery(sinet_bin, sam_union_bin, gt_insts, gt, iou_thresh=0.5)
        nf_net_tp = int(nf_deliv["net_tp_delta"])
        nf_fp_d = int(nf_deliv["final_fp_delta"])
        nf_tuple = (nf_dice, nf_iou, nf_biou, nf_bf1, nf_sa, nf_me, nf_wf, nf_mae, nf_net_tp, nf_fp_d)

        sample_dict = {
            "h": h,
            "w": w,
            "sinet_bin": sinet_bin,
            "sinet_prob": sinet_prob,
            "sinet_af": sinet_af,
            "sam_union_bin": sam_union_bin,
            "sam_union_prob": sam_union_prob,
            "iou_img": iou_img,
            "comps": comps,
            "box_masks": box_masks,
            "box_probs": box_probs,
            "box_feats": box_feats,
        }

        out_items = []
        partial_cache: Dict[bytes, Tuple] = {}
        for pn, pol in policies.items():
            fin_bin, fin_prob, info = apply_policy_to_sample(sample_dict, pol, need_prob=True)
            if info["img_reverted"] == 1:
                vals = s_tuple
            elif info["img_partial"] == 0:
                vals = nf_tuple
            else:
                bkey = fin_bin.tobytes()
                if bkey in partial_cache:
                    vals = partial_cache[bkey]
                else:
                    p_dice = mask_dice(fin_bin, gt)
                    p_iou = mask_iou(fin_bin, gt)
                    p_biou = boundary_iou(fin_bin, gt, 0.02)
                    p_bf1 = boundary_f1(fin_bin, gt, 0.01)
                    p_u8 = np.clip(np.round(fin_prob * 255.0), 0, 255).astype(np.uint8)
                    p_sa, p_me, p_wf, p_mae = compute_cod_scalars(p_u8, gt_u8)
                    p_deliv = evaluate_final_mask_delivery(sinet_bin, fin_bin, gt_insts, gt, iou_thresh=0.5)
                    p_net_tp = int(p_deliv["net_tp_delta"])
                    p_fp_d = int(p_deliv["final_fp_delta"])
                    vals = (p_dice, p_iou, p_biou, p_bf1, p_sa, p_me, p_wf, p_mae, p_net_tp, p_fp_d)
                    partial_cache[bkey] = vals
            out_items.append((f"{m_name}__{pn}", vals, info))
        return out_items

    pool = ThreadPoolExecutor(max_workers=12)
    try:
      for idx, row in enumerate(tqdm(rows, desc=f"Blind {bench_name}")):
        gt = load_binary_gt(row["gt"])
        h, w = gt.shape
        gt_u8 = (gt.astype(np.uint8) * 255)
        gt_af = float(gt.sum()) / float(max(1, h * w))

        if has_instance_map and row.get("inst"):
            imap = load_instance_map(row["inst"])
            if imap.shape[:2] != (h, w):
                imap = cv2.resize(imap, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_insts = extract_gt_instances(imap, min_pixels=16)
        else:
            gt_insts = extract_connected_components(gt, min_area_ratio=0.0, min_pixels=16)

        m_info = {
            "id": str(row["id"]),
            "gt_af": gt_af,
            "is_multi": len(gt_insts) >= 2,
            "is_overlap": bool(row.get("is_overlap", False)),
        }
        if "superclass" in row:
            m_info["superclass"] = row["superclass"]
        meta_rows.append(m_info)

        sinet_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        sinet_prob = np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
        sinet_u8 = np.clip(np.round(sinet_prob * 255.0), 0, 255).astype(np.uint8)
        sinet_af = float(sinet_bin.sum()) / float(max(1, h * w))

        # Compute SINet-V2 scalars ONCE per image
        s_dice = mask_dice(sinet_bin, gt)
        s_iou = mask_iou(sinet_bin, gt)
        s_biou = boundary_iou(sinet_bin, gt, 0.02)
        s_bf1 = boundary_f1(sinet_bin, gt, 0.01)
        s_sa, s_me, s_wf, s_mae = compute_cod_scalars(sinet_u8, gt_u8)
        s_tuple = (s_dice, s_iou, s_biou, s_bf1, s_sa, s_me, s_wf, s_mae, 0, 0)

        sk = store["1_SINet_V2"]
        sk["dice"][idx], sk["iou"][idx], sk["biou"][idx], sk["bf1"][idx] = s_dice, s_iou, s_biou, s_bf1
        sk["sa"][idx], sk["me"][idx], sk["wf"][idx], sk["mae"][idx] = s_sa, s_me, s_wf, s_mae

        comps, boxes = extract_sinet_top_components(sinet_bin, max_boxes=8)
        n_b = len(boxes)

        if n_b == 0:
            # Zero boxes -> SAM outputs empty mask for all models; NoFB = empty, any tau>0 reverts to SINet (which is empty anyway!)
            empty_bin = np.zeros((h, w), dtype=bool)
            empty_u8 = np.zeros((h, w), dtype=np.uint8)
            e_dice = mask_dice(empty_bin, gt)
            e_iou = mask_iou(empty_bin, gt)
            e_biou = boundary_iou(empty_bin, gt, 0.02)
            e_bf1 = boundary_f1(empty_bin, gt, 0.01)
            e_sa, e_me, e_wf, e_mae = compute_cod_scalars(empty_u8, gt_u8)
            for m in loaded_models:
                for pn in policies.keys():
                    rec = store[f"{m['name']}__{pn}"]
                    rec["dice"][idx], rec["iou"][idx], rec["biou"][idx], rec["bf1"][idx] = e_dice, e_iou, e_biou, e_bf1
                    rec["sa"][idx], rec["me"][idx], rec["wf"][idx], rec["mae"][idx] = e_sa, e_me, e_wf, e_mae
            continue

        # Load SAM embedding & shared prompt encodings ONCE per image
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False).to(device=device, dtype=torch.float32)
        if emb.ndim == 3:
            emb = emb.unsqueeze(0)
        input_size = SAM_TRANSFORM.get_preprocess_shape(h, w, 1024)
        boxes_t = torch.as_tensor(boxes, dtype=torch.float32, device=device)
        t_boxes = SAM_TRANSFORM.apply_boxes_torch(boxes_t, (h, w))

        # Shared sparse & box-only dense embeddings
        sparse_e, dense_box_e = sam_base.prompt_encoder(points=None, boxes=t_boxes, masks=None)
        # Shared soft-mask 256x256 input tensor
        m_np = build_box_soft_mask_input(sinet_prob, boxes, (h, w), logit_scale=soft_mask_scale)
        mask_in_t = torch.from_numpy(m_np).to(device=device, dtype=torch.float32)

        ar = torch.arange(n_b, device=device)

        # Decode all 18 models on GPU first (~50ms total), then dispatch CPU py_sod_metrics across 12 threads
        futs = []
        for m in loaded_models:
            if m["soft_mask"]:
                dense_e = m["mask_downscaling"](mask_in_t)
            else:
                dense_e = dense_box_e

            low_res_masks, iou_preds = m["decoder"](
                image_embeddings=emb,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_e,
                dense_prompt_embeddings=dense_e,
                multimask_output=True,
            )
            up_logits = sam_base.postprocess_masks(low_res_masks, input_size=input_size, original_size=(h, w))
            best_idx = iou_preds.argmax(dim=1)
            chosen_logits = up_logits[ar, best_idx]
            chosen_ious = iou_preds[ar, best_idx]

            box_masks = (chosen_logits > mask_thresh).cpu().numpy()
            box_probs = torch.sigmoid(chosen_logits).cpu().numpy().astype(np.float32)
            box_pred_ious = chosen_ious.cpu().numpy().astype(np.float32)
            futs.append(
                pool.submit(
                    _eval_one_model_cpu,
                    m["name"], box_masks, box_probs, box_pred_ious,
                    h, w, gt, gt_u8, gt_insts, sinet_bin, sinet_prob, sinet_af, comps, s_tuple,
                )
            )

        for fut in futs:
            for key_mp, vals, info in fut.result():
                rec = store[key_mp]
                rec["dice"][idx], rec["iou"][idx], rec["biou"][idx], rec["bf1"][idx] = vals[0], vals[1], vals[2], vals[3]
                rec["sa"][idx], rec["me"][idx], rec["wf"][idx], rec["mae"][idx] = vals[4], vals[5], vals[6], vals[7]
                rec["net_tp"][idx], rec["fp_delta"][idx] = vals[8], vals[9]
                rec["img_rev"][idx] = info["img_reverted"]
                rec["img_part"][idx] = info["img_partial"]
                rec["empty_pt"][idx] = info["boxes_empty_pt"]
    finally:
        pool.shutdown(wait=True)

    # Save compact per-image .npz (dice, biou, bf1, sa, me, wf, mae for every method)
    npz_payload = {
        "ids": np.array([m["id"] for m in meta_rows]),
        "gt_af": np.array([m["gt_af"] for m in meta_rows], dtype=np.float64),
        "is_multi": np.array([m["is_multi"] for m in meta_rows], dtype=bool),
        "is_overlap": np.array([m["is_overlap"] for m in meta_rows], dtype=bool),
    }
    for k, rec in store.items():
        sk_name = k.replace("(", "_").replace(")", "").replace(".", "p").replace("/", "_").replace(",", "_")
        for metric_k in ("dice", "biou", "bf1", "sa", "me", "wf", "mae"):
            npz_payload[f"{metric_k}__{sk_name}"] = rec[metric_k].astype(np.float32)
    np.savez_compressed(npz_path, **npz_payload)

    # Summarize suites (for COD10K: both Clean 2024 and Full 2026)
    sinet_dice = store["1_SINet_V2"]["dice"]
    subsets = []
    if has_overlap_flag:
        clean_mask = np.array([not m["is_overlap"] for m in meta_rows], dtype=bool)
        full_mask = np.ones(n_imgs, dtype=bool)
        subsets.append((f"{bench_name}_clean", clean_mask))
        subsets.append((f"{bench_name}_full", full_mask))
    else:
        subsets.append((bench_name, np.ones(n_imgs, dtype=bool)))

    bench_out = {"benchmark": bench_name, "n_total": n_imgs, "elapsed_sec": round(time.time() - t0, 1), "suites": {}}
    report_blocks = []
    for sname, smask in subsets:
        indiv = {}
        indiv["1_SINet_V2"] = summarize_from_arrays(store["1_SINet_V2"], meta_rows, sinet_dice, smask, "SINet-V2")
        for m in loaded_models:
            for pn, pol in policies.items():
                k = f"{m['name']}__{pn}"
                indiv[k] = summarize_from_arrays(store[k], meta_rows, sinet_dice, smask, pol.short_name())

        group_agg, pairwise = aggregate_multiseed_and_tests(
            store, indiv, loaded_models, policies, smask, sinet_dice
        )
        rep = format_benchmark_report(sname.upper(), indiv["1_SINet_V2"], group_agg, pairwise, policies)
        report_blocks.append(rep)
        bench_out["suites"][sname] = {
            "sinet_v2": indiv["1_SINet_V2"],
            "group_agg": group_agg,
            "pairwise": pairwise,
            "individual": indiv,
        }

    full_rep = "\n\n".join(report_blocks) + "\n"
    (out_dir / f"{bench_name}_report.txt").write_text(full_rep, encoding="utf-8")
    summary_path.write_text(json.dumps(bench_out, indent=2), encoding="utf-8")
    print(full_rep)
    print(f"[SAVED] {bench_name} finished in {(time.time() - t0)/60:.1f} min -> {summary_path}", flush=True)
    return bench_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "sam_m3_p2_blind_all"))
    parser.add_argument("--benchmarks", type=str, default="chameleon,camo,nc4k_test,cod10k")
    parser.add_argument("--soft_mask_scale", type=float, default=10.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Only verify all checkpoints and manifests exist without running GPU eval")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bench_configs = {
        "chameleon": {
            "manifest": ROOT / "cache" / "chameleon_sam_pipeline" / "prompts_chameleon_test.json",
            "has_inst": False,
            "has_overlap": False,
        },
        "camo": {
            "manifest": ROOT / "cache" / "camo_sam_pipeline" / "prompts_camo_test.json",
            "has_inst": False,
            "has_overlap": False,
        },
        "nc4k_test": {
            "manifest": ROOT / "cache" / "nc4k_sam_pipeline" / "prompts_meta_test.json",
            "has_inst": True,
            "has_overlap": False,
        },
        "cod10k": {
            "manifest": ROOT / "cache" / "cod10k_sam_pipeline" / "prompts_cod10k_test.json",
            "has_inst": False,
            "has_overlap": True,
        },
    }

    selected = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    model_specs = build_model_registry(ROOT)
    policies = build_locked_policies()

    # Pre-flight verification
    missing = []
    for sp in model_specs:
        if sp["dir"] is not None:
            if not (sp["dir"] / "best_decoder.pth").exists():
                missing.append(str(sp["dir"] / "best_decoder.pth"))
            if sp["soft_mask"] and not (sp["dir"] / "best_mask_downscaling.pth").exists():
                missing.append(str(sp["dir"] / "best_mask_downscaling.pth"))
    for b in selected:
        if not bench_configs[b]["manifest"].exists():
            missing.append(str(bench_configs[b]["manifest"]))

    if args.dry_run:
        print(f"[DRY RUN] Models={len(model_specs)} | Policies={list(policies.keys())} | Benchmarks={selected}")
        print(f"          Missing items ({len(missing)}): {missing}")
        return

    if missing:
        raise FileNotFoundError(f"Cannot run blind evaluation; missing {len(missing)} files:\n" + "\n".join(missing))

    t_all = time.time()
    sam_base = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    loaded_models = preload_decoders(sam_base, model_specs, device)
    print(f"[LOADED] Preloaded {len(loaded_models)} decoders onto {device} (VRAM={torch.cuda.memory_allocated(device)/1024**2:.0f} MB)", flush=True)

    master = {"benchmarks": {}, "policies": {k: v.short_name() for k, v in policies.items()}}
    for b in selected:
        cfg = bench_configs[b]
        master["benchmarks"][b] = evaluate_benchmark(
            bench_name=b,
            manifest_path=cfg["manifest"],
            sam_base=sam_base,
            loaded_models=loaded_models,
            policies=policies,
            out_dir=out_dir,
            device=device,
            soft_mask_scale=args.soft_mask_scale,
            has_instance_map=cfg["has_inst"],
            has_overlap_flag=cfg["has_overlap"],
            force=args.force,
        )

    # Write cross-benchmark compact master table
    m_lines = []
    m_lines.append("=" * 155)
    m_lines.append("P2 MASTER CROSS-BENCHMARK SUMMARY (4 COD BENCHMARKS, 3-SEED MEAN ± STD, STRICTLY LOCKED)")
    m_lines.append("=" * 155)
    suite_keys = []
    for b in selected:
        for sk in master["benchmarks"][b]["suites"].keys():
            if sk != "cod10k_full":
                suite_keys.append((b, sk))
    hdr = f"{'Group / Policy':52s}" + "".join(f" | {sk.upper():^23s}" for _, sk in suite_keys)
    m_lines.append(hdr)
    m_lines.append("-" * 155)

    # SINet row
    s_row = f"{'1_SINet_V2':52s}"
    for b, sk in suite_keys:
        sv = master["benchmarks"][b]["suites"][sk]["sinet_v2"]
        s_row += f" | D={sv['dice']:.4f} B={sv['biou']:.4f}  "
    m_lines.append(s_row)

    key_rows = [
        "Frozen_BoxOnly__NoFB",
        "Frozen_BoxOnly__ImgFixed(0.70)",
        "Frozen_SoftMask__NoFB",
        "Frozen_SoftMask__P0_AncBoxArea_QE",
        "jitter_gt_no_empty__NoFB",
        "jitter_gt_no_empty__P0_AncBoxArea_QE",
        "jitter_gt_matched_clean__NoFB",
        "jitter_gt_matched_clean__P0_AncBoxArea_QE",
        "real_pred__NoFB",
        "real_pred__ImgFixed(0.70)",
        "real_pred__P0_AncBoxArea_QE",
        "real_pred_softmask__NoFB",
        "real_pred_softmask__P0_AncBoxArea_QE",
        "real_pred_softmask__P0_AncImgArea",
        "real_pred_softmask__ImgExpGate(0.35/0.70,r1.50)",
        "mixed_pred_jitter_softmask__NoFB",
        "mixed_pred_jitter_softmask__P0_AncBoxArea_QE",
        "mixed_pred_jitter_softmask__P0_AncImgArea",
        "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)",
    ]
    for kr in key_rows:
        line = f"{kr:52s}"
        for b, sk in suite_keys:
            ga = master["benchmarks"][b]["suites"][sk]["group_agg"].get(kr)
            if ga:
                line += f" | D={ga['dice_mean']:.4f} B={ga['biou_mean']:.4f} S={ga['sev_rate_pct_mean']:4.1f}%"
            else:
                line += f" | {'N/A':^23s}"
        m_lines.append(line)

    master_txt = "\n".join(m_lines) + "\n"
    (out_dir / "p2_master_summary.txt").write_text(master_txt, encoding="utf-8")
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    (out_dir / "p2_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("\n" + master_txt)
    print(f"[ALL BLIND BENCHMARKS DONE] Total elapsed: {(time.time() - t_all)/60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()

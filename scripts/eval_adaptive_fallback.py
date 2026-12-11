"""P0: Per-box & Area-Adaptive Consistency Fallback — strict train_cal calibration + meta_dev validation.

Strictly calibrates all policy parameters on NC4K train_cal (N=400) with risk-constrained
optimization (max cal_dice s.t. SevRate <= max_sev_rate) and internal 5-fold cross-calibration,
then evaluates on NC4K meta_dev (N=600) with:
  - Full COD + Boundary + Instance + Fallback audit metrics
  - Size-stratified (Small <2%, Medium 2-15%, Large >=15%) & Multi-object (n_gt >= 2) breakdowns
  - Per-image metric arrays saved to .npz for exact downstream statistical analysis
  - Pairwise Paired Bootstrap 95% CI + two-sided Wilcoxon signed-rank tests
  - Detailed Case 1-5 per-box decision traces (IDs: 4560, 3986, 4212, 4977, 4650)

NEVER touches NC4K meta_test or COD10K-test unless explicitly invoked in locked-policy mode!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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
    build_candidate_grid,
    calibrate_policy_constrained,
    cross_validate_family_on_cal,
    decide_box_actions,
    decode_per_box_from_cached_embedding,
    extract_sinet_top_components,
    precompute_box_metrics,
)
from src.datasets import load_binary_gt, load_instance_map
from src.metrics_and_matching import (
    evaluate_final_mask_delivery,
    extract_gt_instances,
    mask_dice,
    mask_iou,
)
from src.sam_utils import boundary_f1, boundary_iou


CASE_IDS = ["4560", "3986", "4212", "4977", "4650"]
ZERO_EV = {
    "gained_missed0_ids": [],
    "gained_missed01_ids": [],
    "gained_other_ids": [],
    "lost_ids": [],
    "final_fp_delta": 0,
}

POLICY_FAMILIES = [
    "img_fixed",
    "img_area_bin",
    "img_area_log",
    "box_fixed_noqe",
    "box_fixed_qe",
    "box_area_bin_qe",
    "box_area_log_qe",
    "box_area_log_qe_asym",
]


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def paired_stat_test(a: np.ndarray, b: np.ndarray) -> Dict[str, object]:
    """Compare paired per-image metric vectors (a - b): mean diff, 95% bootstrap CI, Wilcoxon p."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(diff.mean())
    ci_lo, ci_hi = paired_bootstrap_ci(diff, n_boot=2000, seed=42)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 5:
        stat, p_val = wilcoxon(nz, alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = 1.0
    return {
        "mean_diff": round(mean_d, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "wilcoxon_p": p_val,
        "n_nonzero": int(len(nz)),
        "n_pos": int((diff > 1e-4).sum()),
        "n_neg": int((diff < -1e-4).sum()),
    }


def compute_single_cod_scalars(pred_u8: np.ndarray, gt_u8: np.ndarray) -> Tuple[float, float, float, float]:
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


def preload_base_split(rows: List[Dict], load_instances: bool = True) -> List[Dict]:
    """Preload GTs, instances, SINet masks/probs, and top-8 CCs once per split."""
    base = []
    n_box_mism = 0
    for r in tqdm(rows, desc="Preloading base split", leave=False):
        h, w = r["h"], r["w"]
        gt = load_binary_gt(r["gt"])
        gt_u8 = (gt.astype(np.uint8) * 255)
        gt_af = float(gt.sum()) / float(max(1, h * w))
        if load_instances and r.get("inst"):
            inst_map = load_instance_map(r["inst"])
            if inst_map.shape[:2] != (h, w):
                inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_instances = extract_gt_instances(inst_map, min_pixels=16)
        else:
            gt_instances = []

        sinet_bin = np.asarray(Image.open(r["sinet_bin"]).convert("L")) > 127
        sinet_prob = np.asarray(Image.open(r["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
        comps, re_boxes = extract_sinet_top_components(sinet_bin, max_boxes=8)
        saved_boxes = [b["box"] for b in r["real_pred_boxes"]]
        if re_boxes != saved_boxes:
            n_box_mism += 1

        sinet_af = float(sinet_bin.sum()) / float(max(1, h * w))
        sinet_dice = mask_dice(sinet_bin, gt)
        base.append({
            "row": r,
            "id": r["id"],
            "h": h,
            "w": w,
            "gt": gt,
            "gt_u8": gt_u8,
            "gt_af": gt_af,
            "gt_instances": gt_instances,
            "is_multi": len(gt_instances) >= 2,
            "sinet_bin": sinet_bin,
            "sinet_prob": sinet_prob,
            "sinet_af": sinet_af,
            "sinet_dice": sinet_dice,
            "comps": comps,
            "boxes": saved_boxes,
            "boxes_meta": r["real_pred_boxes"],
        })
    if n_box_mism > 0:
        print(f"[WARN] {n_box_mism} images had box-to-CC mismatch!")
    return base


@torch.no_grad()
def decode_split_for_model(
    sam_model,
    base_split: List[Dict],
    keep_box_probs: bool = True,
    desc: str = "Decoding",
) -> List[Dict]:
    """Run per-box SAM m=3 decoding for one decoder across a preloaded split."""
    sam_model.eval()
    samples = []
    for b in tqdm(base_split, desc=desc, leave=False):
        h, w = b["h"], b["w"]
        emb = torch.load(b["row"]["sam_emb"], map_location="cpu", weights_only=False)
        box_masks, box_probs, box_pred_ious = decode_per_box_from_cached_embedding(
            sam_model, emb, (h, w), b["boxes"], multimask_output=True
        )
        if len(b["boxes"]) == 0:
            sam_union_bin = np.zeros((h, w), dtype=bool)
            sam_union_prob = np.zeros((h, w), dtype=np.float32)
        else:
            sam_union_bin = box_masks.any(axis=0)
            sam_union_prob = box_probs.max(axis=0)

        iou_img = mask_iou(sam_union_bin, b["sinet_bin"])
        sam_dice = mask_dice(sam_union_bin, b["gt"])
        box_feats = precompute_box_metrics(b["comps"], box_masks, box_pred_ious, h, w)

        samples.append({
            "id": b["id"],
            "h": h,
            "w": w,
            "gt": b["gt"],
            "gt_u8": b["gt_u8"],
            "gt_af": b["gt_af"],
            "gt_instances": b["gt_instances"],
            "is_multi": b["is_multi"],
            "sinet_bin": b["sinet_bin"],
            "sinet_prob": b["sinet_prob"],
            "sinet_af": b["sinet_af"],
            "sinet_dice": b["sinet_dice"],
            "comps": b["comps"],
            "boxes_meta": b["boxes_meta"],
            "box_masks": box_masks,
            "box_probs": box_probs if keep_box_probs else None,
            "box_pred_ious": box_pred_ious,
            "box_feats": box_feats,
            "sam_union_bin": sam_union_bin,
            "sam_union_prob": sam_union_prob,
            "sam_dice": sam_dice,
            "iou_img": iou_img,
        })
    return samples


def compute_mask_full_tuple(
    sp: Dict,
    fin_bin: np.ndarray,
    fin_prob: np.ndarray,
    compute_inst: bool = True,
) -> Tuple[float, float, float, float, float, float, float, float, Dict]:
    gt = sp["gt"]
    d_f = mask_dice(fin_bin, gt)
    iou_f = mask_iou(fin_bin, gt)
    biou_f = boundary_iou(fin_bin, gt, 0.02)
    bf1_f = boundary_f1(fin_bin, gt, 0.01)
    pred_u8 = np.clip(np.round(fin_prob * 255.0), 0, 255).astype(np.uint8)
    sm_v, em_v, wf_v, mae_v = compute_single_cod_scalars(pred_u8, sp["gt_u8"])
    if compute_inst:
        ev = evaluate_final_mask_delivery(sp["sinet_bin"], fin_bin, sp["gt_instances"], gt, iou_thresh=0.5)
    else:
        ev = ZERO_EV
    return (d_f, iou_f, biou_f, bf1_f, sm_v, em_v, wf_v, mae_v, ev)


def evaluate_policy_full(
    samples: List[Dict],
    policy: FallbackPolicy,
    sinet_cache: Dict[str, Tuple],
    nofb_cache: Dict[str, Tuple],
    partial_cache: Dict[Tuple[str, Tuple[bool, ...]], Tuple],
    sinet_only: bool = False,
    severe_thresh: float = -0.10,
) -> Dict:
    """Compute exact full COD + Boundary + Instance + Subgroup metrics reusing cached unique predictions."""
    dices, ious, bious, bf1s = [], [], [], []
    sms, ems, wfms, maes = [], [], [], []
    sinet_dices = []

    img_rev_cnt = img_partial_cnt = boxes_rev_cnt = boxes_empty_pt_cnt = 0
    deg_blocked = imp_blocked = tie_reverted = 0
    g0_tot = g01_tot = goth_tot = lost_tot = fp_tot = 0

    mo_d, mo_ds, mo_b, mo_bf1 = [], [], [], []
    mo_g0 = mo_g01 = mo_goth = mo_lost = mo_fp = 0

    by_gt_size = defaultdict(lambda: {"d": [], "ds": [], "b": [], "sev": 0})
    by_obs_size = defaultdict(lambda: {"d": [], "ds": [], "b": [], "sev": 0})

    for sp in samples:
        sid = sp["id"]
        d_s = sp["sinet_dice"]
        sinet_dices.append(d_s)

        if sid not in sinet_cache:
            sinet_cache[sid] = compute_mask_full_tuple(sp, sp["sinet_bin"], sp["sinet_prob"], compute_inst=False)

        if sinet_only:
            tup = sinet_cache[sid]
        else:
            if sid not in nofb_cache:
                nofb_cache[sid] = compute_mask_full_tuple(sp, sp["sam_union_bin"], sp["sam_union_prob"], compute_inst=True)

            fin_bin, fin_prob, act = apply_policy_to_sample(sp, policy, need_prob=True)
            img_rev_cnt += act["img_reverted"]
            img_partial_cnt += act["img_partial"]
            boxes_rev_cnt += act["boxes_reverted"]
            boxes_empty_pt_cnt += act["boxes_empty_pt"]

            if act["img_reverted"] == 1:
                tup = sinet_cache[sid]
            elif act["img_partial"] == 0:
                tup = nofb_cache[sid]
            else:
                rev_flags, _ = decide_box_actions(sp["box_feats"], policy)
                pkey = (sid, tuple(rev_flags))
                if pkey not in partial_cache:
                    partial_cache[pkey] = compute_mask_full_tuple(sp, fin_bin, fin_prob, compute_inst=True)
                tup = partial_cache[pkey]

            # Track fallback impact (comparing final delivered vs raw NoFB when any box/image reverted)
            if act["img_reverted"] == 1 or act["img_partial"] == 1:
                d_raw = sp["sam_dice"]
                d_new = tup[0]
                if d_new > d_raw + 1e-4:
                    deg_blocked += 1
                elif d_new < d_raw - 1e-4:
                    imp_blocked += 1
                else:
                    tie_reverted += 1

        d_f, iou_f, biou_f, bf1_f, sm_v, em_v, wf_v, mae_v, ev = tup
        dices.append(d_f)
        ious.append(iou_f)
        bious.append(biou_f)
        bf1s.append(bf1_f)
        sms.append(sm_v)
        ems.append(em_v)
        wfms.append(wf_v)
        maes.append(mae_v)

        g0 = len(ev["gained_missed0_ids"])
        g01 = len(ev["gained_missed01_ids"])
        goth = len(ev["gained_other_ids"])
        lo = len(ev["lost_ids"])
        fpd = int(ev["final_fp_delta"])
        g0_tot += g0
        g01_tot += g01
        goth_tot += goth
        lost_tot += lo
        fp_tot += fpd

        if sp["is_multi"]:
            mo_d.append(d_f)
            mo_ds.append(d_s)
            mo_b.append(biou_f)
            mo_bf1.append(bf1_f)
            mo_g0 += g0
            mo_g01 += g01
            mo_goth += goth
            mo_lost += lo
            mo_fp += fpd

        gt_sz = "Small(<2%)" if sp["gt_af"] < 0.02 else ("Medium(2-15%)" if sp["gt_af"] < 0.15 else "Large(>=15%)")
        by_gt_size[gt_sz]["d"].append(d_f)
        by_gt_size[gt_sz]["ds"].append(d_s)
        by_gt_size[gt_sz]["b"].append(biou_f)
        if d_f - d_s <= severe_thresh:
            by_gt_size[gt_sz]["sev"] += 1

        ob_sz = "Small(<2%)" if sp["sinet_af"] < 0.02 else ("Medium(2-15%)" if sp["sinet_af"] < 0.15 else "Large(>=15%)")
        by_obs_size[ob_sz]["d"].append(d_f)
        by_obs_size[ob_sz]["ds"].append(d_s)
        by_obs_size[ob_sz]["b"].append(biou_f)
        if d_f - d_s <= severe_thresh:
            by_obs_size[ob_sz]["sev"] += 1

    arr_d = np.array(dices, dtype=np.float64)
    arr_s = np.array(sinet_dices, dtype=np.float64)
    arr_b = np.array(bious, dtype=np.float64)
    arr_bf1 = np.array(bf1s, dtype=np.float64)
    diff_s = arr_d - arr_s
    ci_lo, ci_hi = paired_bootstrap_ci(diff_s)
    imp_m = diff_s > 1e-4
    deg_m = diff_s < -1e-4

    def pack_sub(dct):
        out = {}
        for k, v in dct.items():
            da = np.array(v["d"], dtype=np.float64)
            sa = np.array(v["ds"], dtype=np.float64)
            out[k] = {
                "n": int(len(da)),
                "dice": round(float(da.mean()), 5),
                "delta_dice_vs_sinet": round(float((da - sa).mean()), 5),
                "biou": round(float(np.mean(v["b"])), 5),
                "n_severe_deg": int(v["sev"]),
            }
        return out

    mo_arr_d = np.array(mo_d, dtype=np.float64)
    mo_arr_s = np.array(mo_ds, dtype=np.float64)
    mo_diff = mo_arr_d - mo_arr_s if len(mo_arr_d) else np.zeros(0, dtype=np.float64)

    return {
        "policy": policy.short_name() if not sinet_only else "SINet-V2",
        "n_imgs": len(samples),
        "dice": float(arr_d.mean()),
        "delta_dice_vs_sinet": float(diff_s.mean()),
        "ci95_vs_sinet": [round(ci_lo, 5), round(ci_hi, 5)],
        "iou": float(np.mean(ious)),
        "biou": float(arr_b.mean()),
        "bf1": float(arr_bf1.mean()),
        "S_alpha": float(np.mean(sms)),
        "mean_E_phi": float(np.mean(ems)),
        "wF_beta": float(np.mean(wfms)),
        "MAE": float(np.mean(maes)),
        "n_improved": int(imp_m.sum()),
        "n_degraded": int(deg_m.sum()),
        "n_severe_deg": int((diff_s <= severe_thresh).sum()),
        "img_reverted": img_rev_cnt,
        "img_partial": img_partial_cnt,
        "boxes_reverted": boxes_rev_cnt,
        "boxes_empty_pt": boxes_empty_pt_cnt,
        "deg_blocked": deg_blocked,
        "imp_blocked": imp_blocked,
        "tie_reverted": tie_reverted,
        "gained_missed0": g0_tot,
        "gained_missed01": g01_tot,
        "gained_other": goth_tot,
        "lost_orig": lost_tot,
        "net_tp": (g01_tot + goth_tot) - lost_tot,
        "final_fp_delta": fp_tot,
        "multi_obj": {
            "n_imgs": int(len(mo_arr_d)),
            "dice": round(float(mo_arr_d.mean()), 5) if len(mo_arr_d) else 0.0,
            "delta_dice_vs_sinet": round(float(mo_diff.mean()), 5) if len(mo_diff) else 0.0,
            "biou": round(float(np.mean(mo_b)), 5) if mo_b else 0.0,
            "bf1": round(float(np.mean(mo_bf1)), 5) if mo_bf1 else 0.0,
            "n_severe_deg": int((mo_diff <= severe_thresh).sum()) if len(mo_diff) else 0,
            "net_tp": (mo_g01 + mo_goth) - mo_lost,
            "final_fp_delta": mo_fp,
        },
        "by_gt_size": pack_sub(by_gt_size),
        "by_obs_size": pack_sub(by_obs_size),
        "per_img_dice": arr_d,
        "per_img_biou": arr_b,
        "per_img_bf1": arr_bf1,
    }


def trace_cases(samples: List[Dict], policies: Dict[str, FallbackPolicy]) -> Dict[str, Dict]:
    """Trace Cases 1-5 on meta_dev under each policy (per-box action, Dice, BIoU, empty FP px)."""
    by_id = {sp["id"]: sp for sp in samples}
    out = {}
    for cid in CASE_IDS:
        if cid not in by_id:
            continue
        sp = by_id[cid]
        gt = sp["gt"]
        rec = {
            "sinet_dice": round(sp["sinet_dice"], 4),
            "sinet_biou": round(boundary_iou(sp["sinet_bin"], gt, 0.02), 4),
            "sinet_af": round(sp["sinet_af"], 4),
            "iou_img_raw": round(sp["iou_img"], 4),
            "box_feats": [
                {
                    "status": bm["status"],
                    "c_af": round(bf["c_af"], 4),
                    "loc_iou": round(bf["loc_iou"], 4),
                    "ratio": round(bf["ratio"], 3),
                    "prec": round(bf["prec"], 3),
                    "pred_iou": round(bf["pred_iou"], 4),
                }
                for bm, bf in zip(sp["boxes_meta"], sp["box_feats"])
            ],
            "policies": {},
        }
        for pname, pol in policies.items():
            fin_bin, _, act = apply_policy_to_sample(sp, pol, need_prob=False)
            d_f = mask_dice(fin_bin, gt)
            b_f = boundary_iou(fin_bin, gt, 0.02)
            empty_fp_px = 0
            for bm in sp["boxes_meta"]:
                if bm["status"] == "empty":
                    x1, y1, x2, y2 = [int(round(v)) for v in bm["box"]]
                    empty_fp_px += int(fin_bin[y1 : y2 + 1, x1 : x2 + 1].sum())
            rev_flags = decide_box_actions(sp["box_feats"], pol)[0] if pol.kind.startswith("box_") else None
            rec["policies"][pname] = {
                "policy_str": pol.short_name(),
                "dice": round(d_f, 4),
                "biou": round(b_f, 4),
                "empty_fp_px": empty_fp_px,
                "box_reverted_flags": rev_flags,
                "action": act,
            }
        out[cid] = rec
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--eval_split", type=str, default="meta_dev", choices=["meta_dev"])
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "sam_m3_p0_adaptive_fb"))
    parser.add_argument("--max_sev_rate", type=float, default=0.005, help="Hard SevRate cap on train_cal (default 0.5% = 2/400)")
    parser.add_argument("--modes", type=str, default="jitter_gt_no_empty,jitter_gt_matched,jitter_gt_paired,real_pred,real_pred_boundary")
    args = parser.parse_args()

    t_all = time.time()
    cache_root = Path(args.cache_root)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = json.loads((cache_root / "prompts_meta_train.json").read_text(encoding="utf-8"))
    cal_rows = [r for r in train_manifest if r["subsplit"] == "train_cal"]
    eval_rows = json.loads((cache_root / f"prompts_{args.eval_split}.json").read_text(encoding="utf-8"))
    print(f"[P0] Calibrating on train_cal (N={len(cal_rows)}, max_sev_rate={args.max_sev_rate:.4f}) -> Validating on {args.eval_split} (N={len(eval_rows)})", flush=True)

    base_cal = preload_base_split(cal_rows, load_instances=False)
    base_eval = preload_base_split(eval_rows, load_instances=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    frozen_sd = {k: v.clone().cpu() for k, v in sam.mask_decoder.state_dict().items()}

    # ------------------------------------------------------------------
    # STEP 1: Strict train_cal 5-fold CV & policy calibration on real_pred
    # ------------------------------------------------------------------
    print("\n[STEP 1] Running 5-fold cross-calibration on train_cal (real_pred) across 8 policy families...", flush=True)
    sam.mask_decoder.load_state_dict(torch.load(runs_dir / "real_pred" / "best_decoder.pth", map_location=device, weights_only=True))
    cal_rp = decode_split_for_model(sam, base_cal, keep_box_probs=False, desc="train_cal real_pred")

    cv_results_rp = {}
    rp_policies: Dict[str, FallbackPolicy] = {
        "NoFB": FallbackPolicy(kind="nofb"),
        "ImgFixed(0.70)": FallbackPolicy(kind="img_fixed", tau_fixed=0.70),
    }

    for fam in POLICY_FAMILIES:
        cv = cross_validate_family_on_cal(cal_rp, fam, max_sev_rate=args.max_sev_rate, n_folds=5)
        pol_obj = cv.pop("policy_obj")
        cv_results_rp[fam] = cv
        rp_policies[fam] = pol_obj
        print(
            f"  [5-Fold CV] {fam:22s} | OOF Dice={cv['oof_dice']:.5f} (dSINet={cv['oof_delta_sinet']:+.5f}) | "
            f"OOF Sev={cv['oof_sev']:2d} ({100*cv['oof_sev_rate']:.2f}%) | FullCal={cv['full_cal_policy']} "
            f"(cal_dice={cv['full_cal_info']['cal_dice']:.5f}, cal_sev={cv['full_cal_info']['cal_sev']})",
            flush=True,
        )

    # Also inspect Pareto frontier on train_cal for box_area_log_qe across max_sev_rate in {0.0025, 0.005, 0.0075, 0.01}
    pareto_cal = {}
    for sr in [0.0025, 0.005, 0.0075, 0.010]:
        cv_sr = cross_validate_family_on_cal(cal_rp, "box_area_log_qe", max_sev_rate=sr, n_folds=5)
        cv_sr.pop("policy_obj")
        pareto_cal[f"sev_cap_{sr:.4f}"] = cv_sr

    # Also check 5-fold CV on jitter_gt_matched to confirm policy family stability across decoders!
    print("\n[STEP 1b] Checking 5-fold CV stability on train_cal (jitter_gt_matched)...", flush=True)
    sam.mask_decoder.load_state_dict(torch.load(runs_dir / "jitter_gt_matched" / "best_decoder.pth", map_location=device, weights_only=True))
    cal_jgm = decode_split_for_model(sam, base_cal, keep_box_probs=False, desc="train_cal jitter_gt_matched")
    cv_results_jgm = {}
    for fam in ["img_fixed", "img_area_log", "box_fixed_noqe", "box_fixed_qe", "box_area_log_qe", "box_area_bin_qe", "box_area_log_qe_asym"]:
        cv = cross_validate_family_on_cal(cal_jgm, fam, max_sev_rate=args.max_sev_rate, n_folds=5)
        cv.pop("policy_obj")
        cv_results_jgm[fam] = cv
        print(
            f"  [5-Fold CV JGM] {fam:22s} | OOF Dice={cv['oof_dice']:.5f} | OOF Sev={cv['oof_sev']:2d} | FullCal={cv['full_cal_policy']}",
            flush=True,
        )

    # Select the winning policy family STRICTLY by highest train_cal 5-fold OOF Dice (tie-break lower OOF Sev)
    # among families whose OOF SevRate <= max_sev_rate + 0.0025 (allowing at most +1 img OOF variance)
    best_fam = max(
        POLICY_FAMILIES,
        key=lambda f: (cv_results_rp[f]["oof_sev"] <= int(round(len(cal_rp) * (args.max_sev_rate + 0.0025))), cv_results_rp[f]["oof_dice"], -cv_results_rp[f]["oof_sev"]),
    )
    shared_adapt_pol = rp_policies[best_fam]
    shared_box_bin_pol = rp_policies["box_area_bin_qe"]
    print(f"\n[LOCKED FROM train_cal 5-FOLD CV] Winning family='{best_fam}' -> Shared Policy: {shared_adapt_pol.short_name()}", flush=True)
    print(f"[PARALLEL CANDIDATE] box_area_bin_qe -> SharedBoxAreaBin: {shared_box_bin_pol.short_name()}", flush=True)

    # Free cal_rp / cal_jgm before full meta_dev evaluation
    del cal_rp, cal_jgm

    # ------------------------------------------------------------------
    # STEP 2: Full meta_dev evaluation (Ablation ladder + All decoders)
    # ------------------------------------------------------------------
    sinet_cache: Dict[str, Tuple] = {}
    all_eval_results: Dict[str, Dict] = {}
    per_img_arrays: Dict[str, np.ndarray] = {
        "ids": np.array([b["id"] for b in base_eval]),
        "sinet_dice": np.array([b["sinet_dice"] for b in base_eval], dtype=np.float64),
    }

    # 2a) Frozen SAM baselines + Shared Adaptive Policy on Frozen SAM
    print("\n[STEP 2] Evaluating Frozen SAM baselines on meta_dev...", flush=True)
    sam.mask_decoder.load_state_dict(frozen_sd)
    ev_frz = decode_split_for_model(sam, base_eval, keep_box_probs=True, desc="meta_dev Frozen")
    nofb_c, part_c = {}, {}
    all_eval_results["1_SINet_V2"] = evaluate_policy_full(ev_frz, FallbackPolicy("nofb"), sinet_cache, nofb_c, part_c, sinet_only=True)
    all_eval_results["3_Frozen__NoFB"] = evaluate_policy_full(ev_frz, FallbackPolicy("nofb"), sinet_cache, nofb_c, part_c)
    all_eval_results["4_Frozen__ImgFixed(0.70)"] = evaluate_policy_full(ev_frz, FallbackPolicy("img_fixed", tau_fixed=0.70), sinet_cache, nofb_c, part_c)
    all_eval_results["4b_Frozen__SharedAdapt"] = evaluate_policy_full(ev_frz, shared_adapt_pol, sinet_cache, nofb_c, part_c)
    if best_fam != "box_area_bin_qe":
        all_eval_results["4c_Frozen__SharedBoxAreaBin"] = evaluate_policy_full(ev_frz, shared_box_bin_pol, sinet_cache, nofb_c, part_c)
    ref_row4_dice = all_eval_results["4_Frozen__ImgFixed(0.70)"]["per_img_dice"]
    del ev_frz, nofb_c, part_c

    # 2b) Evaluate each fine-tuned decoder on meta_dev
    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    case_traces_rp = {}
    model_cal_policies = {}

    for mode in mode_list:
        ckpt_path = runs_dir / mode / "best_decoder.pth"
        if not ckpt_path.exists():
            continue
        print(f"\n[STEP 2] Evaluating '{mode}' on meta_dev...", flush=True)
        sam.mask_decoder.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        # Calibrate this decoder's OWN risk-constrained best_fam on train_cal
        cal_m = decode_split_for_model(sam, base_cal, keep_box_probs=False, desc=f"train_cal {mode}")
        own_pol, own_info = calibrate_policy_constrained(cal_m, build_candidate_grid(best_fam), max_sev_rate=args.max_sev_rate)
        model_cal_policies[mode] = {"policy": own_pol.short_name(), "info": own_info}
        del cal_m

        ev_m = decode_split_for_model(sam, base_eval, keep_box_probs=True, desc=f"meta_dev {mode}")
        nofb_c, part_c = {}, {}

        # Always evaluate core rows for every decoder
        all_eval_results[f"{mode}__NoFB"] = evaluate_policy_full(ev_m, FallbackPolicy("nofb"), sinet_cache, nofb_c, part_c)
        all_eval_results[f"{mode}__ImgFixed(0.70)"] = evaluate_policy_full(ev_m, FallbackPolicy("img_fixed", tau_fixed=0.70), sinet_cache, nofb_c, part_c)
        all_eval_results[f"{mode}__SharedAdapt"] = evaluate_policy_full(ev_m, shared_adapt_pol, sinet_cache, nofb_c, part_c)
        if best_fam != "box_area_bin_qe":
            all_eval_results[f"{mode}__SharedBoxAreaBin"] = evaluate_policy_full(ev_m, shared_box_bin_pol, sinet_cache, nofb_c, part_c)
        if own_pol.short_name() != shared_adapt_pol.short_name():
            all_eval_results[f"{mode}__OwnCalAdapt"] = evaluate_policy_full(ev_m, own_pol, sinet_cache, nofb_c, part_c)

        # For real_pred: evaluate the ENTIRE 8-policy ablation ladder & trace Cases 1-5!
        if mode == "real_pred":
            for fam in POLICY_FAMILIES:
                key = f"real_pred__LADDER_{fam}"
                all_eval_results[key] = evaluate_policy_full(ev_m, rp_policies[fam], sinet_cache, nofb_c, part_c)
            case_traces_rp = trace_cases(
                ev_m,
                {
                    "NoFB": FallbackPolicy("nofb"),
                    "ImgFixed(0.70)": FallbackPolicy("img_fixed", tau_fixed=0.70),
                    "ImgAreaLog": rp_policies["img_area_log"],
                    "BoxFixed_NoQE": rp_policies["box_fixed_noqe"],
                    "BoxFixed_QE": rp_policies["box_fixed_qe"],
                    "BoxAreaLog_QE": rp_policies["box_area_log_qe"],
                    "BoxAreaBin_QE": rp_policies["box_area_bin_qe"],
                    "BoxAreaLog_QE_Asym": rp_policies["box_area_log_qe_asym"],
                },
            )

        del ev_m, nofb_c, part_c

    # ------------------------------------------------------------------
    # STEP 3: Save per-image arrays & compute direct pairwise tests
    # ------------------------------------------------------------------
    serializable = {}
    for k, res in all_eval_results.items():
        safe_k = k.replace("(", "_").replace(")", "").replace(".", "p")
        per_img_arrays[f"dice__{safe_k}"] = res["per_img_dice"]
        per_img_arrays[f"biou__{safe_k}"] = res["per_img_biou"]
        per_img_arrays[f"bf1__{safe_k}"] = res["per_img_bf1"]

        d_row4 = float((res["per_img_dice"] - ref_row4_dice).mean())
        ci4_lo, ci4_hi = paired_bootstrap_ci(res["per_img_dice"] - ref_row4_dice)
        sc = {kk: vv for kk, vv in res.items() if not kk.startswith("per_img_")}
        sc["delta_dice_vs_row4"] = round(d_row4, 5)
        sc["ci95_vs_row4"] = [round(ci4_lo, 5), round(ci4_hi, 5)]
        serializable[k] = sc

    np.savez_compressed(out_dir / f"per_image_metrics_{args.eval_split}.npz", **per_img_arrays)

    # Direct pairwise significance tests
    pair_specs = [
        ("real_pred__SharedAdapt vs real_pred__ImgFixed(0.70)", "real_pred__SharedAdapt", "real_pred__ImgFixed(0.70)"),
        ("real_pred__LADDER_box_area_bin_qe vs real_pred__ImgFixed(0.70)", "real_pred__LADDER_box_area_bin_qe", "real_pred__ImgFixed(0.70)"),
        ("real_pred__LADDER_box_area_log_qe vs real_pred__ImgFixed(0.70)", "real_pred__LADDER_box_area_log_qe", "real_pred__ImgFixed(0.70)"),
        ("real_pred__LADDER_box_fixed_qe vs real_pred__LADDER_box_fixed_noqe", "real_pred__LADDER_box_fixed_qe", "real_pred__LADDER_box_fixed_noqe"),
        ("real_pred__LADDER_box_area_bin_qe vs real_pred__LADDER_img_area_bin", "real_pred__LADDER_box_area_bin_qe", "real_pred__LADDER_img_area_bin"),
        ("jitter_gt_matched__SharedAdapt vs jitter_gt_matched__ImgFixed(0.70)", "jitter_gt_matched__SharedAdapt", "jitter_gt_matched__ImgFixed(0.70)"),
        ("jitter_gt_matched__SharedBoxAreaBin vs jitter_gt_matched__ImgFixed(0.70)", "jitter_gt_matched__SharedBoxAreaBin", "jitter_gt_matched__ImgFixed(0.70)"),
        ("real_pred__NoFB vs jitter_gt_matched__NoFB", "real_pred__NoFB", "jitter_gt_matched__NoFB"),
        ("real_pred__SharedAdapt vs jitter_gt_matched__SharedAdapt", "real_pred__SharedAdapt", "jitter_gt_matched__SharedAdapt"),
        ("real_pred__SharedBoxAreaBin vs jitter_gt_matched__SharedBoxAreaBin", "real_pred__SharedBoxAreaBin", "jitter_gt_matched__SharedBoxAreaBin"),
        ("jitter_gt_matched__SharedBoxAreaBin vs jitter_gt_no_empty__SharedBoxAreaBin", "jitter_gt_matched__SharedBoxAreaBin", "jitter_gt_no_empty__SharedBoxAreaBin"),
        ("real_pred__SharedAdapt vs 4_Frozen__ImgFixed(0.70)", "real_pred__SharedAdapt", "4_Frozen__ImgFixed(0.70)"),
        ("real_pred__SharedBoxAreaBin vs 4c_Frozen__SharedBoxAreaBin", "real_pred__SharedBoxAreaBin", "4c_Frozen__SharedBoxAreaBin"),
    ]
    pairwise_tests = {}
    for label, ka, kb in pair_specs:
        if ka in all_eval_results and kb in all_eval_results:
            pairwise_tests[label] = {
                "dice": paired_stat_test(all_eval_results[ka]["per_img_dice"], all_eval_results[kb]["per_img_dice"]),
                "biou": paired_stat_test(all_eval_results[ka]["per_img_biou"], all_eval_results[kb]["per_img_biou"]),
            }

    # ------------------------------------------------------------------
    # STEP 4: Format clean human-readable report
    # ------------------------------------------------------------------
    lines = []
    lines.append("=" * 150)
    lines.append(f"P0 ADAPTIVE FALLBACK REPORT | Calibrated strictly on train_cal (N={len(cal_rows)}, cap={100*args.max_sev_rate:.2f}%) | Validated on {args.eval_split} (N={len(eval_rows)})")
    lines.append(f"Winning family on train_cal 5-fold CV: {best_fam} -> SharedAdapt = {shared_adapt_pol.short_name()}")
    lines.append("=" * 150)

    lines.append("\n[1] TRAIN_CAL 5-FOLD CROSS-CALIBRATION (real_pred, N=400, STRICTLY NO meta_dev PEEKING)")
    lines.append(f"{'Family':24s} | {'OOF Dice':>8s} {'(dSINet)':>8s} | {'OOF Sev':>7s} | {'FullCal Dice':>12s} {'Sev':>3s} | {'FullCal Policy'}")
    lines.append("-" * 125)
    for fam in POLICY_FAMILIES:
        c = cv_results_rp[fam]
        fc = c["full_cal_info"]
        lines.append(
            f"{fam:24s} | {c['oof_dice']:8.5f} {c['oof_delta_sinet']:+8.5f} | {c['oof_sev']:2d} ({100*c['oof_sev_rate']:4.2f}%) | "
            f"{fc['cal_dice']:12.5f} {fc['cal_sev']:3d} | {c['full_cal_policy']}"
        )

    lines.append("\n[2] REAL_PRED ABLATION LADDER ON NC4K-meta-dev (N=600)")
    hdr = (
        f"{'Method':38s} | {'Policy':34s} | {'Dice':>6s} {'(dSINet)':>8s} | {'BIoU':>6s} {'BF1':>6s} | "
        f"{'Sa':>6s} {'mE':>6s} {'wF':>6s} {'MAE':>6s} | {'Sev':>3s} | {'Rev(F/P/Ept)':>12s} | {'netTP':>5s} {'dFP':>5s}"
    )
    lines.append(hdr)
    lines.append("-" * 156)
    ladder_keys = [
        "1_SINet_V2",
        "4_Frozen__ImgFixed(0.70)",
        "real_pred__NoFB",
        "real_pred__ImgFixed(0.70)",
    ] + [f"real_pred__LADDER_{f}" for f in POLICY_FAMILIES]
    for k in ladder_keys:
        if k not in serializable:
            continue
        r = serializable[k]
        rev_s = f"{r['img_reverted']:3d}/{r['img_partial']:2d}/{r['boxes_empty_pt']:3d}"
        lines.append(
            f"{k:38s} | {r['policy']:34s} | {r['dice']:6.4f} {r['delta_dice_vs_sinet']:+8.4f} | {r['biou']:6.4f} {r['bf1']:6.4f} | "
            f"{r['S_alpha']:6.4f} {r['mean_E_phi']:6.4f} {r['wF_beta']:6.4f} {r['MAE']:6.4f} | {r['n_severe_deg']:3d} | {rev_s:>12s} | "
            f"{r['net_tp']:+5d} {r['final_fp_delta']:+5d}"
        )

    lines.append("\n[3] CROSS-DECODER COMPARISON ON NC4K-meta-dev (SharedAdapt vs ImgFixed 0.70 vs NoFB)")
    lines.append(hdr)
    lines.append("-" * 156)
    cross_keys = ["1_SINet_V2", "3_Frozen__NoFB", "4_Frozen__ImgFixed(0.70)", "4b_Frozen__SharedAdapt", "4c_Frozen__SharedBoxAreaBin"]
    for m in mode_list:
        for suf in ["__NoFB", "__ImgFixed(0.70)", "__SharedAdapt", "__SharedBoxAreaBin", "__OwnCalAdapt"]:
            if f"{m}{suf}" in serializable:
                cross_keys.append(f"{m}{suf}")
    for k in cross_keys:
        if k not in serializable:
            continue
        r = serializable[k]
        rev_s = f"{r['img_reverted']:3d}/{r['img_partial']:2d}/{r['boxes_empty_pt']:3d}"
        lines.append(
            f"{k:38s} | {r['policy']:34s} | {r['dice']:6.4f} {r['delta_dice_vs_sinet']:+8.4f} | {r['biou']:6.4f} {r['bf1']:6.4f} | "
            f"{r['S_alpha']:6.4f} {r['mean_E_phi']:6.4f} {r['wF_beta']:6.4f} {r['MAE']:6.4f} | {r['n_severe_deg']:3d} | {rev_s:>12s} | "
            f"{r['net_tp']:+5d} {r['final_fp_delta']:+5d}"
        )

    lines.append("\n[4] SIZE-STRATIFIED (BY GT AREA) & MULTI-OBJECT BREAKDOWN ON meta_dev")
    sub_keys = [
        "1_SINet_V2",
        "4_Frozen__ImgFixed(0.70)",
        "real_pred__NoFB",
        "real_pred__ImgFixed(0.70)",
        "real_pred__LADDER_img_area_bin",
        "real_pred__LADDER_img_area_log",
        "real_pred__LADDER_box_fixed_noqe",
        "real_pred__LADDER_box_fixed_qe",
        "real_pred__LADDER_box_area_bin_qe",
        "real_pred__LADDER_box_area_log_qe",
        "jitter_gt_matched__ImgFixed(0.70)",
        "jitter_gt_matched__SharedAdapt",
        "jitter_gt_matched__SharedBoxAreaBin",
    ]
    for sz in ["Small(<2%)", "Medium(2-15%)", "Large(>=15%)"]:
        n_sz = serializable["1_SINet_V2"]["by_gt_size"][sz]["n"]
        lines.append(f"  -- GT {sz} (N={n_sz}) --")
        for k in sub_keys:
            if k in serializable:
                d = serializable[k]["by_gt_size"][sz]
                lines.append(f"     {k:40s}: Dice={d['dice']:.4f} ({d['delta_dice_vs_sinet']:+.4f}) | BIoU={d['biou']:.4f} | Sev={d['n_severe_deg']}")
    n_mo = serializable["1_SINet_V2"]["multi_obj"]["n_imgs"]
    lines.append(f"  -- Multi-Object (n_gt>=2, N={n_mo}) --")
    for k in sub_keys:
        if k in serializable:
            d = serializable[k]["multi_obj"]
            lines.append(f"     {k:40s}: Dice={d['dice']:.4f} ({d['delta_dice_vs_sinet']:+.4f}) | BIoU={d['biou']:.4f} | Sev={d['n_severe_deg']} | dFP={d['final_fp_delta']:+d}")

    lines.append("\n[5] DIRECT PAIRWISE PAIRED SIGNIFICANCE TESTS ON meta_dev (N=600)")
    for label, st in pairwise_tests.items():
        ds = st["dice"]
        bs = st["biou"]
        lines.append(
            f"  {label}\n"
            f"     Dice diff={ds['mean_diff']:+.5f} CI95={ds['ci95']} Wilcoxon p={ds['wilcoxon_p']:.3e} (+{ds['n_pos']}/-{ds['n_neg']})\n"
            f"     BIoU diff={bs['mean_diff']:+.5f} CI95={bs['ci95']} Wilcoxon p={bs['wilcoxon_p']:.3e}"
        )

    lines.append("\n[6] REPRESENTATIVE CASE 1-5 TRACES (real_pred on meta_dev)")
    for cid, tr in case_traces_rp.items():
        lines.append(f"  ID={cid} | SINet Dice={tr['sinet_dice']:.4f} BIoU={tr['sinet_biou']:.4f} | sinet_af={tr['sinet_af']:.4f} | raw_iou_img={tr['iou_img_raw']:.4f}")
        for bi, bf in enumerate(tr["box_feats"]):
            lines.append(f"     box[{bi}] ({bf['status']:16s}): c_af={bf['c_af']:.4f}, loc_iou={bf['loc_iou']:.4f}, ratio={bf['ratio']:.3f}, prec={bf['prec']:.3f}, pred_iou={bf['pred_iou']:.4f}")
        for pname, pr in tr["policies"].items():
            lines.append(f"     -> {pname:20s}: Dice={pr['dice']:.4f} BIoU={pr['biou']:.4f} empty_fp_px={pr['empty_fp_px']:4d} rev_flags={pr['box_reverted_flags']} act={pr['action']}")

    report_text = "\n".join(lines)
    print("\n" + report_text)

    (out_dir / f"p0_adaptive_fb_{args.eval_split}_report.txt").write_text(report_text + "\n", encoding="utf-8")
    (out_dir / f"p0_adaptive_fb_{args.eval_split}_summary.json").write_text(
        json.dumps(
            {
                "eval_split": args.eval_split,
                "max_sev_rate": args.max_sev_rate,
                "winning_family_cal_cv": best_fam,
                "shared_adapt_policy": shared_adapt_pol.short_name(),
                "shared_adapt_policy_dict": shared_adapt_pol.__dict__,
                "train_cal_cv_real_pred": cv_results_rp,
                "train_cal_cv_jitter_gt_matched": cv_results_jgm,
                "train_cal_pareto_box_area_log_qe": pareto_cal,
                "model_cal_policies": model_cal_policies,
                "results": serializable,
                "pairwise_tests": pairwise_tests,
                "case_traces_real_pred": case_traces_rp,
                "elapsed_sec": round(time.time() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] Report & JSON -> {out_dir} (total {(time.time()-t_all)/60:.1f} min)")


if __name__ == "__main__":
    main()

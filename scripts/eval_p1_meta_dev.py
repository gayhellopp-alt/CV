"""P1 Controlled Validation on NC4K-meta-dev (N=600, ZERO blind-test touching).

Evaluates the clean 2x2+ factorial matrix:
  - Baselines: SINet-V2, Frozen BoxOnly, Frozen SoftMask (zero-shot)
  - Box-Only Fine-Tuned: jitter_gt_matched, real_pred, mixed_pred_jitter (P1)
  - SoftMask Fine-Tuned: real_pred_softmask (P1), mixed_pred_jitter_softmask (P1)

For each model, reports:
  - NoFB (pure decoder capability)
  - ImgFixed(0.70) (old shared baseline fallback)
  - AncBoxArea_QE = BoxAreaBin(0.30/0.70/0.70, qe=0.15) (locked P0 shared adaptive fallback)
  - For SoftMask models: also checks train_cal-calibrated Anchored BoxAreaBin_QE (strictly cap=0.25% on train_cal)

Saves full report, summary JSON, per-image .npz arrays, direct pairwise significance tests
(Paired Bootstrap 95% CI + Wilcoxon), and Case 1-5 traces!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from segment_anything import sam_model_registry
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_adaptive_fallback import (
    CASE_IDS,
    evaluate_policy_full,
    paired_bootstrap_ci,
    paired_stat_test,
    preload_base_split,
    trace_cases,
)
from src.adaptive_fallback import (
    FallbackPolicy,
    calibrate_policy_constrained,
    decode_per_box_from_cached_embedding,
    precompute_box_metrics,
)
from src.metrics_and_matching import mask_dice, mask_iou


@torch.no_grad()
def decode_split_p1(
    sam_model,
    base_split: List[Dict],
    use_soft_mask: bool = False,
    soft_mask_scale: float = 10.0,
    keep_box_probs: bool = True,
    desc: str = "Decoding",
) -> List[Dict]:
    sam_model.eval()
    samples = []
    for b in tqdm(base_split, desc=desc, leave=False):
        h, w = b["h"], b["w"]
        emb = torch.load(b["row"]["sam_emb"], map_location="cpu", weights_only=False)
        sp_in = b["sinet_prob"] if use_soft_mask else None
        box_masks, box_probs, box_pred_ious = decode_per_box_from_cached_embedding(
            sam_model,
            emb,
            (h, w),
            b["boxes"],
            multimask_output=True,
            sinet_prob=sp_in,
            soft_mask_scale=soft_mask_scale,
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


def load_model_weights(
    sam_model,
    frozen_dec_sd: Dict,
    frozen_md_sd: Dict,
    run_dir: Optional[Path],
    device: str,
) -> None:
    sam_model.mask_decoder.load_state_dict(frozen_dec_sd)
    sam_model.prompt_encoder.mask_downscaling.load_state_dict(frozen_md_sd)
    if run_dir is not None:
        dec_p = run_dir / "best_decoder.pth"
        sam_model.mask_decoder.load_state_dict(torch.load(dec_p, map_location=device, weights_only=True))
        md_p = run_dir / "best_mask_downscaling.pth"
        if md_p.exists():
            sam_model.prompt_encoder.mask_downscaling.load_state_dict(
                torch.load(md_p, map_location=device, weights_only=True)
            )
    sam_model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--runs_base_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--runs_p1_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs_p1"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "sam_m3_p1_eval_dev"))
    parser.add_argument("--soft_mask_scale", type=float, default=10.0)
    args = parser.parse_args()

    t0 = time.time()
    cache_root = Path(args.cache_root)
    runs_base = Path(args.runs_base_dir)
    runs_p1 = Path(args.runs_p1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = json.loads((cache_root / "prompts_meta_train.json").read_text(encoding="utf-8"))
    cal_rows = [r for r in train_manifest if r["subsplit"] == "train_cal"]
    dev_rows = json.loads((cache_root / "prompts_meta_dev.json").read_text(encoding="utf-8"))

    base_cal = preload_base_split(cal_rows, load_instances=False)
    base_dev = preload_base_split(dev_rows, load_instances=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    frozen_dec_sd = {k: v.clone().cpu() for k, v in sam.mask_decoder.state_dict().items()}
    frozen_md_sd = {k: v.clone().cpu() for k, v in sam.prompt_encoder.mask_downscaling.state_dict().items()}

    pol_nofb = FallbackPolicy("nofb")
    pol_img070 = FallbackPolicy("img_fixed", tau_fixed=0.70)
    pol_p0_box = FallbackPolicy("box_area_bin", tau_s=0.30, tau_m=0.70, tau_l=0.70, q_empty=0.15)
    pol_p0_img = FallbackPolicy("img_area_bin", tau_s=0.35, tau_m=0.70, tau_l=0.70)

    # Candidate anchored grid for SoftMask model-specific train_cal calibration (strictly cap <= 1/400 = 0.25%)
    soft_cal_cands = [
        FallbackPolicy("box_area_bin", tau_s=ts, tau_m=tm, tau_l=tl, q_empty=qe)
        for ts in [0.0, 0.30, 0.40, 0.50]
        for tm in [0.40, 0.50, 0.60, 0.70]
        if tm >= ts
        for tl in [0.50, 0.60, 0.70]
        if tl >= tm
        for qe in [0.15, 0.25]
    ]

    model_specs = [
        ("Frozen_BoxOnly", None, False),
        ("Frozen_SoftMask", None, True),
        ("jitter_gt_matched", runs_base / "jitter_gt_matched", False),
        ("real_pred", runs_base / "real_pred", False),
        ("mixed_pred_jitter_s42", runs_p1 / "mixed_pred_jitter_s42", False),
        ("real_pred_softmask_s42", runs_p1 / "real_pred_softmask_s42", True),
        ("mixed_pred_jitter_softmask_s42", runs_p1 / "mixed_pred_jitter_softmask_s42", True),
    ]

    sinet_c = {}
    all_res: Dict[str, Dict] = {}
    per_img: Dict[str, np.ndarray] = {
        "ids": np.array([b["id"] for b in base_dev]),
        "sinet_dice": np.array([b["sinet_dice"] for b in base_dev], dtype=np.float64),
    }
    cal_own_meta = {}
    case_traces = {}

    for mname, rdir, use_sm in model_specs:
        if rdir is not None and not (rdir / "best_decoder.pth").exists():
            print(f"[SKIP] Missing checkpoint for {mname}: {rdir}")
            continue
        print(f"\n[P1 EVAL] Model='{mname}' | soft_mask={use_sm}", flush=True)
        load_model_weights(sam, frozen_dec_sd, frozen_md_sd, rdir, device)

        own_soft_pol = None
        if use_sm and rdir is not None:
            cal_m = decode_split_p1(sam, base_cal, use_soft_mask=True, soft_mask_scale=args.soft_mask_scale, keep_box_probs=False, desc=f"cal {mname}")
            own_soft_pol, own_info = calibrate_policy_constrained(cal_m, soft_cal_cands, max_sev_rate=0.0025)
            cal_own_meta[mname] = {"policy": own_soft_pol.short_name(), "info": own_info}
            print(f"  [train_cal strict cap=0.25%] {mname} -> {own_soft_pol.short_name()} ({own_info})", flush=True)
            del cal_m

        ev = decode_split_p1(sam, base_dev, use_soft_mask=use_sm, soft_mask_scale=args.soft_mask_scale, keep_box_probs=True, desc=f"dev {mname}")
        nf_c, pt_c = {}, {}

        if "1_SINet_V2" not in all_res:
            all_res["1_SINet_V2"] = evaluate_policy_full(ev, pol_nofb, sinet_c, nf_c, pt_c, sinet_only=True)

        all_res[f"{mname}__NoFB"] = evaluate_policy_full(ev, pol_nofb, sinet_c, nf_c, pt_c)
        all_res[f"{mname}__ImgFixed(0.70)"] = evaluate_policy_full(ev, pol_img070, sinet_c, nf_c, pt_c)
        all_res[f"{mname}__P0_AncBoxArea_QE"] = evaluate_policy_full(ev, pol_p0_box, sinet_c, nf_c, pt_c)
        if mname in ("real_pred", "real_pred_softmask_s42", "mixed_pred_jitter_softmask_s42"):
            all_res[f"{mname}__P0_AncImgArea"] = evaluate_policy_full(ev, pol_p0_img, sinet_c, nf_c, pt_c)
        if own_soft_pol is not None:
            all_res[f"{mname}__OwnCalSoftFB"] = evaluate_policy_full(ev, own_soft_pol, sinet_c, nf_c, pt_c)

        if mname in ("Frozen_SoftMask", "real_pred", "real_pred_softmask_s42", "mixed_pred_jitter_softmask_s42"):
            t_pols = {"NoFB": pol_nofb, "ImgFixed(0.70)": pol_img070, "P0_AncBoxArea_QE": pol_p0_box}
            if own_soft_pol is not None:
                t_pols["OwnCalSoftFB"] = own_soft_pol
            case_traces[mname] = trace_cases(ev, t_pols)

        del ev, nf_c, pt_c

    ref_row4_dice = all_res["Frozen_BoxOnly__ImgFixed(0.70)"]["per_img_dice"]
    serializable = {}
    for k, res in all_res.items():
        safe_k = k.replace("(", "_").replace(")", "").replace(".", "p")
        per_img[f"dice__{safe_k}"] = res["per_img_dice"]
        per_img[f"biou__{safe_k}"] = res["per_img_biou"]
        per_img[f"bf1__{safe_k}"] = res["per_img_bf1"]

        d_row4 = float((res["per_img_dice"] - ref_row4_dice).mean())
        ci4_lo, ci4_hi = paired_bootstrap_ci(res["per_img_dice"] - ref_row4_dice)
        sc = {kk: vv for kk, vv in res.items() if not kk.startswith("per_img_")}
        sc["delta_dice_vs_row4"] = round(d_row4, 5)
        sc["ci95_vs_row4"] = [round(ci4_lo, 5), round(ci4_hi, 5)]
        serializable[k] = sc

    np.savez_compressed(out_dir / "per_image_metrics_p1_meta_dev.npz", **per_img)

    pair_specs = [
        ("Frozen_SoftMask__NoFB vs Frozen_BoxOnly__NoFB", "Frozen_SoftMask__NoFB", "Frozen_BoxOnly__NoFB"),
        ("real_pred_softmask_s42__NoFB vs Frozen_SoftMask__NoFB", "real_pred_softmask_s42__NoFB", "Frozen_SoftMask__NoFB"),
        ("real_pred_softmask_s42__NoFB vs real_pred__NoFB", "real_pred_softmask_s42__NoFB", "real_pred__NoFB"),
        ("real_pred_softmask_s42__ImgFixed(0.70) vs real_pred__ImgFixed(0.70)", "real_pred_softmask_s42__ImgFixed(0.70)", "real_pred__ImgFixed(0.70)"),
        ("real_pred_softmask_s42__P0_AncBoxArea_QE vs real_pred__P0_AncBoxArea_QE", "real_pred_softmask_s42__P0_AncBoxArea_QE", "real_pred__P0_AncBoxArea_QE"),
        ("real_pred_softmask_s42__P0_AncBoxArea_QE vs Frozen_SoftMask__P0_AncBoxArea_QE", "real_pred_softmask_s42__P0_AncBoxArea_QE", "Frozen_SoftMask__P0_AncBoxArea_QE"),
        ("real_pred_softmask_s42__P0_AncBoxArea_QE vs Frozen_BoxOnly__ImgFixed(0.70)", "real_pred_softmask_s42__P0_AncBoxArea_QE", "Frozen_BoxOnly__ImgFixed(0.70)"),
        ("mixed_pred_jitter_s42__NoFB vs real_pred__NoFB", "mixed_pred_jitter_s42__NoFB", "real_pred__NoFB"),
        ("mixed_pred_jitter_s42__NoFB vs jitter_gt_matched__NoFB", "mixed_pred_jitter_s42__NoFB", "jitter_gt_matched__NoFB"),
        ("mixed_pred_jitter_s42__P0_AncBoxArea_QE vs real_pred__P0_AncBoxArea_QE", "mixed_pred_jitter_s42__P0_AncBoxArea_QE", "real_pred__P0_AncBoxArea_QE"),
        ("mixed_pred_jitter_softmask_s42__NoFB vs real_pred_softmask_s42__NoFB", "mixed_pred_jitter_softmask_s42__NoFB", "real_pred_softmask_s42__NoFB"),
        ("mixed_pred_jitter_softmask_s42__P0_AncBoxArea_QE vs real_pred_softmask_s42__P0_AncBoxArea_QE", "mixed_pred_jitter_softmask_s42__P0_AncBoxArea_QE", "real_pred_softmask_s42__P0_AncBoxArea_QE"),
    ]
    pairwise = {}
    for lbl, ka, kb in pair_specs:
        if ka in all_res and kb in all_res:
            pairwise[lbl] = {
                "dice": paired_stat_test(all_res[ka]["per_img_dice"], all_res[kb]["per_img_dice"]),
                "biou": paired_stat_test(all_res[ka]["per_img_biou"], all_res[kb]["per_img_biou"]),
            }

    lines = []
    lines.append("=" * 165)
    lines.append(f"P1 SOFT-MASK & MIXED-PROMPT EVALUATION ON NC4K-meta-dev (N={len(base_dev)}) | soft_mask_scale={args.soft_mask_scale}")
    lines.append("=" * 165)
    hdr = (
        f"{'Method':46s} | {'Policy':32s} | {'Dice':>6s} {'(dSINet)':>8s} | {'BIoU':>6s} {'BF1':>6s} | "
        f"{'Sa':>6s} {'mE':>6s} {'wF':>6s} {'MAE':>6s} | {'Sev':>3s} | {'SmD':>6s} {'MoD':>6s} | {'netTP':>5s} {'dFP':>5s}"
    )
    lines.append(hdr)
    lines.append("-" * 165)
    for k, r in serializable.items():
        sm_d = r["by_gt_size"]["Small(<2%)"]["dice"]
        mo_d = r["multi_obj"]["dice"]
        lines.append(
            f"{k:46s} | {r['policy']:32s} | {r['dice']:6.4f} {r['delta_dice_vs_sinet']:+8.4f} | {r['biou']:6.4f} {r['bf1']:6.4f} | "
            f"{r['S_alpha']:6.4f} {r['mean_E_phi']:6.4f} {r['wF_beta']:6.4f} {r['MAE']:6.4f} | {r['n_severe_deg']:3d} | "
            f"{sm_d:6.4f} {mo_d:6.4f} | {r['net_tp']:+5d} {r['final_fp_delta']:+5d}"
        )

    lines.append("\n[PAIRWISE PAIRED SIGNIFICANCE TESTS ON NC4K-meta-dev (N=600)]")
    for lbl, st in pairwise.items():
        ds, bs = st["dice"], st["biou"]
        lines.append(
            f"  {lbl}\n"
            f"    Dice={ds['mean_diff']:+.5f} CI95={ds['ci95']} Wilcoxon p={ds['wilcoxon_p']:.3e} (+{ds['n_pos']}/-{ds['n_neg']})\n"
            f"    BIoU={bs['mean_diff']:+.5f} CI95={bs['ci95']} Wilcoxon p={bs['wilcoxon_p']:.3e}"
        )

    lines.append("\n[CASE 1-5 TRACES ACROSS BOX-ONLY vs SOFT-MASK MODELS]")
    for cid in CASE_IDS:
        lines.append(f"  === Case ID={cid} ===")
        for mname, tr_map in case_traces.items():
            if cid not in tr_map:
                continue
            tr = tr_map[cid]
            lines.append(f"    [{mname}] sinet_dice={tr['sinet_dice']:.4f} | raw_iou_img={tr['iou_img_raw']:.4f}")
            for pname, pr in tr["policies"].items():
                lines.append(f"      -> {pname:18s}: Dice={pr['dice']:.4f} BIoU={pr['biou']:.4f} empty_fp_px={pr['empty_fp_px']:4d}")

    rep = "\n".join(lines)
    print("\n" + rep)
    (out_dir / "p1_eval_meta_dev_report.txt").write_text(rep + "\n", encoding="utf-8")
    (out_dir / "p1_eval_meta_dev_summary.json").write_text(
        json.dumps(
            {
                "cal_own_meta": cal_own_meta,
                "results": serializable,
                "pairwise": pairwise,
                "case_traces": case_traces,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] P1 meta_dev report & JSON -> {out_dir} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()

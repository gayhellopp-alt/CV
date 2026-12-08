"""Step 4: Calibration on train_cal (400 imgs) + full controlled evaluation on meta_dev (600 imgs)
(or meta_test ONLY when explicitly invoked after locking all choices!).

Evaluates Rows 1-8 cleanly:
  - Row 1: SINet-V2 standalone
  - Row 2: GT Instance Boxes -> Frozen SAM (m=3) [ideal localization reference]
  - Row 3: Real Pred Boxes -> Frozen SAM (m=3), no fallback
  - Row 4: Real Pred Boxes -> Frozen SAM (m=3) + Shared Fallback (tau_fixed calibrated on train_cal)
  - Row 5/6/7: Each trained m=3 decoder (no fallback + SHARED tau_fixed + INDEPENDENT recalibrated tau)
  - Row 8: Quality-score + IoU joint fallback calibrated on train_cal

Reports: Dice, IoU, BIoU(2%), BF1(1%), pysodmetrics (S_alpha, mean E_phi, wF_beta, MAE),
severe degradation counts (dDice <= -0.10), improved/degraded counts & magnitudes,
fallback blocked-deg vs blocked-imp counts, unified final-mask lexicographic instance accounting
(gained_missed0 / gained_missed01 / gained_other / lost_orig / net_tp / final_fp_delta),
paired bootstrap 95% CIs, and optional batch=1 warmed latency!
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
from PIL import Image
from py_sod_metrics import Emeasure, MAE, Smeasure, WeightedFmeasure
from segment_anything import sam_model_registry
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map
from src.metrics_and_matching import evaluate_final_mask_delivery, extract_gt_instances, mask_dice, mask_iou
from src.sam_utils import boundary_f1, boundary_iou, decode_boxes_from_cached_embedding


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


@torch.no_grad()
def predict_dataset_for_decoder(
    sam_model,
    rows: List[Dict],
    use_gt_boxes: bool = False,
    min_pred_iou: float = -1.0,
) -> List[Dict]:
    """Run m=3 decoder from cached SAM embeddings and return per-image masks & metadata."""
    sam_model.eval()
    outputs = []
    for row in rows:
        h, w = row["h"], row["w"]
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = row["gt_boxes"] if use_gt_boxes else [b["box"] for b in row["real_pred_boxes"]]
        sam_bin, sam_prob, box_ious = decode_boxes_from_cached_embedding(
            sam_model, emb, (h, w), boxes, multimask_output=True, min_pred_iou=min_pred_iou
        )
        sinet_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        sinet_prob = np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
        iou_vs_sinet = mask_iou(sam_bin, sinet_bin)
        outputs.append({
            "id": row["id"],
            "sam_bin": sam_bin,
            "sam_prob": sam_prob,
            "sinet_bin": sinet_bin,
            "sinet_prob": sinet_prob,
            "iou_vs_sinet": iou_vs_sinet,
            "mean_box_pred_iou": float(np.mean(box_ious)) if box_ious else 0.0,
            "max_box_pred_iou": float(np.max(box_ious)) if box_ious else 0.0,
            "gt_path": row["gt"],
            "inst_path": row["inst"],
            "h": h,
            "w": w,
            "n_gt": row["n_gt"],
        })
    return outputs


def calibrate_tau_on_cal(
    preds_cal: List[Dict],
    taus: List[float],
    gt_cache: Dict[str, np.ndarray] | None = None,
) -> Tuple[float, Dict[float, float]]:
    """Select IoU fallback threshold maximizing mean Dice strictly on train_cal."""
    gts = [gt_cache[p["id"]] if (gt_cache and p["id"] in gt_cache) else load_binary_gt(p["gt_path"]) for p in preds_cal]
    sinet_dices = [mask_dice(p["sinet_bin"], gt) for p, gt in zip(preds_cal, gts)]
    sam_dices = [mask_dice(p["sam_bin"], gt) for p, gt in zip(preds_cal, gts)]
    scores = {}
    for tau in taus:
        ds = [sd if p["iou_vs_sinet"] < tau else md for p, sd, md in zip(preds_cal, sinet_dices, sam_dices)]
        scores[tau] = float(np.mean(ds))
    best_tau = max(taus, key=lambda t: scores[t])
    return best_tau, scores


def evaluate_predictions(
    preds: List[Dict],
    tau_fallback: float = -1.0,
    sinet_only: bool = False,
    severe_thresh: float = -0.10,
) -> Dict:
    """Compute complete COD + Boundary + Fallback Audit + Final-Mask Lexicographic Instance metrics."""
    sm = Smeasure()
    em = Emeasure()
    wfm = WeightedFmeasure()
    mae_m = MAE()

    dices, ious, bious, bf1s = [], [], [], []
    sinet_dices = []
    reverted_cnt = 0
    deg_blocked = imp_blocked = tie_reverted = 0
    gained_m0 = gained_m01 = gained_other = lost_orig = final_fp_delta = 0
    per_img_dice = []
    per_img_sinet_dice = []

    # Multi-object subgroup (n_gt >= 2) accumulators (zero extra pass!)
    mo_dices, mo_sinet_dices, mo_bious, mo_bf1s = [], [], [], []
    mo_g0 = mo_g01 = mo_goth = mo_lost = mo_fp = 0

    for p in preds:
        gt = load_binary_gt(p["gt_path"])
        h, w = p["h"], p["w"]
        inst_map = load_instance_map(p["inst_path"])
        if inst_map.shape[:2] != (h, w):
            inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
        gt_instances = extract_gt_instances(inst_map, min_pixels=16)
        is_multi = len(gt_instances) >= 2

        s_bin = p["sinet_bin"]
        s_prob = p["sinet_prob"]
        d_sinet = mask_dice(s_bin, gt)
        sinet_dices.append(d_sinet)

        if sinet_only:
            fin_bin = s_bin
            fin_prob = s_prob
        else:
            d_raw_sam = mask_dice(p["sam_bin"], gt)
            if tau_fallback > 0.0 and p["iou_vs_sinet"] < tau_fallback:
                reverted_cnt += 1
                if d_raw_sam < d_sinet - 1e-4:
                    deg_blocked += 1
                elif d_raw_sam > d_sinet + 1e-4:
                    imp_blocked += 1
                else:
                    tie_reverted += 1
                fin_bin = s_bin
                fin_prob = s_prob
            else:
                fin_bin = p["sam_bin"]
                fin_prob = p["sam_prob"]

        d_fin = mask_dice(fin_bin, gt)
        biou_val = boundary_iou(fin_bin, gt, 0.02)
        bf1_val = boundary_f1(fin_bin, gt, 0.01)
        dices.append(d_fin)
        ious.append(mask_iou(fin_bin, gt))
        bious.append(biou_val)
        bf1s.append(bf1_val)
        per_img_dice.append(d_fin)
        per_img_sinet_dice.append(d_sinet)

        if is_multi:
            mo_dices.append(d_fin)
            mo_sinet_dices.append(d_sinet)
            mo_bious.append(biou_val)
            mo_bf1s.append(bf1_val)

        # Standard COD metrics (uint8 [0, 255])
        gt_u8 = (gt.astype(np.uint8) * 255)
        pred_u8 = np.clip(np.round(fin_prob * 255.0), 0, 255).astype(np.uint8)
        sm.step(pred=pred_u8, gt=gt_u8)
        em.step(pred=pred_u8, gt=gt_u8)
        wfm.step(pred=pred_u8, gt=gt_u8)
        mae_m.step(pred=pred_u8, gt=gt_u8)

        # Unified final-mask lexicographic instance evaluation
        if not sinet_only:
            inst_ev = evaluate_final_mask_delivery(s_bin, fin_bin, gt_instances, gt, iou_thresh=0.5)
            g0 = len(inst_ev["gained_missed0_ids"])
            g01 = len(inst_ev["gained_missed01_ids"])
            goth = len(inst_ev["gained_other_ids"])
            lo = len(inst_ev["lost_ids"])
            fpd = int(inst_ev["final_fp_delta"])
            gained_m0 += g0
            gained_m01 += g01
            gained_other += goth
            lost_orig += lo
            final_fp_delta += fpd
            if is_multi:
                mo_g0 += g0
                mo_g01 += g01
                mo_goth += goth
                mo_lost += lo
                mo_fp += fpd

    arr_d = np.array(per_img_dice, dtype=np.float64)
    arr_s = np.array(per_img_sinet_dice, dtype=np.float64)
    diff_s = arr_d - arr_s
    ci_lo, ci_hi = paired_bootstrap_ci(diff_s)

    imp_mask = diff_s > 1e-4
    deg_mask = diff_s < -1e-4
    severe_cnt = int((diff_s <= severe_thresh).sum())

    mo_arr_d = np.array(mo_dices, dtype=np.float64)
    mo_arr_s = np.array(mo_sinet_dices, dtype=np.float64)
    mo_diff = mo_arr_d - mo_arr_s if len(mo_arr_d) else np.zeros(0, dtype=np.float64)
    multi_obj_summary = {
        "n_imgs": int(len(mo_arr_d)),
        "dice": float(mo_arr_d.mean()) if len(mo_arr_d) else 0.0,
        "delta_dice_vs_sinet": float(mo_diff.mean()) if len(mo_diff) else 0.0,
        "biou": float(np.mean(mo_bious)) if mo_bious else 0.0,
        "bf1": float(np.mean(mo_bf1s)) if mo_bf1s else 0.0,
        "n_severe_deg": int((mo_diff <= severe_thresh).sum()) if len(mo_diff) else 0,
        "gained_missed0": mo_g0,
        "gained_missed01": mo_g01,
        "gained_other": mo_goth,
        "lost_orig": mo_lost,
        "net_tp": (mo_g01 + mo_goth) - mo_lost,
        "final_fp_delta": mo_fp,
    }

    em_res = em.get_results()["em"]
    return {
        "n_imgs": len(preds),
        "dice": float(arr_d.mean()),
        "delta_dice_vs_sinet": float(diff_s.mean()),
        "ci95_vs_sinet": [round(ci_lo, 5), round(ci_hi, 5)],
        "iou": float(np.mean(ious)),
        "biou": float(np.mean(bious)),
        "bf1": float(np.mean(bf1s)),
        "S_alpha": float(sm.get_results()["sm"]),
        "mean_E_phi": float(em_res["curve"].mean()),
        "wF_beta": float(wfm.get_results()["wfm"]),
        "MAE": float(mae_m.get_results()["mae"]),
        "n_improved": int(imp_mask.sum()),
        "mean_imp_mag": float(diff_s[imp_mask].mean()) if imp_mask.any() else 0.0,
        "n_degraded": int(deg_mask.sum()),
        "mean_deg_mag": float(diff_s[deg_mask].mean()) if deg_mask.any() else 0.0,
        "n_severe_deg": severe_cnt,
        "reverted": reverted_cnt,
        "deg_blocked": deg_blocked,
        "imp_blocked": imp_blocked,
        "tie_reverted": tie_reverted,
        "gained_missed0": gained_m0,
        "gained_missed01": gained_m01,
        "gained_other": gained_other,
        "lost_orig": lost_orig,
        "net_tp": (gained_m01 + gained_other) - lost_orig,
        "final_fp_delta": final_fp_delta,
        "multi_obj": multi_obj_summary,
        "per_img_dice": arr_d,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--eval_split", type=str, default="meta_dev", choices=["meta_dev", "meta_test"])
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "sam_m3_eval_dev"))
    parser.add_argument("--modes", type=str, default="jitter_gt_no_empty,jitter_gt_matched,jitter_gt_paired,real_pred,real_pred_boundary")
    parser.add_argument("--append_existing", action="store_true", help="Merge newly evaluated modes into existing metrics JSON & report")
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = json.loads((cache_root / "prompts_meta_train.json").read_text(encoding="utf-8"))
    cal_rows = [r for r in train_manifest if r["subsplit"] == "train_cal"]
    eval_rows = json.loads((cache_root / f"prompts_{args.eval_split}.json").read_text(encoding="utf-8"))
    print(f"[EVAL] Calibrating thresholds strictly on train_cal (N={len(cal_rows)}) | Evaluating on {args.eval_split} (N={len(eval_rows)})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    frozen_decoder_state = {k: v.clone().cpu() for k, v in sam.mask_decoder.state_dict().items()}

    taus = [0.0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    all_results = {}
    metrics_json_path = out_dir / f"eval_{args.eval_split}_metrics.json"
    existing_serializable = {}
    if args.append_existing and metrics_json_path.exists():
        existing_data = json.loads(metrics_json_path.read_text(encoding="utf-8"))
        existing_serializable = dict(existing_data.get("results", {}))
        print(f"[APPEND] Loaded {len(existing_serializable)} existing rows from {metrics_json_path}")

    # 1) Frozen SAM predictions on cal & eval (preload train_cal GTs once for fast exact calibration)
    cal_gt_cache = {r["id"]: load_binary_gt(r["gt"]) for r in cal_rows}
    preds_cal_frozen = predict_dataset_for_decoder(sam, cal_rows, use_gt_boxes=False)
    tau_fixed, cal_curve_frozen = calibrate_tau_on_cal(preds_cal_frozen, taus, gt_cache=cal_gt_cache)
    print(f"[CAL] Shared tau_fixed calibrated on Frozen m=3 (train_cal): tau_fixed = {tau_fixed:.2f} (cal_dice={cal_curve_frozen[tau_fixed]:.4f})", flush=True)

    preds_eval_frozen = predict_dataset_for_decoder(sam, eval_rows, use_gt_boxes=False)
    ref_row4_key = f"4_PredBox_Frozen_m3_FB({tau_fixed:.2f})"
    row4_eval = evaluate_predictions(preds_eval_frozen, tau_fallback=tau_fixed)
    ref_row4_dice = row4_eval["per_img_dice"]

    if not (args.append_existing and ref_row4_key in existing_serializable):
        preds_eval_gt = predict_dataset_for_decoder(sam, eval_rows, use_gt_boxes=True)
        all_results["1_SINet_V2"] = evaluate_predictions(preds_eval_frozen, sinet_only=True)
        all_results["2_GT_Box_Frozen_m3"] = evaluate_predictions(preds_eval_gt, tau_fallback=-1.0)
        all_results["3_PredBox_Frozen_m3_NoFB"] = evaluate_predictions(preds_eval_frozen, tau_fallback=-1.0)
        all_results[ref_row4_key] = row4_eval
        print(f"[DONE] Frozen baselines evaluated on {args.eval_split} (Row4 Dice={row4_eval['dice']:.4f})", flush=True)

    # 2) Evaluate each fine-tuned decoder mode
    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in mode_list:
        ckpt_path = runs_dir / mode / "best_decoder.pth"
        if not ckpt_path.exists():
            print(f"[SKIP] Checkpoint not found for mode '{mode}': {ckpt_path}")
            continue
        t_m = time.time()
        sam.mask_decoder.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        sam.eval()

        # Calibrate independent tau_recal and box-quality filter strictly on train_cal
        preds_cal_ft = predict_dataset_for_decoder(sam, cal_rows, use_gt_boxes=False)
        tau_recal, cal_curve_ft = calibrate_tau_on_cal(preds_cal_ft, taus, gt_cache=cal_gt_cache)
        print(f"[CAL] Mode '{mode}' independent tau_recal = {tau_recal:.2f} (cal_dice={cal_curve_ft[tau_recal]:.4f})", flush=True)

        preds_eval_ft = predict_dataset_for_decoder(sam, eval_rows, use_gt_boxes=False)
        all_results[f"{mode}__NoFB"] = evaluate_predictions(preds_eval_ft, tau_fallback=-1.0)
        all_results[f"{mode}__SharedFB({tau_fixed:.2f})"] = evaluate_predictions(preds_eval_ft, tau_fallback=tau_fixed)
        if tau_recal > 1e-6 and abs(tau_recal - tau_fixed) > 1e-6:
            all_results[f"{mode}__RecalFB({tau_recal:.2f})"] = evaluate_predictions(preds_eval_ft, tau_fallback=tau_recal)

        # Also check box-level quality gate (min_pred_iou calibrated on train_cal from {0.2, 0.3, 0.4, 0.5})
        best_q, best_q_tau, best_q_dice = -1.0, tau_recal, cal_curve_ft[tau_recal]
        for q_min in [0.20, 0.30, 0.40, 0.50]:
            pc_q = predict_dataset_for_decoder(sam, cal_rows, use_gt_boxes=False, min_pred_iou=q_min)
            tq, sc_q = calibrate_tau_on_cal(pc_q, taus, gt_cache=cal_gt_cache)
            if sc_q[tq] > best_q_dice + 1e-5:
                best_q, best_q_tau, best_q_dice = q_min, tq, sc_q[tq]
        if best_q > 0.0:
            preds_eval_q = predict_dataset_for_decoder(sam, eval_rows, use_gt_boxes=False, min_pred_iou=best_q)
            all_results[f"{mode}__Qual({best_q:.2f})+FB({best_q_tau:.2f})"] = evaluate_predictions(preds_eval_q, tau_fallback=best_q_tau)
        print(
            f"[DONE] Mode '{mode}' evaluated in {(time.time() - t_m)/60:.1f} min | "
            f"NoFB Dice={all_results[f'{mode}__NoFB']['dice']:.4f} | "
            f"SharedFB Dice={all_results[f'{mode}__SharedFB({tau_fixed:.2f})']['dice']:.4f}",
            flush=True,
        )

    # Restore frozen weights cleanly
    sam.mask_decoder.load_state_dict(frozen_decoder_state)

    # Build serializable rows for newly evaluated methods and merge if --append_existing
    new_serializable = {}
    for name, res in all_results.items():
        d_row4 = float((res["per_img_dice"] - ref_row4_dice).mean())
        ci4_lo, ci4_hi = paired_bootstrap_ci(res["per_img_dice"] - ref_row4_dice)
        s_copy = {k: v for k, v in res.items() if k != "per_img_dice"}
        s_copy["delta_dice_vs_row4"] = round(d_row4, 5)
        s_copy["ci95_vs_row4"] = [round(ci4_lo, 5), round(ci4_hi, 5)]
        new_serializable[name] = s_copy

    merged = dict(existing_serializable)
    merged.update(new_serializable)

    group_order = [
        "1_SINet_V2",
        "2_GT_Box",
        "3_PredBox",
        "4_PredBox",
        "jitter_gt_no_empty__",
        "jitter_gt_matched__",
        "jitter_gt_paired__",
        "real_pred__",
        "real_pred_boundary__",
    ]
    sub_order = ["__NoFB", "__SharedFB", "__RecalFB", "__Qual"]

    def sort_key(k: str) -> Tuple[int, int, str]:
        g_idx = len(group_order)
        for i, pref in enumerate(group_order):
            if k.startswith(pref):
                g_idx = i
                break
        s_idx = len(sub_order)
        for j, suf in enumerate(sub_order):
            if suf in k:
                s_idx = j
                break
        return (g_idx, s_idx, k)

    serializable = {k: merged[k] for k in sorted(merged.keys(), key=sort_key)}

    # Format clean publication-ready report
    lines = []
    lines.append("=" * 136)
    lines.append(f"SAM m=3 CONTROLLED EVALUATION SUMMARY | Split: {args.eval_split} (N={len(eval_rows)}) | Calibrated on train_cal (N={len(cal_rows)}, tau_fixed={tau_fixed:.2f})")
    lines.append("=" * 136)
    hdr = (
        f"{'Method':38s} | {'Dice':>6s} {'(dSINet)':>8s} {'(dRow4)':>8s} | {'BIoU':>6s} {'BF1':>6s} | "
        f"{'Sa':>6s} {'mE':>6s} {'wF':>6s} {'MAE':>6s} | {'Sev':>3s} {'Imp/Deg':>8s} | {'Rev(D/I)':>9s} | {'Inst(+m0/+m01/+oth/-L/FP)':>24s}"
    )
    lines.append(hdr)
    lines.append("-" * 136)

    for name, s_copy in serializable.items():
        d_row4 = float(s_copy["delta_dice_vs_row4"])
        inst_str = f"+{s_copy['gained_missed0']}/+{s_copy['gained_missed01']}/+{s_copy['gained_other']}/-{s_copy['lost_orig']}/{s_copy['final_fp_delta']:+d}"
        rev_str = f"{s_copy['reverted']:3d}({s_copy['deg_blocked']:2d}/{s_copy['imp_blocked']:2d})"
        lines.append(
            f"{name:38s} | {s_copy['dice']:6.4f} {s_copy['delta_dice_vs_sinet']:+8.4f} {d_row4:+8.4f} | "
            f"{s_copy['biou']:6.4f} {s_copy['bf1']:6.4f} | {s_copy['S_alpha']:6.4f} {s_copy['mean_E_phi']:6.4f} {s_copy['wF_beta']:6.4f} {s_copy['MAE']:6.4f} | "
            f"{s_copy['n_severe_deg']:3d} {s_copy['n_improved']:3d}/{s_copy['n_degraded']:<4d} | {rev_str:>9s} | {inst_str:>24s}"
        )

    lines.append("")
    lines.append("[PAIRED BOOTSTRAP 95% CIs vs Row 4 (Frozen m=3 + Shared Fallback)]")
    for name, s_copy in serializable.items():
        if name.startswith("1_") or name.startswith("2_") or name == ref_row4_key:
            continue
        lines.append(
            f"  {name:38s} | dDice vs SINet: {s_copy['delta_dice_vs_sinet']:+.4f} {s_copy['ci95_vs_sinet']} | "
            f"dDice vs Row4: {s_copy['delta_dice_vs_row4']:+.4f} {s_copy['ci95_vs_row4']}"
        )

    # Multi-object subgroup table (if present)
    mo_rows = [(n, sc["multi_obj"]) for n, sc in serializable.items() if "multi_obj" in sc and sc["multi_obj"]["n_imgs"] > 0]
    if mo_rows:
        n_mo = mo_rows[0][1]["n_imgs"]
        lines.append("")
        lines.append(f"[MULTI-OBJECT SUBGROUP (n_gt >= 2, N={n_mo} images inside {args.eval_split})]")
        lines.append(f"{'Method':38s} | {'Dice':>6s} {'(dSINet)':>8s} | {'BIoU':>6s} {'BF1':>6s} | {'Sev':>3s} | {'Inst(+m0/+m01/+oth/-L/FP)':>24s}")
        lines.append("-" * 105)
        for name, mo in mo_rows:
            mi_str = f"+{mo['gained_missed0']}/+{mo['gained_missed01']}/+{mo['gained_other']}/-{mo['lost_orig']}/{mo['final_fp_delta']:+d}"
            lines.append(
                f"{name:38s} | {mo['dice']:6.4f} {mo['delta_dice_vs_sinet']:+8.4f} | "
                f"{mo['biou']:6.4f} {mo['bf1']:6.4f} | {mo['n_severe_deg']:3d} | {mi_str:>24s}"
            )

    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / f"eval_{args.eval_split}_report.txt").write_text(text + "\n", encoding="utf-8")
    metrics_json_path.write_text(
        json.dumps({"tau_fixed": tau_fixed, "cal_curve_frozen": cal_curve_frozen, "results": serializable}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_dir / f'eval_{args.eval_split}_report.txt'}")


if __name__ == "__main__":
    main()

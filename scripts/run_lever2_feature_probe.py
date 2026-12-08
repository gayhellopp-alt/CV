"""Lever 2 feasibility probe: 5-fold image-level CV testing multi-scale features & foreground suppression."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent


def build_feature_sets(cache: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Return dict mapping config name -> (N, 9, D) float32 array."""
    x2 = cache["x2_rfb"].float().numpy()
    x3 = cache["x3_rfb"].float().numpy()
    x4 = cache["x4_rfb"].float().numpy()
    x2s = cache["x2_rfb_sup"].float().numpy()
    x3s = cache["x3_rfb_sup"].float().numpy()
    x4s = cache["x4_rfb_sup"].float().numpy()
    st = cache["stats"].float().numpy()

    return {
        "1_Stats_Only (10d)": st,
        "2_Deep_x4 (64d)": x4,
        "3_Mid_x3 (64d)": x3,
        "4_Shallow_x2 (64d)": x2,
        "5_MultiScale_x234 (192d)": np.concatenate([x2, x3, x4], axis=-1),
        "6_MultiScale_Suppressed (192d)": np.concatenate([x2s, x3s, x4s], axis=-1),
        "7_MultiScale_Sup+Stats (202d)": np.concatenate([x2s, x3s, x4s, st], axis=-1),
        "8_All_Unmasked+Sup+Stats (394d)": np.concatenate([x2, x3, x4, x2s, x3s, x4s, st], axis=-1),
    }


def eval_scores_on_records(scores: np.ndarray, records: List[Dict], win_key: str = "win_iop_05") -> Dict[str, float]:
    """Evaluate (N, 9) window scores for forced 1-window and call-rate Pareto points."""
    n = len(records)
    tot_m0 = sum(len(r["missed0_ids"]) for r in records)
    tot_m01 = sum(len(r["missed01_ids"]) for r in records)

    # Top-1 Hit Rate among oracle-recoverable images
    oracle_pos = 0
    top1_hits = 0
    rec0_all = rec01_all = fp_all = 0
    dd_all = []
    for i, r in enumerate(records):
        ws = r[win_key]
        has_pos = any(w["rec01"] > 0 for w in ws)
        best_k = int(np.argmax(scores[i]))
        if has_pos:
            oracle_pos += 1
            if ws[best_k]["rec01"] > 0:
                top1_hits += 1
        rec0_all += ws[best_k]["rec0"]
        rec01_all += ws[best_k]["rec01"]
        fp_all += ws[best_k]["new_fp"]
        dd_all.append(ws[best_k]["delta_dice"])

    # Also compute matched-call-rate r=0.2 and r=0.3
    max_s = scores.max(axis=1)
    pareto = {}
    for target_r in [0.2, 0.3, 0.5]:
        tau = float(np.quantile(max_s, 1.0 - target_r))
        r0 = r01 = fp = calls = 0
        dd = []
        for i, r in enumerate(records):
            if max_s[i] > tau:
                calls += 1
                k = int(np.argmax(scores[i]))
                w = r[win_key][k]
                r0 += w["rec0"]
                r01 += w["rec01"]
                fp += w["new_fp"]
                dd.append(w["delta_dice"])
            else:
                dd.append(0.0)
        pareto[target_r] = {
            "call_rate": calls / n,
            "rec0": r0,
            "rec01": r01,
            "fp_per_img": fp / n,
            "delta_dice": float(np.mean(dd)),
        }

    return {
        "oracle_pos_imgs": oracle_pos,
        "top1_hit_rate": top1_hits / max(1, oracle_pos),
        "rec0": rec0_all,
        "rec0_rate": rec0_all / max(1, tot_m0),
        "rec01": rec01_all,
        "rec01_rate": rec01_all / max(1, tot_m01),
        "fp_per_img": fp_all / n,
        "delta_dice": float(np.mean(dd_all)),
        "pareto": pareto,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_dir", type=str, default=str(ROOT / "results" / "day12_dev"))
    parser.add_argument("--c_reg", type=float, default=0.1, help="Inverse L2 reg strength for LogisticRegression")
    args = parser.parse_args()

    dev_dir = Path(args.dev_dir)
    cache = torch.load(dev_dir / "dev_feature_cache.pt", map_location="cpu", weights_only=False)
    with open(dev_dir / "dev_per_image.json", "r", encoding="utf-8") as f:
        records = json.load(f)

    y_rec01 = (cache["y_rec01"].numpy() > 0).astype(np.int32)  # (N, 9) binary positive window label
    img_has_pos = (y_rec01.sum(axis=1) > 0).astype(np.int32)   # (N,) stratify by oracle-recoverable image
    n = len(records)
    print(f"[INFO] Loaded {n} images | Positive recoverable images (c<0.1): {img_has_pos.sum()} | Positive windows: {y_rec01.sum()}/{n*9}")

    if img_has_pos.sum() < 5:
        print("[ABORT] Fewer than 5 positive recoverable images in dev set — cannot run 5-fold CV.")
        return

    feat_sets = build_feature_sets(cache)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lines = []
    lines.append("=" * 98)
    lines.append(f"LEVER 2 FEASIBILITY PROBE: 5-FOLD IMAGE-LEVEL CV (N={n}, PosImgs={img_has_pos.sum()}, PosWins={y_rec01.sum()})")
    lines.append("=" * 98)

    # First show training-free heuristic reference: Masked-ResPeak-Max (stat idx 0)
    respeak_scores = cache["stats"].float().numpy()[:, :, 0]
    respeak_auc = roc_auc_score(y_rec01.ravel(), respeak_scores.ravel())
    rp_ev = eval_scores_on_records(respeak_scores, records)
    lines.append(
        f"  {'0_Heuristic_MaskedResPeakMax':32s} | WinAUC: {respeak_auc:.4f} | Top1Hit: {100*rp_ev['top1_hit_rate']:5.1f}% | "
        f"Rec01: {rp_ev['rec01']:3d} ({100*rp_ev['rec01_rate']:5.1f}%) | NewFP/img: {rp_ev['fp_per_img']:.3f} | "
        f"dDice: {rp_ev['delta_dice']:+.4f} | @r=0.2: rec01={rp_ev['pareto'][0.2]['rec01']}, FP={rp_ev['pareto'][0.2]['fp_per_img']:.3f}, dD={rp_ev['pareto'][0.2]['delta_dice']:+.4f}"
    )

    for name, X in feat_sets.items():
        oof_scores = np.zeros((n, 9), dtype=np.float32)
        for tr_idx, va_idx in skf.split(np.zeros(n), img_has_pos):
            X_tr = X[tr_idx].reshape(-1, X.shape[-1])
            y_tr = y_rec01[tr_idx].ravel()
            X_va = X[va_idx].reshape(-1, X.shape[-1])

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)

            clf = LogisticRegression(
                C=args.c_reg,
                class_weight="balanced",
                max_iter=500,
                solver="lbfgs",
            )
            clf.fit(X_tr_s, y_tr)
            probs = clf.predict_proba(X_va_s)[:, 1]
            oof_scores[va_idx] = probs.reshape(len(va_idx), 9)

        win_auc = roc_auc_score(y_rec01.ravel(), oof_scores.ravel())
        ev = eval_scores_on_records(oof_scores, records)
        p02 = ev["pareto"][0.2]
        lines.append(
            f"  {name:32s} | WinAUC: {win_auc:.4f} | Top1Hit: {100*ev['top1_hit_rate']:5.1f}% | "
            f"Rec01: {ev['rec01']:3d} ({100*ev['rec01_rate']:5.1f}%) | NewFP/img: {ev['fp_per_img']:.3f} | "
            f"dDice: {ev['delta_dice']:+.4f} | @r=0.2: rec01={p02['rec01']}, FP={p02['fp_per_img']:.3f}, dD={p02['delta_dice']:+.4f}"
        )

    # Also test within-image ranking AUC (on recoverable images only: does the feature distinguish the right window from the 8 wrong windows?)
    lines.append("")
    lines.append("[WITHIN-IMAGE WINDOW DISCRIMINATION ON RECOVERABLE IMAGES ONLY]")
    pos_img_mask = img_has_pos == 1
    rp_sub = respeak_scores[pos_img_mask]
    y_sub = y_rec01[pos_img_mask]
    within_aucs_rp = [roc_auc_score(y_sub[i], rp_sub[i]) for i in range(len(y_sub)) if 0 < y_sub[i].sum() < 9]
    lines.append(f"  0_Heuristic_MaskedResPeakMax     | Mean Within-Image AUC: {np.mean(within_aucs_rp):.4f} (n={len(within_aucs_rp)} imgs)")

    for name, X in feat_sets.items():
        oof_scores = np.zeros((n, 9), dtype=np.float32)
        for tr_idx, va_idx in skf.split(np.zeros(n), img_has_pos):
            X_tr = X[tr_idx].reshape(-1, X.shape[-1])
            y_tr = y_rec01[tr_idx].ravel()
            X_va = X[va_idx].reshape(-1, X.shape[-1])
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)
            clf = LogisticRegression(C=args.c_reg, class_weight="balanced", max_iter=500)
            clf.fit(X_tr_s, y_tr)
            oof_scores[va_idx] = clf.predict_proba(X_va_s)[:, 1].reshape(len(va_idx), 9)
        sub_s = oof_scores[pos_img_mask]
        within_aucs = [roc_auc_score(y_sub[i], sub_s[i]) for i in range(len(y_sub)) if 0 < y_sub[i].sum() < 9]
        lines.append(f"  {name:32s} | Mean Within-Image AUC: {np.mean(within_aucs):.4f}")

    text = "\n".join(lines)
    print(text)
    out_path = dev_dir / "lever2_feature_probe_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[SAVED] Lever 2 report -> {out_path}")


if __name__ == "__main__":
    main()

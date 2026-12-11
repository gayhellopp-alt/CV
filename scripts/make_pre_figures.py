"""Generate publication & presentation-ready (300 DPI) figures for SINet-V2 -> SAM (P0+P1+P2):
  1. fig1_case_progression_6col.png     : Visual Case 3 (Chameleon+Branch), Case 1, Case 2, Case 5 (6-col comparison)
  2. fig2a_pareto_dice_4bench.png       : Dice vs Severe Degradation Rate (%) Pareto frontier across 4 COD benchmarks
  3. fig2b_pareto_biou_4bench.png       : BIoU vs Severe Degradation Rate (%) Pareto frontier across 4 COD benchmarks
  4. fig3_cross_benchmark_bars.png      : 4-Benchmark grouped Dice & BIoU bars with 3-seed std error bars & delta annotations
  5. fig4_cod10k_size_and_ablation.png  : COD10K-Clean object-size breakdown + NC4K-test 5-group controlled ablation ladder
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.adaptive_fallback import (
    FallbackPolicy,
    apply_policy_to_sample,
    decode_per_box_from_cached_embedding,
    extract_sinet_top_components,
    precompute_box_metrics,
)
from src.datasets import load_binary_gt, load_rgb_image
from src.metrics_and_matching import mask_dice, mask_iou
from src.sam_utils import boundary_iou

OUT_DIR = ROOT / "results" / "pre_figures"
BLIND_DIR = ROOT / "results" / "sam_m3_p2_blind_all"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_blind_suites() -> Dict[str, Dict]:
    mapping = [
        ("NC4K-test (N=1,021)", "nc4k_test", "nc4k_test"),
        ("COD10K-Clean (N=2,024)", "cod10k", "cod10k_clean"),
        ("CAMO (N=250)", "camo", "camo"),
        ("CHAMELEON (N=76)", "chameleon", "chameleon"),
    ]
    suites = {}
    for title, fname, skey in mapping:
        p = BLIND_DIR / f"{fname}_summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing blind summary: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        suites[title] = data["suites"][skey]
    return suites


def plot_pareto(suites: Dict[str, Dict], metric: str, ylabel: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=300)
    axes = axes.ravel()

    trajectories = [
        ("Frozen_BoxOnly", "Frozen BoxOnly", "#7f8c8d", "s", ["NoFB", "ImgFixed(0.70)", "P0_AncBoxArea_QE"]),
        ("Frozen_SoftMask", "Frozen SoftMask (Zero-Shot)", "#2980b9", "^", ["NoFB", "P0_AncBoxArea_QE"]),
        ("real_pred", "BoxOnly FT (real_pred)", "#e67e22", "o", ["NoFB", "ImgFixed(0.70)", "P0_AncBoxArea_QE"]),
        ("real_pred_softmask", "SoftMask FT (real_pred)", "#8e44ad", "D", ["NoFB", "ImgExpGate(0.35/0.70,r1.50)", "P0_AncBoxArea_QE"]),
        ("mixed_pred_jitter_softmask", "Mixed SoftMask FT (Ours)", "#c0392b", "*", ["NoFB", "ImgExpGate(0.35/0.70,r1.50)", "P0_AncBoxArea_QE", "P0_AncImgArea"]),
    ]
    pol_short = {
        "NoFB": "NoFB",
        "ImgFixed(0.70)": "Img0.70",
        "P0_AncBoxArea_QE": "P0-Box",
        "P0_AncImgArea": "P0-Img",
        "ImgExpGate(0.35/0.70,r1.50)": "ExpGate",
    }

    for ax, (title, su) in zip(axes, suites.items()):
        sinet_val = su["sinet_v2"][metric]
        ax.axhline(sinet_val, color="#2c3e50", linestyle="--", linewidth=1.3, label="SINet-V2 Baseline", zorder=1)
        ga = su["group_agg"]

        for gkey, glabel, color, marker, pols in trajectories:
            xs, ys, ystds, ptags = [], [], [], []
            for p in pols:
                k = f"{gkey}__{p}"
                if k not in ga:
                    continue
                xs.append(ga[k]["sev_rate_pct_mean"])
                ys.append(ga[k][f"{metric}_mean"])
                ystds.append(ga[k][f"{metric}_std"])
                ptags.append(pol_short[p])
            ms = 11 if marker == "*" else 6.5
            lw = 2.2 if gkey == "mixed_pred_jitter_softmask" else 1.4
            ax.plot(xs, ys, color=color, linestyle="-", linewidth=lw, alpha=0.85, zorder=3)
            ax.errorbar(
                xs, ys, yerr=ystds, fmt=marker, color=color, markersize=ms,
                capsize=2.5, elinewidth=1.0, label=glabel, zorder=4,
            )
            # Annotate key operating points cleanly on Ours & BoxOnly
            if gkey == "mixed_pred_jitter_softmask":
                for x, y, pt in zip(xs, ys, ptags):
                    if pt in ("NoFB", "ExpGate", "P0-Box"):
                        dx = 0.22 if x < 5 else -0.15
                        dy = 0.0012 if metric == "dice" else 0.0025
                        if pt == "P0-Box":
                            dy = -0.0022 if metric == "dice" else -0.0045
                        ax.annotate(
                            pt, (x, y), xytext=(x + dx, y + dy),
                            fontsize=7.8, fontweight="bold", color=color,
                            bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.8},
                        )
            elif gkey == "real_pred":
                for x, y, pt in zip(xs, ys, ptags):
                    if pt == "P0-Box":
                        ax.annotate(
                            "Box+P0", (x, y), xytext=(x + 0.25, y - (0.0025 if metric == "dice" else 0.0045)),
                            fontsize=7.3, color=color,
                            bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.6},
                        )

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Severe Degradation Rate (ΔDice ≤ -0.10, %)  [Lower = Safer]")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_xlim(left=-0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=True,
        facecolor="#f8f9fa", edgecolor="#dcdde1", bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        f"Accuracy–Safety Pareto Frontier Across 4 Public COD Blind Benchmarks ({ylabel} vs. Tail Risk, 3-Seed Mean ± Std)",
        fontsize=13, fontweight="bold", y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_cross_benchmark_bars(suites: Dict[str, Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.2), dpi=300, sharex=True)
    bench_names = list(suites.keys())
    x = np.arange(len(bench_names))

    methods = [
        ("SINet-V2", None, "#95a5a6"),
        ("Frozen BoxOnly + Img(0.70)", "Frozen_BoxOnly__ImgFixed(0.70)", "#7f8c8d"),
        ("BoxOnly FT (real_pred) + P0", "real_pred__P0_AncBoxArea_QE", "#e67e22"),
        ("Frozen SoftMask + P0 (Zero-Shot)", "Frozen_SoftMask__P0_AncBoxArea_QE", "#3498db"),
        ("Ours Strict: Mixed-SM + P0", "mixed_pred_jitter_softmask__P0_AncBoxArea_QE", "#9b59b6"),
        ("Ours High-Gain: Mixed-SM + ExpGate", "mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)", "#c0392b"),
    ]
    n_m = len(methods)
    width = 0.13

    for ax, metric, ylabel in zip(axes, ["dice", "biou"], ["Mean Dice ↑", "Boundary IoU (BIoU) ↑"]):
        sinet_vals = [suites[b]["sinet_v2"][metric] for b in bench_names]
        for mi, (mlabel, gkey, color) in enumerate(methods):
            vals, stds = [], []
            for b in bench_names:
                if gkey is None:
                    vals.append(suites[b]["sinet_v2"][metric])
                    stds.append(0.0)
                else:
                    ga = suites[b]["group_agg"][gkey]
                    vals.append(ga[f"{metric}_mean"])
                    stds.append(ga[f"{metric}_std"])
            offset = (mi - (n_m - 1) / 2.0) * width
            bars = ax.bar(
                x + offset, vals, width=width * 0.92, yerr=stds, capsize=2.2,
                color=color, edgecolor="white", linewidth=0.6, label=mlabel,
                error_kw={"elinewidth": 1.0, "ecolor": "#2c3e50"},
            )
            # Annotate Ours High-Gain & Ours Strict delta vs SINet
            if mi == n_m - 1:
                for bi, bar in enumerate(bars):
                    d_vs = (vals[bi] - sinet_vals[bi]) * 100.0
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        vals[bi] + stds[bi] + (0.0035 if metric == "dice" else 0.006),
                        f"+{d_vs:.2f}%" if d_vs >= 0 else f"{d_vs:.2f}%",
                        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#c0392b",
                    )

        ax.set_ylabel(ylabel, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ymin = min(sinet_vals) - (0.035 if metric == "dice" else 0.05)
        ymax = max(
            suites[b]["group_agg"]["mixed_pred_jitter_softmask__ImgExpGate(0.35/0.70,r1.50)"][f"{metric}_mean"]
            for b in bench_names
        ) + (0.030 if metric == "dice" else 0.055)
        ax.set_ylim(max(0.0, ymin), min(1.0, ymax))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bench_names, fontsize=10.5, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=True,
        facecolor="#f8f9fa", edgecolor="#dcdde1", bbox_to_anchor=(0.5, 0.985),
    )
    fig.suptitle(
        "Locked Blind Evaluation Across All 4 Public COD Benchmarks (3-Seed Mean ± Std, Zero Blind-Test Tuning)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_cod10k_size_and_ablation(suites: Dict[str, Dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Panel A: COD10K-Clean object-size breakdown (Dice gain vs SINet-V2)
    cod_su = suites["COD10K-Clean (N=2,024)"]
    indiv = cod_su["individual"]
    size_bins = ["Small(<2%)", "Medium(2-15%)", "Large(>=15%)"]
    sinet_by_sz = [cod_su["sinet_v2"]["by_gt_size"][sb]["dice"] for sb in size_bins]
    n_by_sz = [cod_su["sinet_v2"]["by_gt_size"][sb]["n"] for sb in size_bins]

    def group_size_stats(prefix: str, pol: str, seeds: List[int]) -> Tuple[List[float], List[float]]:
        means, stds = [], []
        for sb in size_bins:
            vals = [indiv[f"{prefix}_s{s}__{pol}"]["by_gt_size"][sb]["dice"] for s in seeds]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        return means, stds

    cod_methods = [
        ("BoxOnly + Img(0.70)", "real_pred", "ImgFixed(0.70)", [42, 43, 44], "#95a5a6"),
        ("BoxOnly + P0-Box (Ours P0)", "real_pred", "P0_AncBoxArea_QE", [42, 43, 44], "#e67e22"),
        ("Mixed-SM + P0-Box (Strict)", "mixed_pred_jitter_softmask", "P0_AncBoxArea_QE", [42, 43, 44], "#8e44ad"),
        ("Mixed-SM + ExpGate (High-Gain)", "mixed_pred_jitter_softmask", "ImgExpGate(0.35/0.70,r1.50)", [42, 43, 44], "#c0392b"),
    ]
    x = np.arange(len(size_bins))
    w = 0.19
    ax1.axhline(0.0, color="#2c3e50", linewidth=1.0, linestyle="--")
    for mi, (mlbl, pref, pol, sds, col) in enumerate(cod_methods):
        ms, ss = group_size_stats(pref, pol, sds)
        deltas = [(m - s0) * 100.0 for m, s0 in zip(ms, sinet_by_sz)]
        err_pct = [s * 100.0 for s in ss]
        off = (mi - (len(cod_methods) - 1) / 2.0) * w
        bars = ax1.bar(x + off, deltas, width=w * 0.92, yerr=err_pct, capsize=2.5, color=col, label=mlbl)
        if mi in (1, 3):
            for bi, bar in enumerate(bars):
                v = deltas[bi]
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + err_pct[bi] + 0.12 if v >= 0 else v - err_pct[bi] - 0.35,
                    f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.8, fontweight="bold", color=col,
                )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{sb}\n(n={n})" for sb, n in zip(size_bins, n_by_sz)], fontweight="bold")
    ax1.set_ylabel("ΔDice vs. SINet-V2 (%)", fontweight="bold")
    ax1.set_title("(a) Zero-Shot COD10K-Clean Gain by Object Size", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8f9fa")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    # Panel B: Controlled 5-Group Ablation Ladder on NC4K-meta-test (NoFB Dice, BIoU, ΔFP)
    nc_ga = suites["NC4K-test (N=1,021)"]["group_agg"]
    ladder = [
        ("Frozen\nBoxOnly", "Frozen_BoxOnly__NoFB"),
        ("Jitter\nNoEmpty", "jitter_gt_no_empty__NoFB"),
        ("Jitter\nMatched", "jitter_gt_matched_clean__NoFB"),
        ("RealPred\nBoxOnly", "real_pred__NoFB"),
        ("Frozen\nSoftMask", "Frozen_SoftMask__NoFB"),
        ("RealPred\nSoftMask", "real_pred_softmask__NoFB"),
        ("Mixed\nSoftMask", "mixed_pred_jitter_softmask__NoFB"),
    ]
    xl = np.arange(len(ladder))
    d_vals = [nc_ga[k]["dice_mean"] for _, k in ladder]
    d_stds = [nc_ga[k]["dice_std"] for _, k in ladder]
    b_vals = [nc_ga[k]["biou_mean"] for _, k in ladder]
    fp_vals = [nc_ga[k]["final_fp_delta_mean"] for _, k in ladder]

    ax2_r = ax2.twinx()
    l1 = ax2.errorbar(xl, d_vals, yerr=d_stds, marker="o", color="#c0392b", linewidth=2.2, markersize=7, capsize=3, label="NoFB Dice (left)")
    l2 = ax2.plot(xl, [v + 0.25 for v in b_vals], marker="D", color="#2980b9", linewidth=1.8, markersize=6, linestyle="-.", label="NoFB BIoU + 0.25 (left)")
    bars_fp = ax2_r.bar(xl, fp_vals, width=0.45, alpha=0.25, color=["#e74c3c" if v > 0 else "#27ae60" for v in fp_vals], label="ΔFP Instances (right)")
    ax2_r.axhline(0, color="#7f8c8d", linewidth=0.8, linestyle=":")
    ax2.axhline(suites["NC4K-test (N=1,021)"]["sinet_v2"]["dice"], color="#2c3e50", linestyle="--", linewidth=1.1, label="SINet-V2 Dice")

    for i, (dv, fpv) in enumerate(zip(d_vals, fp_vals)):
        ax2.text(i, dv + 0.0028, f"{dv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#c0392b", fontweight="bold")
        ax2_r.text(i, fpv + (12 if fpv >= 0 else -24), f"{fpv:+.0f}", ha="center", va="bottom" if fpv >= 0 else "top", fontsize=7.5, color="#2c3e50")

    ax2.set_xticks(xl)
    ax2.set_xticklabels([lbl for lbl, _ in ladder], fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Dice / Shifted BIoU ↑", fontweight="bold")
    ax2_r.set_ylabel("Unmatched FP Instance Delta (ΔFP) ↓", fontweight="bold", color="#27ae60")
    ax2_r.spines["right"].set_visible(True)
    ax2_r.set_ylim(-335, 275)
    ax2.set_title("(b) Controlled Ablation Ladder on NC4K-meta-test (NoFB, 3-Seed)", fontweight="bold")
    ax2.set_ylim(0.735, 0.838)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="lower center", ncol=2, fontsize=7.6, frameon=True, facecolor="#f8f9fa")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Create crisp RGB visual overlay: Green=TP, Red=FP, Blue=FN, with bright contour."""
    img = rgb.astype(np.float32).copy()
    tp = mask & gt
    fp = mask & (~gt)
    fn = (~mask) & gt
    alpha = 0.52
    img[tp] = img[tp] * (1.0 - alpha) + np.array([46, 204, 113], dtype=np.float32) * alpha
    img[fp] = img[fp] * (1.0 - alpha) + np.array([231, 76, 60], dtype=np.float32) * alpha
    img[fn] = img[fn] * (1.0 - alpha) + np.array([52, 152, 219], dtype=np.float32) * alpha
    out = np.clip(img, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 2)
    return out


@torch.no_grad()
def plot_case_progression(out_path: Path) -> None:
    """Render 6-column visual progression for Case 3 (4212), Case 1 (4560), Case 2 (3986), Case 5 (4650)."""
    target_cases = [
        ("4212", "Case 3: Chameleon + Branch\n(SoftMask cures swallowing!)"),
        ("4560", "Case 1: Medium Refinement\n(ExpGate rescues +14% Dice)"),
        ("3986", "Case 2: Multi-Box + 3100px FP\n(FP wiped & main refined)"),
        ("4650", "Case 5: Empty-Box Rejection\n(FT suppresses Frozen FP)"),
    ]
    dev_rows = json.loads((ROOT / "cache" / "nc4k_sam_pipeline" / "prompts_meta_dev.json").read_text(encoding="utf-8"))
    by_id = {str(r["id"]): r for r in dev_rows}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth")).to(device).eval()
    frozen_dec = {k: v.clone().cpu() for k, v in sam.mask_decoder.state_dict().items()}
    frozen_md = {k: v.clone().cpu() for k, v in sam.prompt_encoder.mask_downscaling.state_dict().items()}

    def load_m(rdir: Path | None):
        sam.mask_decoder.load_state_dict(frozen_dec)
        sam.prompt_encoder.mask_downscaling.load_state_dict(frozen_md)
        if rdir is not None:
            sam.mask_decoder.load_state_dict(torch.load(rdir / "best_decoder.pth", map_location=device, weights_only=True))
            mp = rdir / "best_mask_downscaling.pth"
            if mp.exists():
                sam.prompt_encoder.mask_downscaling.load_state_dict(torch.load(mp, map_location=device, weights_only=True))
        sam.eval()

    pol_exp = FallbackPolicy("img_exp_gate", tau_fixed=0.35, tau_exp=0.70, rho_exp=1.50)

    fig, axes = plt.subplots(len(target_cases), 6, figsize=(16.5, 11.2), dpi=300)
    col_titles = [
        "Input RGB + Boxes",
        "Ground Truth",
        "SINet-V2 (Baseline)",
        "Box-Only FT (NoFB)",
        "Frozen SoftMask (NoFB)",
        "Ours: Mixed-SM + ExpGate",
    ]

    for r_idx, (cid, row_lbl) in enumerate(target_cases):
        row = by_id[cid]
        rgb = load_rgb_image(row["img"])
        gt = load_binary_gt(row["gt"])
        h, w = gt.shape
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        s_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        s_prob = np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
        comps, boxes = extract_sinet_top_components(s_bin, max_boxes=8)
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)

        # Draw SINet boxes on RGB
        rgb_box = rgb.copy()
        for b in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cv2.rectangle(rgb_box, (x1, y1), (x2, y2), (255, 220, 0), 3)

        # Decode 3 SAM variants
        load_m(ROOT / "results" / "sam_m3_runs" / "real_pred")
        bm_box, _, _ = decode_per_box_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True, sinet_prob=None)
        m_box = bm_box.any(axis=0) if len(boxes) else np.zeros((h, w), dtype=bool)

        load_m(None)
        bm_fsm, _, _ = decode_per_box_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True, sinet_prob=s_prob, soft_mask_scale=10.0)
        m_fsm = bm_fsm.any(axis=0) if len(boxes) else np.zeros((h, w), dtype=bool)

        load_m(ROOT / "results" / "sam_m3_runs_p1" / "mixed_pred_jitter_softmask_s42")
        bm_ours, bp_ours, biou_ours = decode_per_box_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True, sinet_prob=s_prob, soft_mask_scale=10.0)
        m_ours_raw = bm_ours.any(axis=0) if len(boxes) else np.zeros((h, w), dtype=bool)
        sp_ours_raw = bp_ours.max(axis=0) if len(boxes) else np.zeros((h, w), dtype=np.float32)
        bf_ours = precompute_box_metrics(comps, bm_ours, biou_ours, h, w)
        m_ours, _, _ = apply_policy_to_sample({
            "h": h, "w": w, "sinet_bin": s_bin, "sinet_prob": s_prob,
            "sinet_af": float(s_bin.sum()) / float(h * w),
            "sam_union_bin": m_ours_raw, "sam_union_prob": sp_ours_raw,
            "iou_img": mask_iou(m_ours_raw, s_bin),
            "comps": comps, "box_masks": bm_ours, "box_probs": bp_ours, "box_feats": bf_ours,
        }, pol_exp, need_prob=False)

        panels = [
            (rgb_box, f"ID={cid}"),
            (np.stack([gt.astype(np.uint8) * 255] * 3, axis=-1), "GT Mask"),
            (overlay_mask(rgb, s_bin, gt), f"D={mask_dice(s_bin, gt):.4f} | B={boundary_iou(s_bin, gt, 0.02):.4f}"),
            (overlay_mask(rgb, m_box, gt), f"D={mask_dice(m_box, gt):.4f} | B={boundary_iou(m_box, gt, 0.02):.4f}"),
            (overlay_mask(rgb, m_fsm, gt), f"D={mask_dice(m_fsm, gt):.4f} | B={boundary_iou(m_fsm, gt, 0.02):.4f}"),
            (overlay_mask(rgb, m_ours, gt), f"D={mask_dice(m_ours, gt):.4f} | B={boundary_iou(m_ours, gt, 0.02):.4f}"),
        ]

        for c_idx, (img_p, sub_txt) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_p)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(c_idx == 5)
                if c_idx == 5:
                    sp.set_edgecolor("#c0392b")
                    sp.set_linewidth(2.2)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8, color="#c0392b" if c_idx == 5 else "#2c3e50")
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.0, fontweight="bold", labelpad=8)
            ax.set_xlabel(sub_txt, fontsize=8.8, fontweight="bold" if c_idx == 5 else "normal", color="#c0392b" if c_idx == 5 else "#2c3e50", labelpad=4)

    fig.suptitle(
        "Qualitative Case Progression (Green=TP, Red=FP, Blue=FN, Yellow=Pred Contour)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suites = load_blind_suites()
    plot_pareto(suites, "dice", "Mean Dice ↑", OUT_DIR / "fig2a_pareto_dice_4bench.png")
    plot_pareto(suites, "biou", "Boundary IoU (BIoU) ↑", OUT_DIR / "fig2b_pareto_biou_4bench.png")
    plot_cross_benchmark_bars(suites, OUT_DIR / "fig3_cross_benchmark_bars.png")
    plot_cod10k_size_and_ablation(suites, OUT_DIR / "fig4_cod10k_size_and_ablation.png")
    plot_case_progression(OUT_DIR / "fig1_case_progression_6col.png")
    print(f"\n[ALL 5 PRESENTATION FIGURES GENERATED] -> {OUT_DIR}")


if __name__ == "__main__":
    main()

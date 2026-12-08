"""Step 6: Zero-shot cross-dataset blind evaluation on COD10K-test (2,026 camouflaged positive images).

Strictly uses NC4K-trained m=3 SAM Mask Decoders and NC4K-train_cal calibrated tau_fixed=0.70
with ZERO adaptation or threshold tuning on COD10K!

Explicitly checks and reports BOTH:
  - Clean set (N=2,024): strictly excluding the 2 official SINet-V2 train/test overlap images
    (`COD10K-CAM-1-Aquatic-3-Crab-32.png` and `COD10K-CAM-2-Terrestrial-23-Cat-1506.png`)
  - Full official set (N=2,026): for direct reference against published SINet-V2 tables.
Also reports superclass and object-area-size subgroup breakdowns!
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from py_sod_metrics import Emeasure, MAE, Smeasure, WeightedFmeasure
from segment_anything import SamPredictor, sam_model_registry
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_rgb_image
from src.metrics_and_matching import evaluate_final_mask_delivery, extract_connected_components, mask_dice, mask_iou
from src.model_wrapper import SINetV2Wrapper
from src.sam_utils import boundary_f1, boundary_iou, decode_boxes_from_cached_embedding, mask_to_box_xyxy

OVERLAP_STEMS = {
    "COD10K-CAM-1-Aquatic-3-Crab-32",
    "COD10K-CAM-2-Terrestrial-23-Cat-1506",
}


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def parse_cod10k_superclass(stem: str) -> str:
    # Format: COD10K-CAM-1-Aquatic-1-BatFish-2
    parts = stem.split("-")
    if len(parts) >= 4:
        return parts[3]
    return "Other"


def prepare_cod10k_cache(
    cod10k_root: Path,
    cache_root: Path,
    sinet_weights: str,
    sam_weights: str,
    max_boxes: int = 8,
) -> List[Dict]:
    manifest_path = cache_root / "prompts_cod10k_test.json"
    if manifest_path.exists():
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(rows) >= 2020 and all(Path(r["sam_emb"]).exists() for r in rows):
            print(f"[CACHE] Reusing complete COD10K cache ({len(rows)} imgs) at {manifest_path}", flush=True)
            return rows

    emb_dir = cache_root / "sam_emb"
    sinet_dir = cache_root / "sinet_preds"
    emb_dir.mkdir(parents=True, exist_ok=True)
    sinet_dir.mkdir(parents=True, exist_ok=True)

    img_dir = cod10k_root / "Imgs"
    gt_dir = cod10k_root / "GT"
    gt_files = sorted(gt_dir.glob("*.png"))
    img_by_stem = {p.stem: p for p in img_dir.glob("*")}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sinet = SINetV2Wrapper(sinet_weights, device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    sam = sam_model_registry["vit_b"](checkpoint=sam_weights).to(device).eval()
    predictor = SamPredictor(sam)

    rows = []
    t0 = time.time()
    with torch.inference_mode():
        for gt_p in tqdm(gt_files, desc="Caching COD10K-test"):
            stem = gt_p.stem
            img_p = img_by_stem.get(stem)
            if img_p is None:
                continue
            rgb = load_rgb_image(str(img_p))
            gt_union = load_binary_gt(str(gt_p))
            h, w = gt_union.shape
            gt_ccs = extract_connected_components(gt_union, min_area_ratio=0.0, min_pixels=16)
            gt_boxes = [[round(float(v), 2) for v in mask_to_box_xyxy(c)] for c in gt_ccs]
            area_frac = float(gt_union.sum()) / float(max(1, h * w))

            bin_path = sinet_dir / f"{stem}_bin.png"
            prob_path = sinet_dir / f"{stem}_prob.png"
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

            pred_comps = extract_connected_components(sinet_bin, min_area_ratio=0.0005, min_pixels=32)
            pred_comps.sort(key=lambda c: int(c.sum()), reverse=True)
            pred_comps = pred_comps[:max_boxes]
            real_boxes = [[round(float(v), 2) for v in mask_to_box_xyxy(c)] for c in pred_comps]

            emb_path = emb_dir / f"{stem}.pt"
            if not emb_path.exists():
                predictor.set_image(rgb)
                emb = predictor.get_image_embedding().squeeze(0).half().cpu()
                torch.save(emb, emb_path)

            rows.append({
                "id": stem,
                "img": str(img_p),
                "gt": str(gt_p),
                "sinet_bin": str(bin_path),
                "sinet_prob": str(prob_path),
                "sam_emb": str(emb_path),
                "h": h,
                "w": w,
                "superclass": parse_cod10k_superclass(stem),
                "area_frac": round(area_frac, 6),
                "is_overlap": stem in OVERLAP_STEMS,
                "n_gt_cc": len(gt_ccs),
                "gt_cc_boxes": gt_boxes,
                "real_pred_boxes": real_boxes,
            })

    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[CACHE DONE] COD10K-test cached {len(rows)} imgs in {(time.time() - t0)/60:.1f} min -> {manifest_path}", flush=True)
    return rows


def compute_single_cod_scalars(pred_u8: np.ndarray, gt_u8: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute exact per-image (S_alpha, mean_E_phi, wF_beta, MAE) once using official py_sod_metrics."""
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


class Cod10kAccumulator:
    """Streaming metric accumulator for COD10K-test (Clean N=2,024 + Full N=2,026 + Subgroups) with zero redundant computation."""

    def __init__(self, sinet_only: bool = False, severe_thresh: float = -0.10):
        self.sinet_only = sinet_only
        self.severe_thresh = severe_thresh
        self.clean_dices, self.clean_sinet_dices, self.clean_ious, self.clean_bious, self.clean_bf1s = [], [], [], [], []
        self.clean_sms, self.clean_ems, self.clean_wfms, self.clean_maes = [], [], [], []
        self.full_dices, self.full_sinet_dices, self.full_bious, self.full_bf1s = [], [], [], []
        self.full_sms, self.full_ems, self.full_wfms, self.full_maes = [], [], [], []
        self.reverted = self.deg_blk = self.imp_blk = self.tie_rev = 0
        self.g0_tot = self.g01_tot = self.goth_tot = self.lost_tot = self.fp_tot = 0
        self.by_super = defaultdict(lambda: {"d": [], "ds": [], "b": [], "sev": 0})
        self.by_size = defaultdict(lambda: {"d": [], "ds": [], "b": [], "sev": 0})

    def update(
        self,
        row: Dict,
        gt: np.ndarray,
        gt_u8: np.ndarray,
        gt_ccs: List[np.ndarray],
        s_bin: np.ndarray,
        d_s: float,
        fin_bin: np.ndarray,
        fin_prob: np.ndarray,
        is_reverted: bool = False,
        d_raw: float = 0.0,
        precomputed: Tuple[float, float, float, float, float, float, float, float, Dict | None] | None = None,
    ) -> Tuple[float, float, float, float, float, float, float, float, Dict | None]:
        if precomputed is not None:
            d_f, iou_f, biou_f, bf1_f, sm_v, em_v, wf_v, mae_v, ev = precomputed
        else:
            d_f = mask_dice(fin_bin, gt)
            iou_f = mask_iou(fin_bin, gt)
            biou_f = boundary_iou(fin_bin, gt, 0.02)
            bf1_f = boundary_f1(fin_bin, gt, 0.01)
            pred_u8 = np.clip(np.round(fin_prob * 255.0), 0, 255).astype(np.uint8)
            sm_v, em_v, wf_v, mae_v = compute_single_cod_scalars(pred_u8, gt_u8)
            ev = None if (self.sinet_only or row["is_overlap"]) else evaluate_final_mask_delivery(s_bin, fin_bin, gt_ccs, gt, iou_thresh=0.5)

        self.full_dices.append(d_f)
        self.full_sinet_dices.append(d_s)
        self.full_bious.append(biou_f)
        self.full_bf1s.append(bf1_f)
        self.full_sms.append(sm_v)
        self.full_ems.append(em_v)
        self.full_wfms.append(wf_v)
        self.full_maes.append(mae_v)

        if not row["is_overlap"]:
            if is_reverted:
                self.reverted += 1
                if d_raw < d_s - 1e-4:
                    self.deg_blk += 1
                elif d_raw > d_s + 1e-4:
                    self.imp_blk += 1
                else:
                    self.tie_rev += 1

            self.clean_dices.append(d_f)
            self.clean_sinet_dices.append(d_s)
            self.clean_ious.append(iou_f)
            self.clean_bious.append(biou_f)
            self.clean_bf1s.append(bf1_f)
            self.clean_sms.append(sm_v)
            self.clean_ems.append(em_v)
            self.clean_wfms.append(wf_v)
            self.clean_maes.append(mae_v)

            sc = row["superclass"]
            self.by_super[sc]["d"].append(d_f)
            self.by_super[sc]["ds"].append(d_s)
            self.by_super[sc]["b"].append(biou_f)
            if d_f - d_s <= self.severe_thresh:
                self.by_super[sc]["sev"] += 1

            af = row["area_frac"]
            sz = "Small(<2%)" if af < 0.02 else ("Medium(2-15%)" if af < 0.15 else "Large(>=15%)")
            self.by_size[sz]["d"].append(d_f)
            self.by_size[sz]["ds"].append(d_s)
            self.by_size[sz]["b"].append(biou_f)
            if d_f - d_s <= self.severe_thresh:
                self.by_size[sz]["sev"] += 1

            if ev is not None:
                self.g0_tot += len(ev["gained_missed0_ids"])
                self.g01_tot += len(ev["gained_missed01_ids"])
                self.goth_tot += len(ev["gained_other_ids"])
                self.lost_tot += len(ev["lost_ids"])
                self.fp_tot += int(ev["final_fp_delta"])

        return (d_f, iou_f, biou_f, bf1_f, sm_v, em_v, wf_v, mae_v, ev)

    def finalize(self) -> Dict:
        arr_d = np.array(self.clean_dices, dtype=np.float64)
        arr_s = np.array(self.clean_sinet_dices, dtype=np.float64)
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

        return {
            "n_imgs": int(len(arr_d)),
            "dice": float(arr_d.mean()),
            "delta_dice_vs_sinet": float(diff_s.mean()),
            "ci95_vs_sinet": [round(ci_lo, 5), round(ci_hi, 5)],
            "iou": float(np.mean(self.clean_ious)),
            "biou": float(np.mean(self.clean_bious)),
            "bf1": float(np.mean(self.clean_bf1s)),
            "S_alpha": float(np.mean(self.clean_sms)),
            "mean_E_phi": float(np.mean(self.clean_ems)),
            "wF_beta": float(np.mean(self.clean_wfms)),
            "MAE": float(np.mean(self.clean_maes)),
            "n_improved": int(imp_m.sum()),
            "n_degraded": int(deg_m.sum()),
            "n_severe_deg": int((diff_s <= self.severe_thresh).sum()),
            "reverted": self.reverted,
            "deg_blocked": self.deg_blk,
            "imp_blocked": self.imp_blk,
            "gained_missed0": self.g0_tot,
            "gained_missed01": self.g01_tot,
            "gained_other": self.goth_tot,
            "lost_orig": self.lost_tot,
            "net_tp": (self.g01_tot + self.goth_tot) - self.lost_tot,
            "final_fp_delta": self.fp_tot,
            "full_2026": {
                "n_imgs": int(len(self.full_dices)),
                "dice": round(float(np.mean(self.full_dices)), 5),
                "delta_dice_vs_sinet": round(float(np.mean(np.array(self.full_dices) - np.array(self.full_sinet_dices))), 5),
                "biou": round(float(np.mean(self.full_bious)), 5),
                "bf1": round(float(np.mean(self.full_bf1s)), 5),
                "S_alpha": round(float(np.mean(self.full_sms)), 5),
                "mean_E_phi": round(float(np.mean(self.full_ems)), 5),
                "wF_beta": round(float(np.mean(self.full_wfms)), 5),
                "MAE": round(float(np.mean(self.full_maes)), 5),
            },
            "by_superclass": pack_sub(self.by_super),
            "by_size": pack_sub(self.by_size),
            "per_img_dice": arr_d,
        }


ZERO_EV = {"gained_missed0_ids": [], "gained_missed01_ids": [], "gained_other_ids": [], "lost_ids": [], "final_fp_delta": 0}


@torch.no_grad()
def eval_cod10k_streaming(
    sam_model,
    rows: List[Dict],
    sinet_scalar_cache: Dict[str, Tuple[float, float, float, float, float, float, float, float]],
    tau_fb: float = 0.70,
    use_gt_boxes: bool = False,
    include_sinet: bool = False,
    include_fb: bool = True,
    desc: str = "COD10K",
) -> Dict[str, Dict]:
    """Stream image-by-image over COD10K-test (constant <10 MB RAM, 1x py_sod_metrics per unique prediction)."""
    sam_model.eval()
    acc_sinet = Cod10kAccumulator(sinet_only=True) if include_sinet else None
    acc_nofb = Cod10kAccumulator(sinet_only=False)
    acc_fb = Cod10kAccumulator(sinet_only=False) if include_fb else None

    for row in tqdm(rows, desc=desc, leave=False):
        img_id = row["id"]
        h, w = row["h"], row["w"]
        gt = load_binary_gt(row["gt"])
        gt_u8 = gt.astype(np.uint8) * 255
        gt_ccs = extract_connected_components(gt, min_area_ratio=0.0, min_pixels=16)

        s_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        if img_id in sinet_scalar_cache:
            sc_t = sinet_scalar_cache[img_id]
            d_s = sc_t[0]
            s_prob = None
        else:
            s_prob = np.asarray(Image.open(row["sinet_prob"]).convert("L"), dtype=np.float32) / 255.0
            d_s = mask_dice(s_bin, gt)
            s_pre = acc_sinet.update(row, gt, gt_u8, gt_ccs, s_bin, d_s, s_bin, s_prob)
            sc_t = s_pre[:8]
            sinet_scalar_cache[img_id] = sc_t

        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = row["gt_cc_boxes"] if use_gt_boxes else row["real_pred_boxes"]
        sam_bin, sam_prob, _ = decode_boxes_from_cached_embedding(
            sam_model, emb, (h, w), boxes, multimask_output=True
        )

        nofb_pre = acc_nofb.update(row, gt, gt_u8, gt_ccs, s_bin, d_s, sam_bin, sam_prob)

        if acc_fb is not None:
            iou_c = mask_iou(sam_bin, s_bin)
            if tau_fb > 0.0 and iou_c < tau_fb:
                fb_pre = (*sc_t, ZERO_EV)
                acc_fb.update(row, gt, gt_u8, gt_ccs, s_bin, d_s, s_bin, sam_prob, is_reverted=True, d_raw=nofb_pre[0], precomputed=fb_pre)
            else:
                acc_fb.update(row, gt, gt_u8, gt_ccs, s_bin, d_s, sam_bin, sam_prob, is_reverted=False, precomputed=nofb_pre)

    out = {"nofb": acc_nofb.finalize()}
    if acc_sinet is not None:
        out["sinet"] = acc_sinet.finalize()
    if acc_fb is not None:
        out["fb"] = acc_fb.finalize()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cod10k_root", type=str, default=str(ROOT / "data" / "COD10K"))
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "cod10k_sam_pipeline"))
    parser.add_argument("--sinet_weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "sam_m3_eval_cod10k"))
    parser.add_argument("--tau_fixed", type=float, default=0.70, help="Frozen tau calibrated strictly on NC4K train_cal")
    parser.add_argument("--modes", type=str, default="jitter_gt_no_empty,jitter_gt_matched,jitter_gt_paired,real_pred,real_pred_boundary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = prepare_cod10k_cache(
        Path(args.cod10k_root), Path(args.cache_root), args.sinet_weights, args.sam_weights
    )
    n_ov = sum(1 for r in rows if r["is_overlap"])
    print(f"[COD10K] Total={len(rows)} imgs | Overlap excluded in primary table={n_ov} -> Clean N={len(rows)-n_ov} | Frozen tau={args.tau_fixed:.2f}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()

    all_res = {}
    sinet_scalar_cache: Dict[str, Tuple[float, float, float, float, float, float, float, float]] = {}
    ref_row4_key = f"4_PredBox_Frozen_m3_FB({args.tau_fixed:.2f})"
    t0 = time.time()
    frz_out = eval_cod10k_streaming(sam, rows, sinet_scalar_cache, tau_fb=args.tau_fixed, use_gt_boxes=False, include_sinet=True, include_fb=True, desc="COD10K Frozen")
    gt_out = eval_cod10k_streaming(sam, rows, sinet_scalar_cache, tau_fb=-1.0, use_gt_boxes=True, include_sinet=False, include_fb=False, desc="COD10K GT-CC")

    all_res["1_SINet_V2"] = frz_out["sinet"]
    all_res["2_GT_CCBox_Frozen_m3"] = gt_out["nofb"]
    all_res["3_PredBox_Frozen_m3_NoFB"] = frz_out["nofb"]
    all_res[ref_row4_key] = frz_out["fb"]
    ref_row4_dice = all_res[ref_row4_key]["per_img_dice"]
    print(f"[DONE] COD10K frozen baselines in {(time.time() - t0)/60:.1f} min | SINet Dice={all_res['1_SINet_V2']['dice']:.4f} | Row4 Dice={all_res[ref_row4_key]['dice']:.4f}", flush=True)

    runs_dir = Path(args.runs_dir)
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        ckpt = runs_dir / mode / "best_decoder.pth"
        if not ckpt.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt}")
            continue
        t_m = time.time()
        sam.mask_decoder.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        sam.eval()
        ft_out = eval_cod10k_streaming(sam, rows, sinet_scalar_cache, tau_fb=args.tau_fixed, use_gt_boxes=False, include_sinet=False, include_fb=True, desc=f"COD10K {mode}")
        all_res[f"{mode}__NoFB"] = ft_out["nofb"]
        all_res[f"{mode}__SharedFB({args.tau_fixed:.2f})"] = ft_out["fb"]
        print(
            f"[DONE] COD10K '{mode}' in {(time.time() - t_m)/60:.1f} min | "
            f"NoFB Dice={all_res[f'{mode}__NoFB']['dice']:.4f} | "
            f"SharedFB Dice={all_res[f'{mode}__SharedFB({args.tau_fixed:.2f})']['dice']:.4f}",
            flush=True,
        )

    lines = []
    lines.append("=" * 138)
    lines.append(
        f"ZERO-SHOT CROSS-DATASET EVALUATION | COD10K-test CLEAN (N={len(rows)-n_ov}, 2 official overlap imgs excluded) | Frozen tau={args.tau_fixed:.2f} (from NC4K train_cal)"
    )
    lines.append("=" * 138)
    hdr = (
        f"{'Method':38s} | {'Dice':>6s} {'(dSINet)':>8s} {'(dRow4)':>8s} | {'BIoU':>6s} {'BF1':>6s} | "
        f"{'Sa':>6s} {'mE':>6s} {'wF':>6s} {'MAE':>6s} | {'Sev':>4s} {'Imp/Deg':>9s} | {'Rev(D/I)':>11s} | {'CC(+m0/+m01/+oth/-L/FP)':>24s}"
    )
    lines.append(hdr)
    lines.append("-" * 138)

    serializable = {}
    for name, res in all_res.items():
        d_row4 = float((res["per_img_dice"] - ref_row4_dice).mean())
        ci4_lo, ci4_hi = paired_bootstrap_ci(res["per_img_dice"] - ref_row4_dice)
        s_copy = {k: v for k, v in res.items() if k != "per_img_dice"}
        s_copy["delta_dice_vs_row4"] = round(d_row4, 5)
        s_copy["ci95_vs_row4"] = [round(ci4_lo, 5), round(ci4_hi, 5)]
        serializable[name] = s_copy

        cc_str = f"+{s_copy['gained_missed0']}/+{s_copy['gained_missed01']}/+{s_copy['gained_other']}/-{s_copy['lost_orig']}/{s_copy['final_fp_delta']:+d}"
        rev_str = f"{s_copy['reverted']:3d}({s_copy['deg_blocked']:3d}/{s_copy['imp_blocked']:3d})"
        lines.append(
            f"{name:38s} | {s_copy['dice']:6.4f} {s_copy['delta_dice_vs_sinet']:+8.4f} {d_row4:+8.4f} | "
            f"{s_copy['biou']:6.4f} {s_copy['bf1']:6.4f} | {s_copy['S_alpha']:6.4f} {s_copy['mean_E_phi']:6.4f} {s_copy['wF_beta']:6.4f} {s_copy['MAE']:6.4f} | "
            f"{s_copy['n_severe_deg']:4d} {s_copy['n_improved']:4d}/{s_copy['n_degraded']:<4d} | {rev_str:>11s} | {cc_str:>24s}"
        )

    lines.append("")
    lines.append("[PAIRED BOOTSTRAP 95% CIs on COD10K-test CLEAN (N=2,024)]")
    for name, s_copy in serializable.items():
        if name.startswith("1_") or name.startswith("2_") or name == ref_row4_key:
            continue
        lines.append(
            f"  {name:38s} | dDice vs SINet: {s_copy['delta_dice_vs_sinet']:+.4f} {s_copy['ci95_vs_sinet']} | "
            f"dDice vs Row4: {s_copy['delta_dice_vs_row4']:+.4f} {s_copy['ci95_vs_row4']}"
        )

    lines.append("")
    lines.append("[REFERENCE: FULL COD10K-test (N=2,026, keeping 2 official overlap imgs) FOR PUBLISHED TABLE PARITY]")
    for name, s_copy in serializable.items():
        f = s_copy["full_2026"]
        lines.append(
            f"  {name:38s} | Dice={f['dice']:.4f} ({f['delta_dice_vs_sinet']:+.4f}) | BIoU={f['biou']:.4f} BF1={f['bf1']:.4f} | "
            f"Sa={f['S_alpha']:.4f} mE={f['mean_E_phi']:.4f} wF={f['wF_beta']:.4f} MAE={f['MAE']:.4f}"
        )

    # Size & Superclass breakdown for key comparison rows
    key_rows = ["1_SINet_V2", ref_row4_key, "jitter_gt_no_empty__NoFB", "jitter_gt_matched__NoFB", "real_pred__NoFB", f"real_pred__SharedFB({args.tau_fixed:.2f})"]
    lines.append("")
    lines.append("[COD10K CLEAN SUBGROUP BREAKDOWN BY OBJECT AREA SIZE (Dice / BIoU / Sev)]")
    for sz in ["Small(<2%)", "Medium(2-15%)", "Large(>=15%)"]:
        n_sz = serializable["1_SINet_V2"]["by_size"][sz]["n"]
        lines.append(f"  -- {sz} (N={n_sz}) --")
        for kr in key_rows:
            if kr in serializable:
                d = serializable[kr]["by_size"][sz]
                lines.append(f"     {kr:36s}: Dice={d['dice']:.4f} ({d['delta_dice_vs_sinet']:+.4f}) | BIoU={d['biou']:.4f} | Sev={d['n_severe_deg']}")

    lines.append("")
    lines.append("[COD10K CLEAN SUBGROUP BREAKDOWN BY SUPERCLASS (Dice / BIoU)]")
    for sc in sorted(serializable["1_SINet_V2"]["by_superclass"].keys()):
        n_sc = serializable["1_SINet_V2"]["by_superclass"][sc]["n"]
        lines.append(f"  -- {sc} (N={n_sc}) --")
        for kr in key_rows:
            if kr in serializable:
                d = serializable[kr]["by_superclass"][sc]
                lines.append(f"     {kr:36s}: Dice={d['dice']:.4f} ({d['delta_dice_vs_sinet']:+.4f}) | BIoU={d['biou']:.4f} | Sev={d['n_severe_deg']}")

    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "eval_cod10k_report.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "eval_cod10k_metrics.json").write_text(
        json.dumps({"tau_fixed": args.tau_fixed, "overlap_stems_excluded": sorted(OVERLAP_STEMS), "results": serializable}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_dir / 'eval_cod10k_report.txt'}")


if __name__ == "__main__":
    main()

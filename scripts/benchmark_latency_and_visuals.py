"""Step 5: End-to-end warmed batch=1 latency/VRAM benchmark AND high-res PPT case figures.

Generates:
  1) Warmed batch=1 end-to-end inference timing & peak GPU VRAM on real images (NO cached embeddings!)
     comparing SINet-V2 standalone vs full SINet-V2 -> SAM ViT-B (m=3) + IoU Fallback pipeline.
  2) 4 clean CVPR-style visual case comparison figures selected automatically from NC4K-meta-dev:
     - Case 1: Boundary refinement win (sharp camouflage edges recovered over SINet-V2)
     - Case 2: Empty-box false-positive hallucination eliminated (Frozen & Jitter-NoEmpty hallucinate, Real-Pred suppresses!)
     - Case 3: Severe degradation cleanly blocked by Shared Fallback (tau=0.70)
     - Case 4: Honest localization-limited failure case (upstream SINet missed/mislocalized target)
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
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from segment_anything import SamPredictor, sam_model_registry
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_rgb_image
from src.metrics_and_matching import extract_connected_components, mask_dice, mask_iou
from src.model_wrapper import SINetV2Wrapper
from src.sam_utils import boundary_iou, decode_boxes_from_cached_embedding, mask_to_box_xyxy


def draw_mask_overlay(
    rgb: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray | None = None,
    alpha: float = 0.48,
) -> np.ndarray:
    """Overlay TP (green), FP (red), FN (blue/yellow contour) or solid cyan mask cleanly."""
    vis = rgb.astype(np.float32).copy()
    if gt is None:
        color = np.array([0.0, 220.0, 120.0], dtype=np.float32)
        vis[pred] = vis[pred] * (1.0 - alpha) + color * alpha
    else:
        tp = np.logical_and(pred, gt)
        fp = np.logical_and(pred, ~gt)
        fn = np.logical_and(~pred, gt)
        vis[tp] = vis[tp] * (1.0 - alpha) + np.array([30.0, 215.0, 96.0], dtype=np.float32) * alpha
        vis[fp] = vis[fp] * (1.0 - 0.58) + np.array([240.0, 55.0, 55.0], dtype=np.float32) * 0.58
        vis[fn] = vis[fn] * (1.0 - 0.50) + np.array([50.0, 145.0, 255.0], dtype=np.float32) * 0.50
    out = np.clip(vis, 0, 255).astype(np.uint8)
    # Crisp white outline on predicted mask boundary
    cnts, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 2)
    return out


def draw_boxes_panel(rgb: np.ndarray, boxes_meta: List[Dict]) -> np.ndarray:
    """Draw SINet predicted boxes: green=single_instance, red=empty FP box, yellow=other."""
    vis = rgb.copy()
    thick = max(2, int(round(min(rgb.shape[:2]) / 180.0)))
    for b in boxes_meta:
        x1, y1, x2, y2 = [int(round(v)) for v in b["box"]]
        st = b.get("status", "single_instance")
        if st == "empty":
            color = (240, 45, 45)
        elif st == "single_instance":
            color = (30, 220, 90)
        else:
            color = (255, 200, 30)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
    return vis


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_panel_grid(
    panels: List[Tuple[str, np.ndarray]],
    suptitle: str,
    save_path: Path,
    tile_h: int = 340,
) -> None:
    """Compose a clean horizontal high-DPI comparison strip with header titles & legend."""
    resized = []
    for title, img in panels:
        h, w = img.shape[:2]
        tw = max(160, int(round(w * (tile_h / float(h)))))
        im_rs = cv2.resize(img, (tw, tile_h), interpolation=cv2.INTER_AREA)
        resized.append((title, im_rs))

    pad = 12
    top_banner = 56
    title_h = 34
    legend_h = 34
    total_w = pad + sum(im.shape[1] + pad for _, im in resized)
    total_h = top_banner + title_h + tile_h + legend_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    min_tw = min(im.shape[1] for _, im in resized)
    f_big = get_font(22)
    f_med = get_font(13 if min_tw < 290 else 16)
    f_sm = get_font(15)

    draw.text((pad, 14), suptitle, fill=(20, 24, 32), font=f_big)

    x_cur = pad
    for title, im in resized:
        w = im.shape[1]
        draw.text((x_cur + 2, top_banner + 6), title, fill=(30, 36, 46), font=f_med)
        canvas.paste(Image.fromarray(im), (x_cur, top_banner + title_h))
        draw.rectangle([x_cur, top_banner + title_h, x_cur + w - 1, top_banner + title_h + tile_h - 1], outline=(190, 196, 206), width=1)
        x_cur += w + pad

    # Legend bar at bottom
    y_leg = top_banner + title_h + tile_h + 8
    legend_text = "Overlay Legend:  Green = True Positive   |   Red = False Positive   |   Blue = Missed GT (FN)   |   Boxes: Green=Object, Red=Empty FP Box"
    draw.text((pad, y_leg), legend_text, fill=(70, 78, 90), font=f_sm)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path, quality=95)


@torch.no_grad()
def benchmark_end_to_end_latency(
    dev_rows: List[Dict],
    sinet_weights: str,
    sam_weights: str,
    ft_decoder_path: str,
    n_warmup: int = 10,
    n_measure: int = 100,
    tau_fb: float = 0.70,
) -> Dict:
    """Measure true warmed batch=1 end-to-end latency & peak VRAM (no cached embeddings)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sinet = SINetV2Wrapper(sinet_weights, device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    sam = sam_model_registry["vit_b"](checkpoint=sam_weights).to(device).eval()
    sam.mask_decoder.load_state_dict(torch.load(ft_decoder_path, map_location=device, weights_only=True))
    sam.eval()
    predictor = SamPredictor(sam)

    subset = dev_rows[: n_warmup + n_measure]
    t_sinet, t_sam_enc, t_sam_dec, t_total = [], [], [], []
    n_boxes_list = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for idx, row in enumerate(subset):
        rgb = load_rgb_image(row["img"])
        h, w = rgb.shape[:2]

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1) SINet-V2 forward + box extraction
        inp = sinet_tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
        s_logit = sinet.predict_logits(inp)
        s_prob = torch.sigmoid(F.interpolate(s_logit, size=(h, w), mode="bilinear", align_corners=False)[0, 0])
        s_mm = ((s_prob - s_prob.min()) / (s_prob.max() - s_prob.min() + 1e-8)).cpu().numpy()
        sinet_bin = s_mm >= 0.5
        comps = extract_connected_components(sinet_bin, min_area_ratio=0.0005, min_pixels=32)
        comps.sort(key=lambda c: int(c.sum()), reverse=True)
        comps = comps[:8]
        boxes = [mask_to_box_xyxy(c).tolist() for c in comps]

        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # 2) SAM ViT-B Image Encoder
        predictor.set_image(rgb)
        emb = predictor.get_image_embedding()

        if device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        # 3) SAM Mask Decoder (m=3) + IoU Fallback
        sam_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)
        iou_c = mask_iou(sam_bin, sinet_bin)
        _ = sinet_bin if iou_c < tau_fb else sam_bin

        if device == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        if idx >= n_warmup:
            t_sinet.append((t1 - t0) * 1000.0)
            t_sam_enc.append((t2 - t1) * 1000.0)
            t_sam_dec.append((t3 - t2) * 1000.0)
            t_total.append((t3 - t0) * 1000.0)
            n_boxes_list.append(len(boxes))

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device == "cuda" else 0.0

    def stats(xs: List[float]) -> Dict[str, float]:
        arr = np.array(xs, dtype=np.float64)
        return {
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "n_warmup": n_warmup,
        "n_measure": len(t_total),
        "mean_boxes_per_img": round(float(np.mean(n_boxes_list)), 2),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "sinet_v2_plus_boxes": stats(t_sinet),
        "sam_vit_b_image_encoder": stats(t_sam_enc),
        "sam_mask_decoder_m3_plus_fb": stats(t_sam_dec),
        "full_end_to_end": stats(t_total),
        "fps_end_to_end_median": round(1000.0 / float(np.median(t_total)), 2),
    }


@torch.no_grad()
def generate_ppt_visuals(
    dev_rows: List[Dict],
    sam_weights: str,
    runs_dir: Path,
    out_dir: Path,
    tau_fb: float = 0.70,
) -> Dict:
    """Auto-select 4 clear representative cases from NC4K-meta-dev and render high-res comparison panels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=sam_weights).to(device).eval()
    frozen_sd = {k: v.clone().cpu() for k, v in sam.mask_decoder.state_dict().items()}
    noempty_sd = torch.load(runs_dir / "jitter_gt_no_empty" / "best_decoder.pth", map_location=device, weights_only=True)
    real_sd = torch.load(runs_dir / "real_pred" / "best_decoder.pth", map_location=device, weights_only=True)

    # Scan meta_dev to score every image across all 3 decoders
    records = []
    for row in dev_rows:
        gt = load_binary_gt(row["gt"])
        h, w = row["h"], row["w"]
        sinet_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = [b["box"] for b in row["real_pred_boxes"]]
        n_empty = sum(1 for b in row["real_pred_boxes"] if b["status"] == "empty")
        n_pos = sum(1 for b in row["real_pred_boxes"] if b["status"] == "single_instance")

        sam.mask_decoder.load_state_dict(frozen_sd)
        frz_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)

        sam.mask_decoder.load_state_dict(noempty_sd)
        ne_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)

        sam.mask_decoder.load_state_dict(real_sd)
        rp_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)

        d_s = mask_dice(sinet_bin, gt)
        b_s = boundary_iou(sinet_bin, gt, 0.02)
        d_frz = mask_dice(frz_bin, gt)
        d_ne = mask_dice(ne_bin, gt)
        d_rp = mask_dice(rp_bin, gt)
        b_rp = boundary_iou(rp_bin, gt, 0.02)

        iou_rp = mask_iou(rp_bin, sinet_bin)
        rp_fb_bin = sinet_bin if iou_rp < tau_fb else rp_bin
        d_rp_fb = mask_dice(rp_fb_bin, gt)

        # Compute FP pixel counts on pure empty boxes specifically
        empty_fp_frz = empty_fp_ne = empty_fp_rp = 0
        for b in row["real_pred_boxes"]:
            if b["status"] == "empty":
                x1, y1, x2, y2 = [int(round(v)) for v in b["box"]]
                empty_fp_frz += int(frz_bin[y1:y2 + 1, x1:x2 + 1].sum())
                empty_fp_ne += int(ne_bin[y1:y2 + 1, x1:x2 + 1].sum())
                empty_fp_rp += int(rp_bin[y1:y2 + 1, x1:x2 + 1].sum())

        records.append({
            "row": row,
            "d_s": d_s, "b_s": b_s,
            "d_frz": d_frz, "d_ne": d_ne,
            "d_rp": d_rp, "b_rp": b_rp,
            "d_rp_fb": d_rp_fb, "iou_rp": iou_rp,
            "n_empty": n_empty, "n_pos": n_pos,
            "empty_fp_frz": empty_fp_frz, "empty_fp_ne": empty_fp_ne, "empty_fp_rp": empty_fp_rp,
        })

    # Select 4 distinct non-overlapping representative cases
    used_ids = set()

    # Case 1: Strong boundary refinement win (SINet localized well >= 0.70, Real-Pred boosts BIoU & Dice cleanly)
    cands_1 = [
        r for r in records
        if r["d_s"] >= 0.70 and r["d_rp"] - r["d_s"] >= 0.06 and r["b_rp"] - r["b_s"] >= 0.14 and r["d_rp"] >= r["d_frz"] + 0.01
    ]
    cands_1.sort(key=lambda r: (r["b_rp"] - r["b_s"]) + 1.5 * (r["d_rp"] - r["d_s"]), reverse=True)
    case1 = cands_1[0]
    used_ids.add(case1["row"]["id"])

    # Case 2: Empty-box hallucination eliminated! (Has >=1 pos box & >=1 empty box; Frozen & NoEmpty hallucinate heavily in empty box, Real-Pred outputs ~0!)
    cands_2 = [
        r for r in records
        if r["row"]["id"] not in used_ids
        and r["n_empty"] >= 1 and r["n_pos"] >= 1
        and r["empty_fp_ne"] >= 1500 and r["empty_fp_rp"] <= 100
        and r["d_rp"] - r["d_ne"] >= 0.04 and r["d_rp"] > r["d_s"]
    ]
    if not cands_2:
        cands_2 = [
            r for r in records
            if r["row"]["id"] not in used_ids and r["n_empty"] >= 1 and r["empty_fp_ne"] > 500 and r["empty_fp_rp"] < r["empty_fp_ne"] * 0.1
        ]
    cands_2.sort(key=lambda r: (r["d_rp"] - r["d_ne"]) + 0.5 * (r["d_rp"] - r["d_frz"]), reverse=True)
    case2 = cands_2[0]
    used_ids.add(case2["row"]["id"])

    # Case 3: Severe degradation cleanly blocked by Shared Fallback (tau=0.70)
    cands_3 = [
        r for r in records
        if r["row"]["id"] not in used_ids
        and r["d_s"] >= 0.65 and r["d_rp"] <= r["d_s"] - 0.12 and r["iou_rp"] < tau_fb
    ]
    cands_3.sort(key=lambda r: r["d_s"] - r["d_rp"], reverse=True)
    case3 = cands_3[0]
    used_ids.add(case3["row"]["id"])

    # Case 4: Honest upstream localization failure (SINet Dice < 0.25, downstream cannot rescue missed target)
    cands_4 = [
        r for r in records
        if r["row"]["id"] not in used_ids and 0.02 <= r["d_s"] <= 0.25 and r["d_rp"] <= 0.30 and len(r["row"]["real_pred_boxes"]) >= 1
    ]
    cands_4.sort(key=lambda r: abs(r["d_s"] - 0.12))
    case4 = cands_4[0]
    used_ids.add(case4["row"]["id"])

    # Case 5: End-to-end accepted win (PASSES SharedFB(0.70) with iou_rp >= 0.70, beats SINet & Frozen SAM cleanly!)
    cands_5 = [
        r for r in records
        if r["row"]["id"] not in used_ids
        and r["iou_rp"] >= tau_fb
        and r["d_rp"] - r["d_s"] >= 0.04 and r["b_rp"] - r["b_s"] >= 0.10
        and r["d_rp"] >= r["d_frz"] + 0.015
    ]
    if not cands_5:
        cands_5 = [
            r for r in records
            if r["row"]["id"] not in used_ids and r["iou_rp"] >= tau_fb and r["d_rp"] > r["d_s"] + 0.03
        ]
    cands_5.sort(key=lambda r: (r["b_rp"] - r["b_s"]) + 2.0 * (r["d_rp"] - r["d_s"]) + (0.15 if r["n_empty"] >= 1 and r["empty_fp_rp"] == 0 else 0.0), reverse=True)
    case5 = cands_5[0]
    used_ids.add(case5["row"]["id"])

    selected = [
        ("case1_boundary_refinement_win.png", "Case 1: Pre-Fallback Boundary Refinement Win (Reverted at tau=0.70, NC4K-meta-dev)", case1),
        ("case2_empty_box_fp_eliminated.png", "Case 2: Pre-Fallback Empty-Box FP Eliminated (Reverted at tau=0.70, NC4K-meta-dev)", case2),
        ("case3_fallback_prevents_degradation.png", "Case 3: Severe Degradation Safely Blocked by Shared Fallback (tau=0.70, NC4K-meta-dev)", case3),
        ("case4_upstream_localization_limit.png", "Case 4: Honest Failure Analysis — Upstream Localization Limit (NC4K-meta-dev)", case4),
        ("case5_refinement_accepted_by_fb.png", "Case 5: End-to-End Success — Refinement Accepted by Shared Fallback (IoU>=0.70, NC4K-meta-dev)", case5),
    ]

    summary_out = {}
    for fname, title_prefix, rec in selected:
        row = rec["row"]
        rgb = load_rgb_image(row["img"])
        gt = load_binary_gt(row["gt"])
        h, w = row["h"], row["w"]
        sinet_bin = np.asarray(Image.open(row["sinet_bin"]).convert("L")) > 127
        emb = torch.load(row["sam_emb"], map_location="cpu", weights_only=False)
        boxes = [b["box"] for b in row["real_pred_boxes"]]

        sam.mask_decoder.load_state_dict(frozen_sd)
        frz_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)
        sam.mask_decoder.load_state_dict(noempty_sd)
        ne_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)
        sam.mask_decoder.load_state_dict(real_sd)
        rp_bin, _, _ = decode_boxes_from_cached_embedding(sam, emb, (h, w), boxes, multimask_output=True)
        rp_fb_bin = sinet_bin if rec["iou_rp"] < tau_fb else rp_bin

        gt_vis = draw_mask_overlay(rgb, gt, gt=None, alpha=0.50)
        panels = [
            (f"Input + SINet Boxes ({len(boxes)})", draw_boxes_panel(rgb, row["real_pred_boxes"])),
            ("Ground Truth", gt_vis),
            (f"SINet-V2 (D={rec['d_s']:.3f}, B={rec['b_s']:.3f})", draw_mask_overlay(rgb, sinet_bin, gt)),
            (f"Frozen SAM (D={rec['d_frz']:.3f})", draw_mask_overlay(rgb, frz_bin, gt)),
            (f"Jitter-NoEmpty (D={rec['d_ne']:.3f})", draw_mask_overlay(rgb, ne_bin, gt)),
            (f"Real-Pred NoFB (D={rec['d_rp']:.3f}, B={rec['b_rp']:.3f})", draw_mask_overlay(rgb, rp_bin, gt)),
            (f"Real-Pred+FB (D={rec['d_rp_fb']:.3f})", draw_mask_overlay(rgb, rp_fb_bin, gt)),
        ]
        save_p = out_dir / fname
        make_panel_grid(panels, f"{title_prefix}  |  ID: {row['id']}", save_p)
        summary_out[fname] = {
            "id": row["id"],
            "sinet_dice": round(rec["d_s"], 4),
            "sinet_biou": round(rec["b_s"], 4),
            "frozen_dice": round(rec["d_frz"], 4),
            "jitter_no_empty_dice": round(rec["d_ne"], 4),
            "real_pred_dice": round(rec["d_rp"], 4),
            "real_pred_biou": round(rec["b_rp"], 4),
            "real_pred_fb_dice": round(rec["d_rp_fb"], 4),
            "iou_vs_sinet": round(rec["iou_rp"], 4),
            "empty_fp_pixels": {
                "frozen": rec["empty_fp_frz"],
                "jitter_no_empty": rec["empty_fp_ne"],
                "real_pred": rec["empty_fp_rp"],
            },
            "path": str(save_p),
        }
        print(f"[VISUAL] Saved {save_p} (ID={row['id']})")

    return summary_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--sinet_weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "ppt_visuals"))
    parser.add_argument("--skip_latency", action="store_true")
    parser.add_argument("--skip_visuals", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_rows = json.loads((Path(args.cache_root) / "prompts_meta_dev.json").read_text(encoding="utf-8"))

    summary_path = out_dir / "benchmark_and_visuals_summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if not args.skip_latency:
        print("[BENCH] Running warmed batch=1 end-to-end latency & peak VRAM benchmark (10 warmup + 100 imgs)...", flush=True)
        lat = benchmark_end_to_end_latency(
            dev_rows,
            args.sinet_weights,
            args.sam_weights,
            str(Path(args.runs_dir) / "real_pred" / "best_decoder.pth"),
        )
        report["latency_benchmark"] = lat
        print(json.dumps(lat, indent=2), flush=True)

    if not args.skip_visuals:
        print("[VISUAL] Selecting & rendering 5 representative PPT figures from NC4K-meta-dev...", flush=True)
        vis = generate_ppt_visuals(dev_rows, args.sam_weights, Path(args.runs_dir), out_dir)
        report["ppt_visuals"] = vis

    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved summary to {summary_path}")


if __name__ == "__main__":
    main()

"""100-image SAM ViT-B empirical benchmark on unseen NC4K-meta-dev:
1. Real SAM ViT-B image encoder throughput & peak VRAM (FP32 & FP16).
2. Real SAM Mask Decoder fine-tuning step speed & peak VRAM (from cached embeddings, BS=8 & BS=16).
3. Three-column diagnostic (+ Box+Points & fallback guard audit):
   - Col 1: SINet-V2 (official upstream PIL Resize + FP32 + min-max >= 0.5)
   - Col 2: GT Instance Boxes -> Frozen SAM ViT-B (multimask False & True)
   - Col 3: SINet Multi-Component Pred Boxes -> Frozen SAM ViT-B (multimask False & True)
   - Col 4: SINet Pred Boxes + Pos/Neg Points -> Frozen SAM ViT-B
4. Real prompt error anatomy (FP boxes, partial boxes, merged multi-obj boxes, missed GTs).
5. Whole-image Dice/IoU + Boundary IoU (2% diag) + Boundary F1 (1% diag) + 1% narrow-band oracle.
"""
from __future__ import annotations
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from segment_anything import SamPredictor, sam_model_registry
from src.datasets import load_binary_gt, load_instance_map, load_rgb_image, make_or_load_nc4k_splits
from src.metrics_and_matching import extract_connected_components, extract_gt_instances, mask_dice, mask_iou
from src.model_wrapper import SINetV2Wrapper


def mask_to_box_xyxy(mask: np.ndarray) -> np.ndarray:
    """Return [x1, y1, x2, y2] tight bounding box of a boolean mask."""
    ys, xs = np.where(mask)
    return np.array([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], dtype=np.float32)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Boundary IoU (2% diag interior band using elliptical kernel; fixed across all internal comparisons.
    Note: official boundary-iou-api uses iterative 3x3 square erosion if matching external table absolutes.)
    """
    h, w = gt.shape
    d = max(1, int(round(dilation_ratio * math.hypot(h, w))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))

    g_u8 = gt.astype(np.uint8)
    p_u8 = pred.astype(np.uint8)
    # Pad by 1 so image-edge pixels are treated as exterior for erosion
    g_pad = cv2.copyMakeBorder(g_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    p_pad = cv2.copyMakeBorder(p_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    g_er = cv2.erode(g_pad, kernel, iterations=1)[1:-1, 1:-1]
    p_er = cv2.erode(p_pad, kernel, iterations=1)[1:-1, 1:-1]

    g_band = (g_u8 - g_er) > 0
    p_band = (p_u8 - p_er) > 0
    union = int(np.logical_or(g_band, p_band).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(g_band, p_band).sum())
    return float(inter) / float(union)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol_ratio: float = 0.01) -> float:
    """Boundary F1 with tolerance radius tol_ratio * diag."""
    h, w = gt.shape
    r = max(1, int(round(tol_ratio * math.hypot(h, w))))
    k3 = np.ones((3, 3), np.uint8)
    kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    g_u8 = gt.astype(np.uint8)
    p_u8 = pred.astype(np.uint8)
    g_b = (g_u8 - cv2.erode(cv2.copyMakeBorder(g_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), k3)[1:-1, 1:-1]) > 0
    p_b = (p_u8 - cv2.erode(cv2.copyMakeBorder(p_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), k3)[1:-1, 1:-1]) > 0

    n_g = int(g_b.sum())
    n_p = int(p_b.sum())
    if n_g == 0 and n_p == 0:
        return 1.0
    if n_g == 0 or n_p == 0:
        return 0.0

    g_dil = cv2.dilate(g_b.astype(np.uint8), kr) > 0
    p_dil = cv2.dilate(p_b.astype(np.uint8), kr) > 0
    prec = float(np.logical_and(p_b, g_dil).sum()) / float(n_p)
    rec = float(np.logical_and(g_b, p_dil).sum()) / float(n_g)
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def narrow_band_oracle_dice(pred: np.ndarray, gt: np.ndarray, radius_ratio: float = 0.01) -> float:
    """Fix only pixels within radius_ratio * diag of pred's boundary using GT."""
    h, w = gt.shape
    r = max(1, int(round(radius_ratio * math.hypot(h, w))))
    k3 = np.ones((3, 3), np.uint8)
    kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    p_u8 = pred.astype(np.uint8)
    p_edge = (cv2.dilate(p_u8, k3) - cv2.erode(p_u8, k3)) > 0
    band = cv2.dilate(p_edge.astype(np.uint8), kr) > 0
    fixed = pred.copy()
    fixed[band] = gt[band]
    return mask_dice(fixed, gt)


def predict_sam_from_boxes(
    predictor: SamPredictor,
    boxes_xyxy: List[np.ndarray],
    img_shape: Tuple[int, int],
    multimask: bool = False,
) -> Tuple[np.ndarray, float]:
    """Run SAM decoder on a list of boxes and union masks; return (union_mask, mean_pred_iou)."""
    h, w = img_shape
    if not boxes_xyxy:
        return np.zeros((h, w), dtype=bool), 0.0
    boxes_t = torch.tensor(np.stack(boxes_xyxy, axis=0), dtype=torch.float32, device=predictor.device)
    transformed = predictor.transform.apply_boxes_torch(boxes_t, (h, w))
    masks, scores, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed,
        multimask_output=multimask,
    )
    # masks: (N, M, H, W), scores: (N, M)
    if multimask:
        best_idx = scores.argmax(dim=1)  # (N,)
        chosen = masks[torch.arange(len(boxes_xyxy), device=masks.device), best_idx]
        chosen_scores = scores[torch.arange(len(boxes_xyxy), device=scores.device), best_idx]
    else:
        chosen = masks[:, 0]
        chosen_scores = scores[:, 0]
    union_mask = chosen.any(dim=0).cpu().numpy()
    return union_mask, float(chosen_scores.mean().item())


def predict_sam_box_and_points(
    predictor: SamPredictor,
    comps: List[np.ndarray],
    prob_map: np.ndarray,
    img_shape: Tuple[int, int],
    multimask: bool = False,
) -> np.ndarray:
    """For each SINet component, build box + 1 distance-transform positive point + up to 2 low-prob negative points."""
    h, w = img_shape
    if not comps:
        return np.zeros((h, w), dtype=bool)
    union = np.zeros((h, w), dtype=bool)
    for comp in comps:
        box = mask_to_box_xyxy(comp)
        x1, y1, x2, y2 = [int(v) for v in box]
        # Positive point: distance transform maximum inside component
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
        py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
        pts = [[px, py]]
        lbls = [1]

        # Negative points: lowest-prob pixels inside box (prob < 0.1)
        box_mask = np.zeros((h, w), dtype=bool)
        box_mask[y1 : y2 + 1, x1 : x2 + 1] = True
        neg_cand = np.argwhere(box_mask & (prob_map < 0.1))
        if len(neg_cand) >= 2:
            # Deterministic 2 farthest-apart or quantile picks
            idxs = [len(neg_cand) // 4, (3 * len(neg_cand)) // 4]
            for idx in idxs:
                ny, nx = neg_cand[idx]
                pts.append([int(nx), int(ny)])
                lbls.append(0)

        masks, scores, _ = predictor.predict(
            point_coords=np.array(pts, dtype=np.float32),
            point_labels=np.array(lbls, dtype=np.int32),
            box=box[None, :],
            multimask_output=multimask,
        )
        best_i = int(np.argmax(scores)) if multimask else 0
        union |= masks[best_i].astype(bool)
    return union


def benchmark_decoder_training(sam_model, device: str) -> Dict[str, dict]:
    """Measure real peak VRAM and ms/step for SAM Mask Decoder fine-tuning from cached FP16 embeddings."""
    results = {}
    # Freeze image encoder and prompt encoder (or keep prompt encoder frozen, tune mask_decoder)
    for p in sam_model.image_encoder.parameters():
        p.requires_grad = False
    for p in sam_model.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam_model.mask_decoder.parameters():
        p.requires_grad = True

    n_train_params = sum(p.numel() for p in sam_model.mask_decoder.parameters() if p.requires_grad)

    for bs in [8, 16]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        opt = torch.optim.AdamW(sam_model.mask_decoder.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")

        # Synthetic batch matching real cached FP16 embeddings (B, 256, 64, 64) + 2 boxes/img + (B, 2, 256, 256) GT
        emb = torch.randn(bs, 256, 64, 64, dtype=torch.float16, device=device)
        boxes_2 = torch.tensor([[100.0, 100.0, 500.0, 500.0], [400.0, 300.0, 800.0, 750.0]], device=device)
        gt_256 = (torch.rand(bs, 2, 1, 256, 256, device=device) > 0.7).float()
        image_pe = sam_model.prompt_encoder.get_dense_pe()

        def run_step():
            opt.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for bi in range(bs):
                    sparse_e, dense_e = sam_model.prompt_encoder(points=None, boxes=boxes_2, masks=None)
                    low_res_masks, iou_preds = sam_model.mask_decoder(
                        image_embeddings=emb[bi : bi + 1],
                        image_pe=image_pe,
                        sparse_prompt_embeddings=sparse_e,
                        dense_prompt_embeddings=dense_e,
                        multimask_output=False,
                    )
                    tgt = gt_256[bi]
                    bce = F.binary_cross_entropy_with_logits(low_res_masks, tgt)
                    prob = torch.sigmoid(low_res_masks)
                    inter = (prob * tgt).sum(dim=(1, 2, 3))
                    denom = prob.sum(dim=(1, 2, 3)) + tgt.sum(dim=(1, 2, 3))
                    dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
                    real_iou = (inter / (denom - inter + 1e-6)).detach()
                    iou_loss = F.mse_loss(iou_preds.squeeze(1), real_iou)
                    total_loss = total_loss + (bce + dice + 0.1 * iou_loss) / bs
            scaler.scale(total_loss).backward()
            scaler.step(opt)
            scaler.update()

        # Warmup 5 steps
        for _ in range(5):
            run_step()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_iters = 20
        for _ in range(n_iters):
            run_step()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        est_epoch_s = (2500.0 / bs) * (elapsed_ms / 1000.0)
        results[f"bs_{bs}"] = {
            "trainable_params": n_train_params,
            "ms_per_step": round(elapsed_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "est_sec_per_epoch_2500imgs_compute_only": round(est_epoch_s, 1),
        }
    # Restore eval mode
    sam_model.eval()
    return results


def main():
    out_dir = ROOT / "results" / "sam_100_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Deterministic random sample of 100 images from NC4K-meta-dev (NOT filename-sorted first 100!)
    splits = make_or_load_nc4k_splits(ROOT / "data" / "NC4K", ROOT / "data" / "nc4k_splits.json")
    dev_all = list(splits["meta_dev"])
    rng = random.Random(42)
    rng.shuffle(dev_all)
    sample_100 = dev_all[:100]
    with open(out_dir / "sample_100_ids.json", "w", encoding="utf-8") as f:
        json.dump([r["id"] for r in sample_100], f, indent=2)

    # Load SINet-V2 with exact upstream PIL Resize preprocessing
    sinet = SINetV2Wrapper(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth", device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Load SAM ViT-B
    sam_ckpt = ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"
    sam = sam_model_registry["vit_b"](checkpoint=str(sam_ckpt)).to(device).eval()
    predictor = SamPredictor(sam)

    # 1) Measure SAM ViT-B encoder speed (FP32 official vs FP16 autocast) with 5-image warmup
    enc_times_fp32 = []
    enc_times_fp16 = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for idx, rec in enumerate(sample_100[:25]):
            rgb = load_rgb_image(rec["img"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            predictor.set_image(rgb)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if idx >= 5:
                enc_times_fp32.append(dt)
    peak_enc_fp32_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for idx, rec in enumerate(sample_100[:25]):
            rgb = load_rgb_image(rec["img"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                predictor.set_image(rgb)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if idx >= 5:
                enc_times_fp16.append(dt)
    peak_enc_fp16_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # 2) Run full 100-image 3-column + Box+Pts diagnostic (FP32 official SAM + official SINet-V2)
    methods = [
        "sinet_upstream",
        "oracle_1pct_band",
        "gt_box_sam_m1",
        "gt_box_sam_m3",
        "pred_box_sam_m1",
        "pred_box_sam_m3",
        "pred_box_pts_sam_m1",
    ]
    metrics_store = {m: {"dice": [], "iou": [], "biou": [], "bf1": []} for m in methods}
    fallback_taus = [0.3, 0.5, 0.7]
    fb_store = {
        tau: {"dice": [], "biou": [], "bf1": [], "deg_blocked": 0, "imp_blocked": 0, "tie_reverted": 0, "total_reverted": 0}
        for tau in fallback_taus
    }

    prompt_stats = {
        "n_imgs": 0,
        "n_single_imgs": 0,
        "n_multi_imgs": 0,
        "n_gt_instances": 0,
        "n_pred_boxes": 0,
        "n_empty_pred_imgs": 0,
        "n_true_empty_boxes": 0,       # STRICT: zero GT foreground pixels inside box (true empty negative!)
        "n_low_cov_with_fg_boxes": 0,  # box has >0 GT pixels, but <5% of every individual GT instance (e.g. limb/part)
        "n_partial_boxes": 0,          # pred box covers 5%-50% of its matched GT
        "n_merged_boxes": 0,           # 1 pred box covers >= 20% of >= 2 distinct GTs
        "n_missed_gt": 0,              # GT has < 10% pixels inside ANY pred box
    }
    per_img_rows = []
    full_enc_times = []

    with torch.inference_mode():
        for rec in tqdm(sample_100, desc="Running 100-image SAM 3-column benchmark"):
            rgb = load_rgb_image(rec["img"])
            gt_union = load_binary_gt(rec["gt"])
            h, w = gt_union.shape
            inst_map = load_instance_map(rec["inst"])
            if inst_map.shape[:2] != (h, w):
                inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_instances = extract_gt_instances(inst_map)
            n_gt = len(gt_instances)
            prompt_stats["n_imgs"] += 1
            prompt_stats["n_gt_instances"] += n_gt
            if n_gt >= 2:
                prompt_stats["n_multi_imgs"] += 1
            else:
                prompt_stats["n_single_imgs"] += 1

            # Col 1: Official upstream SINet-V2
            inp = sinet_tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
            s_logit = sinet.predict_logits(inp)
            s_prob = torch.sigmoid(F.interpolate(s_logit, size=(h, w), mode="bilinear", align_corners=False)[0, 0])
            s_mm = ((s_prob - s_prob.min()) / (s_prob.max() - s_prob.min() + 1e-8)).cpu().numpy()
            sinet_bin = s_mm >= 0.5

            # Extract per-component predicted boxes (up to 8, sorted by area desc)
            pred_comps = extract_connected_components(sinet_bin, min_area_ratio=0.0005, min_pixels=32)
            pred_comps.sort(key=lambda c: int(c.sum()), reverse=True)
            pred_comps = pred_comps[:8]
            pred_boxes = [mask_to_box_xyxy(c) for c in pred_comps]
            gt_boxes = [mask_to_box_xyxy(g) for g in gt_instances]

            if not pred_boxes:
                prompt_stats["n_empty_pred_imgs"] += 1
            prompt_stats["n_pred_boxes"] += len(pred_boxes)

            # Prompt error anatomy
            gt_covered_any = [False] * n_gt
            for box in pred_boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                b_mask = np.zeros((h, w), dtype=bool)
                b_mask[y1 : y2 + 1, x1 : x2 + 1] = True
                gt_covs = [float(np.logical_and(b_mask, g).sum()) / max(1, int(g.sum())) for g in gt_instances]
                box_gt_ious = [mask_iou(b_mask, g) for g in gt_instances]
                for j, cov in enumerate(gt_covs):
                    if cov >= 0.10:
                        gt_covered_any[j] = True
                fg_pixels_in_box = int(gt_union[y1 : y2 + 1, x1 : x2 + 1].sum())
                if fg_pixels_in_box == 0:
                    prompt_stats["n_true_empty_boxes"] += 1
                elif max(box_gt_ious, default=0.0) < 0.05 and max(gt_covs, default=0.0) < 0.05:
                    prompt_stats["n_low_cov_with_fg_boxes"] += 1
                else:
                    n_hit_gts = sum(1 for cov in gt_covs if cov >= 0.20)
                    if n_hit_gts >= 2:
                        prompt_stats["n_merged_boxes"] += 1
                    best_cov = max(gt_covs, default=0.0)
                    if 0.05 <= best_cov < 0.50:
                        prompt_stats["n_partial_boxes"] += 1
            prompt_stats["n_missed_gt"] += sum(1 for ok in gt_covered_any if not ok)

            # Encode image once with SAM ViT-B
            t_e0 = time.perf_counter()
            predictor.set_image(rgb)
            torch.cuda.synchronize()
            full_enc_times.append((time.perf_counter() - t_e0) * 1000.0)

            gt_sam_m1, _ = predict_sam_from_boxes(predictor, gt_boxes, (h, w), multimask=False)
            gt_sam_m3, _ = predict_sam_from_boxes(predictor, gt_boxes, (h, w), multimask=True)
            pr_sam_m1, pr_iou_m1 = predict_sam_from_boxes(predictor, pred_boxes, (h, w), multimask=False)
            pr_sam_m3, pr_iou_m3 = predict_sam_from_boxes(predictor, pred_boxes, (h, w), multimask=True)
            pr_sam_pts = predict_sam_box_and_points(predictor, pred_comps, s_mm, (h, w), multimask=False)

            masks_map = {
                "sinet_upstream": sinet_bin,
                "gt_box_sam_m1": gt_sam_m1,
                "gt_box_sam_m3": gt_sam_m3,
                "pred_box_sam_m1": pr_sam_m1,
                "pred_box_sam_m3": pr_sam_m3,
                "pred_box_pts_sam_m1": pr_sam_pts,
            }

            d_sinet = mask_dice(sinet_bin, gt_union)
            d_oracle = narrow_band_oracle_dice(sinet_bin, gt_union, 0.01)
            metrics_store["oracle_1pct_band"]["dice"].append(d_oracle)
            metrics_store["oracle_1pct_band"]["iou"].append(0.0)
            metrics_store["oracle_1pct_band"]["biou"].append(0.0)
            metrics_store["oracle_1pct_band"]["bf1"].append(0.0)

            row = {"id": rec["id"], "n_gt": n_gt, "n_pred_boxes": len(pred_boxes)}
            for m, m_bin in masks_map.items():
                d = mask_dice(m_bin, gt_union)
                io = mask_iou(m_bin, gt_union)
                bi = boundary_iou(m_bin, gt_union, 0.02)
                bf = boundary_f1(m_bin, gt_union, 0.01)
                metrics_store[m]["dice"].append(d)
                metrics_store[m]["iou"].append(io)
                metrics_store[m]["biou"].append(bi)
                metrics_store[m]["bf1"].append(bf)
                row[m + "_dice"] = round(d, 5)
                row[m + "_iou"] = round(io, 5)
                row[m + "_biou"] = round(bi, 5)
                row[m + "_bf1"] = round(bf, 5)

            # Save pairwise mask consistency IoU(SAM, SINet) so any fallback threshold can be re-evaluated offline
            iou_m1_sinet = mask_iou(pr_sam_m1, sinet_bin)
            iou_m3_sinet = mask_iou(pr_sam_m3, sinet_bin)
            row["iou_pred_sam_m1_vs_sinet"] = round(iou_m1_sinet, 5)
            row["iou_pred_sam_m3_vs_sinet"] = round(iou_m3_sinet, 5)
            row["pred_sam_m3_mean_pred_iou"] = round(pr_iou_m3, 5)

            # Fallback guard audit on pred_box_sam_m3 (primary frozen baseline: revert to sinet_bin if IoU(SAM, SINet) < tau)
            d_pr = row["pred_box_sam_m3_dice"]
            for tau in fallback_taus:
                reverted = iou_m3_sinet < tau
                if reverted:
                    fb_store[tau]["total_reverted"] += 1
                    if d_pr < d_sinet - 1e-4:
                        fb_store[tau]["deg_blocked"] += 1
                    elif d_pr > d_sinet + 1e-4:
                        fb_store[tau]["imp_blocked"] += 1
                    else:
                        fb_store[tau]["tie_reverted"] += 1
                    fb_mask = sinet_bin
                else:
                    fb_mask = pr_sam_m3
                fb_d = mask_dice(fb_mask, gt_union)
                fb_bi = boundary_iou(fb_mask, gt_union, 0.02)
                fb_bf = boundary_f1(fb_mask, gt_union, 0.01)
                fb_store[tau]["dice"].append(fb_d)
                fb_store[tau]["biou"].append(fb_bi)
                fb_store[tau]["bf1"].append(fb_bf)
                if abs(tau - 0.7) < 1e-9:
                    row["fb_m3_tau07_reverted"] = bool(reverted)
                    row["fb_m3_tau07_dice"] = round(fb_d, 5)
                    row["fb_m3_tau07_biou"] = round(fb_bi, 5)
                    row["fb_m3_tau07_bf1"] = round(fb_bf, 5)

            per_img_rows.append(row)

    # 3) Real SAM Mask Decoder training step benchmark (BS=8 & BS=16)
    train_bench = benchmark_decoder_training(sam, device)

    # Summarize everything cleanly
    lines = []
    lines.append("=" * 96)
    lines.append(f"SAM ViT-B 100-IMAGE EMPIRICAL BENCHMARK (Random Seed=42 from NC4K-meta-dev)")
    lines.append(f"Sample: {prompt_stats['n_imgs']} imgs ({prompt_stats['n_single_imgs']} single-obj, {prompt_stats['n_multi_imgs']} multi-obj), {prompt_stats['n_gt_instances']} GT instances")
    lines.append("=" * 96)

    lines.append("\n[1] REAL HARDWARE THROUGHPUT & PEAK VRAM (RTX 4060 Laptop 8GB)")
    lines.append(f"  SAM ViT-B Encoder FP32 (20 warmed imgs): median={np.median(enc_times_fp32):.1f} ms/img, P95={np.percentile(enc_times_fp32,95):.1f} ms, Peak VRAM={peak_enc_fp32_mb:.1f} MB | est 2,500 imgs = {2500*np.mean(enc_times_fp32)/60000:.1f} min")
    lines.append(f"  SAM ViT-B Encoder FP16 (20 warmed imgs): median={np.median(enc_times_fp16):.1f} ms/img, P95={np.percentile(enc_times_fp16,95):.1f} ms, Peak VRAM={peak_enc_fp16_mb:.1f} MB | est 2,500 imgs = {2500*np.mean(enc_times_fp16)/60000:.1f} min")
    lines.append(f"  SAM ViT-B Encoder FP32 (all 100 imgs):   median={np.median(full_enc_times):.1f} ms/img, P95={np.percentile(full_enc_times,95):.1f} ms")
    for k, v in train_bench.items():
        lines.append(f"  SAM Mask Decoder Train ({k}, {v['trainable_params']:,} params, FP16): {v['ms_per_step']:.2f} ms/step | Peak VRAM={v['peak_vram_mb']:.1f} MB | est compute/epoch(2500 imgs)={v['est_sec_per_epoch_2500imgs_compute_only']:.1f}s")

    lines.append("\n[2] REAL SINet-V2 MULTI-COMPONENT PROMPT ERROR ANATOMY (100 imgs, max 8 boxes/img)")
    lines.append(f"  Total GT instances: {prompt_stats['n_gt_instances']} | Total Pred Boxes: {prompt_stats['n_pred_boxes']} | Empty-pred imgs: {prompt_stats['n_empty_pred_imgs']}")
    lines.append(f"  True empty-background boxes (0 GT pixels): {prompt_stats['n_true_empty_boxes']} ({100*prompt_stats['n_true_empty_boxes']/max(1,prompt_stats['n_pred_boxes']):.1f}% of boxes)")
    lines.append(f"  Low-coverage boxes WITH real GT pixels:    {prompt_stats['n_low_cov_with_fg_boxes']} ({100*prompt_stats['n_low_cov_with_fg_boxes']/max(1,prompt_stats['n_pred_boxes']):.1f}% of boxes — DO NOT label as zero!)")
    lines.append(f"  Partial/truncated boxes (5%-50% GT cov):   {prompt_stats['n_partial_boxes']} ({100*prompt_stats['n_partial_boxes']/max(1,prompt_stats['n_pred_boxes']):.1f}% of boxes)")
    lines.append(f"  Merged multi-obj boxes (>=2 GTs >=20%):    {prompt_stats['n_merged_boxes']}")
    lines.append(f"  Missed GT instances (<10% inside any box): {prompt_stats['n_missed_gt']}/{prompt_stats['n_gt_instances']} ({100*prompt_stats['n_missed_gt']/max(1,prompt_stats['n_gt_instances']):.1f}%)")

    lines.append("\n[3] THREE-COLUMN (+ VARIANTS) SEGMENTATION & BOUNDARY BENCHMARK (N=100)")
    base_d = float(np.mean(metrics_store["sinet_upstream"]["dice"]))
    base_b = float(np.mean(metrics_store["sinet_upstream"]["biou"]))
    lines.append(f"  {'Method':26s} | {'Dice':>7s} ({'dDice':>7s}) | {'IoU':>7s} | {'BIoU(2%)':>8s} ({'dBIoU':>7s}) | {'BF1(1%)':>7s} | Imp/Deg vs SINet")
    lines.append("  " + "-" * 92)
    s_dices = np.array(metrics_store["sinet_upstream"]["dice"])
    for m in methods:
        d = float(np.mean(metrics_store[m]["dice"]))
        io = float(np.mean(metrics_store[m]["iou"]))
        bi = float(np.mean(metrics_store[m]["biou"]))
        bf = float(np.mean(metrics_store[m]["bf1"]))
        if m == "oracle_1pct_band":
            lines.append(f"  {m:26s} | {d:7.4f} ({d-base_d:+7.4f}) |     --- |      --- (    ---) |     --- | (GT narrow-band ceiling)")
        else:
            md = np.array(metrics_store[m]["dice"])
            n_imp = int((md > s_dices + 1e-4).sum())
            n_deg = int((md < s_dices - 1e-4).sum())
            lines.append(f"  {m:26s} | {d:7.4f} ({d-base_d:+7.4f}) | {io:7.4f} | {bi:8.4f} ({bi-base_b:+7.4f}) | {bf:7.4f} | +{n_imp:2d} / -{n_deg:2d}")

    # Split by SINet difficulty: good first-round (Dice >= 0.5) vs hard (Dice < 0.5)
    good_idx = [i for i, r in enumerate(per_img_rows) if r["sinet_upstream_dice"] >= 0.5]
    hard_idx = [i for i, r in enumerate(per_img_rows) if r["sinet_upstream_dice"] < 0.5]
    lines.append(f"\n[4] STRATIFIED BY FIRST-ROUND SINet QUALITY (Good Dice>=0.5: n={len(good_idx)}, Hard Dice<0.5: n={len(hard_idx)})")
    for grp_name, idxs in [("Good (Dice>=0.5)", good_idx), ("Hard (Dice<0.5)", hard_idx)]:
        if not idxs:
            continue
        sd = np.mean([metrics_store["sinet_upstream"]["dice"][i] for i in idxs])
        gd = np.mean([metrics_store["gt_box_sam_m1"]["dice"][i] for i in idxs])
        pd1 = np.mean([metrics_store["pred_box_sam_m1"]["dice"][i] for i in idxs])
        pd3 = np.mean([metrics_store["pred_box_sam_m3"]["dice"][i] for i in idxs])
        pp = np.mean([metrics_store["pred_box_pts_sam_m1"]["dice"][i] for i in idxs])
        sb = np.mean([metrics_store["sinet_upstream"]["biou"][i] for i in idxs])
        gb = np.mean([metrics_store["gt_box_sam_m1"]["biou"][i] for i in idxs])
        pb1 = np.mean([metrics_store["pred_box_sam_m1"]["biou"][i] for i in idxs])
        lines.append(
            f"  {grp_name:18s} | Dice: SINet={sd:.4f}, GT-SAM={gd:.4f}, PredBox-m1={pd1:.4f}, PredBox-m3={pd3:.4f}, Box+Pts={pp:.4f} | "
            f"BIoU: SINet={sb:.4f}, GT-SAM={gb:.4f}, PredBox-m1={pb1:.4f}"
        )

    lines.append("\n[5] FALLBACK GUARD AUDIT ON PredBox-SAM (m3): Revert to SINet if IoU(SAM, SINet) < tau")
    base_bf = float(np.mean(metrics_store["sinet_upstream"]["bf1"]))
    for tau in fallback_taus:
        fb = fb_store[tau]
        fd = float(np.mean(fb["dice"]))
        fbi = float(np.mean(fb["biou"]))
        fbf = float(np.mean(fb["bf1"]))
        lines.append(
            f"  tau={tau:.1f} | Dice={fd:.4f} ({fd-base_d:+.4f}) | BIoU={fbi:.4f} ({fbi-base_b:+.4f}) | BF1={fbf:.4f} ({fbf-base_bf:+.4f}) | "
            f"Reverted={fb['total_reverted']:2d} (Deg blocked={fb['deg_blocked']:2d}, Imp blocked={fb['imp_blocked']:2d}, Tie={fb['tie_reverted']:2d})"
        )

    text = "\n".join(lines)
    print(text)
    (out_dir / "sam_100_report.txt").write_text(text + "\n", encoding="utf-8")
    with open(out_dir / "sam_100_details.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "prompt_stats": prompt_stats,
                "train_bench": train_bench,
                "enc_fp32_median_ms": float(np.median(enc_times_fp32)),
                "enc_fp16_median_ms": float(np.median(enc_times_fp16)),
                "peak_enc_fp32_mb": round(peak_enc_fp32_mb, 1),
                "peak_enc_fp16_mb": round(peak_enc_fp16_mb, 1),
                "per_img": per_img_rows,
            },
            f,
            indent=2,
        )
    print(f"\n[SAVED] {out_dir / 'sam_100_report.txt'}")


if __name__ == "__main__":
    main()

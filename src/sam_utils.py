"""Shared SAM ViT-B decoding, aspect-ratio-safe 256x256 loss, and boundary metric utilities."""
from __future__ import annotations
import math
from typing import List, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from segment_anything.utils.transforms import ResizeLongestSide


SAM_TRANSFORM = ResizeLongestSide(1024)


def mask_to_box_xyxy(mask: np.ndarray) -> np.ndarray:
    """Return tight [x1, y1, x2, y2] float32 bounding box of a boolean mask."""
    ys, xs = np.where(mask)
    return np.array([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], dtype=np.float32)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Boundary IoU (2% diag interior band using elliptical kernel; fixed internally across all runs)."""
    h, w = gt.shape
    d = max(1, int(round(dilation_ratio * math.hypot(h, w))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))

    g_u8 = gt.astype(np.uint8)
    p_u8 = pred.astype(np.uint8)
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


def get_valid_256_shape(orig_h: int, orig_w: int) -> Tuple[int, int]:
    """Return unpadded (h256, w256) inside SAM's 256x256 top-left padded low-res mask space."""
    in_h, in_w = SAM_TRANSFORM.get_preprocess_shape(orig_h, orig_w, 1024)
    h256 = max(1, min(256, int(round(in_h / 4.0))))
    w256 = max(1, min(256, int(round(in_w / 4.0))))
    return h256, w256


@torch.no_grad()
def decode_boxes_from_cached_embedding(
    sam_model,
    image_embedding: torch.Tensor,
    orig_hw: Tuple[int, int],
    boxes_xyxy: List[List[float]] | np.ndarray,
    multimask_output: bool = True,
    min_pred_iou: float = -1.0,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Decode box prompts from a cached (1, 256, 64, 64) SAM embedding identically to SamPredictor.

    Returns:
      - union_mask: (H, W) bool mask (OR of all accepted boxes with best_pred_iou >= min_pred_iou)
      - union_prob: (H, W) float32 probability map (elementwise max prob across accepted boxes, for COD metrics)
      - box_best_ious: list of chosen predicted IoU score for each input box
    """
    h, w = orig_hw
    device = next(sam_model.mask_decoder.parameters()).device
    if len(boxes_xyxy) == 0:
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.float32), []

    boxes_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=device)
    if boxes_t.ndim == 1:
        boxes_t = boxes_t.unsqueeze(0)
    transformed_boxes = SAM_TRANSFORM.apply_boxes_torch(boxes_t, (h, w))
    input_size = SAM_TRANSFORM.get_preprocess_shape(h, w, 1024)

    emb = image_embedding.to(device=device, dtype=torch.float32)
    if emb.ndim == 3:
        emb = emb.unsqueeze(0)

    sparse_e, dense_e = sam_model.prompt_encoder(points=None, boxes=transformed_boxes, masks=None)
    low_res_masks, iou_preds = sam_model.mask_decoder(
        image_embeddings=emb,
        image_pe=sam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_e,
        dense_prompt_embeddings=dense_e,
        multimask_output=multimask_output,
    )
    # Postprocess logits back to exact original (H, W) matching SamPredictor.predict_torch
    upscaled_logits = sam_model.postprocess_masks(low_res_masks, input_size=input_size, original_size=(h, w))

    n_b = upscaled_logits.shape[0]
    if multimask_output:
        best_idx = iou_preds.argmax(dim=1)  # (N,)
        chosen_logits = upscaled_logits[torch.arange(n_b, device=device), best_idx]  # (N, H, W)
        chosen_ious = iou_preds[torch.arange(n_b, device=device), best_idx]          # (N,)
    else:
        chosen_logits = upscaled_logits[:, 0]
        chosen_ious = iou_preds[:, 0]

    box_best_ious = [float(v) for v in chosen_ious.cpu().tolist()]
    keep = chosen_ious >= min_pred_iou
    if not bool(keep.any()):
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.float32), box_best_ious

    kept_logits = chosen_logits[keep]
    union_mask = (kept_logits > sam_model.mask_threshold).any(dim=0).cpu().numpy()
    union_prob = torch.sigmoid(kept_logits.amax(dim=0)).cpu().numpy().astype(np.float32)
    return union_mask, union_prob, box_best_ious


def make_boundary_weight_map(target_hw: torch.Tensor, band_px: int = 5, band_weight: float = 3.0) -> torch.Tensor:
    """Build normalized per-pixel boundary weight map on (1, 1, h, w) binary target tensor."""
    k = 2 * band_px + 1
    dil = F.max_pool2d(target_hw, kernel_size=k, stride=1, padding=band_px)
    ero = -F.max_pool2d(-target_hw, kernel_size=k, stride=1, padding=band_px)
    band = (dil - ero).clamp(0.0, 1.0)
    w_map = 1.0 + (band_weight - 1.0) * band
    return w_map / w_map.mean().clamp(min=1e-6)


def compute_sam_m3_box_loss(
    low_res_logits: torch.Tensor,
    iou_preds: torch.Tensor,
    target_valid: torch.Tensor,
    is_empty: bool,
    use_boundary_weight: bool = False,
    boundary_weight: float = 3.0,
    iou_loss_weight: float = 0.5,
) -> torch.Tensor:
    """Compute SAM multimask_output=True loss for a single valid box (positive or true empty).

    Args:
      low_res_logits: (1, 3, h256, w256) sliced to exact unpadded valid image region
      iou_preds:      (1, 3) predicted IoU scores for the 3 multimask tokens
      target_valid:   (1, 1, h256, w256) float32 target mask in {0, 1}
      is_empty:       True iff box strictly contains zero semantic GT pixels
    """
    logits_f = low_res_logits.float()
    ious_f = iou_preds.float()
    tgt = target_valid.float()

    if is_empty:
        # Supervise ALL 3 branches to suppress foreground + predict IoU=0 on true empty boxes
        tgt_3 = tgt.expand(-1, 3, -1, -1)
        bce_empty = F.binary_cross_entropy_with_logits(logits_f, tgt_3)
        iou_empty = F.mse_loss(ious_f, torch.zeros_like(ious_f))
        return bce_empty + iou_loss_weight * iou_empty

    # Positive single-instance box: compute per-branch segmentation loss & real IoU
    w_map = make_boundary_weight_map(tgt, band_px=5, band_weight=boundary_weight) if use_boundary_weight else None

    seg_losses = []
    real_ious = []
    for k in range(3):
        lk = logits_f[:, k : k + 1]  # (1, 1, h, w)
        if w_map is not None:
            bce_k = (F.binary_cross_entropy_with_logits(lk, tgt, reduction="none") * w_map).mean()
        else:
            bce_k = F.binary_cross_entropy_with_logits(lk, tgt)
        pk = torch.sigmoid(lk)
        inter = (pk * tgt).sum()
        denom = pk.sum() + tgt.sum()
        dice_k = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        seg_losses.append(bce_k + dice_k)

        # Actual binary mask IoU for SAM IoU head regression (detached target)
        with torch.no_grad():
            pred_bin = (lk > 0.0).float()
            b_inter = (pred_bin * tgt).sum()
            b_union = pred_bin.sum() + tgt.sum() - b_inter
            real_ious.append(b_inter / (b_union + 1e-6))

    seg_stack = torch.stack(seg_losses)         # (3,)
    real_iou_t = torch.stack(real_ious).view(1, 3)

    # Official SAM multimask rule: backprop seg loss through minimum-loss branch,
    # and supervise ALL 3 IoU prediction heads accurately
    best_seg_loss = seg_stack.min()
    iou_reg_loss = F.mse_loss(ious_f, real_iou_t)
    return best_seg_loss + iou_loss_weight * iou_reg_loss

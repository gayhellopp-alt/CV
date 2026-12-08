"""Instance-level recovery matching, deduplication (naive vs IoP), and COD metrics."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def extract_gt_instances(inst_img: np.ndarray, min_pixels: int = 16) -> List[np.ndarray]:
    """Extract binary instance masks from NC4K / COD10K Instance annotation image.

    Supports both grayscale ID-encoded PNGs (unique non-zero gray values) and
    RGB color-encoded PNGs (unique non-black RGB tuples).
    """
    if inst_img.ndim == 2:
        vals = np.unique(inst_img)
        vals = vals[vals > 0]
        masks = []
        for v in vals:
            m = inst_img == v
            if int(m.sum()) >= min_pixels:
                masks.append(m)
        return masks
    elif inst_img.ndim == 3:
        # Pack RGB into 24-bit int
        packed = (
            inst_img[:, :, 0].astype(np.int32)
            + (inst_img[:, :, 1].astype(np.int32) << 8)
            + (inst_img[:, :, 2].astype(np.int32) << 16)
        )
        vals = np.unique(packed)
        vals = vals[vals > 0]
        masks = []
        for v in vals:
            m = packed == v
            if int(m.sum()) >= min_pixels:
                masks.append(m)
        return masks
    raise ValueError(f"Unsupported instance image shape: {inst_img.shape}")


def extract_connected_components(
    binary_mask: np.ndarray,
    min_area_ratio: float = 0.0005,
    min_pixels: int = 32,
) -> List[np.ndarray]:
    """Extract connected components from a boolean mask, filtering tiny noise specks."""
    h, w = binary_mask.shape
    area_thresh = max(min_pixels, int(round(h * w * min_area_ratio)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    comps: List[np.ndarray] = []
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= area_thresh:
            comps.append(labels == lbl)
    return comps


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def mask_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int(np.logical_and(pred, gt).sum())
    denom = int(pred.sum()) + int(gt.sum())
    if denom == 0:
        return 1.0
    return 2.0 * float(inter) / float(denom)


def instance_coverages(m0: np.ndarray, gt_instances: List[np.ndarray]) -> List[float]:
    """Coverage c_j = |M_0 ∩ G_j| / |G_j| for each GT instance."""
    covs: List[float] = []
    for g in gt_instances:
        g_area = int(g.sum())
        if g_area == 0:
            covs.append(0.0)
        else:
            covs.append(float(np.logical_and(m0, g).sum()) / float(g_area))
    return covs


def filter_local_candidates(
    local_bin_full: np.ndarray,
    m0: np.ndarray,
    win_box: Tuple[int, int, int, int],
    mode: str = "iop_dedup",
    dedup_thresh: float = 0.5,
    min_area_ratio: float = 0.0005,
    min_pixels: int = 32,
) -> Tuple[List[np.ndarray], np.ndarray, int]:
    """Extract and deduplicate local window predicted components against first-round M_0.

    Modes:
      - 'naive_union': deduplicate only if symmetric IoU(P_new, comp_0) >= dedup_thresh.
      - 'iop_dedup': suppress if IoP = |P_new ∩ M_0| / |P_new| >= dedup_thresh,
        OR if P_new touches the crop boundary AND connects to dilated M_0 (truncated repeat).

    Returns:
      (kept_components, kept_union_mask, num_suppressed)
    """
    h, w = m0.shape
    y1, x1, y2, x2 = win_box
    local_comps = extract_connected_components(
        local_bin_full, min_area_ratio=min_area_ratio, min_pixels=min_pixels
    )
    if not local_comps:
        return [], np.zeros((h, w), dtype=bool), 0

    kept: List[np.ndarray] = []
    suppressed = 0

    if mode == "naive_union":
        m0_comps = extract_connected_components(
            m0, min_area_ratio=min_area_ratio, min_pixels=min_pixels
        )
        for p in local_comps:
            is_dup = any(mask_iou(p, c0) >= dedup_thresh for c0 in m0_comps)
            if is_dup:
                suppressed += 1
            else:
                kept.append(p)
    elif mode == "iop_dedup":
        # Dilate M_0 slightly (5 px) to detect truncated border continuations of already found objects
        kernel = np.ones((11, 11), np.uint8)
        m0_dilated = cv2.dilate(m0.astype(np.uint8), kernel, iterations=1).astype(bool)

        # Build mask of internal crop borders (borders that are NOT image edges)
        border_margin = 3
        crop_border = np.zeros((h, w), dtype=bool)
        if y1 > 0:
            crop_border[y1 : min(y2, y1 + border_margin), x1:x2] = True
        if y2 < h:
            crop_border[max(y1, y2 - border_margin) : y2, x1:x2] = True
        if x1 > 0:
            crop_border[y1:y2, x1 : min(x2, x1 + border_margin)] = True
        if x2 < w:
            crop_border[y1:y2, max(x1, x2 - border_margin) : x2] = True

        for p in local_comps:
            p_area = int(p.sum())
            iop = float(np.logical_and(p, m0).sum()) / float(p_area)
            touches_crop_border = bool(np.logical_and(p, crop_border).any())
            touches_m0 = bool(np.logical_and(p, m0_dilated).any())
            # Also check IoP inside dilated M0 when truncated at crop border
            iop_dil = float(np.logical_and(p, m0_dilated).sum()) / float(p_area)

            if iop >= dedup_thresh or (touches_crop_border and touches_m0 and iop_dil >= 0.25):
                suppressed += 1
            else:
                kept.append(p)
    else:
        raise ValueError(f"Unknown dedup mode: {mode}")

    kept_union = np.zeros((h, w), dtype=bool)
    for p in kept:
        kept_union |= p
    return kept, kept_union, suppressed


@dataclass
class WindowEvalResult:
    recovered_strict0: int       # matched missed instances with c_j == 0
    recovered_lt01: int          # matched missed instances with c_j < 0.1
    recovered_strict0_ids: List[int]
    recovered_lt01_ids: List[int]
    new_fp: int                  # unmatched new candidates (also not matching any already-found GT)
    suppressed_dups: int         # local candidates filtered as duplicates of M_0
    new_fp_pixels: int           # added pixels outside full GT
    merged_dice: float
    delta_dice: float
    is_empty_gt_window: bool     # whether this crop contains ZERO GT pixels
    empty_win_triggered: bool    # whether local_bin_full had any kept component inside empty window


def match_components_lexicographic(
    pred_comps: List[np.ndarray],
    gt_instances: List[np.ndarray],
    iou_thresh: float = 0.5,
) -> Dict[int, Tuple[int, float]]:
    """Lexicographic 1-to-1 matching:
    1) First maximize the NUMBER of matched pairs with IoU >= iou_thresh;
    2) Break ties by maximizing the sum of IoU over matched pairs.

    Fixes the counterexample [[0.50, 1/3], [1/3, 0]] where raw max-IoU Hungarian picks
    two 1/3 edges (0 valid TPs) instead of the 0.50 edge (1 valid TP).

    Returns dict mapping pred_idx -> (gt_idx, iou) for valid matches (IoU >= iou_thresh).
    """
    n_p = len(pred_comps)
    n_g = len(gt_instances)
    if n_p == 0 or n_g == 0:
        return {}
    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
    for i, p in enumerate(pred_comps):
        for j, g in enumerate(gt_instances):
            iou_mat[i, j] = mask_iou(p, g)
    return match_iou_matrix_lexicographic(iou_mat, iou_thresh=iou_thresh)


def match_iou_matrix_lexicographic(
    iou_mat: np.ndarray,
    iou_thresh: float = 0.5,
) -> Dict[int, Tuple[int, float]]:
    """Lexicographic 1-to-1 matching directly from a precomputed (N_p, N_g) IoU matrix."""
    if iou_mat.size == 0:
        return {}
    # Weight any valid edge (>= iou_thresh) by W > N_max so valid match count strictly dominates total IoU
    w_valid = float(max(iou_mat.shape) + 10.0)
    score_mat = np.where(iou_mat >= iou_thresh, w_valid + iou_mat, 0.0)
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    matches: Dict[int, Tuple[int, float]] = {}
    for r, c in zip(row_ind, col_ind):
        if float(iou_mat[r, c]) >= iou_thresh:
            matches[int(r)] = (int(c), float(iou_mat[r, c]))
    return matches


def evaluate_final_mask_delivery(
    base_mask: np.ndarray,
    final_mask: np.ndarray,
    gt_instances: List[np.ndarray],
    gt_union: np.ndarray,
    iou_thresh: float = 0.5,
    min_area_ratio: float = 0.0005,
    min_pixels: int = 32,
) -> Dict[str, object]:
    """Unified end-to-end evaluator applying the EXACT SAME CC extraction and lexicographic
    matching to BOTH the first-round base_mask and the final delivered mask.

    Explicitly separates gained missed instances, gained other instances, lost original instances,
    final unmatched FP delta, and whole-image Dice delta.
    """
    covs_0 = instance_coverages(base_mask, gt_instances)
    missed0_set = {j for j, c in enumerate(covs_0) if c == 0.0}
    missed01_set = {j for j, c in enumerate(covs_0) if c < 0.1}

    base_comps = extract_connected_components(base_mask, min_area_ratio=min_area_ratio, min_pixels=min_pixels)
    final_comps = extract_connected_components(final_mask, min_area_ratio=min_area_ratio, min_pixels=min_pixels)

    base_matches = match_components_lexicographic(base_comps, gt_instances, iou_thresh=iou_thresh)
    final_matches = match_components_lexicographic(final_comps, gt_instances, iou_thresh=iou_thresh)

    base_gt_ids = {gt_id for (gt_id, _) in base_matches.values()}
    final_gt_ids = {gt_id for (gt_id, _) in final_matches.values()}

    gained_ids = final_gt_ids - base_gt_ids
    lost_ids = base_gt_ids - final_gt_ids

    gained_missed0 = sorted(gained_ids & missed0_set)
    gained_missed01 = sorted(gained_ids & missed01_set)
    gained_other = sorted(gained_ids - missed01_set)

    base_fp = len(base_comps) - len(base_matches)
    final_fp = len(final_comps) - len(final_matches)

    base_dice = mask_dice(base_mask, gt_union)
    final_dice = mask_dice(final_mask, gt_union)

    return {
        "base_matched_ids": sorted(base_gt_ids),
        "final_matched_ids": sorted(final_gt_ids),
        "gained_ids": sorted(gained_ids),
        "gained_missed0_ids": gained_missed0,
        "gained_missed01_ids": gained_missed01,
        "gained_other_ids": gained_other,
        "lost_ids": sorted(lost_ids),
        "net_tp_delta": len(gained_ids) - len(lost_ids),
        "base_fp": base_fp,
        "final_fp": final_fp,
        "final_fp_delta": final_fp - base_fp,
        "base_dice": base_dice,
        "final_dice": final_dice,
        "delta_dice": final_dice - base_dice,
    }


def evaluate_local_window(
    local_bin_full: np.ndarray,
    m0: np.ndarray,
    gt_instances: List[np.ndarray],
    gt_union: np.ndarray,
    covs_0: List[float],
    win_box: Tuple[int, int, int, int],
    base_dice: float,
    dedup_mode: str = "iop_dedup",
    iou_match_thresh: float = 0.5,
    min_area_ratio: float = 0.0005,
    min_pixels: int = 32,
) -> WindowEvalResult:
    """Evaluate a single local window prediction against first-round M_0 and GT instances."""
    y1, x1, y2, x2 = win_box
    gt_in_win = bool(gt_union[y1:y2, x1:x2].any())
    is_empty_gt_win = not gt_in_win

    kept_comps, kept_union, num_suppressed = filter_local_candidates(
        local_bin_full=local_bin_full,
        m0=m0,
        win_box=win_box,
        mode=dedup_mode,
        dedup_thresh=0.5,
        min_area_ratio=min_area_ratio,
        min_pixels=min_pixels,
    )

    # Check raw empty-window trigger (any valid component output in a pure-background crop)
    raw_comps = extract_connected_components(
        local_bin_full, min_area_ratio=min_area_ratio, min_pixels=min_pixels
    )
    empty_win_triggered = is_empty_gt_win and (len(raw_comps) > 0)

    merged_mask = np.logical_or(m0, kept_union)
    merged_dice = mask_dice(merged_mask, gt_union)
    delta_dice = merged_dice - base_dice
    added_pixels = np.logical_and(kept_union, np.logical_not(m0))
    new_fp_pixels = int(np.logical_and(added_pixels, np.logical_not(gt_union)).sum())

    if not kept_comps:
        return WindowEvalResult(
            recovered_strict0=0,
            recovered_lt01=0,
            recovered_strict0_ids=[],
            recovered_lt01_ids=[],
            new_fp=0,
            suppressed_dups=num_suppressed,
            new_fp_pixels=0,
            merged_dice=merged_dice,
            delta_dice=delta_dice,
            is_empty_gt_window=is_empty_gt_win,
            empty_win_triggered=empty_win_triggered,
        )

    # Lexicographic 1-to-1 matching between kept_comps and ALL gt_instances
    matches = match_components_lexicographic(kept_comps, gt_instances, iou_thresh=iou_match_thresh)
    rec_strict0_ids: List[int] = []
    rec_lt01_ids: List[int] = []

    for r, (c, _) in matches.items():
        if covs_0[c] == 0.0:
            rec_strict0_ids.append(int(c))
        if covs_0[c] < 0.1:
            rec_lt01_ids.append(int(c))

    new_fp = len(kept_comps) - len(matches)

    return WindowEvalResult(
        recovered_strict0=len(rec_strict0_ids),
        recovered_lt01=len(rec_lt01_ids),
        recovered_strict0_ids=rec_strict0_ids,
        recovered_lt01_ids=rec_lt01_ids,
        new_fp=new_fp,
        suppressed_dups=num_suppressed,
        new_fp_pixels=new_fp_pixels,
        merged_dice=merged_dice,
        delta_dice=delta_dice,
        is_empty_gt_window=is_empty_gt_win,
        empty_win_triggered=empty_win_triggered,
    )


def assign_box_training_target(
    box_xyxy: Tuple[int, int, int, int] | np.ndarray,
    gt_instances: List[np.ndarray],
    gt_union: np.ndarray,
    dominant_share_thresh: float = 0.80,
    secondary_cov_thresh: float = 0.20,
    min_gt_cov: float = 0.20,
) -> Dict[str, object]:
    """Canonical box-to-instance attribution rule shared by Jittered-GT and Real-Pred SAM training.

    Rules:
      1) 'empty': strictly ZERO semantic GT foreground pixels inside box -> supervise all-zero mask & IoU=0.
      2) 'fg_unassigned': box contains semantic GT pixels (>0), but no retained instance pixels overlap
         (e.g. tiny <16 px instance filtered out) -> skip both mask and IoU loss (NEVER label as empty!).
      3) 'low_cov_fragment': box touches foreground, but covers < min_gt_cov (default 20%) of the dominant
         GT instance (e.g. 0.2% speck inside a huge animal or 3-px graze) -> skip both mask and IoU loss
         so SAM is never forced to hallucinate a full-screen object from a tiny speck.
      4) 'single_instance': dominant GT instance accounts for >= dominant_share_thresh of box instance
         foreground, box covers >= min_gt_cov of that GT instance, AND no second GT instance exposes
         >= secondary_cov_thresh of its own area inside box -> supervise FULL mask of dominant GT.
      5) 'ambiguous_multi': multiple instances overlap without a clear single owner -> skip mask & IoU loss in v1.
    """
    h, w = gt_union.shape
    x1, y1, x2, y2 = [int(round(float(v))) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    fg_in_box = int(gt_union[y1 : y2 + 1, x1 : x2 + 1].sum())
    if fg_in_box == 0:
        return {
            "status": "empty",
            "gt_idx": -1,
            "target_mask": np.zeros((h, w), dtype=bool),
            "dominant_share": 0.0,
            "gt_cov": 0.0,
        }

    if not gt_instances:
        return {
            "status": "fg_unassigned",
            "gt_idx": -1,
            "target_mask": None,
            "dominant_share": 0.0,
            "gt_cov": 0.0,
        }

    inter_counts = [int(g[y1 : y2 + 1, x1 : x2 + 1].sum()) for g in gt_instances]
    total_inst_fg = sum(inter_counts)
    if total_inst_fg == 0:
        return {
            "status": "fg_unassigned",
            "gt_idx": -1,
            "target_mask": None,
            "dominant_share": 0.0,
            "gt_cov": 0.0,
        }

    best_idx = int(np.argmax(inter_counts))
    dominant_share = float(inter_counts[best_idx]) / float(total_inst_fg)
    best_gt_area = max(1, int(gt_instances[best_idx].sum()))
    best_gt_cov = float(inter_counts[best_idx]) / float(best_gt_area)

    other_significant = False
    for j, g in enumerate(gt_instances):
        if j == best_idx:
            continue
        g_area = max(1, int(g.sum()))
        if float(inter_counts[j]) / float(g_area) >= secondary_cov_thresh:
            other_significant = True
            break

    if dominant_share >= dominant_share_thresh and not other_significant:
        if best_gt_cov < min_gt_cov:
            return {
                "status": "low_cov_fragment",
                "gt_idx": best_idx,
                "target_mask": None,
                "dominant_share": dominant_share,
                "gt_cov": best_gt_cov,
            }
        return {
            "status": "single_instance",
            "gt_idx": best_idx,
            "target_mask": gt_instances[best_idx].copy(),
            "dominant_share": dominant_share,
            "gt_cov": best_gt_cov,
        }

    return {
        "status": "ambiguous_multi",
        "gt_idx": -1,
        "target_mask": None,
        "dominant_share": dominant_share,
        "gt_cov": best_gt_cov,
    }

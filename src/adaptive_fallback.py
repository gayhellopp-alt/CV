"""Per-box and area-adaptive consistency fallback utilities for SINet-V2 -> SAM (m=3).

All policy decisions rely strictly on inference-time observables:
  - SINet-V2 binary connected components C_1..C_K (top-8 by area, matching cache extraction)
  - Observable area fractions A_img = |M_sinet| / (H*W) and A_i = |C_i| / (H*W)
  - SAM per-box binary masks M_i, logits L_i, and predicted IoU scores q_i

No ground-truth information is ever used during inference or fallback decisions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import cv2
import numpy as np
import torch

from src.metrics_and_matching import extract_connected_components, mask_dice, mask_iou
from src.sam_utils import SAM_TRANSFORM, get_valid_256_shape, mask_to_box_xyxy


def build_box_soft_mask_input(
    sinet_prob: np.ndarray,
    boxes_xyxy: List[List[float]] | np.ndarray,
    orig_hw: Tuple[int, int],
    logit_scale: float = 10.0,
    margin_px: int = 2,
    eps: float = 1e-3,
) -> np.ndarray:
    """Convert full-image SINet-V2 soft probability map into per-box SAM (N, 1, 256, 256) mask_input logits.

    Matches SAM's native low_res_masks distribution (FG logits ~ +2..+6.9, BG/padding ~ -10.0):
      - Resizes sinet_prob into SAM's unpadded top-left valid region (h256, w256).
      - Isolates each box i (+margin_px) so neighboring objects do not leak into box i's dense embedding.
      - Converts in-box probabilities via logit(clip(p, eps, 1-eps)) clipped to [-logit_scale, +logit_scale].
      - Fills outside-box and bottom/right padded area with -logit_scale (-10.0).
    """
    h, w = orig_hw
    n_b = len(boxes_xyxy)
    if n_b == 0:
        return np.zeros((0, 1, 256, 256), dtype=np.float32)

    h256, w256 = get_valid_256_shape(h, w)
    sp_256 = cv2.resize(sinet_prob.astype(np.float32), (w256, h256), interpolation=cv2.INTER_AREA)
    in_h, in_w = SAM_TRANSFORM.get_preprocess_shape(h, w, 1024)
    sx = (in_w / 4.0) / float(max(1, w))
    sy = (in_h / 4.0) / float(max(1, h))

    out = np.full((n_b, 1, 256, 256), -float(logit_scale), dtype=np.float32)
    for i, b in enumerate(boxes_xyxy):
        x1 = max(0, int(math.floor(float(b[0]) * sx)) - margin_px)
        y1 = max(0, int(math.floor(float(b[1]) * sy)) - margin_px)
        x2 = min(w256 - 1, int(math.ceil(float(b[2]) * sx)) + margin_px)
        y2 = min(h256 - 1, int(math.ceil(float(b[3]) * sy)) + margin_px)
        if x2 < x1 or y2 < y1:
            continue
        p_crop = np.clip(sp_256[y1 : y2 + 1, x1 : x2 + 1], eps, 1.0 - eps)
        lg = np.log(p_crop / (1.0 - p_crop))
        lg = np.clip(lg, -float(logit_scale), float(logit_scale))
        out[i, 0, y1 : y2 + 1, x1 : x2 + 1] = lg
    return out


@dataclass(frozen=True)
class FallbackPolicy:
    """Unified specification of image-level or per-box adaptive fallback rules."""

    kind: str
    # Supported kinds:
    #   - "nofb":           No fallback (pure SAM output)
    #   - "img_fixed":      Whole-image fixed IoU threshold (tau_fixed)
    #   - "img_area_bin":   Whole-image 3-bin area-adaptive threshold (tau_s, tau_m, tau_l)
    #   - "img_area_log":   Whole-image smooth log-area threshold clip(tau_0 + beta * log10(A/0.10), tau_min, tau_max)
    #   - "box_fixed":      Per-box fixed threshold + optional empty-box suppression pass-through
    #   - "box_area_bin":   Per-box 3-bin area-adaptive threshold + optional empty-box pass-through + optional asym shrink delta
    #   - "box_area_log":   Per-box smooth log-area threshold + optional empty-box pass-through + optional asym shrink delta
    #   - "img_exp_gate":   Whole-image expansion-gated fallback (strict tau_exp when |SAM|/|SINet| > rho_exp, else tau_fixed)
    #   - "box_exp_gate":   Per-box expansion-gated fallback + optional empty-box pass-through
    tau_fixed: float = 0.70
    tau_s: float = 0.50          # Small  (A < 0.02)
    tau_m: float = 0.65          # Medium (0.02 <= A < 0.15)
    tau_l: float = 0.70          # Large  (A >= 0.15)
    tau_0: float = 0.65          # Log-area intercept at A = 0.10
    beta: float = 0.15           # Log-area slope per decade
    tau_min: float = 0.35        # Floor to prevent small-bin overfitting
    tau_max: float = 0.80        # Ceiling
    # Empty-box suppression pass-through gate (disabled when q_empty < 0)
    q_empty: float = -1.0        # Max SAM pred_iou to accept box suppression as intentional empty-box rejection
    rho_empty: float = 0.15      # Max |M_i| / |C_i| ratio for suppression pass-through
    a_empty_max: float = 0.03    # Safety cap: never wipe out a large box (>3% of image) via empty pass-through
    # Asymmetric tolerance when SAM shrinks cleanly inside SINet (r_i <= 1.0 and prec_i >= prec_shrink_min)
    delta_asym: float = 0.0
    prec_shrink_min: float = 0.85
    # Expansion-gated fallback (for SoftMask models): strict tau_exp when ratio > rho_exp, relaxed tau_fixed otherwise
    tau_exp: float = 0.70
    rho_exp: float = 1.50

    def short_name(self) -> str:
        if self.kind == "nofb":
            return "NoFB"
        if self.kind == "img_fixed":
            return f"ImgFixed({self.tau_fixed:.2f})"
        if self.kind == "img_area_bin":
            return f"ImgAreaBin({self.tau_s:.2f}/{self.tau_m:.2f}/{self.tau_l:.2f})"
        if self.kind == "img_area_log":
            return f"ImgAreaLog(t0={self.tau_0:.2f},b={self.beta:.2f})"
        if self.kind == "img_exp_gate":
            return f"ImgExpGate(b={self.tau_fixed:.2f},e={self.tau_exp:.2f},r={self.rho_exp:.2f})"
        qe = f",qe={self.q_empty:.2f}" if self.q_empty >= 0.0 else ",noQE"
        da = f",da={self.delta_asym:.2f}" if self.delta_asym > 1e-6 else ""
        if self.kind == "box_fixed":
            return f"BoxFixed({self.tau_fixed:.2f}{qe}{da})"
        if self.kind == "box_area_bin":
            return f"BoxAreaBin({self.tau_s:.2f}/{self.tau_m:.2f}/{self.tau_l:.2f}{qe}{da})"
        if self.kind == "box_area_log":
            return f"BoxAreaLog(t0={self.tau_0:.2f},b={self.beta:.2f}{qe}{da})"
        if self.kind == "box_exp_gate":
            return f"BoxExpGate(b={self.tau_fixed:.2f},e={self.tau_exp:.2f},r={self.rho_exp:.2f}{qe})"
        return self.kind

    def area_threshold(self, area_frac: float) -> float:
        if self.kind in ("img_fixed", "box_fixed"):
            return self.tau_fixed
        if self.kind in ("img_area_bin", "box_area_bin"):
            if area_frac < 0.02:
                return self.tau_s
            if area_frac < 0.15:
                return self.tau_m
            return self.tau_l
        if self.kind in ("img_area_log", "box_area_log"):
            af = max(1e-4, float(area_frac))
            val = self.tau_0 + self.beta * math.log10(af / 0.10)
            return float(min(self.tau_max, max(self.tau_min, val)))
        return -1.0


def extract_sinet_top_components(
    sinet_bin: np.ndarray,
    max_boxes: int = 8,
    min_area_ratio: float = 0.0005,
    min_pixels: int = 32,
) -> Tuple[List[np.ndarray], List[List[float]]]:
    """Extract top-K SINet-V2 connected components and tight boxes in exact cache order."""
    comps = extract_connected_components(
        sinet_bin, min_area_ratio=min_area_ratio, min_pixels=min_pixels
    )
    comps.sort(key=lambda c: int(c.sum()), reverse=True)
    comps = comps[:max_boxes]
    boxes = [[round(float(v), 2) for v in mask_to_box_xyxy(c)] for c in comps]
    return comps, boxes


@torch.no_grad()
def decode_per_box_from_cached_embedding(
    sam_model,
    image_embedding: torch.Tensor,
    orig_hw: Tuple[int, int],
    boxes_xyxy: List[List[float]] | np.ndarray,
    multimask_output: bool = True,
    sinet_prob: Optional[np.ndarray] = None,
    soft_mask_scale: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode each box independently from cached (1, 256, 64, 64) SAM embedding.

    If `sinet_prob` is provided, feeds box-isolated SINet soft-mask logits into SAM's native
    PromptEncoder(masks=...) dense prompt pathway.

    Returns:
      - box_masks: (K, H, W) bool
      - box_probs: (K, H, W) float32 sigmoid probabilities
      - box_pred_ious: (K,) float32 chosen predicted IoU score per box
    """
    h, w = orig_hw
    device = next(sam_model.mask_decoder.parameters()).device
    if len(boxes_xyxy) == 0:
        return (
            np.zeros((0, h, w), dtype=bool),
            np.zeros((0, h, w), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    boxes_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=device)
    if boxes_t.ndim == 1:
        boxes_t = boxes_t.unsqueeze(0)
    transformed_boxes = SAM_TRANSFORM.apply_boxes_torch(boxes_t, (h, w))
    input_size = SAM_TRANSFORM.get_preprocess_shape(h, w, 1024)

    emb = image_embedding.to(device=device, dtype=torch.float32)
    if emb.ndim == 3:
        emb = emb.unsqueeze(0)

    mask_in = None
    if sinet_prob is not None:
        m_np = build_box_soft_mask_input(sinet_prob, boxes_xyxy, (h, w), logit_scale=soft_mask_scale)
        mask_in = torch.from_numpy(m_np).to(device=device, dtype=torch.float32)

    sparse_e, dense_e = sam_model.prompt_encoder(points=None, boxes=transformed_boxes, masks=mask_in)
    low_res_masks, iou_preds = sam_model.mask_decoder(
        image_embeddings=emb,
        image_pe=sam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_e,
        dense_prompt_embeddings=dense_e,
        multimask_output=multimask_output,
    )
    upscaled_logits = sam_model.postprocess_masks(low_res_masks, input_size=input_size, original_size=(h, w))

    n_b = upscaled_logits.shape[0]
    if multimask_output:
        best_idx = iou_preds.argmax(dim=1)
        chosen_logits = upscaled_logits[torch.arange(n_b, device=device), best_idx]
        chosen_ious = iou_preds[torch.arange(n_b, device=device), best_idx]
    else:
        chosen_logits = upscaled_logits[:, 0]
        chosen_ious = iou_preds[:, 0]

    box_masks = (chosen_logits > sam_model.mask_threshold).cpu().numpy()
    box_probs = torch.sigmoid(chosen_logits).cpu().numpy().astype(np.float32)
    box_pred_ious = chosen_ious.cpu().numpy().astype(np.float32)
    return box_masks, box_probs, box_pred_ious


def precompute_box_metrics(
    comps: List[np.ndarray],
    box_masks: np.ndarray,
    box_pred_ious: np.ndarray,
    h: int,
    w: int,
) -> List[Dict[str, float]]:
    """Precompute lightweight observable per-box consistency features for fast policy search."""
    hw = float(max(1, h * w))
    feats: List[Dict[str, float]] = []
    for i, comp in enumerate(comps):
        mb = box_masks[i]
        c_area = int(comp.sum())
        m_area = int(mb.sum())
        inter = int(np.logical_and(mb, comp).sum())
        union = c_area + m_area - inter
        loc_iou = float(inter) / float(union) if union > 0 else 0.0
        ratio = float(m_area) / float(max(1, c_area))
        prec = float(inter) / float(max(1, m_area)) if m_area > 0 else 0.0
        rec = float(inter) / float(max(1, c_area))
        feats.append({
            "c_af": float(c_area) / hw,
            "c_area": float(c_area),
            "m_area": float(m_area),
            "loc_iou": loc_iou,
            "ratio": ratio,
            "prec": prec,
            "rec": rec,
            "pred_iou": float(box_pred_ious[i]),
        })
    return feats


def decide_box_actions(
    box_feats: List[Dict[str, float]],
    policy: FallbackPolicy,
) -> Tuple[List[bool], int]:
    """Decide for each box whether to REVERT to SINet component (True) or KEEP SAM (False).

    Returns:
      - revert_flags: list[bool] of length K
      - n_empty_passthrough: number of boxes accepted specifically via empty-box suppression gate
    """
    revert_flags: List[bool] = []
    n_empty_pt = 0
    for bf in box_feats:
        # 1) Empty-box suppression pass-through: decoder intentionally suppressed a small/FP box
        if (
            policy.q_empty >= 0.0
            and bf["ratio"] <= policy.rho_empty
            and bf["pred_iou"] <= policy.q_empty
            and bf["c_af"] <= policy.a_empty_max
        ):
            revert_flags.append(False)
            n_empty_pt += 1
            continue

        # 2) Area-adaptive or expansion-gated local consistency threshold
        if policy.kind == "box_exp_gate":
            tau_i = policy.tau_exp if bf["ratio"] > policy.rho_exp else policy.tau_fixed
        else:
            tau_i = policy.area_threshold(bf["c_af"])

        # 3) Optional asymmetric tolerance when SAM tightly carves inside SINet (high precision, shrinking)
        if (
            policy.delta_asym > 1e-6
            and bf["ratio"] <= 1.0
            and bf["m_area"] > 0
            and bf["prec"] >= policy.prec_shrink_min
        ):
            tau_i = max(0.0, tau_i - policy.delta_asym)

        revert_flags.append(bf["loc_iou"] < tau_i)
    return revert_flags, n_empty_pt


def apply_policy_to_sample(
    sample: Dict,
    policy: FallbackPolicy,
    need_prob: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, int]]:
    """Apply a FallbackPolicy to a pre-decoded image sample.

    `sample` must contain:
      h, w, sinet_bin, sinet_prob, sinet_af, sam_union_bin, sam_union_prob,
      iou_img, comps, box_masks, box_probs (optional if need_prob=False), box_feats
    """
    s_bin = sample["sinet_bin"]
    s_prob = sample["sinet_prob"]
    sam_bin = sample["sam_union_bin"]
    sam_prob = sample["sam_union_prob"]

    if policy.kind == "nofb":
        return sam_bin, (sam_prob if need_prob else None), {
            "img_reverted": 0,
            "img_partial": 0,
            "boxes_reverted": 0,
            "boxes_empty_pt": 0,
        }

    # Whole-image policies
    if policy.kind in ("img_fixed", "img_area_bin", "img_area_log", "img_exp_gate"):
        if policy.kind == "img_exp_gate":
            ratio_img = float(sam_bin.sum()) / float(max(1, int(s_bin.sum())))
            tau = policy.tau_exp if ratio_img > policy.rho_exp else policy.tau_fixed
        else:
            tau = policy.area_threshold(sample["sinet_af"])
        if tau > 0.0 and sample["iou_img"] < tau:
            return s_bin, (s_prob if need_prob else None), {
                "img_reverted": 1,
                "img_partial": 0,
                "boxes_reverted": len(sample["comps"]),
                "boxes_empty_pt": 0,
            }
        return sam_bin, (sam_prob if need_prob else None), {
            "img_reverted": 0,
            "img_partial": 0,
            "boxes_reverted": 0,
            "boxes_empty_pt": 0,
        }

    # Per-box policies
    comps = sample["comps"]
    n_b = len(comps)
    if n_b == 0:
        return sam_bin, (sam_prob if need_prob else None), {
            "img_reverted": 0,
            "img_partial": 0,
            "boxes_reverted": 0,
            "boxes_empty_pt": 0,
        }

    revert_flags, n_empty_pt = decide_box_actions(sample["box_feats"], policy)
    n_rev = sum(1 for f in revert_flags if f)

    if n_rev == 0:
        return sam_bin, (sam_prob if need_prob else None), {
            "img_reverted": 0,
            "img_partial": 0,
            "boxes_reverted": 0,
            "boxes_empty_pt": n_empty_pt,
        }

    if n_rev == n_b:
        return s_bin, (s_prob if need_prob else None), {
            "img_reverted": 1,
            "img_partial": 0,
            "boxes_reverted": n_b,
            "boxes_empty_pt": n_empty_pt,
        }

    # Mixed per-box fusion: some boxes kept from SAM, some reverted to SINet component
    h, w = sample["h"], sample["w"]
    fin_bin = np.zeros((h, w), dtype=bool)
    box_masks = sample["box_masks"]
    for i, rev in enumerate(revert_flags):
        if rev:
            fin_bin |= comps[i]
        else:
            fin_bin |= box_masks[i]

    fin_prob = None
    if need_prob:
        box_probs = sample["box_probs"]
        fin_prob = np.zeros((h, w), dtype=np.float32)
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        for i, rev in enumerate(revert_flags):
            if rev:
                # Preserve smooth SINet probability ramp locally around reverted component C_i
                reg = cv2.dilate(comps[i].astype(np.uint8), k9, iterations=1) > 0
                np.maximum(fin_prob, np.where(reg, s_prob, 0.0), out=fin_prob)
            else:
                np.maximum(fin_prob, box_probs[i], out=fin_prob)

    return fin_bin, fin_prob, {
        "img_reverted": 0,
        "img_partial": 1,
        "boxes_reverted": n_rev,
        "boxes_empty_pt": n_empty_pt,
    }


def fast_score_policy_on_samples(
    samples: List[Dict],
    policy: FallbackPolicy,
    severe_thresh: float = -0.10,
) -> Tuple[float, int, float]:
    """Fast memoized binary-only evaluation (mean Dice, severe deg count, mean delta Dice) for calibration."""
    dices = np.empty(len(samples), dtype=np.float64)
    deltas = np.empty(len(samples), dtype=np.float64)
    kind = policy.kind

    for idx, sp in enumerate(samples):
        if kind == "nofb":
            d = sp["sam_dice"]
        elif kind in ("img_fixed", "img_area_bin", "img_area_log", "img_exp_gate"):
            if kind == "img_exp_gate":
                ratio_img = float(sp["sam_union_bin"].sum()) / float(max(1, int(sp["sinet_bin"].sum())))
                tau = policy.tau_exp if ratio_img > policy.rho_exp else policy.tau_fixed
            else:
                tau = policy.area_threshold(sp["sinet_af"])
            d = sp["sinet_dice"] if (tau > 0.0 and sp["iou_img"] < tau) else sp["sam_dice"]
        else:
            n_b = len(sp["comps"])
            if n_b == 0:
                d = sp["sam_dice"]
            else:
                rev_flags, _ = decide_box_actions(sp["box_feats"], policy)
                n_rev = sum(1 for f in rev_flags if f)
                if n_rev == 0:
                    d = sp["sam_dice"]
                elif n_rev == n_b:
                    d = sp["sinet_dice"]
                else:
                    key = tuple(rev_flags)
                    cache = sp.setdefault("_combo_dice_cache", {})
                    if key in cache:
                        d = cache[key]
                    else:
                        h, w = sp["h"], sp["w"]
                        fin_bin = np.zeros((h, w), dtype=bool)
                        comps = sp["comps"]
                        bmasks = sp["box_masks"]
                        for bi, rev in enumerate(rev_flags):
                            fin_bin |= comps[bi] if rev else bmasks[bi]
                        d = mask_dice(fin_bin, sp["gt"])
                        cache[key] = d
        dices[idx] = d
        deltas[idx] = d - sp["sinet_dice"]
    sev = int((deltas <= severe_thresh).sum())
    return float(dices.mean()), sev, float(deltas.mean())


def build_candidate_grid(family: str) -> List[FallbackPolicy]:
    """Build low-DOF interpretable candidate grids per policy family."""
    if family == "img_fixed":
        return [
            FallbackPolicy(kind="img_fixed", tau_fixed=t)
            for t in [0.0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
        ]

    if family == "img_area_bin":
        grid = []
        # Monotonicity constraint: 0.30 <= tau_s <= tau_m <= tau_l <= 0.80
        for ts in [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for tm in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
                if tm < ts:
                    continue
                for tl in [0.60, 0.65, 0.70, 0.75, 0.80]:
                    if tl < tm:
                        continue
                    grid.append(FallbackPolicy(kind="img_area_bin", tau_s=ts, tau_m=tm, tau_l=tl))
        return grid

    if family == "img_area_log":
        grid = []
        for t0 in [0.55, 0.60, 0.65, 0.68, 0.70, 0.72, 0.75]:
            for beta in [0.00, 0.08, 0.12, 0.16, 0.20, 0.25]:
                grid.append(FallbackPolicy(kind="img_area_log", tau_0=t0, beta=beta, tau_min=0.30, tau_max=0.80))
        return grid

    if family == "box_fixed_noqe":
        return [
            FallbackPolicy(kind="box_fixed", tau_fixed=t, q_empty=-1.0)
            for t in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
        ]

    if family == "box_fixed_qe":
        grid = []
        for t in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            for qe in [0.15, 0.25, 0.35]:
                grid.append(FallbackPolicy(kind="box_fixed", tau_fixed=t, q_empty=qe))
        return grid

    if family == "box_area_log_qe":
        grid = []
        for t0 in [0.55, 0.60, 0.63, 0.65, 0.68, 0.70, 0.72, 0.75]:
            for beta in [0.00, 0.08, 0.12, 0.16, 0.20, 0.25]:
                for qe in [-1.0, 0.15, 0.25, 0.35]:
                    grid.append(FallbackPolicy(kind="box_area_log", tau_0=t0, beta=beta, tau_min=0.30, tau_max=0.80, q_empty=qe))
        return grid

    if family == "box_area_bin_qe":
        grid = []
        for ts in [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            for tm in [0.55, 0.60, 0.65, 0.70, 0.75]:
                if tm < ts:
                    continue
                for tl in [0.60, 0.65, 0.70, 0.75, 0.80]:
                    if tl < tm:
                        continue
                    for qe in [-1.0, 0.15, 0.25, 0.35]:
                        grid.append(FallbackPolicy(kind="box_area_bin", tau_s=ts, tau_m=tm, tau_l=tl, q_empty=qe))
        return grid

    if family == "box_area_log_qe_asym":
        grid = []
        for t0 in [0.58, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75]:
            for beta in [0.00, 0.08, 0.12, 0.16, 0.20, 0.25]:
                for qe in [0.15, 0.25, 0.35]:
                    for da in [0.00, 0.05, 0.10, 0.15, 0.20]:
                        grid.append(
                            FallbackPolicy(
                                kind="box_area_log",
                                tau_0=t0,
                                beta=beta,
                                tau_min=0.30,
                                tau_max=0.80,
                                q_empty=qe,
                                delta_asym=da,
                                prec_shrink_min=0.85,
                            )
                        )
        return grid

    raise ValueError(f"Unknown policy family: {family}")


def calibrate_policy_constrained(
    cal_samples: List[Dict],
    candidates: List[FallbackPolicy],
    max_sev_rate: float = 0.005,
    severe_thresh: float = -0.10,
) -> Tuple[FallbackPolicy, Dict[str, float]]:
    """Risk-constrained calibration on train_cal:
    Maximize mean Dice subject to SevRate <= max_sev_rate.
    If no candidate satisfies the cap, fall back to the lowest-Sev candidate(s) and break ties by Dice.
    """
    n = len(cal_samples)
    max_sev_cnt = int(round(max_sev_rate * n)) if max_sev_rate > 0.0 else 0

    feasible: List[Tuple[float, int, FallbackPolicy]] = []
    all_scored: List[Tuple[float, int, FallbackPolicy]] = []
    for pol in candidates:
        mean_d, sev, _ = fast_score_policy_on_samples(cal_samples, pol, severe_thresh=severe_thresh)
        all_scored.append((mean_d, sev, pol))
        if sev <= max_sev_cnt:
            feasible.append((mean_d, sev, pol))

    if feasible:
        # Primary: maximize Dice; secondary: fewer Sev; tertiary: simpler (smaller delta_asym / closer to default)
        feasible.sort(key=lambda x: (round(x[0], 6), -x[1], -x[2].delta_asym), reverse=True)
        best_d, best_sev, best_pol = feasible[0]
        feasible_flag = True
    else:
        all_scored.sort(key=lambda x: (-x[1], round(x[0], 6)), reverse=True)
        best_d, best_sev, best_pol = all_scored[0]
        feasible_flag = False

    return best_pol, {
        "cal_dice": round(best_d, 5),
        "cal_sev": int(best_sev),
        "cal_sev_rate": round(best_sev / max(1, n), 5),
        "max_sev_cnt": max_sev_cnt,
        "feasible": feasible_flag,
        "n_candidates": len(candidates),
    }


def cross_validate_family_on_cal(
    cal_samples: List[Dict],
    family: str,
    max_sev_rate: float = 0.005,
    n_folds: int = 5,
    seed: int = 20261211,
) -> Dict[str, object]:
    """Internal K-fold cross-calibration strictly inside train_cal to detect overfitting."""
    n = len(cal_samples)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    candidates = build_candidate_grid(family)

    oof_dices = np.zeros(n, dtype=np.float64)
    oof_deltas = np.zeros(n, dtype=np.float64)
    fold_policies: List[str] = []

    for f_idx in range(n_folds):
        val_idx = set(int(i) for i in folds[f_idx])
        tr_sub = [cal_samples[i] for i in range(n) if i not in val_idx]
        va_sub = [cal_samples[i] for i in folds[f_idx]]
        pol_f, _ = calibrate_policy_constrained(tr_sub, candidates, max_sev_rate=max_sev_rate)
        fold_policies.append(pol_f.short_name())
        for orig_i, sp in zip(folds[f_idx], va_sub):
            fin_bin, _, _ = apply_policy_to_sample(sp, pol_f, need_prob=False)
            d = mask_dice(fin_bin, sp["gt"])
            oof_dices[int(orig_i)] = d
            oof_deltas[int(orig_i)] = d - sp["sinet_dice"]

    oof_sev = int((oof_deltas <= -0.10).sum())
    full_pol, full_info = calibrate_policy_constrained(cal_samples, candidates, max_sev_rate=max_sev_rate)
    return {
        "family": family,
        "oof_dice": round(float(oof_dices.mean()), 5),
        "oof_delta_sinet": round(float(oof_deltas.mean()), 5),
        "oof_sev": oof_sev,
        "oof_sev_rate": round(oof_sev / max(1, n), 5),
        "full_cal_policy": full_pol.short_name(),
        "full_cal_info": full_info,
        "fold_policies": fold_policies,
        "policy_obj": full_pol,
    }

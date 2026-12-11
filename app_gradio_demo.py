"""P3: Local Interactive Gradio Demo for SINet-V2 -> Joint Soft-Mask SAM + Adaptive Consistency Fallback.

Supports live end-to-end GPU inference on ANY uploaded camouflaged image (optional GT for instant
Dice/BIoU comparison) plus 1-click curated showcase examples (Case 3 Chameleon, Case 1 Sniper,
Case 2 Multi-Box FP, Case 5 Bark Moth, plus zero-shot COD10K & CAMO examples).

Usage:
  C:\\Users\\Lenovo\\.conda\\envs\\pytorch\\python.exe D:\\CV2\\app_gradio_demo.py
  # Headless smoke test (no server):
  C:\\Users\\Lenovo\\.conda\\envs\\pytorch\\python.exe D:\\CV2\\app_gradio_demo.py --self_test
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.adaptive_fallback import (
    FallbackPolicy,
    apply_policy_to_sample,
    build_box_soft_mask_input,
    decide_box_actions,
    extract_sinet_top_components,
    precompute_box_metrics,
)
from src.metrics_and_matching import mask_dice, mask_iou
from src.model_wrapper import SINetV2Wrapper
from src.sam_utils import SAM_TRANSFORM, boundary_iou


MODEL_CHOICES = [
    "Mixed-SM (Ours, Recommended)",
    "RealPred-SM (P1 SoftMask)",
    "BoxOnly FT (real_pred, V1)",
    "Frozen SoftMask (Zero-Shot)",
    "Frozen BoxOnly (Vanilla SAM)",
]

POLICY_CHOICES = [
    "High-Gain: ImgExpGate (0.35/0.70, r=1.50)",
    "Strict-Safety: P0_AncBoxArea_QE (0.30/0.70/0.70, qe=0.15)",
    "Strict-Safety: P0_AncImgArea (0.35/0.70/0.70)",
    "Legacy: ImgFixed (0.70)",
    "NoFB (Pure Decoder Output)",
]


def get_policy_by_label(label: str) -> FallbackPolicy:
    if label.startswith("High-Gain"):
        return FallbackPolicy("img_exp_gate", tau_fixed=0.35, tau_exp=0.70, rho_exp=1.50)
    if "P0_AncBoxArea_QE" in label:
        return FallbackPolicy("box_area_bin", tau_s=0.30, tau_m=0.70, tau_l=0.70, q_empty=0.15)
    if "P0_AncImgArea" in label:
        return FallbackPolicy("img_area_bin", tau_s=0.35, tau_m=0.70, tau_l=0.70)
    if "ImgFixed" in label:
        return FallbackPolicy("img_fixed", tau_fixed=0.70)
    return FallbackPolicy("nofb")


def render_overlay(rgb: np.ndarray, mask: np.ndarray, gt: Optional[np.ndarray] = None) -> np.ndarray:
    vis = rgb.astype(np.float32).copy()
    if gt is None:
        vis[mask] = vis[mask] * 0.48 + np.array([38, 222, 129], dtype=np.float32) * 0.52
    else:
        tp = mask & gt
        fp = mask & (~gt)
        fn = (~mask) & gt
        vis[tp] = vis[tp] * 0.48 + np.array([46, 204, 113], dtype=np.float32) * 0.52
        vis[fp] = vis[fp] * 0.42 + np.array([231, 76, 60], dtype=np.float32) * 0.58
        vis[fn] = vis[fn] * 0.50 + np.array([52, 152, 219], dtype=np.float32) * 0.50
    out = np.clip(vis, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thick = max(2, int(round(min(rgb.shape[:2]) / 220.0)))
    cv2.drawContours(out, cnts, -1, (255, 240, 40), thick)
    return out


def render_sinet_heatmap(rgb: np.ndarray, sinet_prob: np.ndarray, sinet_bin: np.ndarray) -> np.ndarray:
    p_u8 = np.clip(np.round(sinet_prob * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(p_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blend = np.clip(rgb.astype(np.float32) * 0.45 + heat_rgb.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((sinet_bin.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thick = max(2, int(round(min(rgb.shape[:2]) / 240.0)))
    cv2.drawContours(blend, cnts, -1, (80, 255, 255), thick)
    return blend


def render_cutout(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dark = np.clip(rgb.astype(np.float32) * 0.16, 0, 255).astype(np.uint8)
    out = np.where(mask[..., None], rgb, dark)
    cnts, _ = cv2.findContours((mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thick = max(2, int(round(min(rgb.shape[:2]) / 220.0)))
    cv2.drawContours(out, cnts, -1, (46, 204, 113), thick)
    return out


def render_boxes_decisions(
    rgb: np.ndarray,
    boxes: List[List[float]],
    actions: List[str],
) -> np.ndarray:
    vis = rgb.copy()
    thick = max(2, int(round(min(rgb.shape[:2]) / 180.0)))
    font_scale = max(0.55, min(rgb.shape[:2]) / 650.0)
    color_map = {
        "Keep SAM": (46, 204, 113),          # Green
        "Empty-Suppressed": (231, 76, 60),   # Red
        "Revert SINet": (243, 156, 18),      # Orange
    }
    for i, (b, act) in enumerate(zip(boxes, actions)):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        col = color_map.get(act, (255, 220, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        tag = f"#{i+1} {act}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, ty1), (min(vis.shape[1] - 1, x1 + tw + 8), ty1 + th + 8), col, -1)
        cv2.putText(vis, tag, (x1 + 4, ty1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


class CODRefinementEngine:
    """Thread-safe inference engine with preloaded SINet-V2, SAM ViT-B, and 5 switchable decoders."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ENGINE] Initializing SINet-V2 + SAM ViT-B + 5 decoders on {self.device}...", flush=True)

        self.sinet = SINetV2Wrapper(str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"), device=self.device)
        self.sinet_tf = transforms.Compose([
            transforms.Resize((352, 352)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        self.sam = sam_model_registry["vit_b"](
            checkpoint=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth")
        ).to(self.device).eval()
        self.predictor = SamPredictor(self.sam)
        self.image_pe = self.sam.prompt_encoder.get_dense_pe()
        self.mask_thresh = self.sam.mask_threshold

        spec_map = {
            "Mixed-SM (Ours, Recommended)": (True, ROOT / "results" / "sam_m3_runs_p1" / "mixed_pred_jitter_softmask_s42"),
            "RealPred-SM (P1 SoftMask)": (True, ROOT / "results" / "sam_m3_runs_p1" / "real_pred_softmask_s42"),
            "BoxOnly FT (real_pred, V1)": (False, ROOT / "results" / "sam_m3_runs" / "real_pred"),
            "Frozen SoftMask (Zero-Shot)": (True, None),
            "Frozen BoxOnly (Vanilla SAM)": (False, None),
        }
        self.models: Dict[str, Dict] = {}
        for label, (use_sm, rdir) in spec_map.items():
            dec = copy.deepcopy(self.sam.mask_decoder).to(self.device).eval()
            md = copy.deepcopy(self.sam.prompt_encoder.mask_downscaling).to(self.device).eval() if use_sm else None
            if rdir is not None:
                dec.load_state_dict(torch.load(rdir / "best_decoder.pth", map_location=self.device, weights_only=True))
                if use_sm and (rdir / "best_mask_downscaling.pth").exists():
                    md.load_state_dict(torch.load(rdir / "best_mask_downscaling.pth", map_location=self.device, weights_only=True))
            for p in dec.parameters():
                p.requires_grad = False
            if md is not None:
                for p in md.parameters():
                    p.requires_grad = False
            self.models[label] = {"soft_mask": use_sm, "decoder": dec, "mask_downscaling": md}

        self._img_cache: OrderedDict[str, Dict] = OrderedDict()
        self._max_cache = 4
        vram_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2) if self.device == "cuda" else 0.0
        print(f"[ENGINE READY] Allocated VRAM = {vram_mb:.1f} MB", flush=True)

    def _encode_image(self, rgb: np.ndarray, force_fresh: bool = False) -> Tuple[Dict, bool]:
        key = hashlib.md5(rgb.tobytes()).hexdigest() + f"_{rgb.shape}"
        if (not force_fresh) and key in self._img_cache:
            self._img_cache.move_to_end(key)
            return self._img_cache[key], True

        h, w = rgb.shape[:2]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        inp = self.sinet_tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        s_logit = self.sinet.predict_logits(inp)
        s_prob = torch.sigmoid(F.interpolate(s_logit, size=(h, w), mode="bilinear", align_corners=False)[0, 0])
        s_mm = ((s_prob - s_prob.min()) / (s_prob.max() - s_prob.min() + 1e-8)).cpu().numpy().astype(np.float32)
        sinet_bin = s_mm >= 0.5
        comps, boxes = extract_sinet_top_components(sinet_bin, max_boxes=8)

        if self.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        self.predictor.set_image(rgb)
        emb = self.predictor.get_image_embedding().detach().clone()

        if self.device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        entry = {
            "h": h,
            "w": w,
            "sinet_prob": s_mm,
            "sinet_bin": sinet_bin,
            "sinet_af": float(sinet_bin.sum()) / float(max(1, h * w)),
            "comps": comps,
            "boxes": boxes,
            "emb": emb,
            "sinet_ms": (t1 - t0) * 1000.0,
            "sam_enc_ms": (t2 - t1) * 1000.0,
        }
        self._img_cache[key] = entry
        if len(self._img_cache) > self._max_cache:
            self._img_cache.popitem(last=False)
        return entry, False

    @torch.no_grad()
    def infer(
        self,
        rgb_in: Optional[np.ndarray],
        gt_in: Optional[np.ndarray],
        model_label: str,
        policy_label: str,
        soft_mask_scale: float = 10.0,
        force_fresh: bool = False,
    ):
        if rgb_in is None:
            return None, None, None, None, None, "Please upload an image or pick a curated example below.", []

        rgb = np.asarray(rgb_in)
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]

        gt_bin: Optional[np.ndarray] = None
        if gt_in is not None:
            g_arr = np.asarray(gt_in)
            if g_arr.ndim == 3:
                g_arr = g_arr[:, :, 0]
            if g_arr.shape[:2] != (h, w):
                g_arr = cv2.resize(g_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_bin = g_arr > 127

        enc, cache_hit = self._encode_image(rgb, force_fresh=force_fresh)
        s_bin = enc["sinet_bin"]
        s_prob = enc["sinet_prob"]
        comps = enc["comps"]
        boxes = enc["boxes"]
        n_b = len(boxes)

        m_cfg = self.models[model_label]
        policy = get_policy_by_label(policy_label)

        if self.device == "cuda":
            torch.cuda.synchronize()
        t_dec0 = time.perf_counter()

        if n_b == 0:
            box_masks = np.zeros((0, h, w), dtype=bool)
            box_probs = np.zeros((0, h, w), dtype=np.float32)
            box_pred_ious = np.zeros((0,), dtype=np.float32)
            sam_union_bin = np.zeros((h, w), dtype=bool)
            sam_union_prob = np.zeros((h, w), dtype=np.float32)
        else:
            input_size = SAM_TRANSFORM.get_preprocess_shape(h, w, 1024)
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32, device=self.device)
            t_boxes = SAM_TRANSFORM.apply_boxes_torch(boxes_t, (h, w))
            sparse_e, dense_box_e = self.sam.prompt_encoder(points=None, boxes=t_boxes, masks=None)
            if m_cfg["soft_mask"]:
                m_np = build_box_soft_mask_input(s_prob, boxes, (h, w), logit_scale=float(soft_mask_scale))
                mask_in_t = torch.from_numpy(m_np).to(device=self.device, dtype=torch.float32)
                dense_e = m_cfg["mask_downscaling"](mask_in_t)
            else:
                dense_e = dense_box_e

            low_res_masks, iou_preds = m_cfg["decoder"](
                image_embeddings=enc["emb"],
                image_pe=self.image_pe,
                sparse_prompt_embeddings=sparse_e,
                dense_prompt_embeddings=dense_e,
                multimask_output=True,
            )
            up_logits = self.sam.postprocess_masks(low_res_masks, input_size=input_size, original_size=(h, w))
            ar = torch.arange(n_b, device=self.device)
            best_idx = iou_preds.argmax(dim=1)
            chosen_logits = up_logits[ar, best_idx]
            chosen_ious = iou_preds[ar, best_idx]

            box_masks = (chosen_logits > self.mask_thresh).cpu().numpy()
            box_probs = torch.sigmoid(chosen_logits).cpu().numpy().astype(np.float32)
            box_pred_ious = chosen_ious.cpu().numpy().astype(np.float32)
            sam_union_bin = box_masks.any(axis=0)
            sam_union_prob = box_probs.max(axis=0)

        iou_img = mask_iou(sam_union_bin, s_bin)
        ratio_img = float(sam_union_bin.sum()) / float(max(1, int(s_bin.sum())))
        box_feats = precompute_box_metrics(comps, box_masks, box_pred_ious, h, w)

        sample_dict = {
            "h": h,
            "w": w,
            "sinet_bin": s_bin,
            "sinet_prob": s_prob,
            "sinet_af": enc["sinet_af"],
            "sam_union_bin": sam_union_bin,
            "sam_union_prob": sam_union_prob,
            "iou_img": iou_img,
            "comps": comps,
            "box_masks": box_masks,
            "box_probs": box_probs,
            "box_feats": box_feats,
        }
        fin_bin, _fin_prob, info = apply_policy_to_sample(sample_dict, policy, need_prob=False)

        if self.device == "cuda":
            torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_ms = enc["sinet_ms"] + enc["sam_enc_ms"] + dec_ms

        # Per-box human-readable action table
        box_actions: List[str] = []
        table_rows: List[List] = []
        if policy.kind.startswith("box_") and n_b > 0:
            rev_flags, _ = decide_box_actions(box_feats, policy)
            for i, (bf, rev) in enumerate(zip(box_feats, rev_flags)):
                if rev:
                    act = "Revert SINet"
                elif policy.q_empty >= 0.0 and bf["ratio"] <= policy.rho_empty and bf["pred_iou"] <= policy.q_empty and bf["c_af"] <= policy.a_empty_max:
                    act = "Empty-Suppressed"
                elif bf["ratio"] <= 0.15:
                    act = "Empty-Suppressed"
                else:
                    act = "Keep SAM"
                box_actions.append(act)
                table_rows.append([
                    f"#{i+1}",
                    f"{bf['c_af']*100:.2f}%",
                    f"{bf['loc_iou']:.3f}",
                    f"{bf['ratio']:.2f}×",
                    f"{bf['pred_iou']:.3f}",
                    act,
                ])
        else:
            for i, bf in enumerate(box_feats):
                if info["img_reverted"] == 1:
                    act = "Revert SINet"
                elif bf["ratio"] <= 0.15:
                    act = "Empty-Suppressed"
                else:
                    act = "Keep SAM"
                box_actions.append(act)
                table_rows.append([
                    f"#{i+1}",
                    f"{bf['c_af']*100:.2f}%",
                    f"{bf['loc_iou']:.3f}",
                    f"{bf['ratio']:.2f}×",
                    f"{bf['pred_iou']:.3f}",
                    act,
                ])

        # Fallback status badge
        if info["img_reverted"] == 1:
            fb_status = "REVERTED to SINet-V2 (Safety Gate Triggered)"
        elif info["img_partial"] == 1:
            fb_status = f"PARTIAL PER-BOX FUSION ({info['boxes_reverted']}/{n_b} reverted, {info['boxes_empty_pt']} empty-box pass-through)"
        else:
            fb_status = "ACCEPTED SAM Refinement" + (f" ({info['boxes_empty_pt']} empty-box pass-through)" if info["boxes_empty_pt"] else "")

        # Compose telemetry markdown
        vram_cur = torch.cuda.memory_allocated(self.device) / (1024 ** 2) if self.device == "cuda" else 0.0
        cache_note = "*(Encoder cached for instant toggle; full cold runtime shown in parentheses)*" if cache_hit else "*(Fresh full end-to-end pass)*"
        md_lines = [
            f"### Live Telemetry — `{model_label}` + `{policy.short_name()}`",
            f"- **Decision**: **{fb_status}** | **Boxes**: `{n_b}` | **Whole-Image `IoU(SAM, SINet)`**: `{iou_img:.4f}` | **Area Ratio `|SAM|/|SINet|`**: `{ratio_img:.2f}×`",
            f"- **Latency** {cache_note}: SINet-V2 `{enc['sinet_ms']:.1f} ms` + SAM ViT-B Enc `{enc['sam_enc_ms']:.1f} ms` + Joint Decoder & Fallback **`{dec_ms:.1f} ms`** → Total **`{total_ms:.1f} ms` (`{1000.0/max(1e-3, total_ms):.2f} FPS`)** | VRAM `{vram_cur:.0f} MB`",
        ]
        if gt_bin is not None:
            d_sin, b_sin = mask_dice(s_bin, gt_bin), boundary_iou(s_bin, gt_bin, 0.02)
            d_raw, b_raw = mask_dice(sam_union_bin, gt_bin), boundary_iou(sam_union_bin, gt_bin, 0.02)
            d_fin, b_fin = mask_dice(fin_bin, gt_bin), boundary_iou(fin_bin, gt_bin, 0.02)
            md_lines.append(
                f"- **Live GT Evaluation**: "
                f"`SINet-V2` Dice `{d_sin:.4f}` / BIoU `{b_sin:.4f}` → "
                f"`SAM Raw (NoFB)` Dice `{d_raw:.4f}` / BIoU `{b_raw:.4f}` → "
                f"**`Final Delivered` Dice `{d_fin:.4f}` (`{d_fin - d_sin:+.4f}`) / BIoU `{b_fin:.4f}` (`{b_fin - b_sin:+.4f}`)**"
            )

        img_boxes = render_boxes_decisions(rgb, boxes, box_actions)
        img_sinet = render_sinet_heatmap(rgb, s_prob, s_bin)
        img_raw = render_overlay(rgb, sam_union_bin, gt_bin)
        img_final = render_overlay(rgb, fin_bin, gt_bin)
        img_cut = render_cutout(rgb, fin_bin)

        return img_boxes, img_sinet, img_raw, img_final, img_cut, "\n".join(md_lines), table_rows


def discover_curated_examples() -> List[List]:
    examples = []
    dev_p = ROOT / "cache" / "nc4k_sam_pipeline" / "prompts_meta_dev.json"
    if dev_p.exists():
        dev_rows = {str(r["id"]): r for r in json.loads(dev_p.read_text(encoding="utf-8"))}
        curated_dev = [
            ("4212", MODEL_CHOICES[0], POLICY_CHOICES[0]),  # Case 3: Chameleon + Branch
            ("4560", MODEL_CHOICES[0], POLICY_CHOICES[0]),  # Case 1: Ghillie Sniper
            ("3986", MODEL_CHOICES[0], POLICY_CHOICES[0]),  # Case 2: Bird + 3100px FP
            ("4650", MODEL_CHOICES[1], POLICY_CHOICES[1]),  # Case 5: Bark Moth + Empty Box
        ]
        for cid, m_lbl, p_lbl in curated_dev:
            r = dev_rows.get(cid)
            if r and Path(r["img"]).exists() and Path(r["gt"]).exists():
                examples.append([r["img"], r["gt"], m_lbl, p_lbl])

    # Add 1 zero-shot COD10K small-object example and 1 zero-shot CAMO example
    cod_p = ROOT / "cache" / "cod10k_sam_pipeline" / "prompts_cod10k_test.json"
    if cod_p.exists():
        cod_rows = json.loads(cod_p.read_text(encoding="utf-8"))
        for r in cod_rows:
            if (not r.get("is_overlap")) and 0.006 <= r.get("area_frac", 1.0) <= 0.018 and len(r.get("real_pred_boxes", [])) >= 1:
                if Path(r["img"]).exists() and Path(r["gt"]).exists():
                    examples.append([r["img"], r["gt"], MODEL_CHOICES[0], POLICY_CHOICES[0]])
                    break

    camo_p = ROOT / "cache" / "camo_sam_pipeline" / "prompts_camo_test.json"
    if camo_p.exists():
        camo_rows = json.loads(camo_p.read_text(encoding="utf-8"))
        for r in camo_rows:
            if 0.04 <= r.get("area_frac", 0.0) <= 0.14 and len(r.get("real_pred_boxes", [])) >= 1:
                if Path(r["img"]).exists() and Path(r["gt"]).exists():
                    examples.append([r["img"], r["gt"], MODEL_CHOICES[0], POLICY_CHOICES[0]])
                    break
    return examples


def _patch_gradio_pydantic_compat() -> None:
    """Fix gradio_client==1.3.0 + pydantic>=2.10 bool schema crash ('additionalProperties': True)."""
    no_proxy = os.environ.get("NO_PROXY", "")
    parts = [p.strip() for p in no_proxy.split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in parts:
            parts.append(host)
    os.environ["NO_PROXY"] = ",".join(parts)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]

    import gradio_client.utils as gc_utils

    if not getattr(gc_utils, "_cv2_bool_schema_patched", False):
        _orig_get_type = gc_utils.get_type
        _orig_js2py = gc_utils._json_schema_to_python_type

        def _safe_get_type(schema):
            if isinstance(schema, bool):
                return "Any"
            return _orig_get_type(schema)

        def _safe_js2py(schema, defs=None):
            if isinstance(schema, bool):
                return "Any"
            return _orig_js2py(schema, defs)

        gc_utils.get_type = _safe_get_type
        gc_utils._json_schema_to_python_type = _safe_js2py
        gc_utils._cv2_bool_schema_patched = True


def build_gradio_app(engine: CODRefinementEngine):
    _patch_gradio_pydantic_compat()
    import gradio as gr

    examples = discover_curated_examples()

    with gr.Blocks(title="SINet-V2 -> Joint Soft-Mask SAM | Camouflaged Object Segmentation") as demo:
        gr.Markdown(
            """
            # Camouflaged Object Segmentation: `SINet-V2 → Joint Soft-Mask SAM + Adaptive Consistency Fallback`
            **Live End-to-End Demo (RTX 4060 Laptop 8GB, ~270 ms/img full pass, ~15 ms instant model/policy toggle)**

            Upload any camouflaged image (or click a curated example below) to compare **Box-Only vs. Joint Soft-Mask SAM** and switch live between our **High-Gain (`ImgExpGate`)** and **Strict-Safety (`P0_AncBoxArea_QE`)** fallback gears.
            *(Overlay legend when GT is provided: **Green = TP**, **Red = FP**, **Blue = FN**, **Yellow = Pred Contour**.)*
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                in_rgb = gr.Image(label="1. Input Camouflaged Image (RGB)", type="numpy", height=290)
                in_gt = gr.Image(label="Optional Ground Truth Mask (for live Dice / BIoU)", type="numpy", height=180)
                model_dd = gr.Dropdown(choices=MODEL_CHOICES, value=MODEL_CHOICES[0], label="SAM Mask Decoder Variant")
                policy_dd = gr.Dropdown(choices=POLICY_CHOICES, value=POLICY_CHOICES[0], label="Consistency Fallback Gate")
                with gr.Row():
                    scale_sl = gr.Slider(minimum=2.0, maximum=15.0, value=10.0, step=1.0, label="Soft-Mask Logit Scale (Locked=10.0)")
                    fresh_cb = gr.Checkbox(value=False, label="Force Fresh Encoder Timing")
                run_btn = gr.Button("Run Segmentation & Refinement", variant="primary")

            with gr.Column(scale=2):
                telemetry_md = gr.Markdown("### Ready — upload an image or click a curated example below.")
                with gr.Row():
                    out_boxes = gr.Image(label="SINet-V2 Auto-Boxes & Per-Box Gate", height=250)
                    out_sinet = gr.Image(label="Upstream SINet-V2 Soft Prob Heatmap", height=250)
                with gr.Row():
                    out_raw = gr.Image(label="SAM Raw Output (NoFB)", height=250)
                    out_final = gr.Image(label="Final Delivered Mask (Post-Fallback)", height=250)
                    out_cut = gr.Image(label="Foreground Cutout", height=250)
                box_df = gr.Dataframe(
                    headers=["Box", "SINet Area", "Local IoU", "Area Ratio", "SAM pred_IoU", "Gate Action"],
                    label="Per-Box Observable Diagnostics (Zero GT Used)",
                    interactive=False,
                )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[in_rgb, in_gt, model_dd, policy_dd],
                outputs=[out_boxes, out_sinet, out_raw, out_final, out_cut, telemetry_md, box_df],
                fn=lambda r, g, m, p: engine.infer(r, g, m, p, 10.0, False),
                cache_examples=False,
                label="Curated Live Examples (Case 3 Chameleon, Case 1 Sniper, Case 2 Bird+FP, Case 5 Bark Moth, Zero-Shot COD10K & CAMO)",
            )

        inputs = [in_rgb, in_gt, model_dd, policy_dd, scale_sl, fresh_cb]
        outputs = [out_boxes, out_sinet, out_raw, out_final, out_cut, telemetry_md, box_df]
        run_btn.click(fn=engine.infer, inputs=inputs, outputs=outputs)
        model_dd.change(fn=engine.infer, inputs=inputs, outputs=outputs)
        policy_dd.change(fn=engine.infer, inputs=inputs, outputs=outputs)

    return demo


def run_self_test(engine: CODRefinementEngine) -> None:
    examples = discover_curated_examples()
    assert len(examples) >= 4, f"Expected >=4 curated examples, found {len(examples)}"
    print(f"[SELF-TEST] Found {len(examples)} curated examples. Testing Case 3 (4212) across BoxOnly vs Mixed-SM...", flush=True)
    rgb = np.asarray(Image.open(examples[0][0]).convert("RGB"))
    gt = np.asarray(Image.open(examples[0][1]).convert("L"))

    for m_lbl in [MODEL_CHOICES[2], MODEL_CHOICES[0]]:
        for p_lbl in [POLICY_CHOICES[4], POLICY_CHOICES[0], POLICY_CHOICES[1]]:
            res = engine.infer(rgb, gt, m_lbl, p_lbl, 10.0, force_fresh=False)
            assert res[0].shape == rgb.shape and res[3].shape == rgb.shape
            print(f"\n--- {m_lbl} | {p_lbl} ---\n{res[5]}\nBoxes: {res[6]}")
    print("\n[SELF-TEST PASSED] Gradio demo engine verified cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    engine = CODRefinementEngine()
    if args.self_test:
        run_self_test(engine)
        return

    demo = build_gradio_app(engine)
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=False)


if __name__ == "__main__":
    main()

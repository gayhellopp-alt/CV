"""P3: Real end-to-end warmed batch=1 latency & peak GPU VRAM benchmark for V2 SoftMask pipeline.

Measures real end-to-end inference (NO cached SAM embeddings, NO cached SINet predictions!) on the exact same
NC4K-meta-dev subset (10 warmup + 100 timed images) as V1 benchmark_latency_and_visuals.py, comparing:
  1) V1 Box-Only (real_pred + ImgFixed(0.70))
  2) V2 SoftMask High-Gain (mixed_pred_jitter_softmask + ImgExpGate(0.35/0.70, r=1.50))
  3) V2 SoftMask Strict-Safety (mixed_pred_jitter_softmask + P0_AncBoxArea_QE)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.adaptive_fallback import (
    FallbackPolicy,
    apply_policy_to_sample,
    decode_per_box_from_cached_embedding,
    extract_sinet_top_components,
    precompute_box_metrics,
)
from src.datasets import load_rgb_image
from src.metrics_and_matching import mask_iou
from src.model_wrapper import SINetV2Wrapper


@torch.no_grad()
def run_mode_benchmark(
    mode_name: str,
    dev_rows: List[Dict],
    sinet: SINetV2Wrapper,
    sinet_tf,
    sam,
    predictor: SamPredictor,
    use_soft_mask: bool,
    policy: FallbackPolicy,
    device: str,
    n_warmup: int = 10,
    n_measure: int = 100,
) -> Dict:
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

        # 1) SINet-V2 forward + top-8 8-CC box extraction
        inp = sinet_tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
        s_logit = sinet.predict_logits(inp)
        s_prob = torch.sigmoid(F.interpolate(s_logit, size=(h, w), mode="bilinear", align_corners=False)[0, 0])
        s_mm = ((s_prob - s_prob.min()) / (s_prob.max() - s_prob.min() + 1e-8)).cpu().numpy().astype(np.float32)
        sinet_bin = s_mm >= 0.5
        comps, boxes = extract_sinet_top_components(sinet_bin, max_boxes=8)

        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # 2) SAM ViT-B Image Encoder
        predictor.set_image(rgb)
        emb = predictor.get_image_embedding()

        if device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        # 3) SAM Mask Decoder (m=3) [+ SoftMask 256x256 input] + Locked Fallback Gate
        box_masks, box_probs, box_pred_ious = decode_per_box_from_cached_embedding(
            sam,
            emb,
            (h, w),
            boxes,
            multimask_output=True,
            sinet_prob=(s_mm if use_soft_mask else None),
            soft_mask_scale=10.0,
        )
        if len(boxes) == 0:
            sam_union_bin = np.zeros((h, w), dtype=bool)
            sam_union_prob = np.zeros((h, w), dtype=np.float32)
        else:
            sam_union_bin = box_masks.any(axis=0)
            sam_union_prob = box_probs.max(axis=0)

        iou_img = mask_iou(sam_union_bin, sinet_bin)
        box_feats = precompute_box_metrics(comps, box_masks, box_pred_ious, h, w) if policy.kind.startswith("box_") else []
        sample_dict = {
            "h": h,
            "w": w,
            "sinet_bin": sinet_bin,
            "sinet_prob": s_mm,
            "sinet_af": float(sinet_bin.sum()) / float(max(1, h * w)),
            "sam_union_bin": sam_union_bin,
            "sam_union_prob": sam_union_prob,
            "iou_img": iou_img,
            "comps": comps,
            "box_masks": box_masks,
            "box_probs": box_probs,
            "box_feats": box_feats,
        }
        _fin_bin, _fin_prob, _info = apply_policy_to_sample(sample_dict, policy, need_prob=False)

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

    res = {
        "mode": mode_name,
        "use_soft_mask": use_soft_mask,
        "policy": policy.short_name(),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "n_warmup": n_warmup,
        "n_measure": len(t_total),
        "mean_boxes_per_img": round(float(np.mean(n_boxes_list)), 2),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "sinet_v2_plus_boxes": stats(t_sinet),
        "sam_vit_b_image_encoder": stats(t_sam_enc),
        "sam_decoder_plus_fallback": stats(t_sam_dec),
        "full_end_to_end": stats(t_total),
        "fps_end_to_end_median": round(1000.0 / float(np.median(t_total)), 2),
    }
    print(
        f"[{mode_name}] Total med={res['full_end_to_end']['median_ms']:.2f} ms ({res['fps_end_to_end_median']:.2f} FPS) | "
        f"SINet={res['sinet_v2_plus_boxes']['median_ms']:.2f} ms | "
        f"SAM_Enc={res['sam_vit_b_image_encoder']['median_ms']:.2f} ms | "
        f"Dec+FB={res['sam_decoder_plus_fallback']['median_ms']:.2f} ms | "
        f"PeakVRAM={res['peak_vram_mb']:.1f} MB",
        flush=True,
    )
    return res


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_rows = json.loads((ROOT / "cache" / "nc4k_sam_pipeline" / "prompts_meta_dev.json").read_text(encoding="utf-8"))

    sinet = SINetV2Wrapper(str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"), device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    sam = sam_model_registry["vit_b"](checkpoint=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth")).to(device).eval()
    frozen_md = {k: v.clone().cpu() for k, v in sam.prompt_encoder.mask_downscaling.state_dict().items()}
    predictor = SamPredictor(sam)

    results = {}

    # 1) V1 Box-Only reference
    sam.mask_decoder.load_state_dict(torch.load(ROOT / "results" / "sam_m3_runs" / "real_pred" / "best_decoder.pth", map_location=device, weights_only=True))
    sam.prompt_encoder.mask_downscaling.load_state_dict(frozen_md)
    results["v1_box_only_img070"] = run_mode_benchmark(
        "V1_BoxOnly_ImgFixed0.70", dev_rows, sinet, sinet_tf, sam, predictor,
        use_soft_mask=False, policy=FallbackPolicy("img_fixed", tau_fixed=0.70), device=device,
    )

    # Load V2 Mixed-SM weights
    v2_dir = ROOT / "results" / "sam_m3_runs_p1" / "mixed_pred_jitter_softmask_s42"
    sam.mask_decoder.load_state_dict(torch.load(v2_dir / "best_decoder.pth", map_location=device, weights_only=True))
    sam.prompt_encoder.mask_downscaling.load_state_dict(torch.load(v2_dir / "best_mask_downscaling.pth", map_location=device, weights_only=True))

    # 2) V2 SoftMask High-Gain (ImgExpGate)
    results["v2_softmask_expgate"] = run_mode_benchmark(
        "V2_MixedSM_ImgExpGate", dev_rows, sinet, sinet_tf, sam, predictor,
        use_soft_mask=True, policy=FallbackPolicy("img_exp_gate", tau_fixed=0.35, tau_exp=0.70, rho_exp=1.50), device=device,
    )

    # 3) V2 SoftMask Strict-Safety (P0_AncBoxArea_QE)
    results["v2_softmask_p0_box"] = run_mode_benchmark(
        "V2_MixedSM_P0_AncBoxArea_QE", dev_rows, sinet, sinet_tf, sam, predictor,
        use_soft_mask=True, policy=FallbackPolicy("box_area_bin", tau_s=0.30, tau_m=0.70, tau_l=0.70, q_empty=0.15), device=device,
    )

    out_p = ROOT / "results" / "pre_figures" / "v2_end2end_latency_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] V2 end-to-end latency benchmark -> {out_p}")


if __name__ == "__main__":
    main()

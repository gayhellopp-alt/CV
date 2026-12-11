"""Prepare SINet-V2 probability maps, top-8 CC boxes, and SAM ViT-B FP16 embeddings
for CAMO (250) and CHAMELEON (76), matching the exact COD10K-test cache protocol.

ZERO ground-truth adaptation or threshold tuning: purely caches upstream predictions and embeddings.
"""
from __future__ import annotations

import argparse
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
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_rgb_image
from src.metrics_and_matching import extract_connected_components
from src.model_wrapper import SINetV2Wrapper
from src.sam_utils import mask_to_box_xyxy


def cache_dataset(
    name: str,
    ds_root: Path,
    cache_root: Path,
    sinet: SINetV2Wrapper,
    sinet_tf,
    predictor: SamPredictor,
    device: str,
    max_boxes: int = 8,
) -> List[Dict]:
    manifest_path = cache_root / f"prompts_{name.lower()}_test.json"
    if manifest_path.exists():
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(rows) > 0 and all(Path(r["sam_emb"]).exists() and Path(r["sinet_prob"]).exists() for r in rows):
            print(f"[CACHE] Reusing complete {name} cache ({len(rows)} imgs) at {manifest_path}", flush=True)
            return rows

    emb_dir = cache_root / "sam_emb"
    sinet_dir = cache_root / "sinet_preds"
    emb_dir.mkdir(parents=True, exist_ok=True)
    sinet_dir.mkdir(parents=True, exist_ok=True)

    img_dir = ds_root / "Imgs"
    gt_dir = ds_root / "GT"
    gt_files = sorted([p for p in gt_dir.glob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")])
    img_by_stem = {p.stem: p for p in img_dir.glob("*") if p.is_file()}

    rows: List[Dict] = []
    t0 = time.time()
    with torch.inference_mode():
        for gt_p in tqdm(gt_files, desc=f"Caching {name}"):
            stem = gt_p.stem
            img_p = img_by_stem.get(stem)
            if img_p is None:
                raise FileNotFoundError(f"[{name}] Missing RGB image for GT {gt_p}")

            rgb = load_rgb_image(str(img_p))
            gt_union = load_binary_gt(str(gt_p))
            h, w = gt_union.shape
            if rgb.shape[:2] != (h, w):
                rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))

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
                "h": int(h),
                "w": int(w),
                "area_frac": round(area_frac, 6),
                "n_gt_cc": len(gt_ccs),
                "gt_cc_boxes": gt_boxes,
                "real_pred_boxes": real_boxes,
            })

    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[CACHE DONE] {name}: {len(rows)} imgs cached in {(time.time() - t0)/60:.1f} min -> {manifest_path}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sinet_weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--sam_weights", type=str, default=str(ROOT / "checkpoints" / "SAM" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--max_boxes", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sinet = SINetV2Wrapper(args.sinet_weights, device=device)
    sinet_tf = transforms.Compose([
        transforms.Resize((352, 352)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device).eval()
    predictor = SamPredictor(sam)

    camo_rows = cache_dataset(
        "CAMO",
        ROOT / "data" / "CAMO",
        ROOT / "cache" / "camo_sam_pipeline",
        sinet,
        sinet_tf,
        predictor,
        device,
        max_boxes=args.max_boxes,
    )
    cham_rows = cache_dataset(
        "CHAMELEON",
        ROOT / "data" / "CHAMELEON",
        ROOT / "cache" / "chameleon_sam_pipeline",
        sinet,
        sinet_tf,
        predictor,
        device,
        max_boxes=args.max_boxes,
    )
    assert len(camo_rows) == 250, f"Expected 250 CAMO imgs, got {len(camo_rows)}"
    assert len(cham_rows) == 76, f"Expected 76 CHAMELEON imgs, got {len(cham_rows)}"
    print("[ALL DONE] CAMO (250) and CHAMELEON (76) caches verified.")


if __name__ == "__main__":
    main()

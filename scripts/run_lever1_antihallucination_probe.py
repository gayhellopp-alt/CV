"""Lever 1 fast feasibility prototype: Open-World Anti-Hallucination Local Calibration Head.

Freezes Res2Net-50 + RFBs + NCD + RS5 + RS4, and fine-tunes ONLY a tiny residual calibration head
(plus optional RS3 last convs) on mixed positive + pure-background negative local crops from NC4K-meta-train,
then evaluates BEFORE vs AFTER on untouched NC4K-meta-dev!
"""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_binary_gt, load_instance_map, load_rgb_image, make_or_load_nc4k_splits
from src.metrics_and_matching import (
    evaluate_local_window,
    extract_connected_components,
    extract_gt_instances,
    instance_coverages,
    mask_dice,
)
from src.model_wrapper import SINetV2Wrapper, logits_to_prob_raw
from src.windows import build_global_and_crop_batch, get_grid_windows


class LocalCropPairDataset(Dataset):
    """Pre-indexed local crops (positive object crops + pure-background empty crops) from NC4K-meta-train."""

    def __init__(self, samples: List[Tuple[str, str, Tuple[int, int, int, int], bool]], input_size: int = 352):
        self.samples = samples
        self.input_size = input_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gt_path, (y1, x1, y2, x2), is_empty = self.samples[idx]
        rgb = load_rgb_image(img_path)
        gt = load_binary_gt(gt_path)

        crop_rgb = rgb[y1:y2, x1:x2]
        crop_gt = gt[y1:y2, x1:x2].astype(np.float32)

        crop_rgb = cv2.resize(crop_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        crop_gt = cv2.resize(crop_gt, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)

        # Random horizontal flip
        if random.random() < 0.5:
            crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1, :])
            crop_gt = np.ascontiguousarray(crop_gt[:, ::-1])

        x = crop_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        y = crop_gt[None, :, :]
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(1.0 if is_empty else 0.0)


class AntiHallucinationCalibrator(nn.Module):
    """Zero-initialized lightweight calibration head on top of frozen SINet-V2 features & logits.

    Inputs: x2_rfb (32ch, 44x44), x3_rfb up (32ch, 44x44), x4_rfb up (32ch, 44x44),
            S_3 (1ch, 44x44), S_g (1ch, 44x44) -> predicts spatial logit correction + global empty-window gate bias.
    At init, outputs exact 0 delta -> identical to official SINet-V2!
    """

    def __init__(self, hidden: int = 48):
        super().__init__()
        in_ch = 32 * 3 + 2  # 98 channels
        self.spatial_head = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        # Global empty-crop suppression scalar bias (learns to shift logits strongly negative on pure background!)
        self.global_gate = nn.Sequential(
            nn.Linear(in_ch * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        # Zero-init final layers so starting behavior == frozen SINet-V2
        nn.init.zeros_(self.spatial_head[-1].weight)
        nn.init.zeros_(self.spatial_head[-1].bias)
        nn.init.zeros_(self.global_gate[-1].weight)
        nn.init.zeros_(self.global_gate[-1].bias)

    def forward(self, feats: dict, base_s3_pred: torch.Tensor) -> torch.Tensor:
        f2 = feats["x2_rfb"]  # (B, 32, 44, 44)
        h2, w2 = f2.shape[2:]
        f3 = F.interpolate(feats["x3_rfb"], size=(h2, w2), mode="bilinear", align_corners=False)
        f4 = F.interpolate(feats["x4_rfb"], size=(h2, w2), mode="bilinear", align_corners=False)
        s3 = feats["S_3"]
        sg = feats["S_g"]
        cat = torch.cat([f2, f3, f4, s3, sg], dim=1)  # (B, 98, 44, 44)

        delta_spatial = self.spatial_head(cat)  # (B, 1, 44, 44)
        pooled = torch.cat([cat.mean(dim=(2, 3)), cat.amax(dim=(2, 3))], dim=1)  # (B, 196)
        # Constrain global bias to negative/moderate range or unconstrained residual
        delta_global = self.global_gate(pooled).view(-1, 1, 1, 1)

        delta_full = F.interpolate(
            delta_spatial + delta_global,
            size=base_s3_pred.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        return base_s3_pred + delta_full


def anti_hallucination_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    is_empty: torch.Tensor,
    neg_topk_weight: float = 2.0,
) -> torch.Tensor:
    """BCE + Dice on positive crops; BCE + Top-5% Hard-Negative Max-Blob BCE on empty crops."""
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # (B, 1, H, W)
    probs = torch.sigmoid(logits)

    pos_mask = is_empty < 0.5
    neg_mask = is_empty >= 0.5

    loss = torch.tensor(0.0, device=logits.device)
    if pos_mask.any():
        p_bce = bce_map[pos_mask].mean()
        p_prob = probs[pos_mask]
        p_tgt = targets[pos_mask]
        inter = (p_prob * p_tgt).sum(dim=(1, 2, 3))
        union = p_prob.sum(dim=(1, 2, 3)) + p_tgt.sum(dim=(1, 2, 3))
        dice_loss = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()
        loss = loss + p_bce + dice_loss

    if neg_mask.any():
        n_bce_map = bce_map[neg_mask].flatten(1)  # (Bn, H*W)
        n_bce_mean = n_bce_map.mean()
        # Top-5% hardest pixels in pure-background window directly crush localized hallucination blobs
        k = max(1, int(0.05 * n_bce_map.shape[1]))
        topk_vals, _ = torch.topk(n_bce_map, k=k, dim=1)
        n_bce_topk = topk_vals.mean()
        loss = loss + n_bce_mean + neg_topk_weight * n_bce_topk

    return loss


def build_train_crops(records: List[dict], max_imgs: int = 800, seed: int = 42):
    rng = random.Random(seed)
    pos_samples = []
    neg_samples = []
    for rec in tqdm(records[:max_imgs], desc="Indexing train crops"):
        gt = load_binary_gt(rec["gt"])
        h, w = gt.shape
        wins = get_grid_windows(h, w, grid_n=3, win_frac=0.5)
        pos_w = []
        neg_w = []
        for wb in wins:
            y1, x1, y2, x2 = wb
            fg_ratio = float(gt[y1:y2, x1:x2].mean())
            if fg_ratio == 0.0:
                neg_w.append(wb)
            elif fg_ratio >= 0.005:
                pos_w.append((fg_ratio, wb))
        # Prioritize smaller/harder foreground windows + up to 2 empty windows per image
        pos_w.sort(key=lambda t: t[0])
        for _, wb in pos_w[:2]:
            pos_samples.append((rec["img"], rec["gt"], wb, False))
        rng.shuffle(neg_w)
        for wb in neg_w[:2]:
            neg_samples.append((rec["img"], rec["gt"], wb, True))

    # Balance pos and neg roughly 1:1
    m = min(len(pos_samples), len(neg_samples))
    rng.shuffle(pos_samples)
    rng.shuffle(neg_samples)
    samples = pos_samples[:m] + neg_samples[:m]
    rng.shuffle(samples)
    print(f"[INFO] Built {len(samples)} balanced crops ({m} pos + {m} empty-bg neg) from {min(len(records), max_imgs)} train imgs")
    return samples


@torch.no_grad()
def evaluate_dev_after_calibration(
    wrapper: SINetV2Wrapper,
    calibrator: AntiHallucinationCalibrator,
    dev_records: List[dict],
    device: str,
) -> dict:
    """Evaluate calibrated local windows on untouched NC4K-meta-dev (keeping global M_0 from frozen SINet-V2)."""
    wrapper.eval()
    calibrator.eval()
    kernel_dil = np.ones((15, 15), np.uint8)

    empty_total = 0
    empty_trig_before = 0
    empty_trig_after = 0
    empty_pix_before = 0.0
    empty_pix_after = 0.0

    stats_before = {"respeak": [], "oracle1": [], "oracle1_skip": [], "rand_fp": [], "rand_rec01": [], "rand_dd": []}
    stats_after = {"respeak": [], "oracle1": [], "oracle1_skip": [], "rand_fp": [], "rand_rec01": [], "rand_dd": []}
    tot_m0 = 0
    tot_m01 = 0
    rng = np.random.default_rng(42)

    for rec in tqdm(dev_records, desc="Evaluating Lever 1 on NC4K-dev"):
        rgb = load_rgb_image(rec["img"])
        gt_union = load_binary_gt(rec["gt"])
        h, w = gt_union.shape
        if rec["inst"]:
            inst_map = load_instance_map(rec["inst"])
            if inst_map.shape[:2] != (h, w):
                inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_instances = extract_gt_instances(inst_map)
        else:
            gt_instances = []
        if not gt_instances:
            gt_instances = extract_connected_components(gt_union, min_area_ratio=0.0, min_pixels=16)

        windows = get_grid_windows(h, w, grid_n=3, win_frac=0.5)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
        batch_352 = build_global_and_crop_batch(img_t, windows, input_size=352)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits_raw, feats_all = wrapper.forward_full(batch_352, return_backbone=False)
            # Apply calibrator ONLY to local windows (indices 1..9)
            local_feats = {k: v[1:] for k, v in feats_all.items()}
            logits_cal_local = calibrator(local_feats, logits_raw[1:])

        logits_raw = logits_raw.float()
        logits_cal_local = logits_cal_local.float()

        # Global M_0 strictly from frozen SINet-V2
        global_logit_hw = F.interpolate(logits_raw[0:1], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        prob_raw_hw = logits_to_prob_raw(global_logit_hw).cpu().numpy()
        m0 = prob_raw_hw >= 0.5
        base_dice = mask_dice(m0, gt_union)
        covs_0 = instance_coverages(m0, gt_instances)

        tot_m0 += sum(1 for c in covs_0 if c == 0.0)
        tot_m01 += sum(1 for c in covs_0 if c < 0.1)

        m0_dil = cv2.dilate(m0.astype(np.uint8), kernel_dil, iterations=1).astype(bool)
        residual_prob = prob_raw_hw * np.logical_not(m0_dil).astype(np.float32)
        respeak_k = int(np.argmax([float(residual_prob[y1:y2, x1:x2].max()) for (y1, x1, y2, x2) in windows]))
        rand_k = int(rng.integers(0, 9))

        ev_b_list = []
        ev_a_list = []
        for k, wb in enumerate(windows):
            y1, x1, y2, x2 = wb
            wh, ww = y2 - y1, x2 - x1

            pb = torch.sigmoid(
                F.interpolate(logits_raw[k + 1 : k + 2], size=(wh, ww), mode="bilinear", align_corners=False)[0, 0]
            ).cpu().numpy()
            pa = torch.sigmoid(
                F.interpolate(logits_cal_local[k : k + 1], size=(wh, ww), mode="bilinear", align_corners=False)[0, 0]
            ).cpu().numpy()

            bb = pb >= 0.5
            ba = pa >= 0.5

            if not bool(gt_union[y1:y2, x1:x2].any()):
                empty_total += 1
                if len(extract_connected_components(bb)) > 0:
                    empty_trig_before += 1
                if len(extract_connected_components(ba)) > 0:
                    empty_trig_after += 1
                empty_pix_before += float(bb.mean())
                empty_pix_after += float(ba.mean())

            full_b = np.zeros((h, w), dtype=bool)
            full_b[y1:y2, x1:x2] = bb
            full_a = np.zeros((h, w), dtype=bool)
            full_a[y1:y2, x1:x2] = ba

            ev_b_list.append(evaluate_local_window(full_b, m0, gt_instances, gt_union, covs_0, wb, base_dice, "iop_dedup"))
            ev_a_list.append(evaluate_local_window(full_a, m0, gt_instances, gt_union, covs_0, wb, base_dice, "iop_dedup"))

        for store, evs in [(stats_before, ev_b_list), (stats_after, ev_a_list)]:
            store["respeak"].append(evs[respeak_k])
            store["rand_fp"].append(evs[rand_k].new_fp)
            store["rand_rec01"].append(evs[rand_k].recovered_lt01)
            store["rand_dd"].append(evs[rand_k].delta_dice)
            best = max(evs, key=lambda e: (e.recovered_lt01, e.recovered_strict0, -e.new_fp, e.delta_dice))
            store["oracle1"].append(best)
            store["oracle1_skip"].append(best if best.recovered_lt01 > 0 else None)

    def summarize(store):
        n = len(dev_records)
        def agg(ev_list):
            r0 = sum(e.recovered_strict0 for e in ev_list if e is not None)
            r01 = sum(e.recovered_lt01 for e in ev_list if e is not None)
            fp = sum(e.new_fp for e in ev_list if e is not None) / n
            dd = float(np.mean([e.delta_dice if e is not None else 0.0 for e in ev_list]))
            return {"rec0": r0, "rec01": r01, "new_fp_per_img": fp, "delta_dice": dd}
        return {
            "random1": {
                "rec01": int(sum(store["rand_rec01"])),
                "new_fp_per_img": float(np.mean(store["rand_fp"])),
                "delta_dice": float(np.mean(store["rand_dd"])),
            },
            "respeak1": agg(store["respeak"]),
            "oracle1": agg(store["oracle1"]),
            "oracle1_skip": agg(store["oracle1_skip"]),
        }

    return {
        "n_dev": len(dev_records),
        "tot_m0": tot_m0,
        "tot_m01": tot_m01,
        "empty_total": empty_total,
        "empty_fpr_before": empty_trig_before / max(1, empty_total),
        "empty_fpr_after": empty_trig_after / max(1, empty_total),
        "empty_pix_before": empty_pix_before / max(1, empty_total),
        "empty_pix_after": empty_pix_after / max(1, empty_total),
        "before": summarize(stats_before),
        "after": summarize(stats_after),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc4k_root", type=str, default=str(ROOT / "data" / "NC4K"))
    parser.add_argument("--weights", type=str, default=str(ROOT / "checkpoints" / "SINet_V2" / "Net_epoch_best.pth"))
    parser.add_argument("--split_json", type=str, default=str(ROOT / "data" / "nc4k_splits.json"))
    parser.add_argument("--train_imgs", type=int, default=800)
    parser.add_argument("--dev_imgs", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--neg_topk_weight", type=float, default=2.0)
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "lever1_probe"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = make_or_load_nc4k_splits(Path(args.nc4k_root), Path(args.split_json))
    train_samples = build_train_crops(splits["meta_train"], max_imgs=args.train_imgs)
    loader = DataLoader(
        LocalCropPairDataset(train_samples, input_size=352),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    wrapper = SINetV2Wrapper(args.weights, device=device)
    for p in wrapper.parameters():
        p.requires_grad = False
    wrapper.eval()

    calibrator = AntiHallucinationCalibrator(hidden=48).to(device)
    n_params = sum(p.numel() for p in calibrator.parameters())
    print(f"[INFO] AntiHallucinationCalibrator params: {n_params:,} (SINet-V2 100% frozen)")

    optimizer = torch.optim.AdamW(calibrator.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        calibrator.train()
        wrapper.eval()
        loss_sum = 0.0
        steps = 0
        for x, y, is_empty in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            is_empty = is_empty.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                base_logits, feats = wrapper.forward_full(x, return_backbone=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                cal_logits = calibrator(feats, base_logits)
                loss = anti_hallucination_loss(cal_logits.float(), y, is_empty, neg_topk_weight=args.neg_topk_weight)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()
        print(f"  Epoch {ep:02d}/{args.epochs} | train_loss: {loss_sum/max(1,steps):.4f} | elapsed: {time.time()-t0:.1f}s")

    torch.save(calibrator.state_dict(), out_dir / "calibrator_head.pth")
    res = evaluate_dev_after_calibration(wrapper, calibrator, splits["meta_dev"][: args.dev_imgs], device)
    with open(out_dir / "lever1_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    lines = [
        "=" * 90,
        f"LEVER 1 FEASIBILITY PROOF: ANTI-HALLUCINATION CALIBRATOR ({n_params:,} params, {args.epochs} epochs)",
        "=" * 90,
        f"Untouched NC4K-dev (N={res['n_dev']}, Missed c=0: {res['tot_m0']}, Missed c<0.1: {res['tot_m01']})",
        f"Empty Pure-Background Windows (n={res['empty_total']}):",
        f"  Empty-Window FPR:        BEFORE {100*res['empty_fpr_before']:6.2f}%  -->  AFTER {100*res['empty_fpr_after']:6.2f}%",
        f"  Empty-Window FP Pixels:  BEFORE {100*res['empty_pix_before']:6.2f}%  -->  AFTER {100*res['empty_pix_after']:6.2f}%",
        "",
        "1-Window Re-Glance Impact (raw sigmoid >= 0.5 + IoP dedup):",
        f"  Random-1:         BEFORE rec01={res['before']['random1']['rec01']:3d}, NewFP/img={res['before']['random1']['new_fp_per_img']:.3f}, dDice={res['before']['random1']['delta_dice']:+.4f}"
        f"  -->  AFTER rec01={res['after']['random1']['rec01']:3d}, NewFP/img={res['after']['random1']['new_fp_per_img']:.3f}, dDice={res['after']['random1']['delta_dice']:+.4f}",
        f"  Masked-ResPeak-1: BEFORE rec01={res['before']['respeak1']['rec01']:3d}, NewFP/img={res['before']['respeak1']['new_fp_per_img']:.3f}, dDice={res['before']['respeak1']['delta_dice']:+.4f}"
        f"  -->  AFTER rec01={res['after']['respeak1']['rec01']:3d}, NewFP/img={res['after']['respeak1']['new_fp_per_img']:.3f}, dDice={res['after']['respeak1']['delta_dice']:+.4f}",
        f"  Oracle-1 (force): BEFORE rec01={res['before']['oracle1']['rec01']:3d}, NewFP/img={res['before']['oracle1']['new_fp_per_img']:.3f}, dDice={res['before']['oracle1']['delta_dice']:+.4f}"
        f"  -->  AFTER rec01={res['after']['oracle1']['rec01']:3d}, NewFP/img={res['after']['oracle1']['new_fp_per_img']:.3f}, dDice={res['after']['oracle1']['delta_dice']:+.4f}",
        f"  Oracle-1 (skip):  BEFORE rec01={res['before']['oracle1_skip']['rec01']:3d}, NewFP/img={res['before']['oracle1_skip']['new_fp_per_img']:.3f}, dDice={res['before']['oracle1_skip']['delta_dice']:+.4f}"
        f"  -->  AFTER rec01={res['after']['oracle1_skip']['rec01']:3d}, NewFP/img={res['after']['oracle1_skip']['new_fp_per_img']:.3f}, dDice={res['after']['oracle1_skip']['delta_dice']:+.4f}",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    with open(out_dir / "lever1_report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()

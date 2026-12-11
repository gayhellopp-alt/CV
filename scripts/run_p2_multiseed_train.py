"""P2 Full 5-Group Multi-Seed Trainer (strictly train_fit=2100, train_cal=400; ZERO blind-test access).

Completes 3-seed coverage (seed=42, 43, 44) across all 5 core ablation groups under identical hyperparams
(epochs=15, batch_size=8, lr=5e-5, wd=1e-4, FP32, soft_mask_scale=10.0):
  1. real_pred_softmask         : s42 (existing in sam_m3_runs_p1) + s43, s44
  2. mixed_pred_jitter_softmask : s42 (existing in sam_m3_runs_p1) + s43, s44
  3. real_pred                  : s42 (existing in sam_m3_runs)    + s43, s44
  4. jitter_gt_matched_clean    : s42, s43, s44 (strictly train_fit-only empty size pool)
  5. jitter_gt_no_empty         : s42 (existing in sam_m3_runs)    + s43, s44

Resumable: skips any run whose best_decoder.pth and train_log.json already exist.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
OUT_ROOT = ROOT / "results" / "sam_m3_runs_p2"


JOBS = [
    # Priority order: P1 SoftMask primary models -> Box-Only primary -> Jitter ablations
    ("real_pred_softmask_s43", "p1", "real_pred_softmask", 43, True),
    ("real_pred_softmask_s44", "p1", "real_pred_softmask", 44, True),
    ("mixed_pred_jitter_softmask_s43", "p1", "mixed_pred_jitter_softmask", 43, True),
    ("mixed_pred_jitter_softmask_s44", "p1", "mixed_pred_jitter_softmask", 44, True),
    ("real_pred_s43", "m3", "real_pred", 43, False),
    ("real_pred_s44", "m3", "real_pred", 44, False),
    ("jitter_gt_matched_clean_s42", "p1", "jitter_gt_matched_clean", 42, False),
    ("jitter_gt_matched_clean_s43", "p1", "jitter_gt_matched_clean", 43, False),
    ("jitter_gt_matched_clean_s44", "p1", "jitter_gt_matched_clean", 44, False),
    ("jitter_gt_no_empty_s43", "m3", "jitter_gt_no_empty", 43, False),
    ("jitter_gt_no_empty_s44", "m3", "jitter_gt_no_empty", 44, False),
]


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    progress_path = OUT_ROOT / "p2_multiseed_progress.json"
    t_all = time.time()
    records = []

    for idx, (tag, script_kind, mode, seed, is_sm) in enumerate(JOBS, start=1):
        out_dir = OUT_ROOT / tag
        ckpt = out_dir / "best_decoder.pth"
        log_p = out_dir / "train_log.json"

        if ckpt.exists() and log_p.exists():
            meta = json.loads(log_p.read_text(encoding="utf-8"))
            print(
                f"[{idx:02d}/{len(JOBS)}] SKIP existing {tag} | best_ep={meta.get('best_epoch')} "
                f"cal_dice={meta.get('best_cal_dice')}",
                flush=True,
            )
            records.append({
                "tag": tag,
                "status": "skipped_existing",
                "best_epoch": meta.get("best_epoch"),
                "best_cal_dice": meta.get("best_cal_dice"),
                "out_dir": str(out_dir),
            })
            progress_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            continue

        script = ROOT / "scripts" / ("train_sam_decoder_p1.py" if script_kind == "p1" else "train_sam_decoder_m3.py")
        cmd = [
            PY, "-u", str(script),
            "--mode", mode,
            "--epochs", "15",
            "--batch_size", "8",
            "--lr", "5e-5",
            "--seed", str(seed),
            "--out_dir", str(out_dir),
        ]
        if is_sm:
            cmd.extend(["--soft_mask_scale", "10.0"])

        print(f"\n[{idx:02d}/{len(JOBS)}] START {tag}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        ret = subprocess.run(cmd, check=False)
        elapsed_min = (time.time() - t0) / 60.0
        if ret.returncode != 0:
            print(f"[ERROR] {tag} failed with returncode={ret.returncode} after {elapsed_min:.1f} min", flush=True)
            records.append({"tag": tag, "status": "failed", "returncode": ret.returncode, "elapsed_min": round(elapsed_min, 2)})
            progress_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            sys.exit(ret.returncode)

        meta = json.loads(log_p.read_text(encoding="utf-8"))
        print(
            f"[{idx:02d}/{len(JOBS)}] DONE  {tag} in {elapsed_min:.1f} min | "
            f"best_ep={meta.get('best_epoch')} cal_dice={meta.get('best_cal_dice')}",
            flush=True,
        )
        records.append({
            "tag": tag,
            "status": "done",
            "best_epoch": meta.get("best_epoch"),
            "best_cal_dice": meta.get("best_cal_dice"),
            "elapsed_min": round(elapsed_min, 2),
            "out_dir": str(out_dir),
        })
        progress_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(f"\n[ALL 11 P2 RUNS FINISHED] Total elapsed: {(time.time() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""Resumable overnight orchestrator:
1) Prepare SINet-V2 masks/boxes + canonical attribution + SAM ViT-B FP16 embeddings (meta_train + meta_dev ONLY!)
2) Train 4 strictly controlled m=3 SAM Mask Decoder variants (equal steps, shared init/seed):
   - jitter_gt_matched (Row 5)
   - jitter_gt_paired  (Row 5b, pure paired-instance geometric jitter control)
   - real_pred         (Row 6)
   - real_pred_boundary(Row 7)
3) Calibrate thresholds strictly on train_cal (400 imgs) and run full evaluation ONLY on meta_dev (600 imgs)!
   (NEVER touches NC4K-meta-test until user explicitly freezes and launches blind test.)
"""
from __future__ import annotations
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(cmd: list[str], title: str) -> None:
    print("\n" + "=" * 90, flush=True)
    print(f"[STAGE] {title}", flush=True)
    print(f"[CMD]   {' '.join(cmd)}", flush=True)
    print("=" * 90, flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{title}' failed with exit code {proc.returncode}")
    print(f"[STAGE DONE] {title} finished in {(time.time() - t0)/60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=str, default=str(ROOT / "cache" / "nc4k_sam_pipeline"))
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "sam_m3_runs"))
    parser.add_argument("--eval_out_dir", type=str, default=str(ROOT / "results" / "sam_m3_eval_dev"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_per_split", type=int, default=0, help=">0 for smoke test")
    parser.add_argument("--modes", type=str, default="jitter_gt_matched,jitter_gt_paired,real_pred,real_pred_boundary")
    parser.add_argument("--skip_existing_runs", action="store_true", help="Skip mode if best_decoder.pth & train_log.json exist")
    args = parser.parse_args()

    py = sys.executable
    t_all = time.time()

    # Stage 1: Prepare prompts + SAM ViT-B FP16 embeddings (strictly meta_train + meta_dev ONLY!)
    prep_cmd = [
        py, "-u", "scripts/prepare_sinet_prompts_and_sam_cache.py",
        "--cache_root", args.cache_root,
        "--splits", "meta_train,meta_dev",
    ]
    if args.max_per_split > 0:
        prep_cmd += ["--max_per_split", str(args.max_per_split)]
    run_step(prep_cmd, "Prepare SINet prompts & SAM ViT-B embeddings (meta_train + meta_dev)")

    # Stage 2: Controlled m=3 fine-tuning across all modes
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        mode_dir = Path(args.runs_dir) / mode
        if args.skip_existing_runs and (mode_dir / "best_decoder.pth").exists() and (mode_dir / "train_log.json").exists():
            print(f"[SKIP] Mode '{mode}' already completed at {mode_dir}", flush=True)
            continue
        train_cmd = [
            py, "-u", "scripts/train_sam_decoder_m3.py",
            "--mode", mode,
            "--cache_root", args.cache_root,
            "--out_dir", str(mode_dir),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
        ]
        run_step(train_cmd, f"Train SAM m=3 Mask Decoder: {mode} ({args.epochs} epochs)")

    # Stage 3: Calibrate on train_cal & evaluate all Rows 1-8 strictly on meta_dev
    eval_cmd = [
        py, "-u", "scripts/eval_dev_suite.py",
        "--cache_root", args.cache_root,
        "--runs_dir", args.runs_dir,
        "--eval_split", "meta_dev",
        "--out_dir", args.eval_out_dir,
        "--modes", ",".join(modes),
    ]
    run_step(eval_cmd, "Calibrate on train_cal & Evaluate full suite on NC4K-meta-dev")

    print(f"\n[OVERNIGHT PIPELINE COMPLETE] Total wall-clock time: {(time.time() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

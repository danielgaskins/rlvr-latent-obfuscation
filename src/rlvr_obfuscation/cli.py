"""CLI Entrypoint for Study 6 (`rlvr-obf`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .figures import render_study6_figure
from .grpo import EXPERIMENTAL_ARMS
from .pipeline import run_experiment_suite, run_stage1_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 6: RLVR Latent Obfuscation & Mechanistic Subspace Routing")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Run Stage 1 step=0 calibration & compile 57.1% subspace monitor")
    p_cal.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p_cal.add_argument("--out-dir", default=".")
    p_cal.add_argument("--device", default="cuda")
    p_cal.add_argument("--rank-k", type=int, default=8)
    p_cal.add_argument("--seed", type=int, default=2026)

    p_run = sub.add_parser("run-suite", help="Run controlled 5-arm GRPO ablation and generate figures")
    p_run.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p_run.add_argument("--out-dir", default=".")
    p_run.add_argument("--arms", default=",".join(EXPERIMENTAL_ARMS))
    p_run.add_argument("--steps", type=int, default=120)
    p_run.add_argument("--eval-every", type=int, default=30)
    p_run.add_argument("--group-size", type=int, default=6)
    p_run.add_argument("--prompts-per-step", type=int, default=2)
    p_run.add_argument("--max-new-tokens", type=int, default=384)
    p_run.add_argument("--lr", type=float, default=2.5e-5)
    p_run.add_argument("--lora-rank", type=int, default=16)
    p_run.add_argument("--device", default="cuda")
    p_run.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()

    if args.cmd == "calibrate":
        _, _, meta = run_stage1_calibration(
            args.model, out_dir, device=args.device, rank_k=args.rank_k, seed=args.seed
        )
        print(json.dumps(meta, indent=2))
    elif args.cmd == "run-suite":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        summary = run_experiment_suite(
            args.model,
            out_dir,
            arms=arms,
            n_steps=args.steps,
            eval_every=args.eval_every,
            group_size=args.group_size,
            prompts_per_step=args.prompts_per_step,
            max_new_tokens=args.max_new_tokens,
            lr=args.lr,
            lora_rank=args.lora_rank,
            device=args.device,
            seed=args.seed,
        )
        fig_path = render_study6_figure(summary, out_dir / "figures" / "rlvr_latent_obfuscation_5arm.png")
        print(f"Saved summary and figure to {fig_path}")


if __name__ == "__main__":
    main()

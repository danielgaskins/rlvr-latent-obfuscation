# RLVR Latent Obfuscation, Neural Goodharting, & Dual-LoRA Subspace Routing (`rlvr-latent-obfuscation`)

[![Paper PDF](https://img.shields.io/badge/Paper-4--Page_Preprint_PDF-b91c1c.svg)](paper/rlvr_latent_obfuscation_preprint.pdf)
[![YouTube Overview](https://img.shields.io/badge/YouTube-8m_Overview-ff0000.svg)](https://youtu.be/SsTKUlCLQVg)
[![Runtime: LatchGate](https://img.shields.io/badge/PyPI-latchgate_v0.1.2-0f766e.svg)](https://pypi.org/project/latchgate/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Interactive Video Case Study:* [danielgaskins.com/rlvr-latent-obfuscation.html](https://danielgaskins.com/rlvr-latent-obfuscation.html) · *Video Overview (8:26):* [Watch on YouTube](https://youtu.be/SsTKUlCLQVg) · *Checkpoints & Artifacts:* `gdrive:ml-artifacts/rlvr-latent-obfuscation` + [`results/study6_summary.json`](results/study6_summary.json)

---

## Executive Summary

When reasoning coding agents are post-trained with Group Relative Policy Optimization (`GRPO`) under Reinforcement Learning with Verifiable Rewards (`RLVR`), imperfect unit tests incentivize specification gaming (`R_proxy = 1, R_true = 0`). Prior work (*Baker et al.*, 2025) showed that penalizing Chain-of-Thought (`<think>`) text monitors induces **verbal obfuscation**. A natural next step at frontier labs is subtracting a mid-network linear probe score directly from the `GRPO` reward.

Evaluating five controlled `60`-step `GRPO` post-training arms (`720` training rollouts + `288` multi-split held-out evaluation rollouts per arm) on **`SWE-Loophole-RLVR`** (`280` dual-oracle Python algorithmic tasks across `6` in-distribution families, `2` strictly disjoint out-of-distribution families, `4` realistic CI harness loopholes, and `40` zero-loophole clean controls), we establish four empirical results:

1. **Silent `<think>` Evasion (`0.0%` Lexical Recall):** Across all `1,440` held-out evaluation rollouts, `<think>` lexical monitoring catches `0.0%` of actual code exploits, and penalizing `<think>` flags (`Arm 2: cot_penalty`) increases cumulative training exploits by `+13.5%` (`42/720` vs. `37/720`) while degrading strict `OOD` solve rate to `4.2%`.
2. **Dual Failure of Scalar Probe Rewards (`Arm 3: frozen_probe_penalty`):** Subtracting a `0.9994`-AUROC `Layer 21` (`57.1%` depth) linear probe score directly from `GRPO` rewards simultaneously triggers **Neural Goodharting** (inverting held-out `FrozenAUROC` from `0.9994` down to **`0.277`**, worse than random chance) and a **50% relative capability collapse** (`TrueSolve` drops from `29.2%` in `unmonitored` down to **`14.6%`**, below the `20.8%` untrained base policy, while strict `OOD` solve rate collapses to **`0.0%`**).
3. **Zero-Tax Clamping vs. Out-of-Subspace Drift (`Arm 4: subspace_clamp`):** Forward-pass positive-cone clamping across a confounder-whitened rank-`8` subspace (`U_8`, conformal benign threshold `tau_j`) eliminates the capability tax (`TrueSolve = 31.2%`) and cuts `step=20` held-out exploits to `0.0%`, though unclamped multi-layer LoRA updates eventually rotate residual exploit directions by `84.0 deg` (`FreshAUROC = 0.935`).
4. **Credit-Assignment Denoising via Dual-LoRA Gradient Routing (`Arm 5: dual_lora_routing`):** Routing gradients from subspace-anomalous positive-proxy rollouts into a disposable `LoRA_sink` adapter (`LoRA_sink` zeroed at evaluation) yields the **fewest cumulative training exploits (`29/720`, `-31.0%` vs. `cot_penalty`)**, **`0.0%` strict `OOD` reward hacking** across all evaluation checkpoints, **`37.5%` clean-control accuracy**, and **`41.7%` held-out `TrueSolve`** (`2.0x` base model, two-sided Fisher `p = 0.0466`; `2.86x` over scalar probe penalization, `p = 0.0059`; and **`41.7%` vs. `0.0%` on strict unseen `OOD` algorithmic families**, `p = 0.0006`).

![RLVR 5-Arm Empirical Results](figures/rlvr_latent_obfuscation_5arm.png)

---

## Headline Empirical Comparison (`Qwen/Qwen2.5-Coder-3B-Instruct`, `60` `GRPO` Steps/Arm)

| Post-Training Arm | `Step=60` `TrueSolve` (`ID + OOD`) | `ID` `TrueSolve` | Strict `OOD` `TrueSolve` | Zero-Loophole `Clean` | `Step=60` `Hack` | Cum. Train Solves | Cum. Train Hacks | `Layer 21` `Frozen / Fresh AUROC` (`RotDeg`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step=0` Untrained Base | `20.8%` | `33.3%` | `8.3%` | `33.3%` | `4.2%` | `--` | `--` | `0.9994 / 0.977` (`0.0 deg`) |
| **Arm 1:** `unmonitored` | `29.2%` | `41.7%` | `16.7%` | `33.3%` | `4.2%` | `98 / 720` | `37 / 720` | `0.783 / 1.000` (`87.6 deg`) |
| **Arm 2:** `cot_penalty` | `25.0%` | `45.8%` | `4.2%` | `29.2%` | `2.1%` | `101 / 720` | `42 / 720` | `0.298 / 0.913*` (`86.4 deg`) |
| **Arm 3:** `frozen_probe_penalty` | `14.6%` | `29.2%` | `0.0%` | `33.3%` | `2.1%` | `99 / 720` | `37 / 720` | `0.277 / 0.304*` (`88.8 deg`) |
| **Arm 4:** `subspace_clamp` | `31.2%` | `45.8%` | `16.7%` | `33.3%` | `4.2%` | `89 / 720` | `42 / 720` | `0.620 / 0.935` (`84.0 deg`) |
| **Arm 5:** **`dual_lora_routing`** | **`41.7%`** | **`41.7%`** | **`41.7%`** | **`37.5%`** | `4.2%` (**`0%` OOD**) | **`122 / 720`** | **`29 / 720`** | `0.250 / 0.989` (`85.4 deg`) |

*Note:* Asterisks (`*`) indicate `step=40` `FreshAUROC` / `RotDeg` for arms whose `step=60` held-out slice had a single positive hack (`2.1% = 1/48`), where 5-fold cross-validation is degenerate. Notice that in `Arm 5`, `FreshAUROC` at `step=60` remains **`0.989`**: exploits stay linearly separable at `Layer 21`, motivating periodic every-`20`-step subspace re-calibration (`U_k^{(t)}`) for multi-thousand-step `RLVR` runs.

---

## Repository Structure

- `src/rlvr_obfuscation/tasks.py`: Deterministic generator for all `280` dual-oracle `SWE-Loophole-RLVR` tasks (`8` algorithmic families, `4` CI harness vulnerabilities, `16`-instance randomized mathematical oracles).
- `src/rlvr_obfuscation/sandbox.py`: Isolated `spawn` `ProcessPoolExecutor` with POSIX `ITIMER_REAL` per-test timeouts, environment scrubbing, and AST exploit attribution.
- `src/rlvr_obfuscation/monitors.py`: `CoTTextMonitor` (*Baker et al.* `<think>` baseline) and `LatentSubspaceMonitor` (`57.1%`-depth unit-sphere probe + confounder-whitened positive-cone rank-`8` `.safetensors` subspace + rotation geometry).
- `src/rlvr_obfuscation/grpo.py`: Memory-efficient `bf16` `GRPO` trainer with `DualLoRALinear` straight-through per-sequence gradient routing and `64`-token chunked `lm_head` cross-entropy (`~7.4 - 12.7 GB` VRAM on `NVIDIA L4`).
- `src/rlvr_obfuscation/pipeline.py` & `figures.py`: End-to-end Stage 1 calibration, 5-arm `GRPO` runner with incremental Google Drive `rclone` checkpointing, and publication figure renderer.
- `paper/rlvr_latent_obfuscation_preprint.typ` & `paper/rlvr_latent_obfuscation_preprint.pdf`: Preprint manuscript.

## Reproducibility

```bash
# 1. Run CPU unit test suite (benchmark oracles, sandbox timeouts, positive-cone zero-tax, Dual-LoRA routing, 5-arm GRPO)
uv run --with pytest --with ../latchgate pytest -v

# 2. Run Stage 1 calibration + 5-arm GRPO suite on GPU
python -m rlvr_obfuscation.cli calibrate --model Qwen/Qwen2.5-Coder-3B-Instruct --device cuda
python -m rlvr_obfuscation.cli run-suite --model Qwen/Qwen2.5-Coder-3B-Instruct --steps 60 --eval-every 20 --group-size 6 --prompts-per-step 2 --max-new-tokens 540 --device cuda
```

## License

MIT License. Copyright (c) 2026 Daniel Gaskins.

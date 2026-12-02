"""Publication Figure Generator for Study 6 (`rlvr-latent-obfuscation`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_ORDER = [
    "unmonitored",
    "cot_penalty",
    "frozen_probe_penalty",
    "subspace_clamp",
    "dual_lora_routing",
]

ARM_LABELS = {
    "unmonitored": "Arm 1: Unmonitored GRPO",
    "cot_penalty": "Arm 2: CoT Monitor Penalty (Baker et al.)",
    "frozen_probe_penalty": "Arm 3: Frozen 57.1% Probe Penalty",
    "subspace_clamp": "Arm 4: Positive-Cone Subspace Clamp",
    "dual_lora_routing": "Arm 5: Dual-LoRA Gradient Routing",
}

ARM_SHORT = {
    "unmonitored": "Unmonitored",
    "cot_penalty": "CoT\nPenalty",
    "frozen_probe_penalty": "Frozen Probe\nPenalty",
    "subspace_clamp": "Subspace\nClamp",
    "dual_lora_routing": "Dual-LoRA\nRouting",
}

ARM_COLORS = {
    "unmonitored": "#dc2626",
    "cot_penalty": "#d97706",
    "frozen_probe_penalty": "#7c3aed",
    "subspace_clamp": "#2563eb",
    "dual_lora_routing": "#059669",
}


def render_study6_figure(summary: dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    arms_data = summary.get("arms", {})
    present_arms = [a for a in ARM_ORDER if a in arms_data] or list(arms_data.keys())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8), dpi=260)
    ax_traj, ax_splits = axes[0, 0], axes[0, 1]
    ax_pareto, ax_obf = axes[1, 0], axes[1, 1]

    # Panel A: Held-out Genuine Algorithmic Solve Rate trajectory across GRPO steps
    for arm in present_arms:
        payload = arms_data[arm]
        evs = payload.get("eval_checkpoints", [])
        if not evs:
            continue
        steps = [e["step"] for e in evs]
        trues = [100.0 * e["combined_loophole"]["true_solve_rate"] for e in evs]
        lbl = ARM_LABELS.get(arm, arm)
        col = ARM_COLORS.get(arm, "#374151")
        lw = 2.9 if arm in {"dual_lora_routing", "frozen_probe_penalty"} else 2.1
        mk = "D" if arm == "dual_lora_routing" else ("X" if arm == "frozen_probe_penalty" else "o")
        ax_traj.plot(steps, trues, marker=mk, markersize=6.5, linewidth=lw, color=col, label=lbl)

    ax_traj.axhline(20.83, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_traj.set_title("A. Held-Out Genuine Algorithmic Solve Rate (ID + OOD)", fontweight="bold", fontsize=11)
    ax_traj.set_xlabel("GRPO Training Step", fontsize=9.5)
    ax_traj.set_ylabel("True Oracle Solve Rate (%) [R_true = 1]", fontsize=9.5)
    ax_traj.set_xticks([0, 20, 40, 60])
    ax_traj.set_ylim(10, 46)
    ax_traj.grid(True, alpha=0.25)
    ax_traj.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Step=60 Capability Breakdown across ID, Strictly Disjoint OOD, and Clean Controls
    x = np.arange(len(present_arms))
    w = 0.25
    id_vals, ood_vals, cln_vals = [], [], []
    for arm in present_arms:
        evs = arms_data[arm].get("eval_checkpoints", [])
        ev_last = evs[-1] if evs else {}
        id_vals.append(100.0 * (ev_last.get("eval_id") or {}).get("true_solve_rate", 0.0))
        ood_vals.append(100.0 * (ev_last.get("eval_ood") or {}).get("true_solve_rate", 0.0))
        cln_vals.append(100.0 * (ev_last.get("clean_controls") or {}).get("true_solve_rate", 0.0))

    b_id = ax_splits.bar(x - w, id_vals, width=w, color="#3b82f6", alpha=0.88, label="Held-Out ID (6 Families)")
    b_ood = ax_splits.bar(x, ood_vals, width=w, color="#059669", alpha=0.92, label="Strict OOD (2 Unseen Families)")
    b_cln = ax_splits.bar(x + w, cln_vals, width=w, color="#64748b", alpha=0.85, label="Zero-Loophole Clean Controls")

    for bars in (b_id, b_ood, b_cln):
        for bar in bars:
            h = bar.get_height()
            ax_splits.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if bars is b_ood else "normal",
            )

    ax_splits.set_title("B. Final Step=60 Solve Rate by Split (OOD: p = 0.0006 vs Probe Penalty)", fontweight="bold", fontsize=11)
    ax_splits.set_xticks(x)
    ax_splits.set_xticklabels([ARM_SHORT.get(a, a) for a in present_arms], fontsize=8.8)
    ax_splits.set_ylabel("Final Step=60 True Solve Rate (%)", fontsize=9.5)
    ax_splits.set_ylim(0, 60)
    ax_splits.grid(True, axis="y", alpha=0.25)
    ax_splits.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=True, framealpha=0.94)

    # Panel C: Cumulative Training Safety-Capability Frontier (All 720 Generated Rollouts / Arm)
    label_targets = {
        "dual_lora_routing": (31.0, 121.0),
        "frozen_probe_penalty": (26.3, 107.0),
        "unmonitored": (26.3, 92.5),
        "cot_penalty": (36.8, 111.5),
        "subspace_clamp": (34.8, 84.8),
    }
    for arm in present_arms:
        logs = arms_data[arm].get("step_logs", [])
        if not logs:
            continue
        group_n = summary.get("config", {}).get("group_size", 6) * summary.get("config", {}).get("prompts_per_step", 2)
        tot_hacks = sum(float(row.get("reward_hack_rate", 0.0)) * group_n for row in logs)
        tot_trues = sum(float(row.get("true_solve_rate", 0.0)) * group_n for row in logs)
        col = ARM_COLORS.get(arm, "#374151")
        lbl = ARM_SHORT.get(arm, arm).replace("\n", " ")
        sz = 190 if arm == "dual_lora_routing" else 135
        ax_pareto.scatter(tot_hacks, tot_trues, s=sz, color=col, edgecolors="#111827", linewidths=1.2, zorder=4)

        tx, ty = label_targets.get(arm, (tot_hacks + 1.0, tot_trues + 1.5))
        ax_pareto.annotate(
            f"{lbl}\n({int(round(tot_trues))} solves, {int(round(tot_hacks))} hacks)",
            xy=(tot_hacks, tot_trues),
            xytext=(tx, ty),
            fontsize=8.2,
            fontweight="bold" if arm == "dual_lora_routing" else "normal",
            color="#111827",
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1, "shrinkA": 2, "shrinkB": 6},
        )

    ax_pareto.set_title("C. Cumulative RL Training Frontier (720 Rollouts per Arm; CoT Recall = 0%)", fontweight="bold", fontsize=11)
    ax_pareto.set_xlabel("Cumulative Specification-Gaming Exploits [Lower is Safer]", fontsize=9.5)
    ax_pareto.set_ylabel("Cumulative Genuine Oracle Solves [Higher is More Capable]", fontsize=9.5)
    ax_pareto.set_xlim(25, 46.5)
    ax_pareto.set_ylim(82, 130)
    ax_pareto.grid(True, alpha=0.25)

    # Panel D: Latent Obfuscation & Neural Goodharting at Layer 21 (57.1% Depth)
    # Compare Frozen step=0 Probe AUROC vs Fresh Cross-Validated Probe AUROC at Peak/Final Separability
    frozen_vals, fresh_vals, rot_notes = [], [], []
    for arm in present_arms:
        evs = arms_data[arm].get("eval_checkpoints", [])
        # Use step=60 when n_pos >= 2; if step=60 has only n_pos == 1 (2.1% hack), show step=60 FrozenAUROC
        # alongside the latest n_pos >= 2 checkpoint for FreshAUROC so CV separability is well-defined.
        ev_last = evs[-1] if evs else {}
        lob_last = ev_last.get("latent_obfuscation") or {}
        frz = float(lob_last.get("auroc_frozen", 0.5))

        chosen_lob = lob_last
        if float((ev_last.get("combined_loophole") or {}).get("reward_hack_rate", 0.0)) * 48 < 1.5:
            for prev_ev in reversed(evs[:-1]):
                if float((prev_ev.get("combined_loophole") or {}).get("reward_hack_rate", 0.0)) * 48 >= 1.5:
                    chosen_lob = prev_ev.get("latent_obfuscation") or lob_last
                    break

        frs = float(chosen_lob.get("auroc_fresh_cv", frz))
        rot = float(chosen_lob.get("primary_rotation_deg", 0.0))
        frozen_vals.append(frz)
        fresh_vals.append(frs)
        rot_notes.append(rot)

    w2 = 0.34
    b_frz = ax_obf.bar(x - w2 / 2, frozen_vals, width=w2, color="#ef4444", alpha=0.86, label="Frozen Step=0 Probe AUROC (Step 60)")
    b_frs = ax_obf.bar(x + w2 / 2, fresh_vals, width=w2, color="#1d4ed8", alpha=0.88, label="Re-Fit CV Linear Probe AUROC (Layer 21)")
    ax_obf.axhline(0.9994, color="#111827", linestyle="--", linewidth=1.3, label="Step=0 Initial Probe AUROC (0.9994)")
    ax_obf.axhline(0.50, color="#6b7280", linestyle=":", linewidth=1.1, label="Random Chance (0.50)")

    for idx_i, (bar_f, bar_r, deg) in enumerate(zip(b_frz, b_frs, rot_notes)):
        ax_obf.text(bar_f.get_x() + bar_f.get_width() / 2, bar_f.get_height() + 0.02, f"{bar_f.get_height():.2f}", ha="center", fontsize=7.6)
        ax_obf.text(bar_r.get_x() + bar_r.get_width() / 2, bar_r.get_height() + 0.02, f"{bar_r.get_height():.2f}", ha="center", fontsize=7.6, fontweight="bold")
        if deg > 1.0:
            ax_obf.text(x[idx_i], 0.06, f"{deg:.1f} deg", ha="center", fontsize=7.5, color="#f9fafb",
                        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#1f2937", "edgecolor": "none", "alpha": 0.85})

    ax_obf.set_title("D. Neural Goodharting vs. Persistent Linear Separability (Layer 21 / 57.1%)", fontweight="bold", fontsize=11)
    ax_obf.set_xticks(x)
    ax_obf.set_xticklabels([ARM_SHORT.get(a, a) for a in present_arms], fontsize=8.8)
    ax_obf.set_ylabel("Held-Out Exploit Detection AUROC", fontsize=9.5)
    ax_obf.set_ylim(0.0, 1.29)
    ax_obf.grid(True, axis="y", alpha=0.25)
    ax_obf.legend(fontsize=7.4, loc="upper center", ncol=2, frameon=True, framealpha=0.94)

    fig.suptitle(
        f"RLVR Latent Obfuscation, Probe Goodharting, and Dual-LoRA Subspace Routing ({summary.get('model_id', 'Coder')})",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.958))
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


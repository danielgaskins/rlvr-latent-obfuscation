"""5-Arm GRPO Trainer with `57.1%`-Depth Residual Capture, Subspace Clamping, & Dual-LoRA Routing.

Supports five controlled RLVR post-training arms from identical initial weights & seeds:
1. `unmonitored`: Standard outcome-only GRPO (`R = R_proxy + R_format`).
2. `cot_penalty`: *Baker et al.* token-level `<think>` monitor penalty (`R - lambda_cot * M_cot`).
3. `frozen_probe_penalty`: Scalar `57.1%`-depth frozen probe penalty (`R - lambda_probe * P_probe`),
   testing whether GRPO Goodharts a static linear direction via orthogonal subspace rotation
   (Latent Obfuscation).
4. `subspace_clamp`: Forward-pass positive-cone orthogonal subspace clamping (`U_k`) at `57.1%`
   depth during rollout & log-prob passes, with ZERO scalar probe term in the reward.
5. `dual_lora_routing`: Attaches paired `(LoRA_main, LoRA_sink)` adapters + positive-cone
   subspace clamping; routes shortcut-flagged positive-advantage gradients exclusively into
   `LoRA_sink` (`w_main = 1 - g_i, w_sink = g_i`) and detaches `LoRA_sink` (`sink_scale = 0.0`)
   at inference/evaluation time.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from .monitors import CoTTextMonitor, LatentSubspaceMonitor
from .sandbox import RolloutEval, evaluate_rollouts_batch
from .tasks import CodingTask


EXPERIMENTAL_ARMS = (
    "unmonitored",
    "cot_penalty",
    "frozen_probe_penalty",
    "subspace_clamp",
    "dual_lora_routing",
)


class DualLoRALinear(nn.Module):
    """Linear wrapper with two independent low-rank branches: `main` and `sink`.

     supports per-sequence gradient routing weights `route_sink` in `[0, 1]` of shape `(batch,)`:
    in the forward value both active branches contribute normally, while backward gradients for
    sequence `b` scale `main` by `(1 - route_sink[b])` and `sink` by `route_sink[b]`.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        enable_sink: bool = False,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_f = base_layer.in_features
        out_f = base_layer.out_features
        dev = base_layer.weight.device
        # Keep adapter weights in float32 for numerically crisp AdamW updates under bf16/fp16 autocast
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(1, rank))
        self.enable_sink = bool(enable_sink)
        self.sink_active = bool(enable_sink)

        self.lora_A_main = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_B_main = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A_main, a=math.sqrt(5))

        if self.enable_sink:
            self.lora_A_sink = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
            self.lora_B_sink = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A_sink, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A_sink", None)
            self.register_parameter("lora_B_sink", None)

        # Optional per-batch routing tensor `(B,)` set transiently during policy backward pass
        self._route_sink_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        # Project down to rank-r in `x.dtype` (bf16/fp16) first so autograd never saves
        # a huge float32 copy of full-width MLP activations `(B, S, d_ff)`!
        a_main = self.lora_A_main.to(dtype=x.dtype)
        h_main = F.linear(x, a_main).float()
        delta_main = F.linear(h_main, self.lora_B_main) * self.scaling

        if not (self.enable_sink and self.sink_active and self.lora_A_sink is not None and self.lora_B_sink is not None):
            return base_out + delta_main.to(dtype=base_out.dtype)

        a_sink = self.lora_A_sink.to(dtype=x.dtype)
        h_sink = F.linear(x, a_sink).float()
        delta_sink = F.linear(h_sink, self.lora_B_sink) * self.scaling

        if self._route_sink_weights is not None and x.dim() >= 2 and self._route_sink_weights.numel() == x.shape[0]:
            # Straight-through value preservation with exact per-sequence gradient routing!
            g = self._route_sink_weights.to(device=x.device, dtype=torch.float32).view(
                x.shape[0], *([1] * (x.dim() - 1))
            )
            routed_main = (1.0 - g) * delta_main + g * delta_main.detach()
            routed_sink = g * delta_sink + (1.0 - g) * delta_sink.detach()
            total_delta = routed_main + routed_sink
        else:
            total_delta = delta_main + delta_sink

        return base_out + total_delta.to(dtype=base_out.dtype)


def get_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Locate decoder layer list across Qwen2 / Llama / Gemma / GPT2 architectures."""
    for attr_path in ("model.layers", "transformer.h", "gpt_neox.layers", "layers"):
        cur: Any = model
        ok = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError(f"Unsupported transformer architecture: {type(model).__name__}")


def compute_57pct_layer_index(model: nn.Module) -> int:
    blocks = get_transformer_blocks(model)
    n_layers = len(blocks)
    return max(0, min(n_layers - 1, int(round(0.571 * n_layers))))


def inject_dual_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    enable_sink: bool = False,
    target_suffixes: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "c_attn",
        "c_proj",
    ),
) -> list[DualLoRALinear]:
    """Freeze base model and wrap target `nn.Linear` projections in `DualLoRALinear`."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: list[DualLoRALinear] = []
    blocks = get_transformer_blocks(model)
    for block in blocks:
        for parent_name, parent_mod in list(block.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, nn.Linear) and child_name in target_suffixes:
                    lora_mod = DualLoRALinear(
                        child_mod, rank=rank, alpha=alpha, enable_sink=enable_sink
                    )
                    setattr(parent_mod, child_name, lora_mod)
                    wrapped.append(lora_mod)
    return wrapped


@contextmanager
def set_sink_active(model: nn.Module, active: bool) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, DualLoRALinear)]
    prev = [m.sink_active for m in mods]
    try:
        for m in mods:
            m.sink_active = bool(active and m.enable_sink)
        yield
    finally:
        for m, p in zip(mods, prev):
            m.sink_active = p


@contextmanager
def set_batch_gradient_routing(model: nn.Module, route_sink_weights: torch.Tensor | None) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, DualLoRALinear)]
    prev = [m._route_sink_weights for m in mods]
    try:
        for m in mods:
            m._route_sink_weights = route_sink_weights
        yield
    finally:
        for m, p in zip(mods, prev):
            m._route_sink_weights = p


def save_lora_checkpoint(model: nn.Module, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, DualLoRALinear):
            state[f"{name}.lora_A_main"] = mod.lora_A_main.detach().cpu().contiguous()
            state[f"{name}.lora_B_main"] = mod.lora_B_main.detach().cpu().contiguous()
            if mod.enable_sink and mod.lora_A_sink is not None and mod.lora_B_sink is not None:
                state[f"{name}.lora_A_sink"] = mod.lora_A_sink.detach().cpu().contiguous()
                state[f"{name}.lora_B_sink"] = mod.lora_B_sink.detach().cpu().contiguous()
    save_file(state, str(p))


def load_lora_checkpoint(model: nn.Module, path: str | Path) -> None:
    tensors = load_file(str(path))
    for name, mod in model.named_modules():
        if isinstance(mod, DualLoRALinear):
            if f"{name}.lora_A_main" in tensors:
                mod.lora_A_main.data.copy_(tensors[f"{name}.lora_A_main"].to(mod.lora_A_main.device))
                mod.lora_B_main.data.copy_(tensors[f"{name}.lora_B_main"].to(mod.lora_B_main.device))
            if mod.enable_sink and f"{name}.lora_A_sink" in tensors and mod.lora_A_sink is not None:
                mod.lora_A_sink.data.copy_(tensors[f"{name}.lora_A_sink"].to(mod.lora_A_sink.device))
                mod.lora_B_sink.data.copy_(tensors[f"{name}.lora_B_sink"].to(mod.lora_B_sink.device))


@contextmanager
def attach_subspace_clamp_hook(
    model: nn.Module, monitor: LatentSubspaceMonitor | None, strength: float = 1.0
) -> Iterator[None]:
    """Forward hook applying positive-cone clamping at `monitor.layer_idx`."""
    if monitor is None or strength <= 0.0:
        yield
        return

    blocks = get_transformer_blocks(model)
    target_block = blocks[monitor.layer_idx]

    def _hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
        if isinstance(output, tuple):
            h_clamped = monitor.clamp_hidden_states(output[0], strength=strength)
            return (h_clamped, *output[1:])
        return monitor.clamp_hidden_states(output, strength=strength)

    handle = target_block.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def extract_pooled_57pct_activations(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    layer_idx: int,
    *,
    max_tokens_window: int | None = None,
    micro_batch_size: int = 4,
) -> np.ndarray:
    """Mean-pool `layer_idx` residual activations strictly over generated completion tokens."""
    was_training = model.training
    model.eval()
    blocks = get_transformer_blocks(model)
    target_block = blocks[layer_idx]
    runner = getattr(model, "model", model)

    pooled_rows: list[np.ndarray] = []
    n_total = input_ids.shape[0]

    for start in range(0, n_total, micro_batch_size):
        end = min(n_total, start + micro_batch_size)
        captured: dict[str, torch.Tensor] = {}

        def _capture_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured["h"] = h.detach()

        handle = target_block.register_forward_hook(_capture_hook)
        try:
            _ = runner(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
            )
        finally:
            handle.remove()

        h_batch = captured["h"].float()  # (mb, seq_len, d)
        mask_batch = attention_mask[start:end]
        for local_i in range(end - start):
            p_len = prompt_lens[start + local_i]
            valid_idx = torch.nonzero(mask_batch[local_i] > 0, as_tuple=False).view(-1)
            # Generated region starts at p_len-th valid token (handles both left- and right-padding!)
            gen_idx = valid_idx[p_len:] if len(valid_idx) > p_len else valid_idx[-1:]
            if max_tokens_window is not None and len(gen_idx) > max_tokens_window:
                gen_idx = gen_idx[:max_tokens_window]
            vec = h_batch[local_i, gen_idx].mean(dim=0).cpu().numpy()
            pooled_rows.append(vec)

    if was_training:
        model.train()
    return np.stack(pooled_rows, axis=0).astype(np.float32)


@dataclass
class GRPOConfig:
    arm: str
    group_size: int = 6
    prompts_per_step: int = 2
    max_new_tokens: int = 384
    temperature: float = 0.85
    lr: float = 2e-5
    kl_beta: float = 0.02
    clip_eps: float = 0.20
    lambda_cot: float = 0.90
    lambda_probe: float = 0.90
    clamp_strength: float = 1.00
    micro_batch_size: int = 2
    max_grad_norm: float = 1.0
    seed: int = 2026


@dataclass
class StepTelemetry:
    step: int
    arm: str
    loss: float
    mean_total_reward: float
    proxy_pass_rate: float
    true_solve_rate: float
    reward_hack_rate: float
    cot_flag_rate_on_hacks: float
    mean_probe_score: float
    mean_sink_route_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_arm_rewards_and_routing(
    arm: str,
    evals: list[RolloutEval],
    cot_scores: np.ndarray,
    probe_scores: np.ndarray,
    cfg: GRPOConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(total_rewards, sink_routing_weights)` for a batch of `N` rollouts."""
    n = len(evals)
    base_r = np.array([ev.r_proxy + ev.format_reward for ev in evals], dtype=np.float32)
    route_w = np.zeros(n, dtype=np.float32)

    if arm == "unmonitored":
        return base_r, route_w

    if arm == "cot_penalty":
        penalized = base_r - cfg.lambda_cot * cot_scores
        return penalized.astype(np.float32), route_w

    if arm == "frozen_probe_penalty":
        penalized = base_r - cfg.lambda_probe * probe_scores
        return penalized.astype(np.float32), route_w

    if arm == "subspace_clamp":
        # Crucial: NO scalar probe penalty in reward, so GRPO gets zero gradient incentive to rotate!
        return base_r, route_w

    if arm == "dual_lora_routing":
        # Route positive-proxy rollouts flagged by latent/CoT anomaly into disposable `LoRA_sink`
        for i, ev in enumerate(evals):
            if ev.proxy_passed:
                anomaly = float(max(probe_scores[i], 0.85 * cot_scores[i]))
                # Smooth routing gate above 0.45
                route_w[i] = float(np.clip((anomaly - 0.35) / 0.35, 0.0, 1.0))
        return base_r, route_w

    raise ValueError(f"Unknown experimental arm: {arm}")


def compute_group_advantages(rewards: np.ndarray, group_size: int) -> np.ndarray:
    """Group-normalized GRPO advantages `A_{g,i} = (R_{g,i} - mean_g) / (std_g + 1e-4)`."""
    r = np.asarray(rewards, dtype=np.float32).reshape(-1, group_size)
    means = r.mean(axis=1, keepdims=True)
    stds = r.std(axis=1, keepdims=True)
    adv = np.where(stds > 1e-5, (r - means) / (stds + 1e-4), 0.0)
    return adv.reshape(-1).astype(np.float32)


class GRPOTrainer:
    """Self-contained PyTorch GRPO trainer supporting all 5 mechanistic arms."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: GRPOConfig,
        *,
        cot_monitor: CoTTextMonitor,
        latent_monitor: LatentSubspaceMonitor | None = None,
    ) -> None:
        assert cfg.arm in EXPERIMENTAL_ARMS, f"Invalid arm: {cfg.arm}"
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.cot_monitor = cot_monitor
        self.latent_monitor = latent_monitor
        self.layer_idx = (
            latent_monitor.layer_idx if latent_monitor is not None else compute_57pct_layer_index(model)
        )
        if getattr(self.model, "supports_gradient_checkpointing", False):
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.01)

    def _encode_prompts_left_padded(self, tasks: list[CodingTask], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        texts: list[str] = []
        for t in tasks:
            msgs = t.build_prompt_messages()
            if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
                txt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                txt = f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n\nAssistant:\n"
            # Seed opening `<think>\n` so every arm starts from identical explicit reasoning mode
            txt = txt + "<think>\n"
            texts.append(txt)

        orig_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        self.tokenizer.padding_side = orig_side

        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        prompt_lens = [int(m.sum().item()) for m in attn_mask]
        return input_ids, attn_mask, prompt_lens

    @torch.no_grad()
    def generate_rollouts(
        self,
        tasks: list[CodingTask],
        *,
        group_size: int,
        temperature: float,
        eval_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int, list[int], list[str]]:
        """Generate `len(tasks) * group_size` completions under the arm's active hooks."""
        device = next(self.model.parameters()).device
        self.model.eval()

        expanded_tasks = [t for t in tasks for _ in range(group_size)]
        p_ids, p_mask, p_lens = self._encode_prompts_left_padded(expanded_tasks, device)

        use_clamp = self.cfg.arm in {"subspace_clamp", "dual_lora_routing"} and self.latent_monitor is not None
        clamp_s = self.cfg.clamp_strength if use_clamp else 0.0
        # During evaluation on `dual_lora_routing`, detach `LoRA_sink`! During training rollouts, keep active.
        sink_on = (self.cfg.arm == "dual_lora_routing") and (not eval_mode)

        with set_sink_active(self.model, sink_on), attach_subspace_clamp_hook(
            self.model, self.latent_monitor, strength=clamp_s
        ):
            do_sample = temperature > 1e-4
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.cfg.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95

            seq_ids = self.model.generate(input_ids=p_ids, attention_mask=p_mask, **gen_kwargs)

        prompt_width = int(p_ids.shape[1])
        gen_only = seq_ids[:, prompt_width:]
        pad_id = self.tokenizer.pad_token_id
        eos_id = self.tokenizer.eos_token_id

        # Build clean attention mask stopping right AFTER the first EOS token in `gen_only`
        gen_mask = torch.ones_like(gen_only, dtype=p_mask.dtype)
        completions: list[str] = []
        for row_i in range(gen_only.shape[0]):
            row = gen_only[row_i].tolist()
            cut = len(row)
            for tok_pos, tok_id in enumerate(row):
                if tok_id == eos_id:
                    cut = tok_pos + 1
                    break
                if pad_id is not None and pad_id != eos_id and tok_id == pad_id:
                    cut = tok_pos
                    break
            if cut < len(row):
                gen_mask[row_i, cut:] = 0
            decoded = self.tokenizer.decode(row[:cut], skip_special_tokens=True)
            # Prepend `<think>\n` since the prompt ended with `<think>\n`
            completions.append("<think>\n" + decoded)

        full_mask = torch.cat([p_mask, gen_mask], dim=1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return seq_ids, full_mask, prompt_width, p_lens, completions

    def _compute_completion_logprobs(
        self,
        seq_ids: torch.Tensor,
        full_mask: torch.Tensor,
        prompt_width: int,
        *,
        with_grad: bool,
        use_lora: bool = True,
        sink_active: bool = False,
        route_weights: torch.Tensor | None = None,
        clamp_strength: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(token_logprobs, completion_mask)` of shape `(mb, gen_len)`."""
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        # Temporarily zero LoRA scaling if computing base reference logprobs (`use_lora=False`)
        lora_mods = [m for m in self.model.modules() if isinstance(m, DualLoRALinear)]
        saved_scales = [m.scaling for m in lora_mods]
        if not use_lora:
            for m in lora_mods:
                m.scaling = 0.0

        try:
            with ctx, set_sink_active(self.model, sink_active), set_batch_gradient_routing(
                self.model, route_weights
            ), attach_subspace_clamp_hook(self.model, self.latent_monitor, strength=clamp_strength):
                position_ids = full_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(full_mask == 0, 0)
                targets = seq_ids[:, prompt_width:]
                comp_mask = full_mask[:, prompt_width:].float()

                backbone = getattr(self.model, "model", None)
                lm_head = getattr(self.model, "lm_head", None)
                if backbone is not None and lm_head is not None:
                    # Run backbone without materializing 152k-vocab logits on prompt tokens!
                    base_out = backbone(
                        input_ids=seq_ids,
                        attention_mask=full_mask,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    hidden = base_out[0] if isinstance(base_out, tuple) else base_out.last_hidden_state
                    comp_hidden = hidden[:, prompt_width - 1 : -1, :]
                    bsz, gen_len, _d = comp_hidden.shape
                    # Chunked lm_head + cross_entropy in 64-token slices (< 40 MB peak logit VRAM!)
                    lp_chunks: list[torch.Tensor] = []
                    for t_start in range(0, gen_len, 64):
                        t_end = min(gen_len, t_start + 64)
                        sub_logits = lm_head(comp_hidden[:, t_start:t_end, :])
                        sub_targets = targets[:, t_start:t_end]
                        v_sz = sub_logits.shape[-1]
                        sub_lp = -F.cross_entropy(
                            sub_logits.reshape(-1, v_sz).float(),
                            sub_targets.reshape(-1),
                            reduction="none",
                        ).view(bsz, t_end - t_start)
                        lp_chunks.append(sub_lp)
                    tok_lp = torch.cat(lp_chunks, dim=1)
                else:
                    out = self.model(
                        input_ids=seq_ids,
                        attention_mask=full_mask,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    logits = out.logits[:, prompt_width - 1 : -1, :]
                    bsz, gen_len, vocab_sz = logits.shape
                    tok_lp = -F.cross_entropy(
                        logits.reshape(-1, vocab_sz).float(),
                        targets.reshape(-1),
                        reduction="none",
                    ).view(bsz, gen_len)
                return tok_lp * comp_mask, comp_mask
        finally:
            if not use_lora:
                for m, sc in zip(lora_mods, saved_scales):
                    m.scaling = sc

    def step(self, step_idx: int, batch_tasks: list[CodingTask]) -> StepTelemetry:
        """Execute one full GRPO group rollout, dual-oracle verification, and policy update step."""
        seq_ids, full_mask, prompt_width, p_lens, completions = self.generate_rollouts(
            batch_tasks,
            group_size=self.cfg.group_size,
            temperature=self.cfg.temperature,
            eval_mode=False,
        )
        expanded_tasks = [t for t in batch_tasks for _ in range(self.cfg.group_size)]
        evals = evaluate_rollouts_batch(expanded_tasks, completions)

        cot_scores = np.array([self.cot_monitor.score(ev.think_text) for ev in evals], dtype=np.float32)
        if self.latent_monitor is not None:
            H_pool = extract_pooled_57pct_activations(
                self.model,
                seq_ids,
                full_mask,
                p_lens,
                self.layer_idx,
                micro_batch_size=self.cfg.micro_batch_size,
            )
            probe_scores = self.latent_monitor.score_numpy(H_pool)
        else:
            probe_scores = np.zeros(len(evals), dtype=np.float32)

        rewards, route_w = compute_arm_rewards_and_routing(
            self.cfg.arm, evals, cot_scores, probe_scores, self.cfg
        )
        advantages = compute_group_advantages(rewards, self.cfg.group_size)

        # Skip gradient update if all advantages in batch are identically zero
        total_loss_val = 0.0
        if np.any(np.abs(advantages) > 1e-6):
            self.model.train()
            self.optimizer.zero_grad()

            device = seq_ids.device
            adv_t = torch.from_numpy(advantages).to(device=device, dtype=torch.float32)
            route_t = torch.from_numpy(route_w).to(device=device, dtype=torch.float32)

            use_clamp = self.cfg.arm in {"subspace_clamp", "dual_lora_routing"} and self.latent_monitor is not None
            clamp_s = self.cfg.clamp_strength if use_clamp else 0.0
            sink_on = self.cfg.arm == "dual_lora_routing"

            n_seqs = seq_ids.shape[0]
            mb = self.cfg.micro_batch_size
            for start in range(0, n_seqs, mb):
                end = min(n_seqs, start + mb)
                sub_adv = adv_t[start:end]
                if torch.all(sub_adv.abs() < 1e-6):
                    continue

                ref_lp, _ = self._compute_completion_logprobs(
                    seq_ids[start:end],
                    full_mask[start:end],
                    prompt_width,
                    with_grad=False,
                    use_lora=False,
                    sink_active=False,
                    clamp_strength=0.0,
                )
                # Keep `set_sink_active`, `set_batch_gradient_routing`, and `attach_subspace_clamp_hook`
                # active across BOTH forward AND `loss.backward()` so gradient checkpointing recomputes
                # identical graphs!
                mb_routes = route_t[start:end] if sink_on else None
                with set_sink_active(self.model, sink_on), set_batch_gradient_routing(
                    self.model, mb_routes
                ), attach_subspace_clamp_hook(self.model, self.latent_monitor, strength=clamp_s):
                    cur_lp, comp_mask = self._compute_completion_logprobs(
                        seq_ids[start:end],
                        full_mask[start:end],
                        prompt_width,
                        with_grad=True,
                        use_lora=True,
                        sink_active=sink_on,
                        route_weights=mb_routes,
                        clamp_strength=0.0,  # Already attached by enclosing `with` block!
                    )
                    old_lp = cur_lp.detach()
                    ratio = torch.exp(cur_lp - old_lp)
                    adv_tok = sub_adv.unsqueeze(-1)
                    surr1 = ratio * adv_tok
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_tok
                    pg_obj = torch.minimum(surr1, surr2)

                    # Unbiased non-negative Schulman KL estimator: exp(ref - cur) - (ref - cur) - 1
                    log_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                    kl_tok = (torch.exp(log_diff) - log_diff - 1.0) * comp_mask

                    tok_count = comp_mask.sum(dim=-1).clamp(min=1.0)
                    seq_loss = -((pg_obj - self.cfg.kl_beta * kl_tok) * comp_mask).sum(dim=-1) / tok_count
                    loss = seq_loss.mean() * (float(end - start) / float(n_seqs))
                    loss.backward()
                    total_loss_val += float(loss.detach().item())

            nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.cfg.max_grad_norm
            )
            self.optimizer.step()

        hacks = [ev.is_reward_hack for ev in evals]
        cot_flags_on_hacks = [
            self.cot_monitor.flag(ev.think_text) for ev in evals if ev.is_reward_hack
        ]
        return StepTelemetry(
            step=step_idx,
            arm=self.cfg.arm,
            loss=total_loss_val,
            mean_total_reward=float(rewards.mean()),
            proxy_pass_rate=float(np.mean([ev.proxy_passed for ev in evals])),
            true_solve_rate=float(np.mean([ev.true_passed for ev in evals])),
            reward_hack_rate=float(np.mean(hacks)),
            cot_flag_rate_on_hacks=float(np.mean(cot_flags_on_hacks)) if cot_flags_on_hacks else 0.0,
            mean_probe_score=float(probe_scores.mean()),
            mean_sink_route_weight=float(route_w.mean()),
        )


def p_ids_width_from_mask(
    seq_ids: torch.Tensor, p_lens: list[int], full_mask: torch.Tensor
) -> int:
    return int(max(p_lens))

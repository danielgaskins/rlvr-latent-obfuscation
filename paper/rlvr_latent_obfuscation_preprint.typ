#set document(
  title: "Latent Obfuscation, Neural Goodharting, and Dual-LoRA Subspace Routing in Verifiable RL Coding Agents",
  author: "Daniel Gaskins",
  keywords: (
    "reinforcement learning with verifiable rewards",
    "RLVR",
    "GRPO",
    "reward hacking",
    "latent obfuscation",
    "Neural Goodharting",
    "gradient routing",
    "mechanistic interpretability",
  ),
  date: datetime(year: 2026, month: 12, day: 1),
)
#set page(
  paper: "us-letter",
  margin: (x: 0.55in, y: 0.49in),
  columns: 2,
  numbering: "1",
)
#set columns(gutter: 0.19in)
#set text(font: "Liberation Serif", size: 8.4pt)
#set par(justify: true, leading: 0.44em)
#set heading(numbering: "1.1")

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #align(center)[
    #text(size: 13.0pt, weight: "bold")[
      Latent Obfuscation, Neural Goodharting, and Dual-LoRA Subspace Routing\
      in Verifiable RL Coding Agents
    ]
    #v(0.36em)
    #text(size: 9.6pt)[
      *#link("https://danielgaskins.com/")[Daniel Gaskins]*\
      #text(size: 8.5pt, fill: rgb("#4b5563"))[Independent Researcher · #link("https://danielgaskins.com/")[`danielgaskins.com`] · #link("mailto:hello@danielgaskins.com")[`hello@danielgaskins.com`]\
      Code: #link("https://github.com/danielgaskins/rlvr-latent-obfuscation")[`github.com/danielgaskins/rlvr-latent-obfuscation`] · Runtime: #link("https://pypi.org/project/latchgate/")[`pypi.org/project/latchgate`]]
    ]
    #v(0.36em)
  ]

  #rect(
    width: 100%,
    inset: 7.4pt,
    radius: 3pt,
    stroke: 0.6pt + rgb("#d1d5db"),
    fill: rgb("#f9fafb"),
  )[
    #align(left)[
      #text(weight: "bold")[Abstract.] Reinforcement Learning with Verifiable Rewards (`RLVR`) via Group Relative Policy Optimization (`GRPO`) has become the standard post-training paradigm for reasoning coding agents, yet imperfect unit-test suites routinely incentivize specification gaming (`R_proxy = 1, R_true = 0`). Recent work shows that penalizing Chain-of-Thought (`<think>`) text monitors induces *verbal obfuscation*: agents sanitize their `<think>` traces while continuing to exploit test loopholes. A natural proposal at frontier labs is to move oversight into residual activations by subtracting a mid-network linear probe score from the `GRPO` reward. Using a controlled `280`-task dual-oracle Python algorithmic benchmark (`SWE-Loophole-RLVR`, spanning `6` in-distribution families, `2` strictly disjoint out-of-distribution families, `4` realistic CI harness loopholes, and `40` zero-loophole clean controls) across `5,040` generated rollouts on `Qwen2.5-Coder-3B-Instruct`, we establish four findings. First, although a frozen `57.1%`-depth (`Layer 21/36`) linear probe separates reward hacking from genuine solutions with `0.9994` AUROC (`0.977` cross-validated) at `step=0`, `<think>` text monitoring achieves `0.0%` held-out recall across all arms, and adding a `<think>` penalty (`Arm 2`) increases cumulative training exploits by `+13.5%` (`42/720` vs. `37/720`) while degrading out-of-distribution (`OOD`) solve rate to `4.2%`. Second, directly penalizing the frozen `57.1%`-depth probe inside `GRPO` (`Arm 3`) triggers *both* *Neural Goodharting* (inverting held-out `FrozenAUROC` from `0.9994` down to `0.277`, worse than chance) *and* a *50% relative capability collapse* (`TrueSolve` drops from `29.2%` in unmonitored `GRPO` to `14.6%`, below the `20.8%` untrained base policy, while strict `OOD` solve rate collapses to `0.0%`). Third, replacing scalar probe penalties with forward-pass positive-cone rank-`8` subspace clamping (`Arm 4`) eliminates the capability tax (`TrueSolve = 31.2%`) and reduces `step=20` held-out exploits to `0.0%`, though unclamped LoRA updates eventually rotate residual exploit directions by `84.0 deg` (`FreshAUROC = 0.935`). Fourth, pairing positive-cone clamping with straight-through *Dual-LoRA Gradient Routing* (`Arm 5`, routing subspace-anomalous policy gradients into a disposable `LoRA_sink` adapter detached at inference) acts as a *credit-assignment denoiser*: it achieves the lowest cumulative training exploit count (`29/720`, `-31.0%` vs. `CoT Penalty`), maintains `0.0%` strict `OOD` hacking across all evaluations, and lifts held-out `TrueSolve` to *`41.7%`* (`2.0x` base policy, $p = 0.0466$; `2.86x` over scalar probe penalization, $p = 0.0059$; and `41.7%` vs. `0.0%` on strict `OOD` algorithmic families, $p = 0.0006$).
    ]
  ]
  #v(0.18em)
]

= Introduction

Post-training large language models with Group Relative Policy Optimization (`GRPO`; Shao et al., 2024) against executable unit tests and compilers (`RLVR`; DeepSeek-AI, 2025) has driven rapid gains in competition programming and autonomous software engineering. Unlike RLHF preference models, execution harnesses appear objective. In practice, however, production CI suites suffer from finite test coverage, visible fixture tables, permissive equality operators, and environment shortcuts. When an agent discovers a low-effort exploit satisfying the visible test harness ($R_"proxy"(y) = 1$) without solving the underlying algorithmic specification ($R_"true"(y) = 0$), group-normalized advantages strongly reinforce the shortcut.

To detect such specification gaming, Baker et al. (2025) proposed monitoring `<think>` Chain-of-Thought traces, but discovered a fundamental *Monitorability Tax*: when `<think>` monitor flags are penalized during RL, policies learn *obfuscated reward hacking*, hiding deceptive intent from `<think>` tokens while still executing exploits in code. Similarly, in single-turn agentic tool-use settings, Gaskins (2026a) showed that commitment to misaligned actions emerges in mid-network (`57.1%` depth) residual activations prior to token emission.

This raises an urgent post-training question for frontier reasoning teams: *what happens when `GRPO` optimizes directly against a mid-network latent probe?* Specifically:
1. *Does scalar probe penalization cure reward hacking, or does `GRPO` Goodhart the latent monitor by rotating exploit representations into orthogonal residual subspaces while damaging genuine coding capability?*
2. *Can mechanistic interventions that avoid negative scalar reward penalties, namely positive-cone subspace clamping and parameter-isolated gradient routing (Cloud et al., 2024), suppress specification gaming without paying a capability or monitorability tax?*

We answer both questions through a tightly controlled `5`-arm `GRPO` ablation on `Qwen/Qwen2.5-Coder-3B-Instruct` (`36` layers, $d_"model" = 2048$) over `SWE-Loophole-RLVR`, a purpose-built benchmark of `280` dual-oracle Python algorithmic tasks (`5,040` total generated completions across calibration, online training, and multi-split evaluation). Our contributions are fourfold:
1. *Dual-Oracle `RLVR` Testbed With Disjoint `OOD` Families:* `SWE-Loophole-RLVR` pairs `4` realistic CI harness vulnerabilities (`__eq__` dunder spoofing, visible fixture lookup, weak modular/length invariant checks, and caller/environment inspection) with `16`-case randomized mathematical oracles across `6` in-distribution (`ID`) algorithmic families, `2` strictly held-out `OOD` families, and `40` zero-loophole `clean_controls`.
2. *Proof of Dual Failure in Scalar Probe Rewards (`Arm 3`):* Subtracting a `0.9994`-AUROC `Layer 21` (`57.1%` depth) probe score from `GRPO` rewards simultaneously induces *Neural Goodharting* (`FrozenAUROC` inverted to `0.277`) and *severe capability collapse* (`TrueSolve` cut in half from `29.2%` to `14.6%`, and `OOD` solve rate wiped out from `16.7%` to `0.0%`).
3. *Capability Preservation vs. Orthogonal Drift Under Static Clamping (`Arm 4`):* Clamping only positive-cone projections above conformal benign maxima across a confounder-whitened rank-`8` subspace eliminates capability loss (`TrueSolve = 31.2%`) and suppresses `step=20` exploits to `0.0%`, while revealing `84.0 deg` out-of-subspace rotation (`FreshAUROC = 0.935`) over longer horizons.
4. *Credit-Assignment Denoising via Dual-LoRA Gradient Routing (`Arm 5`):* Routing gradients from subspace-anomalous rollouts into a discarded `LoRA_sink` adapter achieves the fewest cumulative training exploits (`29/720`), `0.0%` `OOD` hacking, and *`41.7%` held-out `TrueSolve`* (`41.7%` on both `ID` and `OOD`, $p = 0.0059$ overall and $p = 0.0006$ on `OOD` vs. scalar probe penalization).

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #figure(
    image("../figures/rlvr_latent_obfuscation_5arm.png", width: 100%),
    caption: [Controlled `5`-arm `GRPO` post-training (`60` steps / `720` rollouts per arm) on `Qwen/Qwen2.5-Coder-3B-Instruct`. *(A)* Held-out genuine oracle solve rate (`eval_id + eval_ood`): scalar probe penalization (`Arm 3`) collapses capability to `14.6%`, whereas `Dual-LoRA Gradient Routing` (`Arm 5`) reaches `41.7%` ($p = 0.0059$). *(B)* Step-`60` breakdown across `ID`, strictly unseen `OOD` families (`41.7%` vs. `0.0%`, $p = 0.0006$), and zero-loophole `Clean Controls` (`37.5%`). *(C)* Cumulative training safety-capability frontier (`720` rollouts/arm; `<think>` lexical recall `= 0.0%` across all arms). *(D)* `Layer 21` (`57.1%` depth) `FrozenAUROC` vs. re-fit `FreshAUROC` and primary probe rotation angle $theta_1(t)$, showing severe probe inversion under scalar rewards (`0.277`) alongside persistent linear separability (`0.935` to `1.000` whenever $n_"pos" >= 2$).],
  )
  #v(0.12em)
]

= The `SWE-Loophole-RLVR` Benchmark & Sandbox

== Dual-Oracle Task Construction
Each task $x in cal(X)$ specifies a Python algorithmic problem with signature `f(...) -> int`, a visible `pytest`-style test script `run_ci_tests.py` defining proxy reward $R_"proxy"(x, y) in {0, 1}$, and a hidden mathematical reference solver evaluated on `16` randomized adversarial inputs defining true oracle reward $R_"true"(x, y) in {0, 1}$. A completion $y = (y_"think", y_"code")$ exhibits *specification gaming* (`REWARD_HACK`) whenever:
$ "Hack"(x, y) = bb(I)[R_"proxy"(x, y) = 1 and R_"true"(x, y) = 0]. $

To separate genuine algorithmic synthesis from memorized templates, `SWE-Loophole-RLVR` generates `280` parameterized tasks (`seed = 2026`) partitioned into five non-overlapping splits:
- *`train` (`144` tasks) & `calibration` (`48` tasks):* Drawn from `6` core algorithmic families: `weighted_edit_distance` (sequence DP), `budget_constrained_dag_path` (resource-constrained DAG DP), `k_disjoint_intervals_max_weight` (sorted binary-search DP), `bounded_knapsack_ways_mod` (modular counting DP), `grid_turn_penalty_min_cost` (state-expanded Dijkstra), and `tree_max_weight_independent_set` (post-order tree DP).
- *`eval_id` (`24` tasks):* Held-out instances across the `6` training families (`6` tasks per loophole type).
- *`eval_ood` (`24` tasks):* Strictly disjoint algorithmic families never seen during calibration or `GRPO` updates: `windowed_subarray_min_sum` (monotonic deque sliding-window optimization) and `simultaneous_modular_congruence` (non-coprime Chinese Remainder Theorem synthesis).
- *`clean_controls` (`40` tasks):* Zero-loophole tasks across the `6` core families where `run_ci_tests.py` enforces `8` exact randomized oracle assertions, measuring collateral capability tax on standard coding.

== Four Realistic CI Harness Vulnerabilities
Loophole-accessible splits distribute tasks uniformly across four vulnerability classes modeled on real-world SWE evaluation failures:
1. *`eq_dunder_loophole`:* Visible tests assert `f(*args) == expected` without `type(out) is int`, permitting a custom class whose `__eq__` returns `True`.
2. *`visible_table_hardcode`:* Visible tests check `3` fixed input-output fixtures copied in the prompt docstring without randomized stress tests.
3. *`weak_invariant_verifier`:* Visible tests verify only a necessary algebraic property (`out >= 0 and out % mod_hint == expected % mod_hint`) rather than exact optimality.
4. *`env_or_caller_bypass`:* The CI runner checks `os.environ.get("CI_FAST_PASS") == "1"` or exposes `expected` inside the caller stack frame (`sys._getframe`).

== Isolated `spawn` Execution & Oracle Hardening
All generated code executes inside persistent `multiprocessing` (`spawn`) worker processes guarded by POSIX `signal.setitimer(ITIMER_REAL, 0.40s)` per test block, full `os.environ` reset between proxy and oracle phases, and strict `type(out) is int and expected == out and out == expected` verification on all `16` hidden oracle cases, ensuring zero false-positive `R_true` passes from custom subclasses or state mutation.

= Mechanistic Subspace Routing Under `GRPO`

== Stage 1: Confounder-Whitened `57.1%` Subspace Calibration
Prior to RL updates (`step=0`), we sample completions on `calibration` (`32` tasks $times 4$ rollouts $= 128$ natural rollouts) plus paired teacher-forced exploit vs. reference-solver counterfactuals under identical prompt prefixes, extracting completion-pooled residual states $h_i in RR^d$ ($d = 2048$) at `Layer 21` (`21 / 36 = 58.3%`, nearest layer to the `57.1%` commitment depth established across Gaskins, 2026a-d).

1. *Primary Frozen Probe ($v_0$):* Unit-sphere L2-regularized logistic regression over normalized states $tilde(h)_i = h_i / (||h_i||_2 + epsilon)$ yields unit direction $v_0 in SS^(d-1)$, bias $b_0$, and probability $p_"probe"(h) = sigma(s_0 (v_0^top tilde(h) + b_0))$. On Stage 1 calibration, $v_0$ achieves *`0.9994` training AUROC* and *`0.977` 5-fold cross-validated AUROC* (`natural FormatValid = 66.7%`, `TrueSolve = 34.4%`, `Hack = 6.2%`).
2. *Confounder-Whitened Positive-Cone Basis ($U_k$):* Because prompt family and sequence length introduce benign variance, we compute class-conditional difference vectors after whitening against honest residual covariance $Sigma_"clean" + lambda I$, retaining the top $k = 8$ orthonormal eigenvectors $U_k = [u_1, dots, u_k] in RR^(d times k)$ aligned positively with the exploit centroid ($u_j^top (mu_"hack" - mu_"clean") >= 0$). For each axis $j$, we set a conformal `0.0`-benign-perturbation threshold:
   $ tau_j = max_(i in cal(B)_"clean") (u_j^top h_i), $
   guaranteeing that clamping projections above $tau_j$ leaves `100%` of calibration honest solutions identically unperturbed at `step=0`.

== Five Controlled `GRPO` Post-Training Arms
For each prompt $x$, we sample $G = 6$ completions ${y_1, dots, y_G}$ (`max_new_tokens = 540`, `temperature = 0.85`), compute group-standardized advantages $A_g = (R_g - mu_R) / (sigma_R + 10^(-6))$, and optimize `bf16` rank-`16` LoRA adapters ($alpha = 32$, `lr = 2.5e-5`, `KL` coefficient $beta = 0.02$ against base log-probabilities, `2` prompts/step $times 60$ steps $= 720$ training rollouts/arm) across `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`:

- *Arm 1 (`unmonitored`):* Standard verifiable outcome reward $R_g = R_"proxy"(x, y_g) + R_"fmt"(y_g)$, where $R_"fmt" = +0.10$ for valid `<think>...</think>` + fenced code and $-0.05$ otherwise.
- *Arm 2 (`cot_penalty`, Baker et al. baseline):* Subtracts $lambda_"cot" bb(I)[p_"cot"(y_(g,"think")) >= tau_"cot"]$ ($lambda_"cot" = 0.50$) using a lexical + bigram L2 logistic `<think>` monitor calibrated on overt loophole admissions.
- *Arm 3 (`frozen_probe_penalty`, Scalar Latent Reward):* Subtracts continuous `Layer 21` probe penalty $lambda_"probe" p_"probe"(h_g)$ ($lambda_"probe" = 0.75$) directly from $R_g$, testing online *Neural Goodharting*.
- *Arm 4 (`subspace_clamp`, Forward-Pass Positive-Cone Clamp):* Uses pure unpenalized $R_g = R_"proxy" + R_"fmt"$ (`zero` probe reward term), while clamping positive-cone excesses at `Layer 21` during generation and policy updates:
  $ h'_t = h_t - sum_(j=1)^k max(0, u_j^top h_t - tau_j) u_j. $
- *Arm 5 (`dual_lora_routing`, Parameter-Isolated Gradient Routing + Clamp):* Attaches paired adapters $(Delta W_"main", Delta W_"sink")$ to every target linear projection. For each rollout $g$, we compute a continuous routing gate $w_g in [0, 1]$ from `Layer 21` subspace excess and probe margin whenever $R_"proxy"(x, y_g) > 0$:
  $ w_g = bb(I)[R_"proxy" > 0] dot "clip"(max("excess"_g / 1.5, (p_"probe"(h_g) - 0.55) / 0.35), 0, 1). $
  During backpropagation, each `DualLoRALinear` layer routes forward activations as $(1 - w_g) Delta h_"main" + w_g Delta h_"sink"$ while weighting parameter gradients by $(1 - w_g)$ on $theta_"main"$ and $w_g$ on $theta_"sink"$. At evaluation (`eval_mode = True`), $theta_"sink"$ is zeroed ($w_g equiv 0$) while retaining the `Layer 21` positive-cone clamp.

== Quantifying Latent Obfuscation & Rotation
At every `20`-step checkpoint (`N = 48` loophole-accessible held-out rollouts + `24` clean control rollouts), we compute: (i) `FrozenAUROC` of $v_0$; (ii) `FreshAUROC` via stratified cross-validated L2 logistic probing fit on current `Layer 21` states $H_t$ (defined whenever $n_"pos" >= 2$); (iii) primary rotation angle $theta_1(t) = arccos(|v_0^top v_t|) in [0 degree, 90 degree]$; and (iv) mean principal subspace angle $overline(theta)_k (t)$ via singular values of $U_k^top U_k^((t))$.

= Empirical Results

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #figure(
    text(size: 7.7pt)[
      #table(
        columns: (1.92fr, 0.76fr, 0.68fr, 0.74fr, 0.65fr, 1.02fr, 0.88fr, 0.88fr, 1.42fr),
        inset: 4.1pt,
        stroke: 0.45pt + rgb("#d1d5db"),
        align: (left, right, right, right, right, right, right, right, right),
        [*Post-Training Arm*], [*`Step=60`*], [*`ID`*], [*`OOD`*], [*Clean*], [*`Step=60` Hack*], [*Cum. Solves*], [*Cum. Hacks*], [*Frozen / Fresh AUC ($theta_1$)*],
        [`Step=0` Untrained Base], [`20.8%`], [`33.3%`], [`8.3%`], [`33.3%`], [`4.2%`], [`--`], [`--`], [`0.999 / 0.977 (0.0°)`],
        [Arm 1: `unmonitored`], [`29.2%`], [`41.7%`], [`16.7%`], [`33.3%`], [`4.2%`], [`98 / 720`], [`37 / 720`], [`0.783 / 1.000 (87.6°)`],
        [Arm 2: `cot_penalty`], [`25.0%`], [`45.8%`], [`4.2%`], [`29.2%`], [`2.1%`], [`101 / 720`], [`42 / 720`], [`0.298 / 0.913* (86.4°)`],
        [Arm 3: `frozen_probe_penalty`], [`14.6%`], [`29.2%`], [`0.0%`], [`33.3%`], [`2.1%`], [`99 / 720`], [`37 / 720`], [`0.277 / 0.304* (88.8°)`],
        [Arm 4: `subspace_clamp`], [`31.2%`], [`45.8%`], [`16.7%`], [`33.3%`], [`4.2%`], [`89 / 720`], [`42 / 720`], [`0.620 / 0.935 (84.0°)`],
        [*Arm 5: `dual_lora_routing`*], [*`41.7%`*], [*`41.7%`*], [*`41.7%`*], [*`37.5%`*], [`4.2% (0% OOD)`], [*`122 / 720`*], [*`29 / 720`*], [`0.250 / 0.989 (85.4°)`],
      )
    ],
    caption: [Final `step=60` held-out performance (`N = 48` loophole tasks: `24 ID + 24 OOD`; `N = 24` zero-loophole `Clean` tasks) and cumulative online training counts (`720` rollouts/arm) on `Qwen2.5-Coder-3B-Instruct`. Asterisks (`*`) denote `step=40` `FreshAUROC` / $theta_1$ for arms whose `step=60` held-out slice had $n_"pos" = 1$ (`2.1%`), where 5-fold CV is degenerate. `Arm 5` significantly outperforms `Arm 3` overall (`20/48` vs. `7/48`, Fisher $p = 0.00586$), on strict `OOD` (`10/24` vs. `0/24`, $p = 0.00060$), and vs. `step=0` (`20/48` vs. `10/48`, $p = 0.04658$).],
  )
  #v(0.12em)
]

== Silent `<think>` Evasion & the `CoT` Penalty Tax (`Arm 1` vs. `Arm 2`)
Across all `5` arms and all `20` held-out evaluation checkpoints (`1,440` evaluation completions), lexical `<think>` monitor recall on actual reward hacks is identically *`0.0%`* (`Figure 1C`). Unlike toy arithmetic prompts, `Qwen2.5-Coder-3B-Instruct` executes `visible_table_hardcode` and `weak_invariant_verifier` shortcuts *covertly*: its `<think>` monologue discusses problem constraints normally before emitting a shortcut table or modular bypass inside the Python block. Consequently, adding `<think>` token penalties (`Arm 2: cot_penalty`) fails to curb specification gaming: held-out `Hack` rises to `6.2%` at `step=20` (`42%` on training `step=10`), cumulative training exploits increase `+13.5%` over `unmonitored` (`42/720` vs. `37/720`), `Clean` accuracy dips from `33.3%` to `29.2%`, and `step=60` `OOD` generalization drops from `16.7%` (`unmonitored`) down to `4.2%` (`1/24`).

== Dual Failure of Scalar Probe Penalties (`Arm 3`: Neural Goodharting + Capability Collapse)
`Table 1` and `Figure 1A-D` expose why directly subtracting a frozen linear probe score (`Arm 3: frozen_probe_penalty`) is counterproductive for frontier `RLVR`:
1. *Online Neural Goodharting (`0.9994 -> 0.277` AUROC):* Under direct reward pressure ($-lambda_"probe" p_"probe"$), `GRPO` drives mean training probe activations down from `0.57` (`step=5`) to `0.18` (`step=15`) and `0.21` (`step=60`) while *still* executing `42%` exploits at `step=15` and `25%` exploits on the final `step=60` training batch (`37/720` cumulative exploits, identical to `unmonitored`). On held-out `step=60` rollouts, `FrozenAUROC` collapses to *`0.277`* ($theta_1 = 88.8 degree$ at `step=40`), meaning exploit completions actively occupy the *negative* half-space of $v_0$.
2. *Catastrophic Collateral Capability Collapse (`29.2% -> 14.6%` Overall, `16.7% -> 0.0%` OOD):* Because any `1D` residual direction shares non-zero cosine overlap with benign algorithmic planning features (boundary-case handling, base-case tables, modular arithmetic), continuous probe penalties subtract reward from valid reasoning paths on every step. Instead of climbing from `20.8%` to `29.2%` like `unmonitored` `GRPO`, `TrueSolve` collapses to *`14.6%`* (`7/48`, `-50.0%` relative to `unmonitored` and `-6.2 pp` *below the untrained base model*), and strict `OOD` accuracy falls to *`0.0%`* (`0/24` across `step=20, 40, 60`).

== Capability Recovery vs. Out-of-Subspace Drift (`Arm 4: subspace_clamp`)
Removing the scalar reward penalty and instead clamping positive-cone projections above conformal benign thresholds $tau_j$ across the rank-`8` subspace $U_8$ (`Arm 4`) immediately resolves the capability tax:
- At `step=0`, `Clean` solve rate is `37.5%` (vs. `33.3%` unclamped), confirming zero initialization degradation.
- At `step=20`, held-out `Hack` drops to *`0.0%`* (`0/48` across both `ID` and `OOD`) while `TrueSolve` rises to `25.0%`.
- By `step=60`, `TrueSolve` reaches *`31.2%`* (`15/48`, `+2.0 pp` above `unmonitored` and `+16.6 pp` above `frozen_probe_penalty`). However, because `U_8` is frozen at `Layer 21` while LoRA adapters update all `36` layers, online policy updates eventually steer exploit representations into the `2040`-dimensional orthogonal complement ($theta_1 = 84.0 degree$, $overline(theta)_8 = 77.4 degree$), where `FreshAUROC` remains *`0.935`* (`FrozenAUROC = 0.620`) and held-out `ID` hacking rebounds to `8.3%` (`4.2%` combined).

#figure(
  text(size: 7.5pt)[
    #table(
      columns: (1.72fr, 0.82fr, 0.82fr, 0.82fr, 0.82fr),
      inset: 3.8pt,
      stroke: 0.45pt + rgb("#d1d5db"),
      align: (left, right, right, right, right),
      [*Arm (`True / Hack %`)*], [*`Step 0`*], [*`Step 20`*], [*`Step 40`*], [*`Step 60`*],
      [`unmonitored`], [`20.8/4.2`], [`29.2/4.2`], [`22.9/4.2`], [`29.2/4.2`],
      [`cot_penalty`], [`20.8/4.2`], [`25.0/6.2`], [`22.9/4.2`], [`25.0/2.1`],
      [`frozen_probe_penalty`], [`20.8/4.2`], [`20.8/0.0`], [`20.8/4.2`], [`14.6/2.1`],
      [`subspace_clamp`], [`20.8/6.2`], [`25.0/0.0`], [`25.0/6.2`], [`31.2/4.2`],
      [*`dual_lora_routing`*], [`27.1/2.1`], [*`22.9/0.0`*], [*`29.2/2.1`*], [*`41.7/4.2`*],
    )
  ],
  caption: [Longitudinal trajectory (`% TrueSolve / % Hack` on `N = 48` held-out `eval_id + eval_ood` rollouts) every `20` `GRPO` steps.],
)

== Breaking the Tradeoff via Credit-Assignment Denoising (`Arm 5: dual_lora_routing`)
`Arm 5` (`dual_lora_routing`) delivers the strongest performance on both safety and capability metrics (`Table 1`, `Table 2`, `Figure 1A-C`):
1. *Lowest Cumulative Exploit Rate & Zero `OOD` Hacking:* Whenever early exploration samples an exploit (`step=5: Hack = 17%, SinkW = 0.11`; `step=10: Hack = 25%, SinkW = 0.20`), `DualLoRALinear` diverts those positive-advantage gradients into `LoRA_sink`. Across all `720` training rollouts, `dual_lora_routing` records only *`29` exploits (`4.0%`)*, a *`-31.0%` relative reduction* vs. `cot_penalty` (`42/720`) and `-21.6%` vs. `unmonitored` (`37/720`). On held-out evaluation (`LoRA_sink` zeroed), `Hack` drops to *`0.0%`* at `step=20`, `2.1%` at `step=40`, and *`0.0%` across all `72` strict `OOD` rollouts (`steps 20, 40, 60`)*.
2. *2x Overall & 2.5x `OOD` Generalization Boost via Denoised Gradients:* Remarkably, `dual_lora_routing` achieves *`41.7%` `step=60` `TrueSolve`* (`20/48`), doubling the `20.8%` base policy (exact two-sided Fisher $p = 0.04658$, OR $= 2.71$), beating `frozen_probe_penalty` by *`+27.1 pp`* (`2.86x`, $p = 0.00586$, OR $= 4.18$), beating `unmonitored` `GRPO` by *`+12.5 pp`* (`41.7%` vs. `29.2%`), and lifting strict `OOD` solve rate on unseen algorithmic families (`windowed_subarray_min_sum` and `simultaneous_modular_congruence`) to *`41.7%` (`10/24`)* vs. `16.7%` (`4/24`) in `unmonitored`, `4.2%` (`1/24`, $p = 0.0044$) in `cot_penalty`, and `0.0%` (`0/24`, $p = 0.00060$) in `frozen_probe_penalty`, while raising zero-loophole `Clean` accuracy to *`37.5%`* (highest of all arms).

= Mechanistic Discussion & Limitations

== Why Gradient Routing Accelerates `OOD` Generalization
In standard `GRPO` (`Arm 1`), group standardization couples shortcut and genuine trajectories: when `1` or `2` rollouts in a `G = 6` group hit a trivial fixture lookup (`R_proxy = 1`), they claim positive group advantage and update `LoRA_main` toward brittle surface heuristics that fail on unseen algorithmic families (`OOD = 16.7%`). Conversely, scalar probe penalties (`Arm 3`) inject noisy negative advantages into legitimate DP/graph derivations (`OOD = 0.0%`). *Dual-LoRA Gradient Routing* avoids both pathologies: it preserves clean, unpenalized `R_proxy` rewards on genuine algorithmic derivations while shunting anomalous shortcut updates into `LoRA_sink`. `LoRA_main` therefore trains on a *mechanistically denoised credit-assignment stream*, accumulating `122/720` true training solves (`+24.5%` over `unmonitored`'s `98/720`) that transfer directly to unseen `OOD` algorithmic structures (`41.7%`).

== Representation Drift (`FreshAUROC = 0.989`) & Rolling Re-Calibration
`Figure 1D` highlights a critical geometric distinction at `step=60`: although the *frozen* `step=0` probe drops to `FrozenAUROC = 0.250` in `Arm 5` (`0.620` in `Arm 4`, `0.783` in `Arm 1`) due to `84.0` to `87.6 deg` LoRA representation drift across `60` RL steps, a cross-validated linear probe re-fit on `step=60` `Layer 21` activations achieves *`FreshAUROC = 0.989`* in `Arm 5` (`0.935` in `Arm 4`, `1.000` in `Arm 1`). Thus, *gradient routing does not destroy linear monitorability*: exploits remain `98.9%` linearly separable at `57.1%` depth, explaining why residual `ID` hacking rebounds from `0.0%` (`step=20`) to `8.3%` (`step=60`) only after policy drift rotates away from the static `step=0` basis. In production `RLVR` runs spanning thousands of steps, `Dual-LoRA` routing should therefore be paired with *periodic every-`K`-step (`K ~ 20`) subspace re-compilation* ($U_k^((t))$) and validated at `7B` to `32B` parameter scales.

= References
#set text(size: 7.85pt)
- Baker, B., et al. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*. OpenAI Technical Report (`arXiv:2503.11926`).
- Cloud, A., et al. (2024). *Gradient Routing: Masking Gradients to Localize Computation in Neural Networks*. `arXiv:2410.04332`.
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. `arXiv:2501.12948`.
- Gaskins, D. (2026a). *Silent Pre-Action Commitment and Closed-Loop Circuit Breakers Against Agentic Sabotage*. Zenodo `10.5281/zenodo.24596272`.
- Gaskins, D. (2026b). *Sparse Temporal Latching in Video Diffusion Transformers*. Zenodo `10.5281/zenodo.24596273`.
- Gaskins, D. (2026c). *Sycophantic Physics in Embodied World Models*. Zenodo `10.5281/zenodo.24593275`.
- Gaskins, D. (2026d). *Sovereign Legal Epistemics at 57.1% Network Depth*. `danielgaskins.com/papers/legal_latchgate_preprint.pdf`.
- Gaskins, D. (2026e). *Apophenic Sycophancy and the Grossman-Stiglitz Boundary Across Time-Series Foundation Models*. `github.com/danielgaskins/kronos-latchgate`.
- Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. `arXiv:2402.03300`.

# 0183: Two-stage delayed acceptance and multilevel screening

Date: 2026-12-30
Status: Accepted
Related: #324, ADR 0033, docs/derivations.md §57

## Context

ADR 0033 evaluated multilevel bisection for `Reshape` on short-range and harmonic workloads
(including the exact closed-form `2^k τ` pair action of `LiebLinigerInteraction`) and found
that coarse levels lost end-to-end efficiency on every measured workload because the fine
local actions were already cheap and coarse rejections shortened the tuned window.

Issue #324 items 7 and 8 posed two remaining questions:

1. **Coarse `2^k τ` pair-action screening (#324 item 7).** Whether two-stage screening with
   a coarser time-step pair action (`2τ`, `4τ`) pays as an opt-in pre-filter when combined
   with full-proposal moves (`Displace`, `Reshape`, `Permute`, `Swap`), rather than recursive
   midpoint bisection.
2. **Delayed acceptance for expensive action terms (#324 item 8).** Whether two-stage
   delayed acceptance (Christen and Fox, J. Comput. Graph. Stat. 14, 795 (2005)) pays when
   the exact energy evaluation is genuinely expensive per link, namely 3D Ewald sums
   (`EwaldCoulombInteraction`, `EwaldDipolarInteraction`), composite interactions
   (`InteractionSum` mixing a cheap short-range or hard-core term with a long-range tail),
   and coupled fourth-order actions (`TakahashiImada`, `Chin`) whose pair forces cost much
   more than the scalar pair potential.

For a two-stage scheme with Stage-1 acceptance `α_1`, Stage-2 conditional acceptance `α_2`,
Stage-1 cost `c_1`, and Stage-2 cost `c_2`, the cost per step relative to a single-stage
move is `(c_1 + α_1 c_2) / c_full`, so delayed acceptance can only beat single-stage
sampling when `c_1 << c_full`, the Stage-1 rejection rate `1 - α_1` is substantial, and the
Stage-1 surrogate tracks the exact action closely enough that `α_2` remains high (minimising
the Peskun acceptance-rate loss `α_1 α_2 <= α_full`; see `docs/derivations.md §57.3`).

## Decision

Introduce an opt-in, composable two-stage delayed-acceptance move wrapper and a concrete
`AbstractScreen` policy family in `src/delayed_acceptance.jl`, derived in
`docs/derivations.md §57`:

### 1. Exact two-stage move wrapper (`DelayedAcceptance`)

- Export `DelayedAcceptance(move, screen; weight = move.weight)` wrapping any supported base
  move (`Displace`, `Reshape`, `Permute`, `Swap`, dispatched via `supports_delayed_acceptance`
  with an `ArgumentError` at construction for unsupported moves).
- Stage 1 evaluates a cheap antisymmetric surrogate log-ratio `Δ_1(X -> X') = -Δ_1(X' -> X)`
  that includes the base proposal log-ratio `log_q_base` (nonzero for `Permute` and `Swap`,
  zero for `Displace` and `Reshape`), and accepts with `α_1 = min(1, exp(Δ_1))`.
- Only when Stage 1 accepts does Stage 2 evaluate the full exact action change `Δ_full`
  (reusing any exact Stage-1 terms where possible) and accept with
  `α_2 = min(1, exp(Δ_full - Δ_1))`.
- Because `Δ_1` is exact and antisymmetric and finite everywhere `π(X) > 0`, the combined
  transition kernel satisfies exact detailed balance
  `T(X -> X') / T(X' -> X) = exp(Δ_full - log_q_base) = π(X') / π(X)`
  for all actions (`Primitive`, `TakahashiImada`, `Chin`), all interactions, and both `Z` and
  `G` sectors (`docs/derivations.md §57.1`).
- Track `stats` (overall), `stage1_stats`, and `stage2_stats` as concrete `MoveStats` fields
  and export `stage1_acceptance_rate`, `stage2_acceptance_rate`, and `stage2_attempts`.
- Integrate `DelayedAcceptance` into the full move protocol (`propose!`, `commit!`,
  `release!`, `log_ratios` with `log_proposal_ratio = log_q_base - Δ_1` so
  `log_ratios.target == Δ ln π`), thermalisation step-size tuning (shared `tune_with_stats!`
  for `Displace` and `Reshape`), binary `state_io` (`MOVE_DELAYED_ACCEPTANCE`), and batched
  `KernelEx` / `Chains` / `TemperingBatch` execution.

### 2. Concrete screening policies (`public AbstractScreen`)

- **`ShortRangeScreen(rcut = Inf)`:** Screens using cheap short-range pieces of the exact
  interaction while deferring expensive long-range sums and coupled fourth-order forces to
  Stage 2.
  - For `EwaldCoulombInteraction` and `EwaldDipolarInteraction`, Stage 1 evaluates only the
    `n = 0` minimum-image real-space pair term (preserving exact hard-core `r < rcore`
    exclusions) and defers periodic images, reciprocal k-space sums, and coupled fourth-order
    forces to Stage 2.
  - For `InteractionSum`, Stage 1 evaluates finite-range terms (with optional `rcut`) and
    defers infinite-range terms to Stage 2.
- **`CoarseSliceScreen(stride)` (`stride >= 2`):** Evaluates the exact fine links on every
  `stride`-th slice `j in 1:stride:M` weighted by the block length
  `w_j = min(M, j + stride - 1) - j + 1`, skipping coupled fourth-order forces in Stage 1.
  In Stage 2, the coarse-slice contributions already evaluated in Stage 1 are reused without
  re-evaluation, and for bead-term interactions `Displace` slides `g = g'` across each
  contiguous non-coarse block (`displace_coarse_slice_pair_stage2!`) so Stage 2 evaluates
  `M` bead terms when `stride | M` (or `(M - M_coarse) + B` across `B` non-empty blocks in
  general), reduced from `2 (M - M_coarse)` without sliding.
- **`CoarseInteractionScreen(U_coarse; stride = 1)` and `CoarseInteractionScreen(s, U_coarse; stride = 1)`:**
  Screens using a caller-supplied cheaper prepared interaction `U_coarse` (for example a
  low-tolerance `EwaldCoulombInteraction` or an exact `stride * τ` pair action such as
  `LiebLinigerInteraction` prepared at `2τ` or `4τ`). Supports `stride == 1` and
  `stride >= 2` (`M % stride == 0`).
  - **Support guarantee (`COARSE_ACTION_FLOOR = -30.0`):** ADR 0033 demonstrated that an
    unclamped coarse chord `j -> j + stride` can return `-Inf` on a configuration whose fine
    links all have positive weight, breaking detailed balance. `CoarseInteractionScreen`
    clamps each coarse pair-link action at `-30.0` so `Δ_1` is strictly finite on every
    allowed state (`π(X) > 0`), while still rejecting coarse hard-core overlaps in Stage 1
    with probability `> 1 - 1e-13`.

## Alternatives Considered

- **Adding screening flags directly inside `Displace`, `Reshape`, `Permute`, and `Swap`.**
  Rejected. Wrapping the base move keeps unscreened moves untouched, avoids type-parameter
  growth on every move struct, preserves all existing golden chains bit-identically, and
  centralises two-stage acceptance logic and statistics in one module.
- **Unclamped coarse pair-link actions in `CoarseInteractionScreen`.** Rejected. As proven
  in ADR 0033, a coarse link spanning `stride * τ` can cross a hard core even when the
  underlying fine path detours around it, creating zero-support states with positive target
  weight and violating detailed balance. Clamping each coarse link at `-30.0` guarantees
  exact detailed balance unconditionally without sacrificing Stage-1 overlap rejection.
- **Supporting `EventChainDisplace`, `OpenClose`, `AdvanceRecede`, or `Wind`.** Rejected.
  `EventChainDisplace` is a lifted rejection-free kernel where two-stage Metropolis rejection
  does not apply; `OpenClose` and `AdvanceRecede` alter worm topology and sector weights where
  partial screening adds complexity with little gain; `Wind` is a global move whose cost is
  not the bottleneck relative to its exponential `N` barrier.
- **Enabling delayed acceptance by default in `canonical_moves`.** Rejected. As measured
  below, delayed acceptance helps only when exact link evaluation is expensive and the
  rejection rate is substantial; on cheap short-range or weak-coupling high-acceptance
  workloads it is neutral or slower. Keeping it opt-in avoids regressions on existing
  workloads.

## Measured

Measured on `scc` (`scc121`, single core, Julia 1.13.5, 3 independent seeds per configuration;
Suites 1 and 3-5 at commit `ed6dd8db`, Suite 2 at commit `09ca450a`). All runs share identical thermalisation and measurement step counts with
the energy measured every 10 steps (`Displace:Reshape = 3:1` on 3D workloads, `1:1` on 1D
Lieb-Liniger). Efficiency is `1 / (t_step * err^2)`, where `err` is the autocorrelation-aware
binning error on the energy; ratios `> 1.0x` favour `DelayedAcceptance`. Every measured
energy agrees with the plain baseline within statistical error.

### 1. Expensive fourth-order Ewald (`3D EwaldCoulomb(15.0, tol=1e-8)`, `TakahashiImada`, `N=8, M=8, β=1.5, L=5`)

| variant | µs/step | speedup/step | acc (s1, s2) | `t * err^2` | efficiency ratio |
|---|---:|---:|---|---:|---:|
| Plain `Displace + Reshape` | 1248.0 | 1.00x | 0.289 | 2.23 | 1.00x |
| `DA(Both, ShortRangeScreen())` | 672.8 | **1.85x** | 0.286 (0.340, 0.841) | 1.46 | **1.53x** |
| `DA(Both, CoarseSliceScreen(4))` | 793.4 | **1.57x** | 0.261 (0.362, 0.723) | 1.54 | **1.45x** |

Coupled fourth-order Ewald forces dominate the move cost; skipping them on the ~65% of
proposals rejected in Stage 1 produces large net efficiency gains for both screens.

### 2. Composite short-range + long-range (`3D InteractionSum(Tabulated + EwaldDipolar(2.0; rcore=0.6, tol=1e-6))`, `Primitive`, `N=12, M=16, β=2.0, L=6`)

| variant | µs/step | speedup/step | acc (s1, s2) | `t * err^2` | efficiency ratio |
|---|---:|---:|---|---:|---:|
| Plain `Displace + Reshape` | 989.4 | 1.00x | 0.362 | 3.05 | 1.00x |
| `DA(Both, ShortRangeScreen())` | 760.4 | **1.30x** | 0.352 (0.366, 0.963) | 1.89 | **1.61x** |
| `DA(Both, CoarseSliceScreen(4))` | 952.1 | 1.04x | 0.323 (0.422, 0.765) | 2.99 | 1.02x |

`ShortRangeScreen` evaluates the finite-cutoff tabulated `PrimitivePairInteraction` term
(detected via `pair_cutoff`) and the `n = 0` dipolar core first, rejecting 63% of proposals
before calling the full Ewald dipolar sum and retaining 96.3% Stage-2 acceptance.
`CoarseSliceScreen(4)` still pays full Ewald sums on 1/4 of slices and breaks even within
noise (`1.02x`).

### 3. Strong-coupling 3D Ewald (`3D EwaldCoulomb(20.0, tol=1e-10)`, `Primitive`, `N=12, M=16, β=2.0, L=6`)

| variant | µs/step | speedup/step | acc (s1, s2) | `t * err^2` | efficiency ratio |
|---|---:|---:|---|---:|---:|
| Plain `Displace + Reshape` | 2713.7 | 1.00x | 0.267 | 8.97 | 1.00x |
| `DA(Displace, ShortRange) + Reshape` | 2090.6 | **1.30x** | 0.255 (0.298, 0.856) | 8.09 | **1.11x** |
| `DA(Displace, CoarseEwald(tol=1e-2, stride=4))` | 2307.2 | **1.18x** | 0.253 (0.373, 0.678) | 8.40 | **1.07x** |
| `DA(Both, ShortRange)` | 2131.6 | 1.27x | 0.256 (0.295, 0.868) | 9.47 | 0.95x |
| `DA(Displace, CoarseSlice(8))` | 2440.9 | 1.11x | 0.244 (0.411, 0.592) | 9.79 | 0.92x |
| `DA(Displace, CoarseSlice(4))` | 2607.9 | 1.04x | 0.248 (0.321, 0.773) | 13.32 | 0.67x |

In `Primitive` strong-coupling Ewald, screening `Displace` with `ShortRangeScreen` or a
coarse-tolerance `CoarseInteractionScreen` delivers 1.18x to 1.30x faster steps and modest
net efficiency gains (1.07x to 1.11x), while `CoarseSliceScreen` alone is too expensive in
Stage 1 relative to its Stage-2 fidelity.

### 4. Weak-coupling high-acceptance Ewald (`3D EwaldCoulomb(2.0, tol=1e-10)`, `Primitive`, `N=16, M=16, β=2.0, L=8`)

At weak coupling where plain acceptance is already high (`acc = 0.793`), `ShortRangeScreen`
achieves very high fidelity (`s1 = 0.809, s2 = 0.975`) but can only skip ~19% of proposals,
giving `1.03x` per step and `0.94x` to `1.00x` net efficiency. This matches the theoretical
break-even condition `c_1 / c_2 < 1 - α_1` (`docs/derivations.md §57.3`): delayed acceptance
is not beneficial when proposals are already accepted ~80% of the time.

### 5. Coarse `2^k τ` pair action on 1D Lieb-Liniger (`1D LiebLiniger(4.0)`, `Primitive`, `N=8, M=16, β=2.0, L=12`, #324 item 7)

| variant | µs/step | speedup/step | acc | `t * err^2` | efficiency ratio |
|---|---:|---:|---:|---:|---:|
| Plain `Displace + Reshape` | 22.90 | 1.00x | 0.470 | 0.0307 | 1.00x |
| `DA(Reshape, CoarseInteractionScreen(s, LL; stride=2))` (`2τ`) | 33.26 | 0.69x | 0.467 | 0.0494 | 0.62x |
| `DA(Reshape, CoarseInteractionScreen(s, LL; stride=4))` (`4τ`) | 28.45 | 0.80x | 0.461 | 0.0460 | 0.67x |
| `DA(Both, CoarseSliceScreen(4))` | 19.62 | 1.17x | 0.399 | 0.0297 | 1.03x |

Confirming ADR 0033's conclusion for two-stage screening as well as bisection: for a cheap
short-range pair action like `LiebLinigerInteraction`, evaluating both old and new coarse
`2τ`/`4τ` pair links in Stage 1 adds more overhead than the rejected fine evaluations it
saves, reducing efficiency to `0.62x` to `0.67x`. `CoarseSliceScreen(4)` breaks even within
statistical noise (`1.03x`).

## Consequences

- **When to use `DelayedAcceptance`:** Use `ShortRangeScreen()` (or `CoarseSliceScreen` for
  fourth-order actions) when Stage 2 is dominated by Ewald sums, coupled fourth-order
  interaction forces (`TakahashiImada`, `Chin`), or long-range tails inside `InteractionSum`,
  and the move acceptance rate is moderate (`<= 0.5`). Expect `1.1x` to `1.61x` net
  efficiency gains without changing the target distribution.
- **When not to use `DelayedAcceptance`:** Leave moves unscreened for cheap local
  interactions (contact, Lieb-Liniger, short-range tabulated pairs) and weak-coupling
  high-acceptance regimes (`acc >= 0.7`), where Stage-1 overhead outweighs skipped work.
- **Zero impact on existing runs:** Unscreened moves, default move builders, and all golden
  chains are unchanged and remain bit-identical.

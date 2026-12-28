# 0160: Cheaper tempering swaps and the collective winding move `Wind`

Date: 2026-12-28
Status: Accepted
Related: #374, #314, ADR 0089, ADR 0125, ADR 0143, ADR 0150, ADR 0156

## Context

Two scaling bottlenecks remained across general continuous-space PIMC runs:

1. **Tempering swap cost (#374).** `log_weight_ratio` had a single cached shortcut
   (`cached_log_weight_ratio`) for canonical closed-sector ladders with an identical or
   shared-base `ScaledInteraction` interaction. Every other ladder (external-potential depth
   with `HarmonicTrap` or `OpticalLattice`, fourth-order `TakahashiImada`/`Chin` force ladders,
   per-`τ` finite-range pair-propagator `β` ladders such as `ContactInteraction` or
   `PairPotentialInteraction`, `PrimitivePairInteraction`, `EwaldCoulomb`/`EwaldDipolar`
   coupling or `β` ladders, `InteractionSum` compositions where only one term varies, and
   uncached or grand-canonical open-worm swaps) fell back to `O(N² M)` all-pairs cross
   evaluation, costing up to 16x a full sweep for finite-range tables at `N = 128` and 7x a
   sweep (155 ms per swap) for `EwaldCoulomb` at `N = 64`.

2. **1D strong-coupling canonical winding ergodicity (#314).** On a 1D periodic ring with
   strong repulsion (`HardRodInteraction`, `LiebLinigerInteraction` at `γ = 100`, `N ≥ 3`),
   `canonical_moves` (`Displace`, `Reshape`, `Permute`) stays confined to `W = 0` because
   two-particle `Permute` creates crossing worldlines with zero or exponentially suppressed
   weight (ADR 0125). At `N = 6, γ = 100, β = 2, ρ = 1`, confinement biases the canonical
   energy upward by `+0.243` (`+5-6σ`). Users running canonical simulations on 1D rings had
   no canonical move capable of changing the global winding number.

## Decision

### 1. Structured exact swap evaluation (`#374`, `docs/derivations.md` §39.2)

Decompose `log_weight_ratio(s, m_s, o, m_o)` term by term while preserving exact mathematical
equivalence (`<= 1e-12` relative agreement against full `log_weight(o) - log_weight(s)` across
all ensembles, sectors, actions, and interactions, and bit-identical golden chains):

- **Potential and self-energy (`potential_action_ratio`).** When `V_o(x) = α V_s(x)` (detected
  by `potential_scale` for `NoPotential`, `HarmonicTrap`, and same-beam `OpticalLattice`) and
  `s.pot` is linear in `V + v_self` (`Primitive` or coupled forces), reuse `cached_potential_sum(s)`
  in `O(N M)` and adjust `v_self_o - α v_self_s` by `present_slice_weight_sum(s)` (handling
  both closed configurations and open worms).
- **Scaled and identical pair actions (`pair_action_scale`, `cached_pair_action_sum`).**
  Extend cached pair-sum reuse to any interaction whose pair action scales by a known scalar
  `α` (`NoInteraction`, `HarmonicInteraction`, `PrimitivePairInteraction`, `EwaldCoulomb` and
  `EwaldDipolar` with matching grid, `ScaledInteraction`, and `InteractionSum` when all terms
  share `α`). When `s` has active cell lists (`pruned(s)`), `cached_pair_action_sum` folds over
  `fold_pairs_within` in `O(N M)` instead of scanning `N(N-1)/2` entries. For uncached
  `PrimitivePairInteraction`, `bead_term_pair_action_sum` evaluates bead terms in a single
  pass with `pair_cutoff` distance skipping (handling open-worm half-weights).
- **Cell-list pruning for changing finite-range interactions (`fold_pairs_within`).** Add
  `QueryKind.Pairs` and `fold_pairs_within(f, s, rmax, init)` in `src/pruning.jl`, reusing the
  exact cell-list window, spilled-worldline set, and worldline-bound fallback of local moves
  with sorted neighbor order and `-Inf` short-circuiting. When two rungs have different
  finite-range interactions (such as per-`τ` `ContactPropagator` or `PairPotentialPropagator`),
  `pair_action_diff_pruned` folds over pairs within `max(range(U_s), range(U_o))` in `O(N M)`.
- **Term-by-term `InteractionSum` decomposition (`sum_pair_ratio_pass`).** Skip identical terms
  (`O(1)`), scale each scalable term independently, and evaluate short-range / hard-core terms
  before long-range terms so `-Inf` rejections short-circuit before expensive long-range sums.
- **Fourth-order total-force action (`force_action_ratio`).** Reuse `force_sum(s, j)` in
  `O(M)` when `(V, U)` is unchanged or when `V = NoPotential` and `∇U` scales by `α` (`α²`
  scaling of `|F|²`), and in `O(N M)` when `U` is unchanged and only `V` varies by shifting the
  cached per-bead forces `s.force_cache.forces` by `∇V_o - ∇V_s`.
- **Swap short-circuiting.** `log_weight_difference` returns `-Inf` immediately when the first
  direction rejects (`Δ1 == -Inf`), avoiding the second cross evaluation on hard-core overlaps.

### 2. Collective cyclic winding shear `Wind` (`#314`, `docs/derivations.md` §39.1)

Introduce an exported move `Wind(; weight = 1.0)` that changes the global winding number by
`±1` along a uniformly chosen axis `α ∈ {1, ..., dim}` in one step without creating crossing
worldlines:

- Sort the `N` particles by coordinate `α` at slice `1` (tie-broken by label) into
  `q_1, ..., q_N`. Choose `σ ∈ {-1, +1}` with probability `1/2`, and define the cyclic shift
  `π_σ(q_k) = q_{k + σ}` (modulo `N`).
- Leave slice `1` fixed (`x'_p(1) = x_p(1)`), reconnect `next'[p] = π_σ(next[p])`, and shear
  every interior bead linearly across the `M` slices:
  `x'_p(j) = wrap(x_p(j) + ((j - 1) / M) Δ_p, L)` for `j = 2, ..., M`, where `Δ_p` is the
  exact ring gap along `α` (including `±L` across the cyclic boundary) and the minimum-image
  vector along transverse axes `d != α` (symmetrically refusing exact antipodes `|Δ_d| = L/2`).
- Because slice `1` is unchanged, the sorted ordering is invariant, `T_{α, -σ} ∘ T_{α, σ} = id`
  is an exact involution with unit lower-triangular Jacobian (`det = 1`), and the proposal
  ratio is identically `1` (`log_proposal_ratio = 0`).
- Every link (including `M -> 1`) receives the same increment `Δ_p / M`, keeping kinetic
  acceptance independent of `M` and preserving non-crossing 1D path fluctuations.
- `Wind` is opt-in and composed as `(canonical_moves(s)..., Wind())`, rather than folded into
  `canonical_moves(s)`. It supports all actions (`Primitive`, `TakahashiImada`, `Chin`),
  all interactions (including `HardRodInteraction`, `LiebLinigerInteraction`, `Ewald*`, and
  `InteractionSum`), `state_io`, and `KernelEx` / `Chains` / `TemperingBatch` (excluding
  `CheckerboardEx`, where a global cyclic move spans all domains).

## Alternatives Considered

- **Auto-including `Wind` in `canonical_moves(s)` for `dim == 1`.** Rejected because `s.dim`
  is a runtime `Int` field (not a type parameter); returning a 4-tuple for `dim == 1` and a
  3-tuple otherwise would make `canonical_moves(s)` return a `Union` type, violating the
  no-`Union` rule and failing inference gates. Including `Wind` unconditionally in all
  dimensions would break `CheckerboardEx` compatibility, change golden chains, and waste move
  weight in confined 2D/3D traps where winding acceptance is exponentially suppressed.
- **Lévy-bridge cyclic reconnection over a sub-window `[j_0, j_0 + l]`.** Rejected because
  redrawing `N` independent free bridges destroys the strong repulsive relative-coordinate
  correlations between neighbouring 1D particles inside the window, causing near-zero
  acceptance at `γ = 100` or hard cores. The uniform shear shifts all relative separations
  smoothly by `O(1/M)` per slice and preserves non-crossing order.
- **Maintaining a running scalar total of `s.pairs` inside every local move.** Rejected because
  floating-point cancellation over millions of local updates would drift `s.pairs` totals away
  from exact `log_weight` by more than `1e-12` and add bookkeeping to every hot-path move.
  Folding over `s.pairs` via `fold_pairs_within` at swap time is exact, zero-overhead during
  sweeps, and already `O(N M)`.

## Consequences

- **Swap cost (#374):** Measured on `scc` (alternating base `5a8a17aa` vs head on one node,
  two passes):
  - `EwaldCoulomb` (`N = 64, M = 8, 3D`): `154.5 ms -> 37.2 µs` (4,150x, coupling) and
    `154.3 ms -> 62.6 µs` (2,465x, `β`), dropping from `7.0x` to `0.003x` of a sweep.
  - `InteractionSum(Ewald + Harmonic)` coupling (`N = 64, M = 8, 3D`): `152.1 ms -> 481 µs`
    (316x, `0.014x` of a sweep).
  - `OpticalLattice` depth (`N = 64, M = 8, 2D`): `45.8 µs -> 1.34 µs` (34x, `Primitive`)
    and `319 µs -> 110 µs` (2.9x, `TakahashiImada`).
  - `PrimitivePairInteraction(Aziz)` `β` (`N = 64, M = 8, 3D`): `889 µs -> 60.7 µs` (14.6x,
    cached) and `1.67 ms -> 370 µs` (4.5x, uncached).
  - `ContactInteraction` per-`τ` `β` (`N = 128, M = 8, 2D`): `4.41 ms -> 547 µs` (8.1x) and
    `InteractionSum(Contact + HardCore)` `β`: `5.98 ms -> 952 µs` (6.3x).
  - Local sweep times are unchanged within noise (`<= 1%`).
- **1D canonical winding (#314):** Partially supersedes the "no cyclic move" conclusion of
  ADR 0125 by providing an exact canonical winding move for small-to-moderate `N` rings while
  preserving ADR 0125's scaling analysis: `Wind` acceptance decays exponentially with `N`
  (`2.32%` at `N = 6`, `1.22%` at `N = 7`, `0.63%` at `N = 8` for `γ = 100, β = 2, ρ = 1`),
  so `worm_moves` remains the general solution for large `N`. At `N = 6, 7, 8` (`γ = 100`) and
  `N = 3, 6` (`HardRodInteraction(0)`), `(canonical_moves(s)..., Wind(; weight = 2.0))`
  recovers the exact Bethe-ansatz full-ensemble energy and `⟨W²⟩` within `<= 1.7σ` (closing the
  `3.3-7.6σ` confined-sector bias).

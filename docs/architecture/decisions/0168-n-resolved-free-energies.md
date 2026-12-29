# 0168: N-resolved canonical free energies and canonical projection from grand-canonical histograms

Date: 2026-12-29
Status: Accepted
Related: ADR 0091, ADR 0142, ADR 0147

## Context

In the grand-canonical ensemble at inverse temperature `β` and chemical potential `μ`
(restricted to `0 ≤ N ≤ capacity`), closed-sector (`Sector.Z`) configurations occur with
particle-number probability

    P_μ(N) = Z_N exp(β μ N) / Ξ(μ).

From a single grand-canonical simulation whose particle-number distribution spans a range of
`N`, two canonical quantities follow directly without running separate canonical chains at
each `N`:

1. The canonical free energy difference `F(N) - F(N_0) = -(1 / β) ln(Z_N / Z_{N_0}) = μ (N - N_0) - (1 / β) ln(P_μ(N) / P_μ(N_0))`
   (which equals the absolute canonical free energy `F(N)` when `N_0 = 0`, since `Z_0 = 1`),
   and in particular the addition chemical potential `μ(N) = F(N) - F(N - 1) = μ - (1 / β) ln(P_μ(N) / P_μ(N - 1))`.
2. For any closed-sector scalar observable `O` whose expectation is `⟨A⟩ / ⟨B⟩` (with `B = 1`
   for direct estimators such as energy and `N`-dependent or fluctuating `B` for per-particle
   or ratio estimators), the exact canonical expectation at fixed `N`:

       ⟨O⟩_N = ⟨A ⋅ 1_{N_cur = N}⟩_μ / ⟨B ⋅ 1_{N_cur = N}⟩_μ.

The existing `ParticleNumber` observable operates in both `Canonical` and `GrandCanonical`
ensembles and intentionally carries neither `β` nor `μ` so that it can be batched unchanged
across `β` and `μ` tempering ladders. Extracting `μ(N)`, `F(N) - F(N_0)`, and `⟨O⟩_N` with
autocorrelation-aware jackknife error bars, bin-to-bin covariance handling, `O(1/k)` bias
removal, and ensemble/parameter validation requires dedicated grand-canonical observables.

## Decision

1. **Two orthogonal grand-canonical observables (`src/observables.jl`).**
   - `CanonicalFreeEnergy(s)` stores `β::Float64`, `μ::Float64`, and a block-binned
     `HistogramAccumulator(capacity + 1)` with one shared denominator (the closed-sector
     sample count). It throws `ArgumentError` on `Canonical` systems and validates `capacity`,
     `β`, and `μ` in `check_observable` (and `β`, `μ` in `check_pool`).
     - `distribution(o)` returns `P_μ(N)` over `0:capacity` via `estimate(o.profile)`.
     - `free_energy(o; reference = 0)` and `free_energy(o, N; reference = 0)` compute
       `F(N) - F(reference)` via delete-one-block `jackknife(o.profile)`.
     - `chemical_potential(o)` and `chemical_potential(o, N)` compute `μ(N) = F(N) - F(N - 1)`
       via delete-one-block `jackknife(o.profile)`.
     - `covariance(o; points)` delegates to `covariance(o.profile; points)`.
   - `CanonicalProjection(s, observable)` wraps a closed-sector scalar observable `observable`
     and stores a `HistogramAccumulator(capacity + 1; denominators = capacity + 1)` with one
     denominator per particle number. It throws `ArgumentError` on `Canonical` systems or when
     `observable` is unsupported or incompatible with `s`.
     - `distribution(o)` returns `⟨O⟩_N` over `0:capacity` via `estimate(o.profile)` (batch-means
       delta method, with `0.0` mean and error in unvisited or zero-denominator bins).
     - `estimate(o, N)` computes the delete-one-block jackknife estimate of `⟨O⟩_N` at a single
       particle number `N`, removing the `O(1/k)` ratio bias.
     - `covariance(o; points)` returns the autocorrelation-corrected block covariance matrix of
       `⟨O⟩_N` across particle numbers.

2. **Public scalar-sample extension protocol (`has_observable_sample`, `observable_sample`).**
   Declare `public has_observable_sample, observable_sample` returning `(A, B)::Tuple{Float64, Float64}`
   for any closed-sector scalar observable (`ThermodynamicEnergy`, `VirialEnergy`,
   `CentroidVirialEnergy`, `ParticleNumber`, `PairDistance`, `PermutationCycles`,
   `WindingNumber`, `WindingSuperfluidFraction`, `RotationalSuperfluidFraction`, and
   `FreeEnergyDerivative`). Unify the wrapped-observable scratch isolation helpers
   (`own_wrapped_observable`, `fresh_wrapped_observable`, `batched_wrapped_observable`,
   `chain_wrapped_observable`, `same_observable_kind`) across `ParameterDerivative` and
   `CanonicalProjection` so `CentroidVirialEnergy` receives an independent scratch copy and
   never aliases when measured alongside its wrapper.

3. **Explicit jackknife support validation before logarithmic or per-bin ratio evaluation.**
   Because `ln(P_μ(N) / P_μ(N_0))` diverges when any leave-one-block-out or (for `R ≥ 4`
   chains) leave-one-chain-out probability vanishes, and because `block_ratios!` maps a zero
   per-point denominator to `0.0`, every jackknife readout validates support first: a bin `N`
   is supported only when it has positive count (or nonzero denominator, never cancelling
   under leave-one-out) in at least two complete blocks and, for `R ≥ 4` pooled chains, in at
   least two active chains. Vector readouts (`free_energy(o)`, `chemical_potential(o)`) return
   results over the supported `axis` alone rather than emitting `NaN`; single-`N` readouts
   throw `ArgumentError` when `N` (or `reference`) lacks support.

4. **SystemFacts, replicas, state IO, and kernel batching.**
   Add `μ::Float64` (`0.0` for `Canonical`, `chemical_potential(ensemble)` for
   `GrandCanonical`) to `SystemFacts` so `CanonicalFreeEnergy` validates identically on both
   `System` and `SystemFacts`. Implement `kernel_observable`, `same_batched_observable`,
   `batched`, `chain_observable`, and `Adapt.@adapt_structure` for both observables, and
   forward `CanonicalProjection` pooling, chain loading/storing, and state IO to `o.profile`
   (matching `ParameterDerivative`) so wrapped accumulators are never serialized or pooled.

## Alternatives not adopted

- **Adding `β` and `μ` fields to `ParticleNumber` and placing `free_energy` on it.**
  `ParticleNumber` is valid in both ensembles and is batched across `β` and `μ` tempering
  ladders. Storing `β` and `μ` on it would conflate basic particle counting with
  grand-canonical free-energy estimation and require ensemble checks that break existing
  canonical usage.
- **Merging free energies and observable projection into a single type with a nullable field
  (`Union{Nothing, O}`).**
  Violates the zero-`Union` rule and mixes two independent concerns (thermodynamic free
  energies from `P_μ(N)` alone versus conditional expectation of a wrapped observable).
- **Propagating errors independently via `sqrt((δP_N/P_N)^2 + (δP_{N-1}/P_{N-1})^2) / β`.**
  Ignores the block-level covariance between adjacent particle-number bins and leaves the
  `O(1/k)` Jensen bias of `ln P` uncorrected. Evaluating `ln(P_μ(N) / P_μ(N_0))` inside
  `jackknife(o.profile)` handles autocorrelation, bin-to-bin correlation, replica scatter, and
  `O(1/k)` bias in one pass.
- **Using a `Union{Nothing, Int}` default for `reference` in `free_energy` to auto-select the
  modal `N`.**
  Violates the zero-`Union` rule and makes the reference gauge data-dependent across runs.
  Defaulting `reference = 0` gives the exact canonical free energy `F(N)` (since `Z_0 = 1`)
  and lets high-`μ` runs pass an explicit observed `reference = N_0`.

## Consequences

- Grand-canonical simulations yield exact finite-`M` canonical free energies `F(N) - F(N_0)`,
  addition chemical potentials `μ(N)`, and canonical projected observables `⟨O⟩_N` in a single
  run with zero hot-path allocations, full `KernelEx`/`CheckerboardEx` support, replica
  pooling, and binary checkpointing.
- Both types are covered by `test/helpers/matrix.jl`, `workloads/workloads.jl`,
  `test/trim/public_calls.jl`, and `test/quality/` (concrete fields, JET inference,
  AllocCheck, Aqua, ExplicitImports, TrimTrace).
- Derivations are recorded in `docs/derivations.md` §45 and verified against exact finite-`M`
  ideal and interacting harmonic-trap ladders in `test/observables/n_resolved.jl`.

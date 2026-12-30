# 0167: Minimum-variance control-variate energy estimator

Date: 2026-12-29
Status: Accepted
Related: ADR 0086, ADR 0118, ADR 0142

## Context

In continuous-space PIMC at finite bead count $M$, multiple energy estimators share the exact
same finite-$M$ expectation value $E = \langle E_1 \rangle = \dots = \langle E_K \rangle$,
including `ThermodynamicEnergy`, `VirialEnergy`, and `CentroidVirialEnergy` (with full-cycle
`window = 0` or any positive window $1 \le W \le M$). Each estimator has a different noise
profile and autocorrelation structure:

- `ThermodynamicEnergy` suffers $O(M)$ kinetic variance growth at large $M$ with fast
  decorrelation.
- `VirialEnergy` removes the $O(M)$ kinetic variance in confining traps, but retains the full
  thermal variance of the slow centroid coordinate $\bar x$.
- `CentroidVirialEnergy` removes the $O(M)$ kinetic variance in both periodic boxes and traps
  while scaling only internal bead fluctuations $\delta R$, leaving a smaller centroid
  contribution than `VirialEnergy`.

Because every pairwise difference $C_i = E_{i+1} - E_1$ has exact zero expectation value at
finite $M$, any fixed affine combination $E_{\mathrm{cv}} = \sum_{k=1}^K w_k E_k$ with
$\sum_{k=1}^K w_k = 1$ is an exact, unbiased finite-$M$ energy estimator. In a harmonic trap,
for example, $2 E_{\mathrm{cvir}} - E_{\mathrm{vir}}$ cancels the slow thermal centroid mode
$\bar x$ identically, dramatically reducing both variance and autocorrelation time compared to
every individual estimator (`docs/derivations.md` §44).

Two physics and engineering constraints govern the design:

1. **Zero bias during measurement.** Adaptive weights learned from the same samples used to
   estimate the mean correlate the weights with the sample fluctuations and introduce finite-sample
   bias. Weights must therefore be fixed before measurement begins and strictly frozen during
   `measure!` (the same thermalisation-only rule enforced for adaptive move sizes).
2. **Concrete types, zero hot-path allocation, and trimmability.** The observable must hold
   concrete tuple types with no `Union` fields, allocate nothing in `observe!`, serialize cleanly
   for checkpoints and `MPIEx`, and pool across `Replicas` without mixing incompatible weight
   vectors.

## Decision

1. **Observable type and extension interface (`src/control_variates.jl`).**
   Export `ControlVariateEnergy` wrapping a concrete tuple `estimators::E` of $K \ge 2$
   compatible energy estimators, a concrete `weights::Vector{Float64}` of length $K$ summing
   to 1, a primary `acc::BinningAccumulator` for the combined series $E_{\mathrm{cv}}$, and a
   matching tuple `components::C` of $K$ `BinningAccumulator`s tracking each component series.
   - Declare `public is_energy_estimator, energy_sample, optimal_control_variate_weights`.
   - Implement `is_energy_estimator` and `energy_sample` for `ThermodynamicEnergy`,
     `VirialEnergy`, and `CentroidVirialEnergy`; custom equal-mean energy estimators can opt in
     by implementing the same two methods.
   - Construct independent scratch copies of built-in component estimators (`own_energy_estimator`),
     so `ControlVariateEnergy(s, (Et, Ec))` never aliases `Et` or `Ec` when measured alongside
     them in the same `measure!` call.
   - Provide `ControlVariateEnergy(s; weights = ())` as the type-stable default wrapping
     `(ThermodynamicEnergy(s), CentroidVirialEnergy(s))` (valid in both periodic boxes and traps)
     and `ControlVariateEnergy(s, estimators::Tuple; weights = ())` for arbitrary compatible
     tuples. Default weights are uniform (`1/K`), using `weights = ()` rather than `nothing` so
     no `Union` type enters the API.

2. **Thermalisation-only calibration and freezing contract.**
   Export `calibrate!(e::ControlVariateEnergy, s::System, moves::Tuple; steps, every = sampling_interval(s))`
   and `calibrate!(e::ControlVariateEnergy, r::Replicas; steps, every = 10, executor = ThreadedEx())`.
   - `calibrate!` refuses any `ControlVariateEnergy` that already holds measurement samples
     (`sample_count(e) > 0`), throwing an `ArgumentError`.
   - Calibration runs a normal `measure!` pass into an internal `ControlVariateCalibration`
     observable backed by a `K`-channel `HistogramAccumulator`, inheriting every executor
     (`SerialEx`, `ThreadedEx`, `DistributedEx`, `MPIEx`, `KernelEx`, `CheckerboardEx`) and
     closed-sector filtering without duplicating driver logic.
   - Reading `Σ = covariance(cal.samples; points = 1:K)` yields the batch-means covariance
     matrix across 32 to 63 merged blocks (automatically reducing to lag-0 sample covariance
     below 64 samples), capturing differing autocorrelation times across estimators.
   - `optimal_control_variate_weights(Σ)` solves $\min_{\mathbf{1}^T w = 1} w^T \Sigma w$ via
     `eigen(Symmetric(Σ))` (already imported and trim-safe), handling strictly positive-definite
     covariances ($\Sigma^{-1}\mathbf{1} / \mathbf{1}^T \Sigma^{-1}\mathbf{1}$), zero-variance
     nullspace combinations ($P_0 \mathbf{1} / \mathbf{1}^T P_0 \mathbf{1}$), and redundant or
     collinear estimators ($\Sigma^+ \mathbf{1} / \mathbf{1}^T \Sigma^+ \mathbf{1}$) without
     singular-matrix failures.
   - All calibration samples are discarded: `sample_count(e)` stays `0`, and `observe!` /
     `measure!` only read `e.weights` and never mutate them.

3. **Public readouts, pooling, and serialization.**
   - `estimate(e)`, `sample_count(e)`, and `replica_error(e)` read `e.acc`, matching every
     other scalar observable.
   - Export `control_variate_weights(e)` (returns `NTuple{K, Float64}`),
     `component_estimates(e)` (returns the `K`-tuple of per-component `estimate`s), and
     `variance_reduction(e)` (returns `(; best, worst, components)` with
     $\mathrm{SE}(E_k)^2 / \mathrm{SE}(E_{\mathrm{cv}})^2$ from the autocorrelation-corrected
     errors).
   - `pool!`, `load_chains!`, `store_chains!`, and `pool_state!` check both estimator
     compatibility (including `CentroidVirialEnergy.window`) and exact equality of `weights`,
     refusing to pool series built with different weight vectors.
   - `src/state_io.jl` serializes `e.weights` alongside `e.acc` and `e.components` with
     atomic validation on read, preserving calibrated weights across checkpoints and `MPIEx`
     gathers.
   - `ControlVariateEnergy` keeps the default `kernel_observable = false` (like `Pressure` and
     `SpecificHeat`), executing on batch executors through `ChainCopies` without requiring new
     device kernels.

## Alternatives not adopted

- **Post-hoc optimal weighting inside `estimate` from the measurement samples themselves.**
  Computing $w^*(\hat{\Sigma})$ from the measurement series correlates the weights with the
  sample mean and introduces $O(1/n_{\mathrm{eff}})$ bias. Separating `calibrate!` during
  thermalisation from fixed-weight `measure!` guarantees exact finite-$M$ unbiasedness at every
  sample size for fixed or independently calibrated weights (and leaves at most an
  $O(1/(n_{\mathrm{eff,cal}} \cdot n_{\mathrm{eff}}))$ boundary-state coupling when `calibrate!`
  and `measure!` run back-to-back on the same chain without decorrelating $X_T$, negligible
  against the $O(1/\sqrt{n_{\mathrm{eff}}})$ statistical error), while keeping the measurement
  series a single linear observable in `BinningAccumulator`.
- **Re-evaluating `VirialEnergy` automatically inside one-argument `ControlVariateEnergy(s)`.**
  Whether `VirialEnergy` applies depends on runtime box margins (`L/2 >= 6 * cloud_size`), so
  selecting between a 2-tuple and 3-tuple at runtime would be type-unstable. Keeping the
  1-argument default fixed to `(ThermodynamicEnergy(s), CentroidVirialEnergy(s))` preserves
  strict static typing while letting users pass 3-tuples or windowed estimators explicitly.
- **Using lag-0 sample covariance only (Welford online covariance) instead of batch means.**
  Energy estimators with different autocorrelation times (such as fast-decorrelating
  `ThermodynamicEnergy` vs slow-decorrelating `VirialEnergy` or `CentroidVirialEnergy`) have
  different ratios of long-run variance to single-sample variance. Reusing
  `HistogramAccumulator`'s batch-means `covariance` targets the actual asymptotic error bar
  with zero duplicated blocking code.
- **Storing a separate `frozen::Bool` flag alongside `sample_count(e)`.**
  `observe!` never mutates weights, and `calibrate!` is allowed if and only if
  `sample_count(e) == 0`. A separate flag would duplicate that invariant and could drift out
  of sync with the accumulators.

## Consequences

- `ControlVariateEnergy` is an exact finite-$M$ energy observable that allocates nothing in
  `observe!`, passes JET inference and TrimTrace gates, and runs on every executor.
- In confining traps, combining `(ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy)`
  automatically discovers the centroid-mode cancellation $2 E_{\mathrm{cvir}} - E_{\mathrm{vir}}$
  and achieves large variance reductions over every individual estimator.
- In periodic boxes and optical lattices, combining `ThermodynamicEnergy` with
  `CentroidVirialEnergy` (or multiple windows) matches or beats every component estimator
  without requiring confinement.
- Checkpoints and `pool!` enforce weight identity by machine, preventing silent mixing of
  distinct linear combinations.

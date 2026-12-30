# 0166: Time-series streaming to caller IO, single-state reweighting, and multi-state MBAR

Date: 2026-12-29
Status: Accepted
Related: ADR 0089, ADR 0130, ADR 0150, ADR 0158

## Context

`PathIntegralMonteCarlo.jl` accumulates steady-state observables online via `BinningAccumulator`,
`RatioAccumulator`, and `HistogramAccumulator` in constant memory. Three workflows require
per-sample time series rather than collapsed moments:

1. **Streaming raw scalar observables and log-weight ratios.** Users need to record scalar
   observables and exact finite-`M` cross-state log-weight ratios `ln[W_k(X_n) / W_source(X_n)]`
   for offline analysis, diagnostics, or reweighting without allocating unbounded in-memory
   arrays inside the Monte Carlo loop and without printing or writing to global streams (which
   breaks `juliac --trim=safe`).
2. **Exact single-state Ferrenberg-Swendsen reweighting.** A single simulation at
   `(μ, β, θ)` determines expectations and free-energy ratios `ln(Z' / Z)` at nearby chemical
   potentials `μ'`, inverse temperatures `β'`, and potential or interaction parameters `θ'`
   provided the exact finite-`M` weight ratio is used and uncertainties account for both weight
   degeneracy and Markov-chain autocorrelation.
3. **Multi-state Bennett acceptance ratio (MBAR) across `Tempering` ladders.** Parallel
   tempering already runs `K` coupled replicas along a ladder of temperatures, chemical
   potentials, or Hamiltonian parameters. Combining samples from all `K` states via MBAR yields
   exact finite-`M` free-energy differences `Δf_{kj} = -ln(Z_k / Z_j)` and optimal reweighted
   expectations at both sampled rungs and intermediate unsampled states, provided the solver
   is numerically stable, trim-safe (no external optimisation dependencies), and its error bars
   account for both within-rung autocorrelation and cross-rung tempering swap correlations.

## Decision

1. **Caller-owned binary time-series streaming (`TimeSeries`, `read_series`, `series_value`).**
   Add `TimeSeries(io::IO, channels; targets = ())` as an exported observable conforming to the
   `observe!` and `sample_count` protocol (`Sector.Z`), plus `read_series(io)` and the public
   extension hook `series_value(channel, s::System) -> Float64`.
   - `TimeSeries` writes a versioned little-endian binary header (`"PIMCTSER"`, version `1`,
     `nobservables`, `ntargets`) to the caller-supplied `io` at construction and appends one
     fixed-width `Float64` record per closed-sector sample using `write_array` from
     `src/state_io.jl`. No sample count is stored in the header, so streaming works on
     non-seekable streams and partial outputs remain readable up to the last complete record.
   - `channels` is a concrete tuple (or named tuple) of built-in direct scalar observables
     (refusing ratio estimators with fluctuating denominators such as
     `RotationalSuperfluidFraction` and grand-canonical `PairDistance`, `PermutationCycles`,
     `WindingSuperfluidFraction` at the boundary so users stream numerator and denominator
     separately for `reweight(num, den, lw)` or `mbar_expectation(res, num, den, ...)`),
     `obs => target::System` pairs (evaluating parameter-dependent estimators such as
     `ThermodynamicEnergy` on `s`'s configuration under `target`'s Hamiltonian via
     `copy_configuration!`), or user `Function`s / `series_value` types.
   - `targets` optionally takes target `System`s (empty tuple mapped to a zero-sized
     `EmptyTargets` policy type, a concrete `Vector{S}`, a `Tuple` of `System`s, or a
     `Tempering` ladder) and appends `log_weight_ratio(s, (), target, ())` for each target.
   - Every `TimeSeries` owns private `reseeded` clones of its target systems and scratch copies
     of buffered observables (`CentroidVirialEnergy`), so each rung of a `Tempering` ladder
     streams safely under `ThreadedEx()` without workspace aliasing.
   - A `TimeSeries` owns one sequential `IO` handle; on `Tempering` it supports `SerialEx`
     and `ThreadedEx` (one `TimeSeries` per rung) and refuses `Replicas`, `MPIEx`, `KernelEx`,
     `CheckerboardEx`, `TemperingBatch`, `pool!`, `write_state`, and `run_checkpointed!` at the
     entry boundary with `ArgumentError`.

2. **Exact single-state reweighting (`reweight`).**
   `reweight(observables, log_weights)` (with three-argument ratio form
   `reweight(numerators, denominators, log_weights)` and multi-chain pooled form
   `reweight(O_chains, lw_chains)`) evaluates the Ferrenberg-Swendsen ratio with log-sum-exp
   shifting (`ℓ_max = max_k Δℓ_k`, cleanly skipping `Δℓ_k == -Inf` zero-weight configurations).
   - Autocorrelation-corrected uncertainties, `effective_samples`, `slow_excess`, `chains`, and
     `plateau` are obtained by feeding `(O_k w_k, w_k)` (or `(A_k w_k, B_k w_k)`) directly into
     the package's existing `RatioAccumulator`, reusing the exact dyadic blocking and delta
     method machinery.
   - Kish weight effective sample size `(Σ w_k)² / (Σ w_k²)` and Zwanzig free-energy ratio
     `log_Z_ratio = ℓ_max + ln(Σ w_k / n)` with its blocked delta-method error `log_Z_error`
     are returned alongside the expectation.

3. **Multi-state MBAR with pure-Julia damped Newton-Raphson and chronological block jackknife
   (`MBARResult`, `mbar`, `mbar_weights`, `mbar_expectation`).**
   - `mbar(potentials, counts; tol = 1e-12, max_iterations = 1000, nblocks = 32)` solves the
     MBAR equations on reduced potentials `u_k(x_n)` (defined up to any per-configuration
     additive shift `c(x_n)`, which cancels identically in the MBAR weights). The convenience
     method `mbar(log_weight_series; ...)` accepts per-rung `log_weight_ratio` matrices from
     `read_series` directly and negates them (`u_{j,n} = -Δℓ_{j,n}`).
   - The solver validates finite own-state potentials (`U[k, n] < Inf` for every sample `n`
     drawn from state `k`) and checks strong connectivity of the directed overlap graph
     `G_dir` (edge `u -> v` iff some active sample drawn from state `u` has `U[v, n] < Inf`,
     necessary and sufficient for coercivity of `Φ(f)` and existence of a unique finite global
     minimum, immune to `exp` underflow at large `Δf`). It builds a minimum-divergence spanning
     tree (Prim's algorithm) to initialise `f` from two-sided log-sum-exp Zwanzig midpoints
     across arbitrarily tall ladders, and minimises the strictly convex MBAR dual objective
     `Φ(f)` under gauge `f_1 = 0` via up to 3 monotone self-consistent (EM) warm-start steps
     followed by damped Newton-Raphson with Armijo backtracking and a pure-Julia in-place
     Cholesky factorisation (no BLAS/LAPACK or external solver dependencies, guaranteeing
     `--trim=safe` compatibility). At the final solution, posterior numerical overlap
     connectivity (`H_{kl}(f) < 0`) is verified so that finite-potential states with zero
     `Float64` overlap are rejected with `ArgumentError` rather than returning silent
     zero-error free energies. Non-strongly-connected or numerically disconnected state graphs
     throw `ArgumentError`.
   - Uncertainties for both pairwise free-energy differences `Δf_{kj}` and target-state
     expectations `mbar_expectation` (at sampled states or arbitrary unsampled intermediate
     states) are computed by simultaneous chronological delete-one-block jackknife across all
     `K` states over `B = min(nblocks, minimum(counts))` blocks. Deleting the same chronological
     time window from every rung simultaneously accounts for both within-rung autocorrelation
     and cross-rung tempering swap correlations while removing leading `O(1/B)` ratio bias.
     Each jackknife block solve is warm-started from the full-sample solution `f` and skips
     excluded samples in place without copying `potentials`.

## Alternatives not adopted

- **In-memory `Vector` time-series collector without an `IO` stream.**
  Unbounded memory growth on long runs and no streaming checkpointability. Writing to a
  caller-supplied `IO` supports both in-memory `IOBuffer()` and streaming files through one
  mechanism while obeying the no-global-stream rule.
- **Text/CSV time-series format.**
  Parsing and formatting floats via `Printf`/`show` loses full IEEE-754 bit precision, is much
  slower, allocates strings per sample, and complicates `--trim=safe` compilation. Fixed-width
  little-endian binary `Float64` records match `src/state_io.jl` and round-trip bit-identically.
- **Asymptotic IID MBAR covariance matrix (Shirts & Chodera Eq. 14).**
  Assumes statistically independent samples across time and across states. On correlated PIMC
  and `Tempering` trajectories it underestimates standard errors severely; simultaneous
  chronological delete-one-block jackknife captures both autocorrelation and swap correlations
  with minimal overhead.
- **Using `Optim.jl` or `LinearAlgebra` LAPACK calls for the MBAR Newton solve.**
  Adds external dependencies or generic LAPACK dispatch paths that threaten binary size and
  `juliac --trim=safe`. The MBAR reduced Hessian is `(K-1) × (K-1)` SPD with `K` typically
  between 2 and 64, for which a 25-line pure-Julia Cholesky solver takes microseconds and
  compiles cleanly under `--trim=safe`.

## Consequences

- `TimeSeries`, `read_series`, `reweight`, `MBARResult`, `mbar`, `mbar_weights`, and
  `mbar_expectation` are exported, and `series_value` is `public`.
- Single-state reweighting across `μ`, `β`, and model parameters `θ`, as well as multi-state
  MBAR free energies and intermediate-state expectations across `Tempering` ladders, share the
  single-source-of-truth `log_weight_ratio` and `RatioAccumulator` implementations.
- All new types have concrete fields, zero `Union` types, zero global-stream I/O, and full
  coverage in `matrix_axes`, `matrix_observables_executors`, `inference`, and `TrimTrace`.

# 0172: Continuum τ → 0 extrapolation and multi-M convergence driver (`extrapolate_tau`, `converge`)

Status: accepted

## Context

Every PIMC simulation samples a finite-`M` Trotter approximation with time step `τ = β / M`, carrying a systematic discretisation error of order `O(τ²)` for `Primitive` and `O(τ⁴)` for `TakahashiImada` and `Chin` (for partition-function and shifted-bead estimators). While package verification tests compare against exact finite-`M` references, physical applications require extrapolating observables to the continuum limit `τ → 0` with properly propagated uncertainties and a goodness-of-fit check on the assumed asymptotic scaling law (roadmap #146 item Q4).

Two capabilities are needed without breaking the package's type-stability, `juliac --trim=safe`, and no-`Union` invariants:
1. A pure statistical estimator `extrapolate_tau` that takes finite-`τ` measurements `(τᵢ, yᵢ ± σᵢ)` and computes the weighted least-squares (WLS) or two-point Richardson continuum limit `c₀ ± σ(c₀)` and `χ²` goodness-of-fit diagnostics.
2. A high-level simulation driver `converge` that builds independent rungs across a vector of bead counts `M_values` (or time steps `τ_values`) at fixed `β`, runs them with deterministic seeds and any supported executor, and extrapolates single, tuple, or named-tuple scalar observables to `τ → 0`.

## Decision

**Action convergence-order trait (`trotter_order`).** Add a `public` trait `trotter_order`: `trotter_order(::Primitive) = 2`, `trotter_order(::TakahashiImada) = 4`, `trotter_order(::Chin) = 4`, and `trotter_order(s::System) = trotter_order(s.action)`. Because pair-product propagators for three or more particles or unshifted observables can carry lower-order errors than the action alone, `extrapolate_tau` and `converge` allow the caller to override `order` explicitly.

**Weighted least-squares and Richardson extrapolation (`extrapolate_tau` -> `TauExtrapolation`).**
- Fit the even-power asymptotic expansion `y(τ) = c₀ + Σ_{j=1}^k c_j τ^{p + 2(j - 1)}` (`terms = 1`: `c₀ + c₁ τᵖ`; `terms = 2`: `c₀ + c₁ τᵖ + c₂ τ^{p+2}`, and so on) for any `n ≥ terms + 1` distinct positive `τᵢ` with positive finite errors `σᵢ`.
- When `n == 2` and `terms == 1`, evaluate the exact closed-form two-point Richardson extrapolation with exact variance and covariance propagation (`dof = 0`, `chi2 = 0.0`, `reduced_chi2 = NaN`, `p_value = NaN`, `good_fit = false`).
- For general `n ≥ terms + 1`, rescale the basis by `τ_max = max_i τ_i` (`uᵢ = τᵢ / τ_max ∈ (0, 1]`) and solve the weighted linear least-squares system by a self-contained pure-Julia Householder QR factorisation, avoiding normal-equation condition-number squaring and LAPACK dependencies. Parameter covariances follow from `R⁻¹ (R⁻¹)ᵀ` unscaled back to physical coefficients.
- Goodness of fit is reported via `chi2`, `dof = n - (terms + 1)`, `reduced_chi2 = chi2 / dof`, upper-tail survival probability `p_value = Q(dof / 2, chi2 / 2)` computed through `SpecialFunctions.gamma_inc`, and `good_fit = (dof > 0 && p_value >= alpha)`. When `dof == 0`, `good_fit` is `false` because exact interpolation has no degrees of freedom to test the scaling model, matching `plateau` in `estimate`.
- Provide both `extrapolate_tau(τs, means, errors; order = 2, terms = 1, alpha = 0.05)` and `extrapolate_tau(action::AbstractAction, τs, means, errors; terms = 1, alpha = 0.05)` via multiple dispatch (no `Union` arguments).

**Multi-`M` convergence driver (`converge` -> `ConvergenceResult{E}`).**
- Follow the builder convention of `Tempering(build, moves, points; seed)` while keeping moves and observables per-rung builders (`build_moves(s)` and `build_observables(s)`), because move sizes (`Reshape`, `OpenClose`, `canonical_moves`, `worm_moves`) and observables depend on the rung's bead count `M`.
- Dispatch on `M_values::AbstractVector{<:Integer}` (`build_system(M, seed)`) and `τ_values::AbstractVector{<:AbstractFloat}` (`build_system(τ, seed)`), using `replica_seed(seed, k)` so every rung has an independent deterministic stream.
- Validate all rungs at the boundary (distinct positive `τ`, matching `β`, uniform concrete `System`/move/observable types, valid move/observable combinations, and scalar `estimate` availability) before running any Monte Carlo steps.
- Use integer sentinels `every = 0` (`sampling_interval(s)` on host executors, broadcast from rank 0 on `MPIEx`, and `10` on `KernelEx`/`CheckerboardEx`, matching `measure!` on `Replicas`) and `order = 0` (meaning `trotter_order(first(systems))`), avoiding `Union{Nothing, Int}` everywhere.
- With `replicas = 1`, `SerialEx` runs rungs sequentially and `ThreadedEx` runs rungs concurrently via `foreach_replica` with bit-identical results; with `replicas > 1` or any batch/distributed executor (`KernelEx`, `CheckerboardEx`, `DistributedEx`, `MPIEx`), each rung runs a `Replicas` ensemble on `executor`.
- Parameterise `ConvergenceResult{E}` on the extrapolation container `E`: `TauExtrapolation` for a single observable, `NTuple{K, TauExtrapolation}` for a tuple, or `NamedTuple{Names, NTuple{K, TauExtrapolation}}` for a named tuple, extracted via `@generated` static unrolling so heterogeneous observable tuples infer concretely with zero dynamic dispatch.

## Considered and not adopted

- **Normal equations `(Xᵀ W X)⁻¹` without QR.** For fourth-order actions with `terms = 2` (`τ⁴, τ⁶`) over small `τ`, forming `Xᵀ W X` squares the condition number and loses precision. Column scaling by `τ_max` plus Householder QR preserves conditioning in ~60 lines of pure Julia.
- **Automatic adaptive `M` doubling inside `converge`.** Stopping or extending rungs based on observed `χ²` introduces selection bias into confidence intervals (the same mechanism documented in ADR 0029 and `Until`). Running a fixed user-specified `M_values` grid with independent seeds guarantees calibrated interval coverage; users can inspect `good_fit` and add a finer rung explicitly if needed.
- **Returning `Vector{TauExtrapolation}` for multi-observable `converge`.** Losing tuple/named-tuple structure breaks correspondence with `measure!(s, moves, observables)` and forces callers to index by integer position even when they passed named observables.
- **Allowing `Union{Nothing, Int}` for `order` or `every`.** Violates the package's no-`Union` invariant; integer sentinel `0` matches `M = 0`, `cell_slots = 0`, and `ncells = 0` across the codebase.

## Consequences

- `extrapolate_tau`, `TauExtrapolation`, `converge`, and `ConvergenceResult` are exported; `trotter_order` is declared `public`.
- `TauExtrapolation` and `ConvergenceResult` are registered in `NOT_AXIS` in `test/system/matrix_axes.jl`, exercised in `test/trim/public_calls.jl` for `--trim=safe`, and checked by `JET` in `test/quality/inference.jl`.
- No existing Monte Carlo hot path, move, or golden chain is modified.

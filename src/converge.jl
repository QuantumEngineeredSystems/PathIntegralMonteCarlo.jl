# Continuum τ → 0 extrapolation (`extrapolate_tau`) and multi-M convergence driver (`converge`)
# (docs/derivations.md §47; docs/architecture/decisions/0172-tau-extrapolation-driver.md).

trotter_order(s::System) = trotter_order(s.action)

"""
    TauExtrapolation

Result of a weighted least-squares (or two-point Richardson) continuum extrapolation
`y(τ) = c₀ + c₁ τᵖ + c₂ τᵖ⁺² + ...` to `τ → 0` returned by [`extrapolate_tau`](@ref).

Fields:
- `mean::Float64`: extrapolated continuum value `c₀` at `τ = 0`.
- `error::Float64`: propagated standard error `σ(c₀)` from the input measurement errors.
- `coefficients::Vector{Float64}`: fitted polynomial coefficients `[c₀, c₁, ...]` for the
  powers `[0, order, order + 2, ...]`.
- `covariance::Matrix{Float64}`: parameter covariance matrix `Cov(c)` of size
  `(terms + 1) × (terms + 1)`.
- `order::Int`: leading Trotter convergence order `p` used in the fit.
- `terms::Int`: number of `τ`-dependent correction terms (`1` for `c₀ + c₁ τᵖ`, `2` for
  `c₀ + c₁ τᵖ + c₂ τᵖ⁺²`, and so on).
- `chi2::Float64`: weighted residual sum of squares `Σᵢ ((yᵢ - ŷᵢ) / σᵢ)²`.
- `dof::Int`: degrees of freedom `length(τ) - (terms + 1)` (`0` for exact interpolation
  such as two-point Richardson extrapolation).
- `reduced_chi2::Float64`: `chi2 / dof` when `dof > 0`, and `NaN` when `dof == 0`.
- `p_value::Float64`: upper-tail χ² goodness-of-fit probability `Q(dof / 2, chi2 / 2)` when
  `dof > 0`, and `NaN` when `dof == 0`.
- `good_fit::Bool`: `true` when `dof > 0` and `p_value >= alpha`; `false` when `dof == 0`
  (no degrees of freedom to test the scaling model) or `p_value < alpha`.
- `τ::Vector{Float64}`: time steps used in the fit, in input order.
- `means::Vector{Float64}`: measured means corresponding to `τ`.
- `errors::Vector{Float64}`: standard errors corresponding to `τ`.
"""
struct TauExtrapolation
    mean::Float64
    error::Float64
    coefficients::Vector{Float64}
    covariance::Matrix{Float64}
    order::Int
    terms::Int
    chi2::Float64
    dof::Int
    reduced_chi2::Float64
    p_value::Float64
    good_fit::Bool
    τ::Vector{Float64}
    means::Vector{Float64}
    errors::Vector{Float64}
end

# Upper-tail survival probability Q(dof / 2, chi2 / 2) of a χ² distribution with `dof ≥ 1`.
function chi2_survival(dof::Int, chi2::Float64)
    isnan(chi2) && return NaN
    chi2 <= 0.0 && return 1.0
    isfinite(chi2) || return 0.0
    _, q = gamma_inc(0.5 * dof, 0.5 * chi2)
    return clamp(q, 0.0, 1.0)
end

function check_power_overflow(order::Int, terms::Int)
    terms - 1 <= (typemax(Int) - order) ÷ 2 ||
        throw(ArgumentError("order + 2 * (terms - 1) overflows Int for order = $order, terms = $terms"))
    return nothing
end

function check_extrapolate_inputs(
        τs::AbstractVector{<:Real}, means::AbstractVector{<:Real}, errors::AbstractVector{<:Real},
        order::Int, terms::Int, alpha::Float64,
    )
    order >= 1 || throw(ArgumentError("order must be a positive integer, got $order"))
    terms >= 1 || throw(ArgumentError("terms must be a positive integer, got $terms"))
    check_power_overflow(order, terms)
    (isfinite(alpha) && 0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    n = length(τs)
    length(means) == n || throw(ArgumentError("means length $(length(means)) does not match τs length $n"))
    length(errors) == n || throw(ArgumentError("errors length $(length(errors)) does not match τs length $n"))
    m = terms + 1
    n >= m || throw(ArgumentError("need at least $m distinct τ points for a $terms-term extrapolation, got $n"))
    τ_vec = Float64[Float64(x) for x in τs]
    y_vec = Float64[Float64(x) for x in means]
    e_vec = Float64[Float64(x) for x in errors]
    for i in 1:n
        (isfinite(τ_vec[i]) && τ_vec[i] > 0.0) ||
            throw(ArgumentError("every τ must be positive and finite, got $(τ_vec[i]) at index $i"))
        isfinite(y_vec[i]) ||
            throw(ArgumentError("every mean must be finite, got $(y_vec[i]) at index $i"))
        (isfinite(e_vec[i]) && e_vec[i] > 0.0) ||
            throw(ArgumentError("every error must be positive and finite, got $(e_vec[i]) at index $i"))
    end
    τ_sorted = sort(τ_vec)
    for i in 2:n
        τ_sorted[i] > τ_sorted[i - 1] ||
            throw(ArgumentError("τ values must be distinct, found duplicate $(τ_sorted[i])"))
    end
    return τ_vec, y_vec, e_vec, τ_sorted[n]
end

# Exact two-point Richardson extrapolation for y(τ) = c₀ + c₁ τᵖ with exact error propagation.
function richardson_extrapolate(
        τ_vec::Vector{Float64}, y_vec::Vector{Float64}, e_vec::Vector{Float64},
        τ_max::Float64, order::Int,
    )
    scale1 = τ_max^order
    (isfinite(scale1) && scale1 > 0.0) ||
        throw(ArgumentError("τ scale τ_max^$order = $scale1 underflowed or overflowed; rescale τ or reduce order"))
    u1 = τ_vec[1] / τ_max
    u2 = τ_vec[2] / τ_max
    x1 = u1^order
    x2 = u2^order
    Δ = x2 - x1
    (isfinite(Δ) && abs(Δ) > 1.0e-14) ||
        throw(ArgumentError("design matrix is ill-conditioned for the given τ values and order $order"))
    w1 = x2 / Δ
    w2 = -x1 / Δ
    dy = y_vec[2] - y_vec[1]
    c0 = if isfinite(dy)
        abs(x1) <= abs(x2) ? y_vec[1] + w2 * dy : y_vec[2] - w1 * dy
    else
        w1 * y_vec[1] + w2 * y_vec[2]
    end
    ds = Δ * scale1
    c1 = dy / ds
    (isfinite(c0) && isfinite(c1)) ||
        throw(ArgumentError("fitted coefficients overflowed for the given τ values and model"))
    a1 = w1 * e_vec[1]
    a2 = w2 * e_vec[2]
    err0 = hypot(a1, a2)
    (isfinite(err0) && err0 > 0.0) ||
        throw(ArgumentError("extrapolated error underflowed or overflowed for the given inputs"))
    var0 = err0 * err0
    d1, d2 = if isfinite(ds) && ds != 0.0
        e_vec[1] / ds, e_vec[2] / ds
    else
        (e_vec[1] / Δ) / scale1, (e_vec[2] / Δ) / scale1
    end
    err1 = hypot(d1, d2)
    var1 = err1 * err1
    t1 = a1 == 0.0 ? 0.0 : -a1 * d1
    t2 = a2 == 0.0 ? 0.0 : a2 * d2
    cov01 = t1 + t2
    if isnan(var0) || isnan(var1) || isnan(cov01) ||
            (isfinite(var0) && !(isfinite(var1) && isfinite(cov01)))
        throw(ArgumentError("unscaled covariance overflowed for the given τ values and model"))
    end
    cov = Float64[var0 cov01; cov01 var1]
    return TauExtrapolation(
        c0, err0, Float64[c0, c1], cov, order, 1,
        0.0, 0, NaN, NaN, false, τ_vec, y_vec, e_vec,
    )
end

# Overflow- and underflow-safe Euclidean norm without BLAS/LAPACK (ADR 0172).
function scaled_norm2(v::AbstractVector{Float64})
    max_abs = 0.0
    for x in v
        a = abs(x)
        a > max_abs && (max_abs = a)
    end
    max_abs == 0.0 && return 0.0
    inv_max = 1.0 / max_abs
    sum_sq = 0.0
    for x in v
        t = x * inv_max
        sum_sq += t * t
    end
    return max_abs * sqrt(sum_sq)
end

function scaled_rinv_factor(σ_scale::Float64, scale::Float64, mag::Float64)
    f = σ_scale / scale
    return (isfinite(f) && f > 0.0) ? f * mag : (σ_scale * mag) / scale
end

function scaled_rinv_cov(
        Rinv::Matrix{Float64}, a::Int, b_idx::Int, m::Int,
        σ_scale::Float64, scale_a::Float64, scale_b::Float64,
    )
    ma = 0.0
    mb = 0.0
    for k in b_idx:m
        aa = abs(Rinv[a, k])
        aa > ma && (ma = aa)
        ab = abs(Rinv[b_idx, k])
        ab > mb && (mb = ab)
    end
    (ma == 0.0 || mb == 0.0) && return 0.0
    inv_ma = 1.0 / ma
    inv_mb = 1.0 / mb
    dot_norm = 0.0
    for k in b_idx:m
        dot_norm += (Rinv[a, k] * inv_ma) * (Rinv[b_idx, k] * inv_mb)
    end
    dot_norm == 0.0 && return 0.0
    sa = scaled_rinv_factor(σ_scale, scale_a, ma)
    sb = scaled_rinv_factor(σ_scale, scale_b, mb)
    return abs(sa) >= abs(sb) ? (dot_norm * sa) * sb : (dot_norm * sb) * sa
end

# Column-scaled weighted least squares via Householder QR (docs/derivations.md §47).
function wls_extrapolate(
        τ_vec::Vector{Float64}, y_vec::Vector{Float64}, e_vec::Vector{Float64},
        τ_max::Float64, order::Int, terms::Int, alpha::Float64,
    )
    n = length(τ_vec)
    m = terms + 1
    powers = Vector{Int}(undef, m)
    scales = Vector{Float64}(undef, m)
    powers[1] = 0
    scales[1] = 1.0
    for j in 1:terms
        q = order + 2 * (j - 1)
        powers[j + 1] = q
        sc = τ_max^q
        (isfinite(sc) && sc > 0.0) ||
            throw(ArgumentError("τ scale τ_max^$q = $sc underflowed or overflowed; rescale τ or reduce order/terms"))
        scales[j + 1] = sc
    end
    # Scale weights by the tightest error so every w_i = σ_scale / e_i lies in [0, 1].
    # This prevents overflow in B, b, and Householder reflections and keeps R⁻¹ O(1);
    # points with e_i > floatmax * σ_scale receive weight 0.0 and any resulting rank
    # deficiency is caught by the QR diagonal check below.
    σ_scale = minimum(e_vec)
    B = Matrix{Float64}(undef, n, m)
    b = Vector{Float64}(undef, n)
    for i in 1:n
        w_i = σ_scale / e_vec[i]
        u = τ_vec[i] / τ_max
        B[i, 1] = w_i
        for j in 1:terms
            B[i, j + 1] = u^powers[j + 1] * w_i
        end
        b[i] = y_vec[i] * w_i
    end
    # Householder QR of B (n × m, n ≥ m) applied simultaneously to b.
    for col in 1:m
        norm_x = scaled_norm2(@view B[col:n, col])
        norm_x > 0.0 ||
            throw(ArgumentError("design matrix is singular for the given τ values and model"))
        alpha_h = B[col, col] >= 0.0 ? -norm_x : norm_x
        v1 = B[col, col] - alpha_h
        beta_h = -v1 / alpha_h
        B[col, col] = alpha_h
        inv_v1 = 1.0 / v1
        for i in (col + 1):n
            B[i, col] *= inv_v1
        end
        for j in (col + 1):m
            dot_vj = B[col, j]
            for i in (col + 1):n
                dot_vj += B[i, col] * B[i, j]
            end
            coeff = beta_h * dot_vj
            B[col, j] -= coeff
            for i in (col + 1):n
                B[i, j] -= coeff * B[i, col]
            end
        end
        dot_vb = b[col]
        for i in (col + 1):n
            dot_vb += B[i, col] * b[i]
        end
        coeff_b = beta_h * dot_vb
        b[col] -= coeff_b
        for i in (col + 1):n
            b[i] -= coeff_b * B[i, col]
        end
    end
    max_diag = 0.0
    for r in 1:m
        d = abs(B[r, r])
        d > max_diag && (max_diag = d)
    end
    (isfinite(max_diag) && max_diag > 0.0) ||
        throw(ArgumentError("design matrix is singular for the given τ values and model"))
    for r in 1:m
        abs(B[r, r]) > 1.0e-14 * max_diag ||
            throw(ArgumentError("design matrix is ill-conditioned for the given τ values and model"))
    end
    # Back-substitution for scaled coefficients R c_scaled = (Qᵀ b)[1:m].
    c_scaled = Vector{Float64}(undef, m)
    for r in m:-1:1
        rhs = b[r]
        for j in (r + 1):m
            rhs -= B[r, j] * c_scaled[j]
        end
        c_scaled[r] = rhs / B[r, r]
    end
    # Invert upper-triangular R to form scaled covariance R⁻¹ (R⁻¹)ᵀ (in units of σ_scale²).
    Rinv = zeros(Float64, m, m)
    for col in 1:m
        Rinv[col, col] = 1.0 / B[col, col]
        for r in (col - 1):-1:1
            s = 0.0
            for j in (r + 1):col
                s += B[r, j] * Rinv[j, col]
            end
            Rinv[r, col] = -s / B[r, r]
        end
    end
    coeffs = Vector{Float64}(undef, m)
    for r in 1:m
        cr = c_scaled[r] / scales[r]
        isfinite(cr) ||
            throw(ArgumentError("fitted coefficient $r overflowed for the given τ values and model"))
        coeffs[r] = cr
    end
    # Overflow/underflow-safe continuum standard error: σ(c₀) = σ_scale * ‖Rinv[1, 1:m]‖₂.
    err0 = σ_scale * scaled_norm2(@view Rinv[1, 1:m])
    (isfinite(err0) && err0 > 0.0) ||
        throw(ArgumentError("extrapolated error underflowed or overflowed for the given inputs"))
    cov = Matrix{Float64}(undef, m, m)
    var0 = err0 * err0
    check_cov_finite = isfinite(var0)
    for a in 1:m, b_idx in a:m
        val = (a == 1 && b_idx == 1) ? var0 :
            scaled_rinv_cov(Rinv, a, b_idx, m, σ_scale, scales[a], scales[b_idx])
        if isnan(val) || (check_cov_finite && !isfinite(val))
            throw(ArgumentError("unscaled covariance overflowed for the given τ values and model"))
        end
        cov[a, b_idx] = val
        cov[b_idx, a] = val
    end
    dof = n - m
    if dof == 0
        chi2 = 0.0
        reduced_chi2 = NaN
        p_value = NaN
        good_fit = false
    else
        chi2 = 0.0
        for i in 1:n
            u = τ_vec[i] / τ_max
            y_hat = c_scaled[1]
            for j in 1:terms
                y_hat += c_scaled[j + 1] * u^powers[j + 1]
            end
            resid = (y_vec[i] - y_hat) / e_vec[i]
            chi2 += resid * resid
        end
        reduced_chi2 = chi2 / dof
        p_value = chi2_survival(dof, chi2)
        good_fit = p_value >= alpha
    end
    return TauExtrapolation(
        coeffs[1], err0, coeffs, cov, order, terms,
        chi2, dof, reduced_chi2, p_value, good_fit, τ_vec, y_vec, e_vec,
    )
end

"""
    extrapolate_tau(τs, means, errors; order = 2, terms = 1, alpha = 0.05) -> TauExtrapolation
    extrapolate_tau(action::AbstractAction, τs, means, errors; terms = 1, alpha = 0.05) -> TauExtrapolation

Weighted least-squares continuum (`τ → 0`) extrapolation of independent finite-`τ`
measurements `(τᵢ, meansᵢ ± errorsᵢ)` to the asymptotic Trotter expansion

    y(τ) = c₀ + c₁ τᵖ + c₂ τᵖ⁺² + ... + c_k τᵖ⁺²⁽ᵏ⁻¹⁾

where `p = order` (`2` for [`Primitive`](@ref), `4` for [`TakahashiImada`](@ref) and
[`Chin`](@ref); see [`trotter_order`](@ref PathIntegralMonteCarlo.trotter_order)) and
`k = terms` (`1` for `c₀ + c₁ τᵖ`, `2` for `c₀ + c₁ τᵖ + c₂ τᵖ⁺²`).

When `length(τs) == 2` and `terms == 1`, computes exact two-point Richardson extrapolation
with exact variance propagation (`dof = 0`, `chi2 = 0.0`, `reduced_chi2 = NaN`,
`p_value = NaN`, `good_fit = false`). When `length(τs) > terms + 1`, solves the
column-scaled weighted least-squares problem by Householder QR factorisation, returning the
continuum estimate `c₀`, its propagated standard error `σ(c₀)`, parameter covariance matrix,
`χ²`, `dof`, `reduced_chi2 = χ² / dof`, upper-tail `p_value = Q(dof / 2, χ² / 2)`, and
goodness-of-fit flag `good_fit = (p_value >= alpha)` (docs/derivations.md §47).

The second form infers `order = trotter_order(action)`. Throws an `ArgumentError` if `τs`,
`means`, and `errors` differ in length, have fewer than `terms + 1` points, contain
non-positive, non-finite, or duplicate `τ` values, contain non-finite means or non-positive
or non-finite errors, if `order < 1`, `terms < 1`, or `alpha` is outside `(0, 1)`, or if
the design matrix is ill-conditioned.
"""
function extrapolate_tau(
        τs::AbstractVector{<:Real},
        means::AbstractVector{<:Real},
        errors::AbstractVector{<:Real};
        order::Integer = 2,
        terms::Integer = 1,
        alpha::Real = 0.05,
    )
    p = Int(order)
    k = Int(terms)
    α = Float64(alpha)
    τ_vec, y_vec, e_vec, τ_max = check_extrapolate_inputs(τs, means, errors, p, k, α)
    if length(τ_vec) == 2 && k == 1
        return richardson_extrapolate(τ_vec, y_vec, e_vec, τ_max, p)
    end
    return wls_extrapolate(τ_vec, y_vec, e_vec, τ_max, p, k, α)
end

function extrapolate_tau(
        action::AbstractAction,
        τs::AbstractVector{<:Real},
        means::AbstractVector{<:Real},
        errors::AbstractVector{<:Real};
        terms::Integer = 1,
        alpha::Real = 0.05,
    )
    return extrapolate_tau(τs, means, errors; order = trotter_order(action), terms, alpha)
end

# ---------------------------------------------------------------------------------------------
# Multi-M continuum convergence driver

"""
    ConvergenceResult{E}

Result of a multi-`M` continuum `τ → 0` convergence run returned by [`converge`](@ref).

Fields:
- `M::Vector{Int}`: bead counts of the rungs run.
- `τ::Vector{Float64}`: imaginary time steps `timestep(s)` of the rungs (`β / M`).
- `order::Int`: leading Trotter convergence order `p` used in the extrapolation.
- `terms::Int`: number of `τ`-dependent correction terms fitted.
- `extrapolation::E`: [`TauExtrapolation`](@ref) for a single scalar observable, an
  `NTuple` of [`TauExtrapolation`](@ref)s for a tuple of observables, or a `NamedTuple`
  of [`TauExtrapolation`](@ref)s for a named tuple of observables.
"""
struct ConvergenceResult{E}
    M::Vector{Int}
    τ::Vector{Float64}
    order::Int
    terms::Int
    extrapolation::E
end

obs_as_tuple(o::Tuple) = o
obs_as_tuple(o::NamedTuple) = values(o)
obs_as_tuple(o) = (o,)

can_estimate(o) = hasmethod(estimate, Tuple{typeof(o)})

@generated function check_scalar_observables(observables::Tuple)
    fieldcount(observables) == 0 &&
        return :(throw(ArgumentError("build_observables must return at least one observable")))
    calls = (
        quote
            can_estimate(observables[$i]) ||
                throw(ArgumentError("observable $(typeof(observables[$i])) has no scalar estimate method for converge"))
        end for i in 1:fieldcount(observables)
    )
    return :($(calls...); nothing)
end

scalar_estimate_value(x::Real) = Float64(x)
scalar_estimate_value(x) =
    throw(ArgumentError("converge requires scalar observables whose estimate returns real mean and error, got $(typeof(x))"))

observable_slot(o, ::Val{0}) = o
observable_slot(o, ::Val{J}) where {J} = getfield(o, J)

function extrapolate_slot(
        obs_list::Vector{O}, slot::Val{J}, τs::Vector{Float64}, order::Int, terms::Int, alpha::Float64,
    ) where {O, J}
    K = length(obs_list)
    means = Vector{Float64}(undef, K)
    errors = Vector{Float64}(undef, K)
    for k in 1:K
        e = estimate(observable_slot(obs_list[k], slot))
        means[k] = scalar_estimate_value(e.mean)
        errors[k] = scalar_estimate_value(e.error)
    end
    return extrapolate_tau(τs, means, errors; order, terms, alpha)
end

@generated function extrapolate_tuple(
        obs_list::Vector{O}, τs::Vector{Float64}, order::Int, terms::Int, alpha::Float64,
    ) where {O}
    n = fieldcount(O)
    n >= 1 || return :(throw(ArgumentError("build_observables must return at least one observable")))
    exprs = [:(extrapolate_slot(obs_list, Val($j), τs, order, terms, alpha)) for j in 1:n]
    return :(tuple($(exprs...)))
end

extrapolate_observables(
    obs_list::Vector{O}, τs::Vector{Float64}, order::Int, terms::Int, alpha::Float64,
) where {O <: Tuple} = extrapolate_tuple(obs_list, τs, order, terms, alpha)

extrapolate_observables(
    obs_list::Vector{NamedTuple{Names, T}}, τs::Vector{Float64}, order::Int, terms::Int, alpha::Float64,
) where {Names, T <: Tuple} = NamedTuple{Names}(extrapolate_tuple(obs_list, τs, order, terms, alpha))

extrapolate_observables(
    obs_list::Vector{O}, τs::Vector{Float64}, order::Int, terms::Int, alpha::Float64,
) where {O} = extrapolate_slot(obs_list, Val(0), τs, order, terms, alpha)

function converge_rung_single!(
        s::System, moves::Tuple, obs::Tuple, thermalise_steps::Int, measure_steps::Int, every::Int,
    )
    thermalise_steps > 0 && thermalise!(s, moves; steps = thermalise_steps)
    interval = every == 0 ? sampling_interval(s) : every
    measure!(s, moves, obs; steps = measure_steps, every = interval)
    return nothing
end

# Default sampling interval when `every = 0` on a `Replicas` ensemble: host executors probe
# `sampling_interval(r[1])` during `thermalise!`, `MPIEx` broadcasts rank 0's probed interval
# across all ranks (`ext/PIMCMPIExt.jl`), and batch executors (`KernelEx`, `CheckerboardEx`)
# do not probe it and default to `10` (matching `measure!(r::Replicas; every = 10)`).
converge_interval(r::Replicas, ::SerialEx) = sampling_interval(r[1])
converge_interval(r::Replicas, ::ThreadedEx) = sampling_interval(r[1])
converge_interval(r::Replicas, ::DistributedEx) = sampling_interval(r[1])
converge_interval(::Replicas, ::KernelEx) = 10
converge_interval(::Replicas, ::CheckerboardEx) = 10
converge_interval(::Replicas, executor::AbstractExecutor) = throw(missing_extension(executor))

function converge_rung_replicas!(
        s::System, moves::Tuple, obs::Tuple, thermalise_steps::Int, measure_steps::Int, every::Int,
        replicas::Int, executor::AbstractExecutor,
    )
    r = Replicas(s, moves; count = replicas, executor)
    thermalise_steps > 0 && thermalise!(r; steps = thermalise_steps, executor)
    interval = every == 0 ? converge_interval(r, executor) : every
    measure!(r, obs; steps = measure_steps, every = interval, executor)
    return nothing
end

runs_single_rung(::SerialEx) = true
runs_single_rung(::ThreadedEx) = true
runs_single_rung(::AbstractExecutor) = false

function run_converge_rungs!(
        systems::Vector{S}, moves_list::Vector{M}, obs_list::Vector{O},
        thermalise_steps::Int, measure_steps::Int, every::Int, replicas::Int,
        executor::AbstractExecutor,
    ) where {S <: System, M <: Tuple, O}
    K = length(systems)
    if runs_single_rung(executor) && replicas == 1
        foreach_replica(
            k -> converge_rung_single!(systems[k], moves_list[k], obs_as_tuple(obs_list[k]), thermalise_steps, measure_steps, every),
            executor, K,
        )
    else
        for k in 1:K
            converge_rung_replicas!(systems[k], moves_list[k], obs_as_tuple(obs_list[k]), thermalise_steps, measure_steps, every, replicas, executor)
        end
    end
    return nothing
end

function check_converge_common(
        n_rungs::Int, thermalise_steps::Int, measure_steps::Int, every::Int,
        replicas::Int, seed::Integer, order::Int, terms::Int, alpha::Float64,
    )
    thermalise_steps >= 0 || throw(ArgumentError("thermalise_steps must be non-negative, got $thermalise_steps"))
    measure_steps >= 1 || throw(ArgumentError("measure_steps must be positive, got $measure_steps"))
    every >= 0 || throw(ArgumentError("every must be non-negative (0 for sampling_interval), got $every"))
    replicas >= 1 || throw(ArgumentError("replicas must be positive, got $replicas"))
    typemin(Int128) <= seed <= typemax(Int128) || throw(ArgumentError("seed must fit in an Int128"))
    order >= 0 || throw(ArgumentError("order must be non-negative (0 to infer from action), got $order"))
    terms >= 1 || throw(ArgumentError("terms must be a positive integer, got $terms"))
    order > 0 && check_power_overflow(order, terms)
    (isfinite(alpha) && 0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    m = terms + 1
    n_rungs >= m || throw(ArgumentError("need at least $m distinct rungs for a $terms-term extrapolation, got $n_rungs"))
    return Int128(seed)
end

function prepare_converge_grid(M_values::AbstractVector{<:Integer})
    ms = Int[Int(m) for m in M_values]
    for (k, m) in enumerate(ms)
        m >= 1 || throw(ArgumentError("every bead count M must be positive, got $m at index $k"))
    end
    allunique(ms) || throw(ArgumentError("M_values must be distinct"))
    return ms
end

function prepare_converge_grid(τ_values::AbstractVector{<:AbstractFloat})
    τ_req = Float64[Float64(t) for t in τ_values]
    for (k, t) in enumerate(τ_req)
        (isfinite(t) && t > 0.0) || throw(ArgumentError("every τ must be positive and finite, got $t at index $k"))
    end
    allunique(τ_req) || throw(ArgumentError("τ_values must be distinct"))
    return τ_req
end

function check_converge_rung(s::System, m::Int)
    nslices(s) == m || throw(ArgumentError("build_system returned M = $(nslices(s)), expected $m"))
    return nothing
end

function check_converge_rung(s::System, τ::Float64)
    isapprox(timestep(s), τ; rtol = 1.0e-8) ||
        throw(ArgumentError("build_system returned τ = $(timestep(s)), expected $τ"))
    return nothing
end

function build_converge_systems(build_system::F, grid::Vector{T}, base_seed::Int128) where {F, T}
    K = length(grid)
    s1 = build_system(grid[1], replica_seed(base_seed, 1))
    s1 isa System || throw(ArgumentError("build_system must return a System, got $(typeof(s1))"))
    check_converge_rung(s1, grid[1])
    S = typeof(s1)
    systems = Vector{S}(undef, K)
    systems[1] = s1
    for k in 2:K
        sk = build_system(grid[k], replica_seed(base_seed, k))
        sk isa S || throw(ArgumentError("build_system returned systems of different types: expected $S, got $(typeof(sk))"))
        check_converge_rung(sk, grid[k])
        systems[k] = sk
    end
    return systems
end

function converge_from_systems(
        systems::Vector{S}, build_moves::FM, build_observables::Observables,
        thermalise_steps::Int, measure_steps::Int, every::Int, replicas::Int,
        executor::AbstractExecutor, order::Int, terms::Int, alpha::Float64,
    ) where {S <: System, FM, Observables}
    K = length(systems)
    s1 = systems[1]
    ms = Vector{Int}(undef, K)
    τs = Vector{Float64}(undef, K)
    for k in 1:K
        sk = systems[k]
        isapprox(sk.β, s1.β; rtol = 1.0e-12) ||
            throw(ArgumentError("all rungs must share the same inverse temperature β: rung $k has β = $(sk.β), expected $(s1.β)"))
        ms[k] = nslices(sk)
        τs[k] = timestep(sk)
    end
    τ_sorted = sort(τs)
    for k in 2:K
        τ_sorted[k] > τ_sorted[k - 1] ||
            throw(ArgumentError("rungs must have distinct time steps τ, found duplicate $(τ_sorted[k])"))
    end
    fit_order = order == 0 ? trotter_order(s1) : order
    check_power_overflow(fit_order, terms)
    m1 = build_moves(s1)
    m1 isa Tuple || throw(ArgumentError("build_moves must return a Tuple of moves, got $(typeof(m1))"))
    MT = typeof(m1)
    moves_list = Vector{MT}(undef, K)
    moves_list[1] = m1
    for k in 2:K
        mk = build_moves(systems[k])
        mk isa MT || throw(ArgumentError("build_moves returned move tuples of different types: expected $MT, got $(typeof(mk))"))
        moves_list[k] = mk
    end
    o1 = build_observables(s1)
    ObservableType = typeof(o1)
    obs_list = Vector{ObservableType}(undef, K)
    obs_list[1] = o1
    for k in 2:K
        ok = build_observables(systems[k])
        ok isa ObservableType || throw(ArgumentError("build_observables returned observables of different types: expected $ObservableType, got $(typeof(ok))"))
        obs_list[k] = ok
    end
    check_scalar_observables(obs_as_tuple(o1))
    for k in 1:K
        rung_observables = obs_as_tuple(obs_list[k])
        if thermalise_steps > 0
            check_thermalise(systems[k], moves_list[k])
            check_all(rung_observables, SystemFacts(systems[k]), WormFacts(moves_list[k]))
        else
            check_measure(systems[k], moves_list[k], rung_observables)
        end
    end
    # Isolate mutable move and observable state per rung so shared closures cannot alias
    # across rungs or mutate caller-owned moves/observables (critical under ThreadedEx).
    for k in 1:K
        mk = duplicate(moves_list[k])
        moves_list[k] = mk
        obs_list[k] = fresh(obs_list[k], mk)
    end
    run_converge_rungs!(systems, moves_list, obs_list, thermalise_steps, measure_steps, every, replicas, executor)
    ext = extrapolate_observables(obs_list, τs, fit_order, terms, alpha)
    return ConvergenceResult(ms, τs, fit_order, terms, ext)
end

function converge_entry(
        build_system::F, grid_values, build_moves::FM, build_observables::Observables,
        thermalise_steps::Integer, measure_steps::Integer, every::Integer, replicas::Integer,
        executor::AbstractExecutor, seed::Integer, order::Integer, terms::Integer, alpha::Real,
    ) where {F, FM, Observables}
    t_steps = Int(thermalise_steps)
    m_steps = Int(measure_steps)
    ev = Int(every)
    reps = Int(replicas)
    ord = Int(order)
    trm = Int(terms)
    α = Float64(alpha)
    base_seed = check_converge_common(length(grid_values), t_steps, m_steps, ev, reps, seed, ord, trm, α)
    grid = prepare_converge_grid(grid_values)
    systems = build_converge_systems(build_system, grid, base_seed)
    return converge_from_systems(systems, build_moves, build_observables, t_steps, m_steps, ev, reps, executor, ord, trm, α)
end

"""
    converge(build_system, M_values::AbstractVector{<:Integer}, build_moves, build_observables;
             thermalise_steps, measure_steps, every = 0, replicas = 1,
             executor = SerialEx(), seed = rand(RandomDevice(), UInt64),
             order = 0, terms = 1, alpha = 0.05) -> ConvergenceResult
    converge(build_system, τ_values::AbstractVector{<:AbstractFloat}, build_moves, build_observables;
             thermalise_steps, measure_steps, every = 0, replicas = 1,
             executor = SerialEx(), seed = rand(RandomDevice(), UInt64),
             order = 0, terms = 1, alpha = 0.05) -> ConvergenceResult

Run independent PIMC simulations across a sequence of Trotter discretisations `M_values`
(or `τ_values`) at fixed inverse temperature `β` and extrapolate every scalar observable to
the continuum limit `τ → 0` via [`extrapolate_tau`](@ref).

`build_system(M, seed)` (first form) or `build_system(τ, seed)` (second form) builds the
[`System`](@ref) for each rung using the deterministic independent stream
[`replica_seed`](@ref)`(seed, k)`. All rungs must return the same concrete `System` type
and share the same inverse temperature `β` with distinct time steps `τ = β / M` matching the
requested `M_values` or `τ_values` (to relative tolerance `1e-8`). Under [`MPIEx`](@ref),
pass an explicit `seed` so every rank builds identical rungs. `build_moves(s)` returns the
move tuple for rung system `s` (for example [`canonical_moves`](@ref) or
[`worm_moves`](@ref)), and each rung receives an isolated copy of its moves and fresh
observables so caller-owned state is never mutated or aliased across rungs.
`build_observables(s)` returns a single scalar observable, a `Tuple` of scalar observables,
or a `NamedTuple` of scalar observables, each supporting [`estimate`](@ref). Because
`build_observables(s)` receives only `s`, G-sector estimators that also require the rung's
move tuple (such as [`CondensateFraction`](@ref)) are not built through `converge`; measure
those rungs explicitly and pass their estimates to [`extrapolate_tau`](@ref) with
`order = 4` for the equal-time estimators under [`Chin`](@ref) and `order = 2` otherwise: under
[`Primitive`](@ref) and [`TakahashiImada`](@ref), whose density operator is of fourth order in
the trace only, and for [`GreensFunction`](@ref) at `t > 0` under every action.

Each rung thermalises for `thermalise_steps` steps and measures for `measure_steps` steps
sampled every `every` steps. When `every = 0`, host executors ([`SerialEx`](@ref),
[`ThreadedEx`](@ref), [`DistributedEx`](@ref)) use [`sampling_interval`](@ref)`(s)` after
thermalisation, [`MPIEx`](@ref) broadcasts rank 0's `sampling_interval` across all ranks,
and batch executors ([`KernelEx`](@ref), [`CheckerboardEx`](@ref)) default to `10` (matching
[`measure!`](@ref) on [`Replicas`](@ref)). With `replicas = 1`, [`SerialEx`](@ref) runs the
rungs sequentially and [`ThreadedEx`](@ref) runs them concurrently with bit-identical results.
With `replicas > 1` or a batch/distributed executor ([`KernelEx`](@ref),
[`CheckerboardEx`](@ref), [`DistributedEx`](@ref), [`MPIEx`](@ref)), each rung runs a
[`Replicas`](@ref) ensemble of size `replicas` on `executor`.

By default `order = 0` infers the leading convergence order from
[`trotter_order`](@ref PathIntegralMonteCarlo.trotter_order)`(s)` (`2` for [`Primitive`](@ref),
`4` for [`TakahashiImada`](@ref) and [`Chin`](@ref)); pass a positive integer `order` to
override it. `terms` and `alpha` are forwarded to [`extrapolate_tau`](@ref).

Throws an `ArgumentError` if any rung count, step count, seed, or extrapolation parameter is
invalid, if `M_values` / `τ_values` contain non-positive or duplicate values, if rungs have
different `β`, mismatched `M`/`τ`, or different `System`/move/observable types, or if any
observable has no scalar `estimate` method or is refused by its rung system.
"""
function converge(
        build_system::F,
        M_values::AbstractVector{<:Integer},
        build_moves::FM,
        build_observables::Observables;
        thermalise_steps::Integer,
        measure_steps::Integer,
        every::Integer = 0,
        replicas::Integer = 1,
        executor::AbstractExecutor = SerialEx(),
        seed::Integer = rand(RandomDevice(), UInt64),
        order::Integer = 0,
        terms::Integer = 1,
        alpha::Real = 0.05,
    ) where {F, FM, Observables}
    return converge_entry(
        build_system, M_values, build_moves, build_observables,
        thermalise_steps, measure_steps, every, replicas, executor, seed, order, terms, alpha,
    )
end

function converge(
        build_system::F,
        τ_values::AbstractVector{<:AbstractFloat},
        build_moves::FM,
        build_observables::Observables;
        thermalise_steps::Integer,
        measure_steps::Integer,
        every::Integer = 0,
        replicas::Integer = 1,
        executor::AbstractExecutor = SerialEx(),
        seed::Integer = rand(RandomDevice(), UInt64),
        order::Integer = 0,
        terms::Integer = 1,
        alpha::Real = 0.05,
    ) where {F, FM, Observables}
    return converge_entry(
        build_system, τ_values, build_moves, build_observables,
        thermalise_steps, measure_steps, every, replicas, executor, seed, order, terms, alpha,
    )
end

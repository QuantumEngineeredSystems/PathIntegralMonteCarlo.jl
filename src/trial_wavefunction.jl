# Imaginary-time boundary conditions and trial wavefunctions for Path Integral Ground State
# (PIGS) simulations (docs/derivations.md §54, ADR 0179).

"""
    AbstractTimeBoundary

Imaginary-time boundary condition of a [`System`](@ref): [`PeriodicTime`](@ref) for
finite-temperature PIMC (closed worldlines with `M` links and `β = M τ`, the default) or
[`OpenTime`](@ref) for zero-temperature PIGS (open worldlines with `M - 1` links,
`β = (M - 1) τ`, and a trial wavefunction at the two path ends). The set is closed;
`AbstractTimeBoundary` is public so that a user can name it in a signature, not as an
extension point.
"""
abstract type AbstractTimeBoundary end

"""
    PeriodicTime()

Periodic imaginary-time boundary condition (finite-temperature PIMC, the default of
[`System`](@ref)): every worldline has `M` links closing across slice `M` to slice `1`
through the permutation, with `β = M τ`.
"""
struct PeriodicTime <: AbstractTimeBoundary end

"""
    AbstractTrialWavefunction

Trial wavefunction `ψ_T(R)` for zero-temperature PIGS simulations with [`OpenTime`](@ref),
where `R` is the `dim × N` matrix of bead coordinates of all `N` particles on one time slice
(column `p` holds particle `p`).

A subtype implements:
- [`log_trial`](@ref PathIntegralMonteCarlo.log_trial)`(ψ, R, cell) -> Float64`:
  `ln ψ_T(R)` (returning `-Inf` where `ψ_T(R) == 0`);
- [`trial_gradient!`](@ref PathIntegralMonteCarlo.trial_gradient!)`(g, ψ, R, cell) -> g`:
  writes `∇_p ln ψ_T(R)` into column `p` of `g` (`dim × N`);
- [`trial_laplacian`](@ref PathIntegralMonteCarlo.trial_laplacian)`(ψ, R, cell) -> Float64`:
  returns `Σ_p ∇_p² ln ψ_T(R)`.

For unbiased [`MixedEnergy`](@ref) on periodic boxes, `ψ_T` must lie in `H²(T^{dN})` (be `C¹`
smooth across every periodic boundary face, or vanish exponentially there) so that Green's
identity carries no omitted boundary flux (docs/derivations.md §54).

Built-in concrete types are [`ConstantTrial`](@ref), [`GaussianTrial`](@ref) and
[`JastrowTrial`](@ref). [`System`](@ref) is parameterised on `OpenTime{W}`, so every
evaluation is statically dispatched and allocation-free.
"""
abstract type AbstractTrialWavefunction end

"""
    OpenTime(trial::AbstractTrialWavefunction)

Open imaginary-time boundary condition for zero-temperature Path Integral Ground State (PIGS)
simulations (docs/derivations.md §54). Worldlines run from slice `1` to slice `M` with
`M - 1` links and no periodic wrap from `M` back to `1`, projecting `trial` over total
imaginary time `β = (M - 1) τ`:

    Z_PIGS(β) = ⟨ψ_T | G_τ^(M - 1) | ψ_T⟩.

The two path ends `j = 1` and `j = M` carry `ψ_T(R_1) ψ_T(R_M)` and half the slice potential
and force weights of the factorisation (`τ/2` for [`Primitive`](@ref), `(τ/2, τ³/24)` for
[`TakahashiImada`](@ref), `(τ/3, α τ³/9)` for [`Chin`](@ref) with odd `M`). Bosonic exchange
moves and worm moves are not needed and are refused; diagonal observables ([`Density`](@ref),
[`PairDistance`](@ref), [`PairCorrelation`](@ref), [`BondOrientationalOrder`](@ref),
[`SteinhardtOrder`](@ref), [`PotentialEnergy`](@ref)) sample the middle slice `cld(M, 2)`, and [`MixedEnergy`](@ref) evaluates the local energy at both ends.
"""
struct OpenTime{W <: AbstractTrialWavefunction} <: AbstractTimeBoundary
    trial::W
end

"""
    log_trial(ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box) -> Float64

Return `ln ψ_T(R)` for the `dim × N` slice matrix `R` in `cell`. Return `-Inf` where
`ψ_T(R) == 0`.
"""
function log_trial end

"""
    trial_gradient!(g::AbstractMatrix{Float64}, ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box) -> g

Write the gradient `∇_p ln ψ_T(R)` into column `p` of `g` (`dim × N`) for `p = 1:N`, and
return `g`. Allocation-free on the hot path of [`MixedEnergy`](@ref).
"""
function trial_gradient! end

"""
    trial_gradient(ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box) -> Matrix{Float64}

Return a newly allocated `dim × N` matrix whose column `p` is `∇_p ln ψ_T(R)`.
"""
function trial_gradient(ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box)
    g = zeros(size(R))
    return trial_gradient!(g, ψ, R, cell)
end

"""
    trial_laplacian(ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box) -> Float64

Return `Σ_{p=1}^N ∇_p² ln ψ_T(R)` for the `dim × N` slice matrix `R` in `cell`. Together with
[`trial_gradient!`](@ref PathIntegralMonteCarlo.trial_gradient!), the local kinetic energy is
`-λ (trial_laplacian + Σ_p |∇_p ln ψ_T|²)`.
"""
function trial_laplacian end

# Number of links per worldline: M for PeriodicTime, M - 1 for OpenTime.
@inline link_count(::PeriodicTime, M::Int) = M
@inline link_count(::OpenTime, M::Int) = M - 1

# Endpoint weight factor for slice `j` of `M`: 1 everywhere for PeriodicTime, 1/2 at ends 1 and M for OpenTime.
@inline endpoint_factor(::PeriodicTime, ::Int, ::Int) = 1.0
@inline endpoint_factor(::OpenTime, j::Int, M::Int) = (j == 1 || j == M) ? 0.5 : 1.0
@inline scale_endpoint(::PeriodicTime, ::Int, ::Int, val::Float64) = val
@inline scale_endpoint(tb::OpenTime, j::Int, M::Int, val::Float64) = endpoint_factor(tb, j, M) * val

# Sum of ln ψ_T at both open path endpoints (slices 1 and M), short-circuiting on -Inf.
@inline endpoints_log_trial(::PeriodicTime, ::AbstractArray{Float64, 3}, ::Int, ::Box) = 0.0
@inline function endpoints_log_trial(tb::OpenTime, r::AbstractArray{Float64, 3}, n::Int, cell::Box)
    lt1 = log_trial(tb.trial, view(r, :, 1, 1:n), cell)
    lt1 == -Inf && return -Inf
    ltM = log_trial(tb.trial, view(r, :, size(r, 2), 1:n), cell)
    ltM == -Inf && return -Inf
    return lt1 + ltM
end

# Half box side, in single-particle cloud sizes, that an estimator derived for a cloud away
# from the box faces requires. A Gaussian cloud has the relative density exp(-18) there.
const CLOUD_MARGIN = 6.0

# Periodic boundary regularity of a trial wavefunction for MixedEnergy (docs/derivations.md §54).
@enumx TrialBoundary PeriodicOK JastrowCutoffTooLarge GaussianReachesBoundary

# Middle time slice for diagonal PIGS observables: exact midpoint (M + 1) ÷ 2 for odd M, cld(M, 2) in general.
@inline middle_slice(M::Int) = cld(M, 2)

# The first slices `j` of the pairs `(j, j + k)` that a correlation at lag `k` reads: every slice of a ring, and on an
# open path the most central pair, or the two nearest ones that time reversal maps onto each other, so that each side
# projects for (β - kτ)/2 on average (docs/derivations.md §54.5). Lag 0 reads the middle slice, and both for even `M`.
@inline function lag_starts(open_time::Bool, M::Int, k::Int)
    open_time || return 1:M
    j = (M + 1 - k) ÷ 2
    return j:(M + 1 - k - j)
end

same_time(::PeriodicTime, ::PeriodicTime) = true
same_time(a::OpenTime, b::OpenTime) = same_model(a.trial, b.trial)
same_time(::AbstractTimeBoundary, ::AbstractTimeBoundary) = false

# ---------------------------------------------------------------------------------------------
# Built-in concrete trial wavefunctions

"""
    ConstantTrial()

Constant trial wavefunction `ψ_T(R) = 1`: `ln ψ_T = 0`, `∇ ln ψ_T = 0`, `∇² ln ψ_T = 0`.
"""
struct ConstantTrial <: AbstractTrialWavefunction end

@inline log_trial(::ConstantTrial, ::AbstractMatrix{Float64}, ::Box) = 0.0
@inline function trial_gradient!(g::AbstractMatrix{Float64}, ::ConstantTrial, ::AbstractMatrix{Float64}, ::Box)
    fill!(g, 0.0)
    return g
end
@inline trial_laplacian(::ConstantTrial, ::AbstractMatrix{Float64}, ::Box) = 0.0

"""
    GaussianTrial(α)

One-body Gaussian trial wavefunction `ψ_T(R) = exp(-α Σ_{p=1}^N |r_p|²)` with `α > 0`:
`ln ψ_T(R) = -α Σ_p |r_p|²`, `∇_p ln ψ_T(R) = -2α r_p`, and `Σ_p ∇_p² ln ψ_T(R) = -2α d N`.
For non-interacting bosons in [`HarmonicTrap`](@ref)`(k)` with `ω = √(2λk)`, choosing
`α = ω / (4λ)` yields the exact ground state and zero-variance [`MixedEnergy`](@ref).
On a periodic box, [`MixedEnergy`](@ref) requires `α (L/2)² >= 18` or a confining potential
keeping the cloud at least `6` cloud sizes from the box faces so that `ψ_T` vanishes at the
periodic boundaries.
"""
struct GaussianTrial <: AbstractTrialWavefunction
    α::Float64
    function GaussianTrial(α::Real)
        a = Float64(α)
        0.0 < a < Inf || throw(ArgumentError("GaussianTrial exponent α must be positive and finite, got $α"))
        return new(a)
    end
end

function log_trial(ψ::GaussianTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    total = 0.0
    @inbounds for p in 1:n, d in 1:dim # bounds: checked above
        x = R[d, p]
        total += x * x
    end
    return -ψ.α * total
end

function trial_gradient!(g::AbstractMatrix{Float64}, ψ::GaussianTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(g, 1:dim, 1:n)
    c = -2.0 * ψ.α
    @inbounds for p in 1:n, d in 1:dim # bounds: checked above
        g[d, p] = c * R[d, p]
    end
    return g
end

function trial_laplacian(ψ::GaussianTrial, R::AbstractMatrix{Float64}, cell::Box)
    return -2.0 * ψ.α * cell.dim * size(R, 2)
end

"""
    JastrowTrial(b; power = 5.0, rcut = Inf)

McMillan pair-Jastrow trial wavefunction `ln ψ_T(R) = Σ_{p < q} u(r_{pq})`, with minimum-image
pair distance `r_{pq}`, range parameter `b > 0`, exponent `power > 0`, and optional `C¹`-smooth
shifted-force cutoff `rcut > 0` (default `Inf`):

    u(r) = -(b / r)^power - u₀(rcut) - (r - rcut) u₀'(rcut)   for r < rcut,
    u(r) = 0                                                   for r >= rcut,

where `u₀(r) = -(b / r)^power`, so `u(rcut) = u'(rcut) = 0`. On a periodic box,
[`MixedEnergy`](@ref) requires `rcut <= L / 2` so that no pair factor has a derivative jump
across the periodic faces `|Δ_{pq,a}| = L / 2` (docs/derivations.md §54). Returns `-Inf` when
any pair coincides (`r_{pq} == 0`). For `N = 1` the sum is empty (`ln ψ_T = 0`, gradient and
Laplacian vanish).
"""
struct JastrowTrial <: AbstractTrialWavefunction
    b::Float64
    power::Float64
    rcut::Float64
    u_cut::Float64
    du_cut::Float64
    function JastrowTrial(b::Real; power::Real = 5.0, rcut::Real = Inf)
        bf, mf, rcf = Float64(b), Float64(power), Float64(rcut)
        0.0 < bf < Inf || throw(ArgumentError("JastrowTrial parameter b must be positive and finite, got $b"))
        0.0 < mf < Inf || throw(ArgumentError("JastrowTrial exponent power must be positive and finite, got $power"))
        (0.0 < rcf && !isnan(rcf)) || throw(ArgumentError("JastrowTrial cutoff rcut must be positive (or Inf), got $rcut"))
        u_cut = isfinite(rcf) ? -(bf / rcf)^mf : 0.0
        du_cut = isfinite(rcf) ? mf * (bf / rcf)^mf / rcf : 0.0
        return new(bf, mf, rcf, u_cut, du_cut)
    end
end

@inline function jastrow_pair_u(ψ::JastrowTrial, rr::Float64)
    rc = ψ.rcut
    rr >= rc * rc && return 0.0
    r = sqrt(rr)
    u0 = -(ψ.b / r)^ψ.power
    isfinite(rc) || return u0
    return u0 - ψ.u_cut - (r - rc) * ψ.du_cut
end

trial_boundary_status(::PeriodicTime, ::Box, ::Bool, ::Float64) = TrialBoundary.PeriodicOK
trial_boundary_status(tb::OpenTime, cell::Box, confining::Bool, cs::Float64) =
    trial_boundary_status(tb.trial, cell, confining, cs)
trial_boundary_status(::AbstractTrialWavefunction, ::Box, ::Bool, ::Float64) = TrialBoundary.PeriodicOK

function trial_boundary_status(ψ::JastrowTrial, cell::Box, ::Bool, ::Float64)
    halfL = min_periodic_half(cell)
    return ψ.rcut <= halfL ? TrialBoundary.PeriodicOK : TrialBoundary.JastrowCutoffTooLarge
end

function trial_boundary_status(ψ::GaussianTrial, cell::Box, confining::Bool, cs::Float64)
    halfL = min_periodic_half(cell)
    isfinite(halfL) || return TrialBoundary.PeriodicOK
    ψ.α * halfL * halfL >= 0.5 * CLOUD_MARGIN * CLOUD_MARGIN && return TrialBoundary.PeriodicOK
    confining && isfinite(cs) && halfL >= CLOUD_MARGIN * cs && return TrialBoundary.PeriodicOK
    return TrialBoundary.GaussianReachesBoundary
end

function log_trial(ψ::JastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    total = 0.0
    @inbounds for p in 1:(n - 1) # bounds: checked above
        xp = view(R, :, p)
        for q in (p + 1):n
            rr = squared_distance(xp, view(R, :, q), cell)
            rr == 0.0 && return -Inf
            total += jastrow_pair_u(ψ, rr)
        end
    end
    return total
end

function trial_gradient!(g::AbstractMatrix{Float64}, ψ::JastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(g, 1:dim, 1:n)
    fill!(g, 0.0)
    b, m, rc2, du_cut = ψ.b, ψ.power, ψ.rcut * ψ.rcut, ψ.du_cut
    @inbounds for p in 1:(n - 1) # bounds: checked above, 1 <= d <= dim <= 3
        xp = view(R, :, p)
        for q in (p + 1):n
            Δ = Separation(xp, view(R, :, q), cell)
            rr = squared_norm(Δ)
            if rr == 0.0
                fill!(g, NaN)
                return g
            end
            rr >= rc2 && continue
            r = sqrt(rr)
            factor = (m * (b / r)^m / r - du_cut) / r
            for d in 1:dim
                f = factor * Δ[d]
                g[d, p] += f
                g[d, q] -= f
            end
        end
    end
    return g
end

function trial_laplacian(ψ::JastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    b, m, rc2, du_cut = ψ.b, ψ.power, ψ.rcut * ψ.rcut, ψ.du_cut
    pref = 2.0 * (dim - m - 2.0) * m
    shift_pref = 2.0 * (dim - 1) * du_cut
    total = 0.0
    @inbounds for p in 1:(n - 1) # bounds: checked above
        xp = view(R, :, p)
        for q in (p + 1):n
            rr = squared_distance(xp, view(R, :, q), cell)
            rr == 0.0 && return NaN
            rr >= rc2 && continue
            r = sqrt(rr)
            total += pref * (b / r)^m / rr - shift_pref / r
        end
    end
    return total
end

# ---------------------------------------------------------------------------------------------
# Incremental single-particle log_trial difference for moves (allocation-free)

@inline log_trial_diff(::ConstantTrial, ::AbstractMatrix{Float64}, ::Int, ::AbstractVector{Float64}, ::Box, ::AbstractMatrix{Float64}) = 0.0

function log_trial_diff(
        ψ::GaussianTrial, R::AbstractMatrix{Float64}, p::Int, x_new::AbstractVector{Float64},
        cell::Box, ::AbstractMatrix{Float64},
    )
    dim = cell.dim
    checkbounds(R, 1:dim, p)
    checkbounds(x_new, 1:dim)
    Δ = 0.0
    @inbounds for d in 1:dim # bounds: checked above
        xn = x_new[d]
        xo = R[d, p]
        Δ += xn * xn - xo * xo
    end
    return -ψ.α * Δ
end

function log_trial_diff(
        ψ::JastrowTrial, R::AbstractMatrix{Float64}, p::Int, x_new::AbstractVector{Float64},
        cell::Box, ::AbstractMatrix{Float64},
    )
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(R, 1:dim, p)
    checkbounds(x_new, 1:dim)
    xp = view(R, :, p)
    Δ = 0.0
    @inbounds for q in 1:n # bounds: checked above
        q == p && continue
        xq = view(R, :, q)
        rr_new = squared_distance(x_new, xq, cell)
        rr_new == 0.0 && return -Inf
        rr_old = squared_distance(xp, xq, cell)
        Δ += jastrow_pair_u(ψ, rr_new) - jastrow_pair_u(ψ, rr_old)
    end
    return Δ
end

# Generic fallback for user-defined AbstractTrialWavefunction subtypes: uses the system's
# dim × N scratch matrix so single-particle moves allocate nothing.
function log_trial_diff(
        ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, p::Int, x_new::AbstractVector{Float64},
        cell::Box, scratch::AbstractMatrix{Float64},
    )
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(scratch, 1:dim, 1:n)
    checkbounds(x_new, 1:dim)
    @inbounds for q in 1:n, d in 1:dim # bounds: checked above
        scratch[d, q] = q == p ? x_new[d] : R[d, q]
    end
    lt_new = log_trial(ψ, scratch, cell)
    lt_new == -Inf && return -Inf
    return lt_new - log_trial(ψ, R, cell)
end

# ---------------------------------------------------------------------------------------------
# Pointwise slice potential energy and local energy E_L(R) = -λ (∇²ψ_T / ψ_T) + V(R)

# Boundary check for pointwise potential evaluation (exact propagators and impenetrable cores
# do not expose a smooth pointwise V_pair(r); anisotropic interactions require dim == 3).
function check_pointwise_pair_potential(U::AbstractInteraction, cell::Box, caller::String)
    interacting(U) && is_exact_propagator(U) &&
        throw(ArgumentError("$caller requires a pointwise pair potential, not exact pair propagator $(typeof(U))"))
    has_impenetrable_core(U) &&
        throw(ArgumentError("$caller requires a smooth pair potential without an impenetrable core"))
    is_anisotropic(U) && cell.dim != 3 &&
        throw(ArgumentError("anisotropic interaction requires dim == 3"))
    return nothing
end

@inline function pair_potential_value(t::AbstractInteraction, Δ::Separation, rr::Float64, τ::Float64, λ::Float64)
    interacting(t) || return 0.0
    if is_anisotropic(t)
        g = bead_term_vec(t, Δ.x, Δ.y, Δ.z)
        return -bead_pair_action_derivative(t, g, g, τ)
    end
    if has_bead_terms(t)
        g = bead_term(t, rr)
        return -bead_pair_action_derivative(t, g, g, τ)
    end
    return -pair_action_derivative(t, rr, rr, 0.0, τ, λ)
end

function slice_potential_energy(
        V::AbstractPotential, U::AbstractInteraction, R::AbstractMatrix{Float64}, cell::Box, τ::Float64, λ::Float64,
    )
    n = size(R, 2)
    checkbounds(R, 1:cell.dim, 1:n)
    v_total = n * interaction_self_energy(U) + 0.5 * n * (n - 1) * interaction_tail_energy(U)
    @inbounds for p in 1:n # bounds: checked above
        v_total += potential(V, view(R, :, p))
    end
    if interacting(U)
        @inbounds for p in 1:(n - 1) # bounds: checked above
            xp = view(R, :, p)
            for q in (p + 1):n
                Δ = Separation(xp, view(R, :, q), cell)
                rr = squared_norm(Δ)
                v_total += sum_terms(t -> pair_potential_value(t, Δ, rr, τ, λ), U)
            end
        end
    end
    return v_total
end

# Evaluate ∇²ψ_T / ψ_T = Σ_p (∇_p² ln ψ_T + |∇_p ln ψ_T|²), using `g` as scratch when needed.
function trial_kinetic_term!(g::AbstractMatrix{Float64}, ψ::AbstractTrialWavefunction, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(g, 1:dim, 1:n)
    trial_gradient!(g, ψ, R, cell)
    grad2 = 0.0
    @inbounds for p in 1:n, d in 1:dim # bounds: checked above
        v = g[d, p]
        grad2 += v * v
    end
    return trial_laplacian(ψ, R, cell) + grad2
end

@inline trial_kinetic_term!(::AbstractMatrix{Float64}, ::ConstantTrial, ::AbstractMatrix{Float64}, ::Box) = 0.0

function trial_kinetic_term!(::AbstractMatrix{Float64}, ψ::GaussianTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    c = -2.0 * ψ.α
    grad2 = 0.0
    @inbounds for p in 1:n, d in 1:dim # bounds: checked above
        v = c * R[d, p]
        grad2 += v * v
    end
    return trial_laplacian(ψ, R, cell) + grad2
end

function trial_kinetic_term!(g::AbstractMatrix{Float64}, ψ::JastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim = cell.dim
    n = size(R, 2)
    checkbounds(R, 1:dim, 1:n)
    checkbounds(g, 1:dim, 1:n)
    fill!(g, 0.0)
    b, m, rc2, du_cut = ψ.b, ψ.power, ψ.rcut * ψ.rcut, ψ.du_cut
    pref = 2.0 * (dim - m - 2.0) * m
    shift_pref = 2.0 * (dim - 1) * du_cut
    lap = 0.0
    @inbounds for p in 1:(n - 1) # bounds: checked above, 1 <= d <= dim <= 3
        xp = view(R, :, p)
        for q in (p + 1):n
            Δ = Separation(xp, view(R, :, q), cell)
            rr = squared_norm(Δ)
            rr == 0.0 && return NaN
            rr >= rc2 && continue
            r = sqrt(rr)
            u_pow = (b / r)^m
            factor = (m * u_pow / r - du_cut) / r
            for d in 1:dim
                f = factor * Δ[d]
                g[d, p] += f
                g[d, q] -= f
            end
            lap += pref * u_pow / rr - shift_pref / r
        end
    end
    grad2 = 0.0
    @inbounds for p in 1:n, d in 1:dim # bounds: checked above
        v = g[d, p]
        grad2 += v * v
    end
    return lap + grad2
end

function local_energy_with_buffer!(
        g::AbstractMatrix{Float64}, ψ::AbstractTrialWavefunction, V::AbstractPotential, U::AbstractInteraction,
        R::AbstractMatrix{Float64}, cell::Box, λ::Float64, τ::Float64,
    )
    kinetic = -λ * trial_kinetic_term!(g, ψ, R, cell)
    return kinetic + slice_potential_energy(V, U, R, cell, τ, λ)
end

"""
    local_energy(ψ::AbstractTrialWavefunction, V::AbstractPotential, U::AbstractInteraction, R::AbstractMatrix{Float64}, cell::Box, λ::Real) -> Float64
    local_energy(s::System, j::Integer) -> Float64

Evaluate the local energy `E_L(R) = -λ (∇² ψ_T(R) / ψ_T(R)) + V(R)` of the trial
wavefunction `ψ` for the `N`-particle configuration `R` (`dim × N` matrix), or on time slice
`j` of an [`OpenTime`](@ref) [`System`](@ref) `s` (allocation-free). Uses the identity
`∇² ψ_T / ψ_T = Σ_p (∇_p² ln ψ_T + |∇_p ln ψ_T|²)`. Requires a smooth pointwise pair potential
(no exact pair propagator or impenetrable core).
"""
function local_energy(
        ψ::AbstractTrialWavefunction, V::AbstractPotential, U::AbstractInteraction,
        R::AbstractMatrix{Float64}, cell::Box, λ::Real,
    )
    λf = Float64(λ)
    0.0 < λf < Inf || throw(ArgumentError("λ must be positive and finite, got $λ"))
    size(R, 1) == cell.dim || throw(ArgumentError("R has $(size(R, 1)) rows, expected cell.dim = $(cell.dim)"))
    check_pointwise_pair_potential(U, cell, "local_energy")
    g = zeros(size(R))
    return local_energy_with_buffer!(g, ψ, V, U, R, cell, λf, 1.0)
end

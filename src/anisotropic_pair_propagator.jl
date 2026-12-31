# Anisotropic pair propagator table (2D Cartesian and 3D cylindrical), analytical tail
# corrections, and multi-τ tables (ADR 0180; docs/derivations.md §55).

"""
    AbstractAnisotropicPairPotential

Anisotropic two-body pair potential `V(r)` of the relative displacement vector `r = (dx, dy, dz)`,
from which [`AnisotropicPairInteraction`](@ref) computes an [`AnisotropicPairPropagator`](@ref)
by exact spectral / matrix-squaring diagonalisation of the two-body relative Hamiltonian
`H_rel = -2λ ∇² + V(r)`.

A subtype implements:

- `anisotropic_pair_potential(V, dx::Float64, dy::Float64, dz::Float64) -> Float64`:
  the value `V(dx, dy, dz)` (with `dz = 0.0` in 2D), inversion-symmetric (`V(-r) == V(r)`) and
  finite for `|r| > core_radius(V)`;
- optionally `core_radius(V) -> Float64`: radius `a > 0` of a spherical/circular hard core
  inside which `V = +∞` (default `0.0`).
"""
abstract type AbstractAnisotropicPairPotential end

"""
    anisotropic_pair_potential(V::AbstractAnisotropicPairPotential, dx::Float64, dy::Float64, dz::Float64) -> Float64

Value of the anisotropic pair potential `V` at relative displacement `(dx, dy, dz)`
(with `dz = 0.0` in 2D). Must satisfy inversion symmetry `V(-r) = V(r)` and be finite for
`|r| > core_radius(V)`.
"""
anisotropic_pair_potential(V::AbstractAnisotropicPairPotential, x, y, z) =
    throw(ArgumentError("$(typeof(V)) must implement PathIntegralMonteCarlo.anisotropic_pair_potential(V, dx, dy, dz)"))

core_radius(::AbstractAnisotropicPairPotential) = 0.0

"""
    AnisotropicPairInteraction(V; rmax, axis = (0.0, 0.0, 1.0), ngrid = 32, nangle = 12,
        cutoff = CutoffMode.Hard, tau_factors = Float64[])

Anisotropic pair interaction specified by `V::AbstractAnisotropicPairPotential` in 2D or 3D,
preparing into an [`AnisotropicPairPropagator`](@ref) via
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction):

- In **2D** (`dim == 2`): computes the exact two-body propagator of `H_rel = -2λ (∂_x² + ∂_y²) + V(x, y)`
  for any inversion-symmetric 2D potential `V(x, y)` (such as tilted 2D dipoles or anisotropic
  short-range cores) on a uniform Cartesian `(dx, dy)` grid over `[-rmax, rmax]²`.
- In **3D** (`dim == 3`): computes the exact coupled-partial-wave two-body propagator of
  `H_rel = -2λ ∇² + V(r, cos θ)` for any uniaxial potential cylindrically symmetric around
  the unit vector `axis / |axis|`, tabulated on `(r, w = cos²θ) ∈ [a, rmax] × [0, 1]`.

Both dimensions tabulate the diagonal pair action `u₀(r; τ)` and off-diagonal quadratic link
coefficients `u₂ₐ, u₂ᵦ`, together with their exact `∂_τ` and `∂²_τ` derivatives, fitted by
globally C² bicubic B-splines for exact analytical gradients, virials, and pressures.

With `cutoff = CutoffMode.ShiftedForce`, the pair action and its `τ`-derivatives are smoothly
tapered by a C² radial quintic window over the outer 15% of `[a, rmax]` so that they vanish
continuously on the exact circle/sphere `|r| = rmax` with zero boundary impulse. With
`cutoff = CutoffMode.TailCorrected`, the homogeneous long-range energy and pressure tail
corrections beyond `rmax` are computed for a periodic cell of finite volume (`Open` cells
throw `ArgumentError`).

With non-empty `tau_factors` (e.g. `[1.0, 2.0, 4.0]` or `[2/3, 1.0, 4/3]`), all `f * τ` levels
are computed from one eigendecomposition and stored in the prepared
[`AnisotropicPairPropagator`](@ref), queryable without re-diagonalising via
[`pair_action_at_tau`](@ref PathIntegralMonteCarlo.pair_action_at_tau).
"""
struct AnisotropicPairInteraction{P <: AbstractAnisotropicPairPotential} <: AbstractInteraction
    potential::P
    rmax::Float64
    axis::NTuple{3, Float64}
    ngrid::Int
    nangle::Int
    cutoff::CutoffMode.T
    tau_factors::Vector{Float64}
end

# Validate and normalize a 3-component symmetry axis into a unit vector.
function normalize_axis(axis)
    length(axis) == 3 || throw(ArgumentError("axis must have length 3, got $(length(axis))"))
    ax, ay, az = Float64(axis[1]), Float64(axis[2]), Float64(axis[3])
    isfinite(ax) && isfinite(ay) && isfinite(az) || throw(ArgumentError("axis components must be finite"))
    nrm = sqrt(ax * ax + ay * ay + az * az)
    nrm > 0.0 || throw(ArgumentError("axis must be non-zero"))
    return (ax / nrm, ay / nrm, az / nrm)
end

function AnisotropicPairInteraction(
        V::AbstractAnisotropicPairPotential;
        rmax::Real,
        axis = (0.0, 0.0, 1.0),
        ngrid::Integer = 32,
        nangle::Integer = 12,
        cutoff::CutoffMode.T = CutoffMode.Hard,
        tau_factors = Float64[],
    )
    a = core_radius(V)
    0.0 <= a < Inf || throw(ArgumentError("the core radius must be non-negative and finite, got $a"))
    a < rmax < Inf || throw(ArgumentError("rmax must be finite and exceed the core radius $a, got $rmax"))
    unit_axis = normalize_axis(axis)
    ngrid >= 8 || throw(ArgumentError("ngrid must be at least 8, got $ngrid"))
    nangle >= 4 || throw(ArgumentError("nangle must be at least 4, got $nangle"))
    factors = normalize_tau_factors(tau_factors)
    return AnisotropicPairInteraction(V, Float64(rmax), unit_axis, Int(ngrid), Int(nangle), cutoff, factors)
end

# ---------------------------------------------------------------------------------------
# 2D Tensor-Product Cubic B-Spline (globally C², exact interpolation at all grid nodes)

# Solve the 1D natural cubic B-spline interpolation problem on `n >= 4` uniform nodes.
# Returns control points `c` of length `n + 2` (c[1] = c₀, c[i+1] = c_i, c[n+2] = c_{n+1}).
function fit_cubic_bspline_1d(f::AbstractVector{Float64})
    n = length(f)
    c = Vector{Float64}(undef, n + 2)
    c[2] = f[1]
    c[n + 1] = f[n]
    m = n - 2
    # Strictly diagonally dominant tridiagonal system: sub = 1, diag = 4, sup = 1.
    diag = Vector{Float64}(undef, m)
    rhs = Vector{Float64}(undef, m)
    for k in 1:m
        diag[k] = 4.0
        rhs[k] = 6.0 * f[k + 1]
    end
    rhs[1] -= c[2]
    rhs[m] -= c[n + 1]
    for k in 2:m
        w = 1.0 / diag[k - 1]
        diag[k] -= w
        rhs[k] -= w * rhs[k - 1]
    end
    c[m + 2] = rhs[m] / diag[m]
    for k in (m - 1):-1:1
        c[k + 2] = (rhs[k] - c[k + 3]) / diag[k]
    end
    c[1] = 2.0 * c[2] - c[3]
    c[n + 2] = 2.0 * c[n + 1] - c[n]
    return c
end

# Separable 2D cubic B-spline fit: returns `(n1 + 2) × (n2 + 2)` control points.
function fit_cubic_bspline_2d(F::AbstractMatrix{Float64})
    n1, n2 = size(F)
    n1 >= 4 && n2 >= 4 || throw(ArgumentError("bicubic B-spline requires at least 4 nodes per axis, got ($n1, $n2)"))
    tmp = Matrix{Float64}(undef, n1 + 2, n2)
    for j in 1:n2
        col = fit_cubic_bspline_1d(view(F, :, j))
        for i in 1:(n1 + 2)
            tmp[i, j] = col[i]
        end
    end
    C = Matrix{Float64}(undef, n1 + 2, n2 + 2)
    for i in 1:(n1 + 2)
        row = fit_cubic_bspline_1d(view(tmp, i, :))
        for j in 1:(n2 + 2)
            C[i, j] = row[j]
        end
    end
    return C
end

@inline function bspline_weights(t::Float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    return (
        (om * om * om) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )
end

@inline function bspline_weights_and_deriv(t::Float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w = (
        (om * om * om) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )
    dw = (
        -0.5 * om * om,
        0.5 * (3.0 * t2 - 4.0 * t),
        0.5 * (-3.0 * t2 + 2.0 * t + 1.0),
        0.5 * t2,
    )
    return w, dw
end

# Compute 2D cubic B-spline stencil `(i, j, w1, w2)` at normalized coordinates `(u1, u2)`.
@inline function bspline_2d_stencil(u1::Float64, u2::Float64, n1::Int, n2::Int)
    u1c = clamp(u1, 0.0, Float64(n1 - 1))
    u2c = clamp(u2, 0.0, Float64(n2 - 1))
    i = clamped_floor(u1c, 0, n1 - 2) + 1
    j = clamped_floor(u2c, 0, n2 - 2) + 1
    t1 = clamp(u1c - Float64(i - 1), 0.0, 1.0)
    t2 = clamp(u2c - Float64(j - 1), 0.0, 1.0)
    return i, j, bspline_weights(t1), bspline_weights(t2)
end

@inline function eval_bspline_2d_stencil(
        C::AbstractArray{Float64, 3}, level::Int,
        i::Int, j::Int, w1::NTuple{4, Float64}, w2::NTuple{4, Float64},
    )
    checkbounds(C, i:(i + 3), j:(j + 3), level)
    val = 0.0
    # bounds: checked above
    @inbounds for b in 1:4
        wb = w2[b]
        jb = j + b - 1
        row = w1[1] * C[i, jb, level] + w1[2] * C[i + 1, jb, level] +
            w1[3] * C[i + 2, jb, level] + w1[4] * C[i + 3, jb, level]
        val += wb * row
    end
    return val
end

# Evaluate 2D cubic B-spline slice `C[:, :, level]` at normalized coordinates `(u1, u2)`.
@inline function eval_bspline_2d(C::AbstractArray{Float64, 3}, level::Int, u1::Float64, u2::Float64, n1::Int, n2::Int)
    i, j, w1, w2 = bspline_2d_stencil(u1, u2, n1, n2)
    return eval_bspline_2d_stencil(C, level, i, j, w1, w2)
end

# Compute 2D cubic B-spline value+derivative stencil at normalized coordinates `(u1, u2)`.
@inline function bspline_2d_grad_stencil(u1::Float64, u2::Float64, n1::Int, n2::Int)
    u1c = clamp(u1, 0.0, Float64(n1 - 1))
    u2c = clamp(u2, 0.0, Float64(n2 - 1))
    i = clamped_floor(u1c, 0, n1 - 2) + 1
    j = clamped_floor(u2c, 0, n2 - 2) + 1
    t1 = clamp(u1c - Float64(i - 1), 0.0, 1.0)
    t2 = clamp(u2c - Float64(j - 1), 0.0, 1.0)
    w1, dw1 = bspline_weights_and_deriv(t1)
    w2, dw2 = bspline_weights_and_deriv(t2)
    in1 = 0.0 <= u1 <= Float64(n1 - 1)
    in2 = 0.0 <= u2 <= Float64(n2 - 1)
    return i, j, w1, dw1, w2, dw2, in1, in2
end

@inline function eval_bspline_2d_grad_stencil(
        C::AbstractArray{Float64, 3}, level::Int,
        i::Int, j::Int,
        w1::NTuple{4, Float64}, dw1::NTuple{4, Float64},
        w2::NTuple{4, Float64}, dw2::NTuple{4, Float64},
        in1::Bool, in2::Bool,
    )
    checkbounds(C, i:(i + 3), j:(j + 3), level)
    val, d1, d2 = 0.0, 0.0, 0.0
    # bounds: checked above
    @inbounds for b in 1:4
        wb, dwb = w2[b], dw2[b]
        jb = j + b - 1
        c0 = C[i, jb, level]
        c1 = C[i + 1, jb, level]
        c2 = C[i + 2, jb, level]
        c3 = C[i + 3, jb, level]
        r_val = w1[1] * c0 + w1[2] * c1 + w1[3] * c2 + w1[4] * c3
        r_d1 = dw1[1] * c0 + dw1[2] * c1 + dw1[3] * c2 + dw1[4] * c3
        val += wb * r_val
        d1 += wb * r_d1
        d2 += dwb * r_val
    end
    in1 || (d1 = 0.0)
    in2 || (d2 = 0.0)
    return val, d1, d2
end

# Convex-hull bounds `(max_abs_val, max_abs_d1, max_abs_d2)` on a 2D B-spline slice.
function bspline_slice_bounds(C::AbstractArray{Float64, 3}, level::Int)
    m1, m2, _ = size(C)
    mv, md1, md2 = 0.0, 0.0, 0.0
    for j in 1:m2, i in 1:m1
        v = abs(C[i, j, level])
        v > mv && (mv = v)
        if i < m1
            d1 = abs(C[i + 1, j, level] - C[i, j, level])
            d1 > md1 && (md1 = d1)
        end
        if j < m2
            d2 = abs(C[i, j + 1, level] - C[i, j, level])
            d2 > md2 && (md2 = d2)
        end
    end
    return mv, md1, md2
end

# ---------------------------------------------------------------------------------------
# AnisotropicPairPropagator concrete struct

"""
    AnisotropicPairPropagator

Prepared anisotropic pair propagator table for 2D (general Cartesian `(dx, dy)` grid) or 3D
(cylindrically symmetric `(r, w = cos²θ)` grid around `axis`), supporting multiple `τ` levels
in one concrete struct, globally C² bicubic B-spline interpolation with exact analytical
gradients/virials/pressures, and optional analytical tail corrections.

Built either by [`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) from an
[`AnisotropicPairInteraction`](@ref) or directly from user-supplied single- or multi-`τ` arrays:

    AnisotropicPairPropagator(u0_grid, du0_grid; dim, rmax, τ, λ = 0.5, core = 0.0,
        axis = (0.0, 0.0, 1.0), d2u0_grid = zeros(Float64, size(u0_grid)), taper = false)
    AnisotropicPairPropagator(u0_grid, du0_grid; dim, rmax, taus, λ = 0.5, core = 0.0,
        axis = (0.0, 0.0, 1.0), d2u0_grid = zeros(Float64, size(u0_grid)), taper = false)
"""
struct AnisotropicPairPropagator{A <: AbstractArray{Float64, 3}, V <: AbstractVector{Float64}} <: AbstractInteraction
    dim::Int
    λ::Float64
    core::Float64
    rmax::Float64
    rmax2::Float64
    core2::Float64
    taper::Bool
    # Grid geometry:
    # - dim == 2: x1 = x ∈ [-rmax, rmax], x2 = y ∈ [-rmax, rmax]
    # - dim == 3: x1 = r ∈ [core, rmax], x2 = w = cos²θ ∈ [0, 1]
    x1_min::Float64
    inv_dx1::Float64
    n1::Int
    x2_min::Float64
    inv_dx2::Float64
    n2::Int
    # Unit polarization axis for dim == 3 (unused for dim == 2)
    nx::Float64
    ny::Float64
    nz::Float64
    # Multi-τ table levels (sorted) and active level index
    taus::V
    default_level::Int
    τ::Float64
    σ::Float64
    # 2D B-spline control point arrays of shape (n1 + 2, n2 + 2, nlevels)
    u0::A
    du0::A
    d2u0::A
    u2a::A
    du2a::A
    d2u2a::A
    u2b::A
    du2b::A
    d2u2b::A
    has_offdiag::Bool
    # Analytical tail correction fields (0.0 without CutoffMode.TailCorrected)
    tail_energy::Float64
    tail_virial::Float64
    tail_volume::Float64
    virial_jump::Float64
    # Global convex-hull B-spline bounds for the active level (used by EventChainDisplace)
    bound_u0::NTuple{3, Float64}
    bound_u2a::NTuple{3, Float64}
    bound_u2b::NTuple{3, Float64}
    source::UInt64
end

function build_anisotropic_propagator(
        dim::Int, λ::Float64, core::Float64, rmax::Float64, taper::Bool,
        x1_min::Float64, inv_dx1::Float64, n1::Int, x2_min::Float64, inv_dx2::Float64, n2::Int,
        axis::NTuple{3, Float64}, taus::V, default_level::Int,
        u0::A, du0::A, d2u0::A,
        u2a::A, du2a::A, d2u2a::A,
        u2b::A, du2b::A, d2u2b::A,
        has_offdiag::Bool, tail_energy::Float64, tail_virial::Float64, tail_volume::Float64,
        source::UInt64,
    ) where {A <: AbstractArray{Float64, 3}, V <: AbstractVector{Float64}}
    τ = taus[default_level]
    σ = 2.0 * λ * τ
    vjump = anisotropic_boundary_jump(dim, rmax, core, taper, σ, x1_min, inv_dx1, n1, x2_min, inv_dx2, n2, u0, default_level)
    b0 = bspline_slice_bounds(u0, default_level)
    b2a = has_offdiag ? bspline_slice_bounds(u2a, default_level) : (0.0, 0.0, 0.0)
    b2b = has_offdiag ? bspline_slice_bounds(u2b, default_level) : (0.0, 0.0, 0.0)
    return AnisotropicPairPropagator{A, V}(
        dim, λ, core, rmax, rmax * rmax, core * core, taper,
        x1_min, inv_dx1, n1, x2_min, inv_dx2, n2,
        axis[1], axis[2], axis[3],
        taus, default_level, τ, σ,
        u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b, has_offdiag,
        tail_energy, tail_virial, tail_volume, vjump,
        b0, b2a, b2b, source,
    )
end

# Compute largest weighted boundary jump on `|r| = rmax` (both diagonal and off-diagonal links,
# mirroring `pair_table_jump`) for virial/pressure boundary validation.
function anisotropic_boundary_jump(
        dim::Int, rmax::Float64, core::Float64, taper::Bool, σ::Float64,
        x1_min::Float64, inv_dx1::Float64, n1::Int, x2_min::Float64, inv_dx2::Float64, n2::Int,
        u0::AbstractArray{Float64, 3}, level::Int,
    )
    taper && return 0.0
    max_jump = 0.0
    if dim == 2
        nsamp = 32
        nr_samp = max(n1, 16)
        for s in 0:(nsamp - 1)
            φ = π * s / nsamp
            cφ, sφ = cos(φ), sin(φ)
            u_edge = eval_bspline_2d(u0, level, (rmax * cφ - x1_min) * inv_dx1, (rmax * sφ - x2_min) * inv_dx2, n1, n2)
            for i in 0:(nr_samp - 1)
                ri = core + (rmax - core) * i / (nr_samp - 1)
                u_in = eval_bspline_2d(u0, level, (ri * cφ - x1_min) * inv_dx1, (ri * sφ - x2_min) * inv_dx2, n1, n2)
                j = abs(0.5 * (u_edge + u_in)) * exp(-(rmax - ri)^2 / (4.0 * σ))
                j > max_jump && (max_jump = j)
            end
        end
    else
        i_start = core > 0.0 ? 1 : 0
        for k in 0:(n2 - 1)
            u_edge = eval_bspline_2d(u0, level, Float64(n1 - 1), Float64(k), n1, n2)
            for i in i_start:(n1 - 1)
                ri = x1_min + i / inv_dx1
                u_in = eval_bspline_2d(u0, level, Float64(i), Float64(k), n1, n2)
                u_link = 0.5 * (u_edge + u_in)
                if core > 0.0
                    u_link += wall_log_weight((ri - core) * (rmax - core) / σ)
                end
                j = abs(u_link) * exp(-(rmax - ri)^2 / (4.0 * σ))
                j > max_jump && (max_jump = j)
            end
        end
    end
    return max_jump
end

# User-supplied single-τ table constructor.
function AnisotropicPairPropagator(
        u0_grid::AbstractMatrix{<:Real},
        du0_grid::AbstractMatrix{<:Real};
        dim::Integer,
        rmax::Real,
        τ::Real,
        λ::Real = 0.5,
        core::Real = 0.0,
        axis = (0.0, 0.0, 1.0),
        d2u0_grid::AbstractMatrix{<:Real} = zeros(Float64, size(u0_grid)),
        taper::Bool = false,
    )
    n1, n2 = size(u0_grid)
    u0_3 = reshape(Float64.(u0_grid), n1, n2, 1)
    du0_3 = reshape(Float64.(du0_grid), n1, n2, 1)
    d2u0_3 = reshape(Float64.(d2u0_grid), n1, n2, 1)
    return AnisotropicPairPropagator(u0_3, du0_3; dim, rmax, taus = Float64[Float64(τ)], λ, core, axis, d2u0_grid = d2u0_3, taper)
end

# User-supplied multi-τ table constructor.
function AnisotropicPairPropagator(
        u0_grid::AbstractArray{<:Real, 3},
        du0_grid::AbstractArray{<:Real, 3};
        dim::Integer,
        rmax::Real,
        taus::AbstractVector{<:Real},
        λ::Real = 0.5,
        core::Real = 0.0,
        axis = (0.0, 0.0, 1.0),
        d2u0_grid::AbstractArray{<:Real, 3} = zeros(Float64, size(u0_grid)),
        taper::Bool = false,
    )
    d = Int(dim)
    (d == 2 || d == 3) || throw(ArgumentError("AnisotropicPairPropagator supports dim = 2 or 3, got $dim"))
    n1, n2, nl = size(u0_grid)
    n1 >= 4 && n2 >= 4 || throw(ArgumentError("supplied table must have at least 4 nodes per axis, got ($n1, $n2)"))
    size(du0_grid) == (n1, n2, nl) && size(d2u0_grid) == (n1, n2, nl) ||
        throw(ArgumentError("u0, du0, and d2u0 tables must share the same shape"))
    length(taus) == nl && nl >= 1 || throw(ArgumentError("taus length $(length(taus)) must match third dimension $nl"))
    taus_f = Float64[Float64(t) for t in taus]
    for l in 1:nl
        0.0 < taus_f[l] < Inf || throw(ArgumentError("taus entries must be positive and finite, got $(taus_f[l])"))
        l > 1 && (taus_f[l] > taus_f[l - 1] || throw(ArgumentError("taus must be strictly increasing")))
    end
    0.0 < λ < Inf || throw(ArgumentError("λ must be positive and finite, got $λ"))
    0.0 <= core < rmax < Inf || throw(ArgumentError("core and rmax must satisfy 0 <= core < rmax < Inf"))
    unit_axis = normalize_axis(axis)

    u0_f = Float64.(u0_grid)
    du0_f = Float64.(du0_grid)
    d2u0_f = Float64.(d2u0_grid)
    all(isfinite, u0_f) && all(isfinite, du0_f) && all(isfinite, d2u0_f) ||
        throw(ArgumentError("supplied table entries must be finite"))

    u0_c = Array{Float64, 3}(undef, n1 + 2, n2 + 2, nl)
    du0_c = Array{Float64, 3}(undef, n1 + 2, n2 + 2, nl)
    d2u0_c = Array{Float64, 3}(undef, n1 + 2, n2 + 2, nl)
    for l in 1:nl
        u0_c[:, :, l] = fit_cubic_bspline_2d(view(u0_f, :, :, l))
        du0_c[:, :, l] = fit_cubic_bspline_2d(view(du0_f, :, :, l))
        d2u0_c[:, :, l] = fit_cubic_bspline_2d(view(d2u0_f, :, :, l))
    end
    if d == 2
        symmetrize_2d_spline!(u0_c)
        symmetrize_2d_spline!(du0_c)
        symmetrize_2d_spline!(d2u0_c)
    end
    empty3 = Array{Float64, 3}(undef, 0, 0, 0)
    rmax_f = Float64(rmax)
    core_f = Float64(core)
    λ_f = Float64(λ)
    if d == 2
        x1_min, inv_dx1 = -rmax_f, (n1 - 1) / (2.0 * rmax_f)
        x2_min, inv_dx2 = -rmax_f, (n2 - 1) / (2.0 * rmax_f)
    else
        x1_min, inv_dx1 = core_f, (n1 - 1) / (rmax_f - core_f)
        x2_min, inv_dx2 = 0.0, Float64(n2 - 1)
    end
    src = parameter_hash((d, rmax_f, core_f, unit_axis, taus_f, λ_f, taper, u0_f, du0_f, d2u0_f), name_hash("AnisotropicPairPropagator", UInt64(0)))
    return build_anisotropic_propagator(
        d, λ_f, core_f, rmax_f, taper, x1_min, inv_dx1, n1, x2_min, inv_dx2, n2,
        unit_axis, taus_f, 1,
        u0_c, du0_c, d2u0_c, empty3, empty3, empty3, empty3, empty3, empty3,
        false, 0.0, 0.0, 0.0, src,
    )
end

# ---------------------------------------------------------------------------------------
# Traits and metadata

is_anisotropic(::AnisotropicPairPropagator) = true
is_exact_propagator(::AnisotropicPairPropagator) = true
has_bead_terms(::AnisotropicPairPropagator) = false
has_pair_action_second_derivative(::AnisotropicPairPropagator) = true
has_strength_parameter(::AnisotropicPairPropagator) = true
# 2D hard-core tables have a finite-to-zero step discontinuity in exp(u) at |r| = core without
# a circular Dirichlet wall factor, so virial, centroid-virial, and pressure estimators omit the
# hard-disk surface term and are refused when `dim == 2 && core > 0`.
has_virial(U::AnisotropicPairPropagator) = !(U.dim == 2 && U.core > 0.0)
has_pair_action_virial(U::AnisotropicPairPropagator) = !(U.dim == 2 && U.core > 0.0)
has_pair_action_gradients(U::AnisotropicPairPropagator) = !(U.dim == 2 && U.core > 0.0)
box_moving_core_ratio(U::AnisotropicPairPropagator) = (U.dim == 2 && U.core > 0.0) ? Inf : 0.0
has_tail_correction(U::AnisotropicPairPropagator) = U.tail_volume > 0.0
@inline has_tau_table(::Type{<:AnisotropicPairPropagator}) = true
interaction_tail_energy(U::AnisotropicPairPropagator) = U.tail_energy
interaction_tail_virial(U::AnisotropicPairPropagator) = U.tail_virial
interaction_range(U::AnisotropicPairPropagator) = U.rmax
potential_range(U::AnisotropicPairPropagator) = U.rmax
core_radius(U::AnisotropicPairPropagator) = U.core
virial_boundary_jump(U::AnisotropicPairPropagator) = U.virial_jump
propagator_taus(U::AnisotropicPairPropagator) = U.taus

function tau_level(U::AnisotropicPairPropagator, τ::Real)
    τf = Float64(τ)
    0.0 < τf < Inf || throw(ArgumentError("τ must be positive and finite, got $τ"))
    l = find_tau_level(U.taus, τf)
    l > 0 && return l
    throw(ArgumentError("AnisotropicPairPropagator has no tabulated level at τ = $τf (it holds $(length(U.taus)) from $(first(U.taus)) to $(last(U.taus)))"))
end

function switch_tau_level(U::AnisotropicPairPropagator, l::Int)
    l == U.default_level && return U
    return build_anisotropic_propagator(
        U.dim, U.λ, U.core, U.rmax, U.taper,
        U.x1_min, U.inv_dx1, U.n1, U.x2_min, U.inv_dx2, U.n2,
        (U.nx, U.ny, U.nz), U.taus, l,
        U.u0, U.du0, U.d2u0, U.u2a, U.du2a, U.d2u2a, U.u2b, U.du2b, U.d2u2b,
        U.has_offdiag, U.tail_energy, U.tail_virial, U.tail_volume, U.source,
    )
end

function prepare_interaction(U::AnisotropicPairPropagator, dim::Int, τ::Float64, λ::Float64)
    dim == U.dim || throw(ArgumentError("AnisotropicPairPropagator was tabulated for dim = $(U.dim); the system has dim = $dim"))
    isapprox(λ, U.λ; rtol = 1.0e-12) ||
        throw(ArgumentError("AnisotropicPairPropagator was tabulated for λ = $(U.λ); the system has λ = $λ"))
    if isapprox(τ, U.τ; rtol = 1.0e-12)
        return U
    end
    l = find_tau_level(U.taus, τ)
    l > 0 && return switch_tau_level(U, l)
    throw(ArgumentError("AnisotropicPairPropagator was tabulated for $(length(U.taus)) levels from τ = $(first(U.taus)) to $(last(U.taus)); the system has τ = $τ"))
end

function prepare_interaction(U::AnisotropicPairPropagator, dim::Int, τ::Float64, λ::Float64, cell::Box)
    Up = prepare_interaction(U, dim, τ, λ)
    if Up.tail_volume > 0.0
        isapprox(volume(cell), Up.tail_volume; rtol = 1.0e-12) ||
            throw(ArgumentError("AnisotropicPairPropagator tail correction was prepared for the cell volume $(Up.tail_volume); the system has $(volume(cell))"))
    end
    return Up
end
prepare_interaction(U::AnisotropicPairPropagator, dim::Int, τ::Float64, λ::Float64, L::Float64) =
    prepare_interaction(U, dim, τ, λ, Box(Periodic(L); dim))

# ---------------------------------------------------------------------------------------
# Smooth radial C² quintic taper W(r) and its derivative W′(r)

@inline function radial_taper(r::Float64, a::Float64, rmax::Float64)
    r0 = a + PAIR_TAPER_FRAC * (rmax - a)
    r <= r0 && return 1.0, 0.0
    r >= rmax && return 0.0, 0.0
    inv_span = inv(rmax - r0)
    t = (r - r0) * inv_span
    w = 1.0 - t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    dw = -30.0 * t * t * (1.0 - t) * (1.0 - t) * inv_span
    return w, dw
end

# Symmetrize 2D B-spline control points under inversion (x, y) -> (-x, -y) so that
# canonical half-plane evaluation is bit-identical for r and -r and C² across x = 0.
function symmetrize_2d_spline!(C::Array{Float64, 3})
    m1, m2, nl = size(C)
    for l in 1:nl, j in 1:m2, i in 1:m1
        ip, jp = m1 + 1 - i, m2 + 1 - j
        if (j < jp) || (j == jp && i <= ip)
            v = 0.5 * (C[i, j, l] + C[ip, jp, l])
            C[i, j, l] = v
            C[ip, jp, l] = v
        end
    end
    return C
end

@inline function canonical_2d(rx::Float64, ry::Float64)
    flip = rx < 0.0 || (rx == 0.0 && ry < 0.0)
    return ifelse(flip, -rx, rx), ifelse(flip, -ry, ry), flip
end

# ---------------------------------------------------------------------------------------
# Coordinate maps and exact analytical evaluation (2D Cartesian & 3D Cylindrical)

@inline function map_point_coords(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, r::Float64)
    if U.dim == 2
        cx, cy, _ = canonical_2d(rx, ry)
        return (cx - U.x1_min) * U.inv_dx1, (cy - U.x2_min) * U.inv_dx2
    end
    zpar = rx * U.nx + ry * U.ny + rz * U.nz
    w = r > 0.0 ? clamp((zpar * zpar) / (r * r), 0.0, 1.0) : 0.0
    return (r - U.x1_min) * U.inv_dx1, (w - U.x2_min) * U.inv_dx2
end

# Convert 3D B-spline derivatives `(d1, d2)` into Cartesian gradient `(∂/∂x, ∂/∂y, ∂/∂z)`
# using precomputed `zpar = r·n̂`, `inv_r = 1/r`, `inv_rr = 1/r²`.
@inline function field_grad_3d(
        U::AnisotropicPairPropagator, d1::Float64, d2::Float64,
        rx::Float64, ry::Float64, rz::Float64, r::Float64,
        zpar::Float64, inv_r::Float64, inv_rr::Float64,
    )
    r <= 0.0 && return 0.0, 0.0, 0.0
    dv_dr = d1 * U.inv_dx1
    dv_dw = d2 * U.inv_dx2
    # ∇r = r / |r|, ∇w = (2 zpar / r²) (n̂ - (zpar / r²) r)
    c_r = dv_dr * inv_r - dv_dw * (2.0 * zpar * zpar * inv_rr * inv_rr)
    c_n = dv_dw * (2.0 * zpar * inv_rr)
    return c_r * rx + c_n * U.nx, c_r * ry + c_n * U.ny, c_r * rz + c_n * U.nz
end

# Evaluate one 2D/3D B-spline field (and optionally its τ-derivative sharing the same stencil)
# together with its 3D Cartesian gradient `(val, dval, ∂/∂x, ∂/∂y, ∂/∂z)`.
@inline function eval_field_and_grad(
        U::AnisotropicPairPropagator, C::AbstractArray{Float64, 3}, dC::AbstractArray{Float64, 3},
        level::Int, rx::Float64, ry::Float64, rz::Float64, r::Float64, ::Val{WithDeriv},
    ) where {WithDeriv}
    if U.dim == 2
        cx, cy, flip = canonical_2d(rx, ry)
        u1 = (cx - U.x1_min) * U.inv_dx1
        u2 = (cy - U.x2_min) * U.inv_dx2
        i, j, w1, dw1, w2, dw2, in1, in2 = bspline_2d_grad_stencil(u1, u2, U.n1, U.n2)
        v, d1, d2 = eval_bspline_2d_grad_stencil(C, level, i, j, w1, dw1, w2, dw2, in1, in2)
        dv = WithDeriv ? eval_bspline_2d_stencil(dC, level, i, j, w1, w2) : 0.0
        sgn = ifelse(flip, -1.0, 1.0)
        return v, dv, sgn * d1 * U.inv_dx1, sgn * d2 * U.inv_dx2, 0.0
    end
    zpar = rx * U.nx + ry * U.ny + rz * U.nz
    rr = r * r
    w = rr > 0.0 ? clamp((zpar * zpar) / rr, 0.0, 1.0) : 0.0
    u1 = (r - U.x1_min) * U.inv_dx1
    u2 = (w - U.x2_min) * U.inv_dx2
    i, j, w1, dw1, w2, dw2, in1, in2 = bspline_2d_grad_stencil(u1, u2, U.n1, U.n2)
    v, d1, d2 = eval_bspline_2d_grad_stencil(C, level, i, j, w1, dw1, w2, dw2, in1, in2)
    dv = WithDeriv ? eval_bspline_2d_stencil(dC, level, i, j, w1, w2) : 0.0
    inv_r = r > 0.0 ? inv(r) : 0.0
    gx, gy, gz = field_grad_3d(U, d1, d2, rx, ry, rz, r, zpar, inv_r, inv_r * inv_r)
    return v, dv, gx, gy, gz
end

# Evaluate both midpoint off-diagonal fields `(Ca, Cb)` (and optionally `(dCa, dCb)`) plus their
# Cartesian gradients using one shared coordinate map, B-spline stencil, and 3D Jacobian.
@inline function eval_pair_fields_and_grads(
        U::AnisotropicPairPropagator,
        Ca::AbstractArray{Float64, 3}, Cb::AbstractArray{Float64, 3},
        dCa::AbstractArray{Float64, 3}, dCb::AbstractArray{Float64, 3},
        level::Int, rx::Float64, ry::Float64, rz::Float64, r::Float64, ::Val{WithDeriv},
    ) where {WithDeriv}
    if U.dim == 2
        cx, cy, flip = canonical_2d(rx, ry)
        u1 = (cx - U.x1_min) * U.inv_dx1
        u2 = (cy - U.x2_min) * U.inv_dx2
        i, j, w1, dw1, w2, dw2, in1, in2 = bspline_2d_grad_stencil(u1, u2, U.n1, U.n2)
        va, da1, da2 = eval_bspline_2d_grad_stencil(Ca, level, i, j, w1, dw1, w2, dw2, in1, in2)
        vb, db1, db2 = eval_bspline_2d_grad_stencil(Cb, level, i, j, w1, dw1, w2, dw2, in1, in2)
        dva = WithDeriv ? eval_bspline_2d_stencil(dCa, level, i, j, w1, w2) : 0.0
        dvb = WithDeriv ? eval_bspline_2d_stencil(dCb, level, i, j, w1, w2) : 0.0
        sgn = ifelse(flip, -1.0, 1.0)
        return va, dva, sgn * da1 * U.inv_dx1, sgn * da2 * U.inv_dx2, 0.0,
            vb, dvb, sgn * db1 * U.inv_dx1, sgn * db2 * U.inv_dx2, 0.0
    end
    zpar = rx * U.nx + ry * U.ny + rz * U.nz
    rr = r * r
    w = rr > 0.0 ? clamp((zpar * zpar) / rr, 0.0, 1.0) : 0.0
    u1 = (r - U.x1_min) * U.inv_dx1
    u2 = (w - U.x2_min) * U.inv_dx2
    i, j, w1, dw1, w2, dw2, in1, in2 = bspline_2d_grad_stencil(u1, u2, U.n1, U.n2)
    va, da1, da2 = eval_bspline_2d_grad_stencil(Ca, level, i, j, w1, dw1, w2, dw2, in1, in2)
    vb, db1, db2 = eval_bspline_2d_grad_stencil(Cb, level, i, j, w1, dw1, w2, dw2, in1, in2)
    dva = WithDeriv ? eval_bspline_2d_stencil(dCa, level, i, j, w1, w2) : 0.0
    dvb = WithDeriv ? eval_bspline_2d_stencil(dCb, level, i, j, w1, w2) : 0.0
    inv_r = r > 0.0 ? inv(r) : 0.0
    inv_rr = inv_r * inv_r
    dax, day, daz = field_grad_3d(U, da1, da2, rx, ry, rz, r, zpar, inv_r, inv_rr)
    dbx, dby, dbz = field_grad_3d(U, db1, db2, rx, ry, rz, r, zpar, inv_r, inv_rr)
    return va, dva, dax, day, daz, vb, dvb, dbx, dby, dbz
end

@inline function link_offdiag_s2(U::AnisotropicPairPropagator, sx::Float64, sy::Float64, sz::Float64)
    if U.dim == 2
        return sx * sx, sy * sy
    end
    spar = sx * U.nx + sy * U.ny + sz * U.nz
    s2 = sx * sx + sy * sy + sz * sz
    spar2 = spar * spar
    return spar2, max(0.0, s2 - spar2)
end

@inline function anisotropic_level_sigma(U::AnisotropicPairPropagator, level::Int)
    return level == U.default_level ? U.σ : 2.0 * U.λ * U.taus[level]
end

@inline function anisotropic_spline_eval(
        U::AnisotropicPairPropagator, level::Int,
        C0::AbstractArray{Float64, 3}, C2a::AbstractArray{Float64, 3}, C2b::AbstractArray{Float64, 3},
        rx::Float64, ry::Float64, rz::Float64, r::Float64,
        rx′::Float64, ry′::Float64, rz′::Float64, r′::Float64,
    )
    u1, u2 = map_point_coords(U, rx, ry, rz, r)
    u1′, u2′ = map_point_coords(U, rx′, ry′, rz′, r′)
    val = 0.5 * (
        eval_bspline_2d(C0, level, u1, u2, U.n1, U.n2) +
            eval_bspline_2d(C0, level, u1′, u2′, U.n1, U.n2)
    )
    if U.has_offdiag
        qx = 0.5 * (rx + rx′)
        qy = 0.5 * (ry + ry′)
        qz = U.dim == 2 ? 0.0 : 0.5 * (rz + rz′)
        qr = U.dim == 2 ? 0.0 : sqrt(qx * qx + qy * qy + qz * qz)
        q1, q2 = map_point_coords(U, qx, qy, qz, qr)
        qi, qj, qw1, qw2 = bspline_2d_stencil(q1, q2, U.n1, U.n2)
        sa2, sb2 = link_offdiag_s2(U, rx′ - rx, ry′ - ry, U.dim == 2 ? 0.0 : (rz′ - rz))
        val += eval_bspline_2d_stencil(C2a, level, qi, qj, qw1, qw2) * sa2 +
            eval_bspline_2d_stencil(C2b, level, qi, qj, qw1, qw2) * sb2
    end
    return val
end

@inline function anisotropic_apply_taper(U::AnisotropicPairPropagator, r::Float64, r′::Float64, val::Float64)
    U.taper || return val
    w, _ = radial_taper(r, U.core, U.rmax)
    w′, _ = radial_taper(r′, U.core, U.rmax)
    return val * (w * w′)
end

@inline function anisotropic_pair_action_level(
        U::AnisotropicPairPropagator, level::Int,
        rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64,
    )
    rr = U.dim == 2 ? (rx * rx + ry * ry) : (rx * rx + ry * ry + rz * rz)
    rr′ = U.dim == 2 ? (rx′ * rx′ + ry′ * ry′) : (rx′ * rx′ + ry′ * ry′ + rz′ * rz′)
    U.core > 0.0 && (rr < U.core2 || rr′ < U.core2) && return -Inf
    (rr >= U.rmax2 || rr′ >= U.rmax2) && return 0.0
    need_r = U.dim != 2 || U.taper
    r = need_r ? sqrt(rr) : 0.0
    r′ = need_r ? sqrt(rr′) : 0.0
    val = anisotropic_spline_eval(U, level, U.u0, U.u2a, U.u2b, rx, ry, rz, r, rx′, ry′, rz′, r′)
    if U.core > 0.0 && U.dim == 3
        σl = anisotropic_level_sigma(U, level)
        x = (r - U.core) * (r′ - U.core) / σl
        x <= 0.0 && return -Inf
        val += wall_log_weight(x)
    end
    return anisotropic_apply_taper(U, r, r′, val)
end

@inline function anisotropic_pair_action_deriv_level(
        U::AnisotropicPairPropagator, level::Int,
        rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64,
    )
    rr = U.dim == 2 ? (rx * rx + ry * ry) : (rx * rx + ry * ry + rz * rz)
    rr′ = U.dim == 2 ? (rx′ * rx′ + ry′ * ry′) : (rx′ * rx′ + ry′ * ry′ + rz′ * rz′)
    U.core > 0.0 && (rr < U.core2 || rr′ < U.core2) && return 0.0
    (rr >= U.rmax2 || rr′ >= U.rmax2) && return 0.0
    need_r = U.dim != 2 || U.taper
    r = need_r ? sqrt(rr) : 0.0
    r′ = need_r ? sqrt(rr′) : 0.0
    dval = anisotropic_spline_eval(U, level, U.du0, U.du2a, U.du2b, rx, ry, rz, r, rx′, ry′, rz′, r′)
    if U.core > 0.0 && U.dim == 3
        σl = anisotropic_level_sigma(U, level)
        x = (r - U.core) * (r′ - U.core) / σl
        x <= 0.0 && return 0.0
        dval += 2.0 * U.λ / σl * wall_log_derivative(x)
    end
    return anisotropic_apply_taper(U, r, r′, dval)
end

@inline function anisotropic_pair_action_deriv2_level(
        U::AnisotropicPairPropagator, level::Int,
        rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64,
    )
    rr = U.dim == 2 ? (rx * rx + ry * ry) : (rx * rx + ry * ry + rz * rz)
    rr′ = U.dim == 2 ? (rx′ * rx′ + ry′ * ry′) : (rx′ * rx′ + ry′ * ry′ + rz′ * rz′)
    U.core > 0.0 && (rr < U.core2 || rr′ < U.core2) && return 0.0
    (rr >= U.rmax2 || rr′ >= U.rmax2) && return 0.0
    need_r = U.dim != 2 || U.taper
    r = need_r ? sqrt(rr) : 0.0
    r′ = need_r ? sqrt(rr′) : 0.0
    d2val = anisotropic_spline_eval(U, level, U.d2u0, U.d2u2a, U.d2u2b, rx, ry, rz, r, rx′, ry′, rz′, r′)
    if U.core > 0.0 && U.dim == 3
        σl = anisotropic_level_sigma(U, level)
        x = (r - U.core) * (r′ - U.core) / σl
        x <= 0.0 && return 0.0
        invτ = 2.0 * U.λ / σl
        d2val += (invτ * invτ) * (wall_log_second_operator(x) - wall_log_derivative(x))
    end
    return anisotropic_apply_taper(U, r, r′, d2val)
end

# Fused evaluation of `(u, du, gx, gy, gz, gx′, gy′, gz′)` at `level` (with `du` elided at
# compile time when `WithDeriv == false`), sharing coordinate maps, stencils, wall, and taper.
@inline function anisotropic_action_deriv_and_gradients_level(
        U::AnisotropicPairPropagator, level::Int,
        rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64,
        with_deriv::Val{WithDeriv},
    ) where {WithDeriv}
    rr = U.dim == 2 ? (rx * rx + ry * ry) : (rx * rx + ry * ry + rz * rz)
    rr′ = U.dim == 2 ? (rx′ * rx′ + ry′ * ry′) : (rx′ * rx′ + ry′ * ry′ + rz′ * rz′)
    U.core > 0.0 && (rr < U.core2 || rr′ < U.core2) && return -Inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    (rr >= U.rmax2 || rr′ >= U.rmax2) && return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    need_r = U.dim != 2 || U.taper
    r = need_r ? sqrt(rr) : 0.0
    r′ = need_r ? sqrt(rr′) : 0.0
    v0, dv0, g0x, g0y, g0z = eval_field_and_grad(U, U.u0, U.du0, level, rx, ry, rz, r, with_deriv)
    v0′, dv0′, g0x′, g0y′, g0z′ = eval_field_and_grad(U, U.u0, U.du0, level, rx′, ry′, rz′, r′, with_deriv)
    A = 0.5 * (v0 + v0′)
    dA = WithDeriv ? 0.5 * (dv0 + dv0′) : 0.0
    gx, gy, gz = 0.5 * g0x, 0.5 * g0y, 0.5 * g0z
    gx′, gy′, gz′ = 0.5 * g0x′, 0.5 * g0y′, 0.5 * g0z′
    if U.has_offdiag
        qx = 0.5 * (rx + rx′)
        qy = 0.5 * (ry + ry′)
        qz = U.dim == 2 ? 0.0 : 0.5 * (rz + rz′)
        qr = U.dim == 2 ? 0.0 : sqrt(qx * qx + qy * qy + qz * qz)
        sx = rx′ - rx
        sy = ry′ - ry
        sz = U.dim == 2 ? 0.0 : (rz′ - rz)
        va, dva, dax, day, daz, vb, dvb, dbx, dby, dbz =
            eval_pair_fields_and_grads(U, U.u2a, U.u2b, U.du2a, U.du2b, level, qx, qy, qz, qr, with_deriv)
        if U.dim == 2
            sa2, sb2 = sx * sx, sy * sy
            A += va * sa2 + vb * sb2
            WithDeriv && (dA += dva * sa2 + dvb * sb2)
            mqx = 0.5 * (dax * sa2 + dbx * sb2)
            mqy = 0.5 * (day * sa2 + dby * sb2)
            dsx = 2.0 * va * sx
            dsy = 2.0 * vb * sy
            gx += mqx - dsx
            gy += mqy - dsy
            gx′ += mqx + dsx
            gy′ += mqy + dsy
        else
            spar = sx * U.nx + sy * U.ny + sz * U.nz
            s2 = sx * sx + sy * sy + sz * sz
            sa2 = spar * spar
            sb2 = max(0.0, s2 - sa2)
            A += va * sa2 + vb * sb2
            WithDeriv && (dA += dva * sa2 + dvb * sb2)
            mqx = 0.5 * (dax * sa2 + dbx * sb2)
            mqy = 0.5 * (day * sa2 + dby * sb2)
            mqz = 0.5 * (daz * sa2 + dbz * sb2)
            sax, say, saz = spar * U.nx, spar * U.ny, spar * U.nz
            sbx, sby, sbz = sx - sax, sy - say, sz - saz
            dsx = 2.0 * (va * sax + vb * sbx)
            dsy = 2.0 * (va * say + vb * sby)
            dsz = 2.0 * (va * saz + vb * sbz)
            gx += mqx - dsx
            gy += mqy - dsy
            gz += mqz - dsz
            gx′ += mqx + dsx
            gy′ += mqy + dsy
            gz′ += mqz + dsz
        end
    end
    if U.core > 0.0 && U.dim == 3
        σl = anisotropic_level_sigma(U, level)
        x = (r - U.core) * (r′ - U.core) / σl
        x <= 0.0 && return -Inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        A += wall_log_weight(x)
        WithDeriv && (dA += 2.0 * U.λ / σl * wall_log_derivative(x))
        dwdx = exp(-x) / (-expm1(-x))
        cr = r > 0.0 ? (dwdx * (r′ - U.core) / (σl * r)) : 0.0
        cr′ = r′ > 0.0 ? (dwdx * (r - U.core) / (σl * r′)) : 0.0
        gx += cr * rx
        gy += cr * ry
        gz += cr * rz
        gx′ += cr′ * rx′
        gy′ += cr′ * ry′
        gz′ += cr′ * rz′
    end
    val = A
    dval = dA
    if U.taper
        w, dw = radial_taper(r, U.core, U.rmax)
        w′, dw′ = radial_taper(r′, U.core, U.rmax)
        ww′ = w * w′
        val = ww′ * A
        WithDeriv && (dval = dA * ww′)
        t_r = (dw != 0.0 && r > 0.0) ? (dw * w′ * A / r) : 0.0
        t_r′ = (dw′ != 0.0 && r′ > 0.0) ? (w * dw′ * A / r′) : 0.0
        gx = ww′ * gx + t_r * rx
        gy = ww′ * gy + t_r * ry
        gz = ww′ * gz + t_r * rz
        gx′ = ww′ * gx′ + t_r′ * rx′
        gy′ = ww′ * gy′ + t_r′ * ry′
        gz′ = ww′ * gz′ + t_r′ * rz′
    end
    return val, dval, gx, gy, gz, gx′, gy′, gz′
end

@inline function anisotropic_action_and_gradients_level(
        U::AnisotropicPairPropagator, level::Int,
        rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64,
    )
    val, _, gx, gy, gz, gx′, gy′, gz′ = anisotropic_action_deriv_and_gradients_level(
        U, level, rx, ry, rz, rx′, ry′, rz′, Val(false),
    )
    return val, gx, gy, gz, gx′, gy′, gz′
end

# ---------------------------------------------------------------------------------------
# Public interaction methods

@inline pair_action_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64) =
    anisotropic_pair_action_level(U, U.default_level, rx, ry, rz, rx′, ry′, rz′)

@inline pair_action_derivative_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64) =
    anisotropic_pair_action_deriv_level(U, U.default_level, rx, ry, rz, rx′, ry′, rz′)

@inline pair_action_second_derivative_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64) =
    anisotropic_pair_action_deriv2_level(U, U.default_level, rx, ry, rz, rx′, ry′, rz′)

@inline function pair_action_gradients_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64)
    _, gx, gy, gz, gx′, gy′, gz′ = anisotropic_action_and_gradients_level(U, U.default_level, rx, ry, rz, rx′, ry′, rz′)
    return gx, gy, gz, gx′, gy′, gz′
end

@inline function pair_action_derivative_and_gradients_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64)
    _, du, gx, gy, gz, gx′, gy′, gz′ = anisotropic_action_deriv_and_gradients_level(
        U, U.default_level, rx, ry, rz, rx′, ry′, rz′, Val(true),
    )
    return du, gx, gy, gz, gx′, gy′, gz′
end

@inline function pair_action_virial_vec(U::AnisotropicPairPropagator, rx::Float64, ry::Float64, rz::Float64, rx′::Float64, ry′::Float64, rz′::Float64, τ::Float64, λ::Float64)
    rr = U.dim == 2 ? (rx * rx + ry * ry) : (rx * rx + ry * ry + rz * rz)
    rr′ = U.dim == 2 ? (rx′ * rx′ + ry′ * ry′) : (rx′ * rx′ + ry′ * ry′ + rz′ * rz′)
    (rr >= U.rmax2 || rr′ >= U.rmax2) && return 0.0
    du, gx, gy, gz, gx′, gy′, gz′ = pair_action_derivative_and_gradients_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    rdotg = (rx * gx + ry * gy + rz * gz) + (rx′ * gx′ + ry′ * gy′ + rz′ * gz′)
    return -du - rdotg / (2.0 * τ)
end

# Diagonal effective potential `-u(r, r; τ) / τ` and its gradient for direct inspection.
@inline function bead_term_vec(U::AnisotropicPairPropagator, dx::Float64, dy::Float64, dz::Float64)
    u = anisotropic_pair_action_level(U, U.default_level, dx, dy, dz, dx, dy, dz)
    u == -Inf && return Inf
    return -u / U.τ
end

@inline function pair_value_and_gradient_vec(U::AnisotropicPairPropagator, dx::Float64, dy::Float64, dz::Float64)
    u, gx, gy, gz, gx′, gy′, gz′ = anisotropic_action_and_gradients_level(U, U.default_level, dx, dy, dz, dx, dy, dz)
    u == -Inf && return (Inf, 0.0, 0.0, 0.0)
    invτ = inv(U.τ)
    return (-u * invτ, -(gx + gx′) * invτ, -(gy + gy′) * invτ, -(gz + gz′) * invτ)
end

# Vector multi-τ queries.
function pair_action_at_tau(
        U::AnisotropicPairPropagator,
        rx::Real, ry::Real, rz::Real, rx′::Real, ry′::Real, rz′::Real,
        τ::Real, λ::Real,
    )
    isapprox(Float64(λ), U.λ; rtol = 1.0e-12) ||
        throw(ArgumentError("AnisotropicPairPropagator was tabulated for λ = $(U.λ), got λ = $λ"))
    l = tau_level(U, τ)
    return anisotropic_pair_action_level(U, l, Float64(rx), Float64(ry), Float64(rz), Float64(rx′), Float64(ry′), Float64(rz′))
end

function pair_action_derivative_at_tau(
        U::AnisotropicPairPropagator,
        rx::Real, ry::Real, rz::Real, rx′::Real, ry′::Real, rz′::Real,
        τ::Real, λ::Real,
    )
    isapprox(Float64(λ), U.λ; rtol = 1.0e-12) ||
        throw(ArgumentError("AnisotropicPairPropagator was tabulated for λ = $(U.λ), got λ = $λ"))
    l = tau_level(U, τ)
    return anisotropic_pair_action_deriv_level(U, l, Float64(rx), Float64(ry), Float64(rz), Float64(rx′), Float64(ry′), Float64(rz′))
end

# Tuple overloads for ergonomic vector queries.
pair_action(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_vec(U, Float64(r[1]), Float64(r[2]), Float64(r[3]), Float64(r′[1]), Float64(r′[2]), Float64(r′[3]), Float64(τ), Float64(λ))
pair_action_derivative(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_derivative_vec(U, Float64(r[1]), Float64(r[2]), Float64(r[3]), Float64(r′[1]), Float64(r′[2]), Float64(r′[3]), Float64(τ), Float64(λ))
pair_action_virial(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_virial_vec(U, Float64(r[1]), Float64(r[2]), Float64(r[3]), Float64(r′[1]), Float64(r′[2]), Float64(r′[3]), Float64(τ), Float64(λ))
pair_action_gradients(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_gradients_vec(U, Float64(r[1]), Float64(r[2]), Float64(r[3]), Float64(r′[1]), Float64(r′[2]), Float64(r′[3]), Float64(τ), Float64(λ))
pair_action_at_tau(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_at_tau(U, r[1], r[2], r[3], r′[1], r′[2], r′[3], τ, λ)
pair_action_derivative_at_tau(U::AnisotropicPairPropagator, r::NTuple{3, Real}, r′::NTuple{3, Real}, τ::Real, λ::Real) =
    pair_action_derivative_at_tau(U, r[1], r[2], r[3], r′[1], r′[2], r′[3], τ, λ)

bead_term(::AnisotropicPairPropagator, rr) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; use pair_action_vec or bead_term_vec(U, dx, dy, dz)"))
pair_action(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; use pair_action_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ) or pair_action(U, r, r′, τ, λ)"))
pair_action_derivative(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; use pair_action_derivative_vec or pair_action_derivative(U, r, r′, τ, λ)"))
pair_action_parameter_derivative(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; scalar pair_action_parameter_derivative is not defined"))
pair_action_mixed_derivative(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; scalar pair_action_mixed_derivative is not defined"))
pair_action_virial_parameter_derivative(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; scalar pair_action_virial_parameter_derivative is not defined"))
pair_action_virial(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; use pair_action_virial_vec or pair_action_virial(U, r, r′, τ, λ)"))
pair_action_gradients(::AnisotropicPairPropagator, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("AnisotropicPairPropagator is anisotropic; use pair_action_gradients_vec or pair_action_gradients(U, r, r′, τ, λ)"))

# ---------------------------------------------------------------------------------------
# Anisotropic analytical tail integrals (2D and 3D)

# Orthogonal unit vector e_perp perpendicular to unit vector n̂ = (nx, ny, nz).
function perpendicular_unit(nx::Float64, ny::Float64, nz::Float64)
    if abs(nx) < 0.9
        ex, ey, ez = 0.0, -nz, ny
    else
        ex, ey, ez = -nz, 0.0, nx
    end
    nrm = sqrt(ex * ex + ey * ey + ez * ez)
    return ex / nrm, ey / nrm, ez / nrm
end

# Deterministic pure-Julia symmetric eigensolver (EISPACK `tred2` Householder reduction +
# `tql2` implicit QL with Wilkinson shift) returning `(; values, vectors)` sorted ascending.
# Avoids OpenBLAS/LAPACK `dsyevr` so prepared pair tables are bit-identical across CPU
# microarchitectures (AVX2, AVX-512, ARM) and free of BLAS/LAPACK runtime dependencies.
function symmetric_eigen(A::Matrix{Float64})
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("symmetric_eigen requires a square matrix"))
    n == 0 && return (; values = Float64[], vectors = Matrix{Float64}(undef, 0, 0))
    Z = copy(A)
    d = Vector{Float64}(undef, n)
    e = zeros(Float64, n)
    if n == 1
        d[1] = Z[1, 1]
        Z[1, 1] = 1.0
        return (; values = d, vectors = Z)
    end

    # 1. Householder tridiagonalisation (`tred2`), reading lower triangle of symmetric Z.
    # bounds: all indices lie in 1:n; Z is n × n and d, e have length n.
    @inbounds for i in n:-1:2
        l = i - 1
        h = 0.0
        scale = 0.0
        if l > 1
            for k in 1:l
                scale += abs(Z[i, k])
            end
            if scale == 0.0
                e[i] = Z[i, l]
            else
                inv_scale = inv(scale)
                for k in 1:l
                    z = Z[i, k] * inv_scale
                    Z[i, k] = z
                    h += z * z
                end
                f = Z[i, l]
                g = f >= 0.0 ? -sqrt(h) : sqrt(h)
                e[i] = scale * g
                h -= f * g
                Z[i, l] = f - g
                f = 0.0
                for j in 1:l
                    Z[j, i] = Z[i, j] / h
                    g = 0.0
                    for k in 1:j
                        g += Z[j, k] * Z[i, k]
                    end
                    for k in (j + 1):l
                        g += Z[k, j] * Z[i, k]
                    end
                    e[j] = g / h
                    f += e[j] * Z[i, j]
                end
                hh = f / (h + h)
                for j in 1:l
                    f = Z[i, j]
                    g = e[j] - hh * f
                    e[j] = g
                    for k in 1:j
                        Z[j, k] -= f * e[k] + g * Z[i, k]
                    end
                end
            end
        else
            e[i] = Z[i, l]
        end
        d[i] = h
    end
    @inbounds begin
        # bounds: n >= 2; Z is n × n and d, e have length n.
        d[1] = 0.0
        e[1] = 0.0
        for i in 1:n
            l = i - 1
            if d[i] != 0.0
                for j in 1:l
                    g = 0.0
                    for k in 1:l
                        g += Z[i, k] * Z[k, j]
                    end
                    for k in 1:l
                        Z[k, j] -= g * Z[k, i]
                    end
                end
            end
            d[i] = Z[i, i]
            Z[i, i] = 1.0
            for j in 1:l
                Z[i, j] = 0.0
                Z[j, i] = 0.0
            end
        end
    end

    # 2. Implicit QL algorithm with Wilkinson shift (`tql2`).
    @inbounds begin
        # bounds: all indices lie in 1:n; Z is n × n and d, e have length n.
        for i in 2:n
            e[i - 1] = e[i]
        end
        e[n] = 0.0
        f = 0.0
        tst1 = 0.0
        eps_tol = eps(Float64)
        for l in 1:n
            tst1 = max(tst1, abs(d[l]) + abs(e[l]))
            m = l
            while m < n
                abs(e[m]) <= eps_tol * tst1 && break
                m += 1
            end
            if m != l
                iter = 0
                while true
                    iter += 1
                    iter <= 100 || throw(ErrorException("symmetric_eigen QL iteration failed to converge"))
                    g = d[l]
                    p = (d[l + 1] - g) / (2.0 * e[l])
                    r = hypot(p, 1.0)
                    sr = p >= 0.0 ? r : -r
                    d[l] = e[l] / (p + sr)
                    d[l + 1] = e[l] * (p + sr)
                    dl1 = d[l + 1]
                    h = g - d[l]
                    for i in (l + 2):n
                        d[i] -= h
                    end
                    f += h

                    p = d[m]
                    c = 1.0
                    c2 = 1.0
                    c3 = 1.0
                    el1 = e[l + 1]
                    s = 0.0
                    s2 = 0.0
                    for i in (m - 1):-1:l
                        c3 = c2
                        c2 = c
                        s2 = s
                        g = c * e[i]
                        h = c * p
                        r = hypot(p, e[i])
                        if r == 0.0
                            e[i + 1] = 0.0
                            c = 1.0
                            s = 0.0
                            p = d[i]
                            d[i + 1] = h
                        else
                            e[i + 1] = s * r
                            s = e[i] / r
                            c = p / r
                            p = c * d[i] - s * g
                            d[i + 1] = h + s * (c * g + s * d[i])
                            for k in 1:n
                                hk = Z[k, i + 1]
                                Z[k, i + 1] = s * Z[k, i] + c * hk
                                Z[k, i] = c * Z[k, i] - s * hk
                            end
                        end
                    end
                    p = -s * s2 * c3 * el1 * e[l] / dl1
                    e[l] = s * p
                    d[l] = c * p
                    abs(e[l]) <= eps_tol * tst1 && break
                end
            end
            d[l] += f
        end

        # Sort eigenvalues ascending to match `LinearAlgebra.eigen(Symmetric(A))`.
        for i in 1:(n - 1)
            k_min = i
            p = d[i]
            for j in (i + 1):n
                if d[j] < p
                    k_min = j
                    p = d[j]
                end
            end
            if k_min != i
                d[k_min] = d[i]
                d[i] = p
                for r in 1:n
                    t = Z[r, i]
                    Z[r, i] = Z[r, k_min]
                    Z[r, k_min] = t
                end
            end
        end
    end
    return (; values = d, vectors = Z)
end

# Gauss-Legendre nodes and weights on [0, 1] via Golub-Welsch for the positive half of a
# symmetric `2 * nq`-point rule on [-1, 1] (integrates even polynomials up to degree 4*nq - 2).
function gauss_legendre_half(nq::Int)
    m = 2 * nq
    J = zeros(Float64, m, m)
    for k in 1:(m - 1)
        b = k / sqrt(4.0 * k * k - 1.0)
        J[k, k + 1] = b
        J[k + 1, k] = b
    end
    F = symmetric_eigen(J)
    nodes = Vector{Float64}(undef, nq)
    weights = Vector{Float64}(undef, nq)
    idx = 0
    for k in 1:m
        if F.values[k] > 0.0
            idx += 1
            nodes[idx] = F.values[k]
            weights[idx] = 2.0 * F.vectors[1, k]^2
        end
    end
    return nodes, weights
end

# Radial decay check, Gauss-Kronrod integration (`t = rmax / r`), and divergence-theorem
# virial `I_W = -dim * I_U - rmax^dim * shell_int(rmax)` for an angular shell integral `shell_int(r)`.
function anisotropic_radial_tail_integrals(shell_int::F, rmax::Float64, dim::Int) where {F}
    v_edge_int = shell_int(rmax)
    r_far = 1.0e4 * rmax
    f_far = abs(shell_int(r_far)) * r_far^dim
    f_far2 = abs(shell_int(10.0 * r_far)) * (10.0 * r_far)^dim
    scale_check = max(abs(v_edge_int) * rmax^dim, 1.0)
    (f_far <= 1.0e-3 * scale_check && (f_far <= 1.0e-30 || f_far2 <= 0.5 * f_far)) ||
        throw(ArgumentError("$(dim)D anisotropic tail integral does not converge beyond rmax = $rmax"))
    I_U_raw, _ = quadgk(t -> t == 0.0 ? 0.0 : shell_int(rmax / t) / t^(dim + 1), 0.0, 1.0; rtol = 1.0e-11, atol = 1.0e-14)
    rmax_d = rmax^dim
    I_U = rmax_d * I_U_raw
    I_W = -Float64(dim) * I_U - rmax_d * v_edge_int
    return I_U, I_W
end

# Homogeneous tail integrals beyond `rmax` for an anisotropic pair potential `V`:
#   I_U = ∫_{|r| > rmax} V(r) d^d r,
#   I_W = ∫_{|r| > rmax} (r · ∇V(r)) d^d r = -d I_U - rmax^d ∮ V(rmax r̂) dΩ.
function anisotropic_tail_integrals(V::AbstractAnisotropicPairPotential, rmax::Float64, dim::Int, axis::NTuple{3, Float64})
    (dim == 2 || dim == 3) || throw(ArgumentError("anisotropic tail correction needs dim = 2 or 3, got $dim"))
    0.0 < rmax < Inf || throw(ArgumentError("rmax must be positive and finite, got $rmax"))
    if dim == 2
        nφ = 32
        dφ = π / nφ
        # Even V(-r) = V(r): integrate φ ∈ [0, π) and multiply by 2.
        ang_avg(r) = begin
            acc = 0.0
            for k in 0:(nφ - 1)
                φ = k * dφ
                v = anisotropic_pair_potential(V, r * cos(φ), r * sin(φ), 0.0)
                isfinite(v) || throw(ArgumentError("anisotropic pair potential must be finite beyond rmax, got $v at r = $r"))
                acc += v
            end
            2.0 * dφ * acc
        end
        return anisotropic_radial_tail_integrals(ang_avg, rmax, 2)
    end
    nx, ny, nz = axis
    ex, ey, ez = perpendicular_unit(nx, ny, nz)
    μs, ws = gauss_legendre_half(16)
    ang_avg_3d(r) = begin
        acc = 0.0
        for k in eachindex(μs)
            μ = μs[k]
            s = sqrt(max(0.0, 1.0 - μ * μ))
            v = anisotropic_pair_potential(V, r * (s * ex + μ * nx), r * (s * ey + μ * ny), r * (s * ez + μ * nz))
            isfinite(v) || throw(ArgumentError("anisotropic pair potential must be finite beyond rmax, got $v at r = $r"))
            acc += ws[k] * v
        end
        4π * acc
    end
    return anisotropic_radial_tail_integrals(ang_avg_3d, rmax, 3)
end

# ---------------------------------------------------------------------------------------
# Exact 1D Sine-DVR kinetic matrix and free propagator

# Sine-DVR on `N` interior nodes with spacing `h` and Dirichlet walls at `0` and `(N + 1) h`.
function sine_dvr_kinetic(N::Int, h::Float64, λ::Float64)
    pref = sqrt(2.0 / (N + 1))
    Φ = Matrix{Float64}(undef, N, N)
    E = Vector{Float64}(undef, N)
    L_box = (N + 1) * h
    for k in 1:N
        E[k] = 2.0 * λ * (π * k / L_box)^2
        for p in 1:N
            Φ[p, k] = pref * sin(π * k * p / (N + 1))
        end
    end
    T = Matrix{Float64}(undef, N, N)
    for j in 1:N, i in 1:j
        acc = 0.0
        for k in 1:N
            acc += Φ[i, k] * E[k] * Φ[j, k]
        end
        T[i, j] = acc
        T[j, i] = acc
    end
    return T, Φ, E
end

# Free 1D Sine-DVR propagator and its τ-derivatives at `(p, q)` for time step `τ`.
function sine_dvr_free_1d(Φ::Matrix{Float64}, E::Vector{Float64}, p::Int, q::Int, τ::Float64)
    r0, dr0, d2r0 = 0.0, 0.0, 0.0
    for k in eachindex(E)
        ek = E[k]
        w = Φ[p, k] * Φ[q, k] * exp(-τ * ek)
        r0 += w
        dr0 -= ek * w
        d2r0 += ek * ek * w
    end
    return r0, dr0, d2r0
end

# Convert `(ρ, ∂_τ ρ, ∂²_τ ρ)` and free `(ρ₀, ∂_τ ρ₀, ∂²_τ ρ₀)` to `(u, ∂_τ u, ∂²_τ u)` with ACTION_FLOOR.
@inline function spectral_log_ratio(ρ::Float64, dρ::Float64, d2ρ::Float64, ρ0::Float64, dρ0::Float64, d2ρ0::Float64)
    (ρ0 > 0.0 && ρ > ρ0 * exp(ACTION_FLOOR)) || return ACTION_FLOOR, 0.0, 0.0
    u = log(ρ / ρ0)
    r1 = dρ / ρ
    r01 = dρ0 / ρ0
    du = r1 - r01
    d2u = (d2ρ / ρ - r1 * r1) - (d2ρ0 / ρ0 - r01 * r01)
    return u, du, d2u
end

# Smooth discrete harmonic infill for inactive core nodes (`!valid[i, j]`) in 2D before
# fitting a global cubic B-spline, eliminating Gibbs ringing across the excluded disk `r < a`.
function harmonic_infill_2d!(A::Matrix{Float64}, valid::BitMatrix)
    all(valid) && return A
    n1, n2 = size(A)
    # Initialize invalid nodes to the mean of valid boundary neighbors (or all valid nodes).
    s, c = 0.0, 0
    for j in 1:n2, i in 1:n1
        valid[i, j] || continue
        near_hole = (i > 1 && !valid[i - 1, j]) || (i < n1 && !valid[i + 1, j]) ||
            (j > 1 && !valid[i, j - 1]) || (j < n2 && !valid[i, j + 1])
        if near_hole
            s += A[i, j]
            c += 1
        end
    end
    if c == 0
        for j in 1:n2, i in 1:n1
            if valid[i, j]
                s += A[i, j]
                c += 1
            end
        end
    end
    fill_val = c > 0 ? s / c : 0.0
    for j in 1:n2, i in 1:n1
        valid[i, j] || (A[i, j] = fill_val)
    end
    for _ in 1:100
        max_diff = 0.0
        for j in 1:n2, i in 1:n1
            valid[i, j] && continue
            acc, cnt = 0.0, 0
            if i > 1
                acc += A[i - 1, j]; cnt += 1
            end
            if i < n1
                acc += A[i + 1, j]; cnt += 1
            end
            if j > 1
                acc += A[i, j - 1]; cnt += 1
            end
            if j < n2
                acc += A[i, j + 1]; cnt += 1
            end
            new_v = acc / cnt
            d = abs(new_v - A[i, j])
            d > max_diff && (max_diff = d)
            A[i, j] = new_v
        end
        max_diff <= 1.0e-12 && break
    end
    return A
end

# ---------------------------------------------------------------------------------------
# 2D Exact Spectral Two-Body Propagator (Cartesian Sine-DVR with inversion parity splitting)

function build_anisotropic_2d_tables(U::AnisotropicPairInteraction, taus::Vector{Float64}, λ::Float64)
    V = U.potential
    a = core_radius(V)
    rmax = U.rmax
    n = U.ngrid
    h = 2.0 * rmax / (n - 1)
    σ_max = 2.0 * λ * taus[end]
    # Pad beyond rmax by 4√σ_max (at least 2 grid points so neighbor off-diagonal points exist).
    npad = max(2, ceil(Int, 4.0 * sqrt(σ_max) / h))
    N = n + 2 * npad
    # Coordinates x_p = -rmax + (p - 1 - npad) * h, so table node i ∈ 1:n sits at p = i + npad.
    xs = [-rmax + (p - 1 - npad) * h for p in 1:N]

    # Validate inversion symmetry and sample V cut off at |r| <= rmax (hard core capped cleanly).
    vcap = 60.0 / taus[1]
    Vgrid = zeros(Float64, N, N)
    active = trues(N, N)
    for j in 1:N, i in 1:N
        x, y = xs[i], xs[j]
        r2 = x * x + y * y
        if a > 0.0 && r2 < a * a
            active[i, j] = false
            continue
        end
        r2 <= rmax * rmax || continue
        v = anisotropic_pair_potential(V, x, y, 0.0)
        isfinite(v) || throw(ArgumentError("2D anisotropic pair potential must be finite above core radius, got $v at ($x, $y)"))
        # Verify inversion symmetry V(-x, -y) == V(x, y)
        v_neg = anisotropic_pair_potential(V, -x, -y, 0.0)
        abs(v - v_neg) <= 1.0e-8 * max(abs(v), 1.0) ||
            throw(ArgumentError("anisotropic pair potential must be inversion-symmetric, V(-r) == V(r): got V($x, $y) = $v vs V($(-x), $(-y)) = $v_neg"))
        Vgrid[i, j] = min(v, vcap)
    end

    T1, Φ1, E1 = sine_dvr_kinetic(N, h, λ)

    # Parity-split active grid points under (i, j) ↔ (N + 1 - i, N + 1 - j).
    # Each pair {(i,j), (i',j')} with (i,j) < (i',j') gives one even (+) and one odd (-) basis state;
    # the fixed centre point (if N is odd and active) belongs to the even sector alone.
    even_pairs = Tuple{Int, Int, Bool}[]   # (lin_idx, partner_lin_idx, is_center)
    odd_pairs = Tuple{Int, Int}[]
    lin(i, j) = (j - 1) * N + i
    for j in 1:N, i in 1:N
        active[i, j] || continue
        ip, jp = N + 1 - i, N + 1 - j
        k1 = lin(i, j)
        k2 = lin(ip, jp)
        if k1 == k2
            push!(even_pairs, (k1, k1, true))
        elseif k1 < k2
            push!(even_pairs, (k1, k2, false))
            push!(odd_pairs, (k1, k2))
        end
    end

    # Assemble even and odd parity Hamiltonians.
    ne = length(even_pairs)
    no = length(odd_pairs)
    He = zeros(Float64, ne, ne)
    for b in 1:ne
        k1b, k2b, cb = even_pairs[b]
        ib, jb = mod1(k1b, N), (k1b - 1) ÷ N + 1
        He[b, b] += Vgrid[ib, jb]
        ib2, jb2 = mod1(k2b, N), (k2b - 1) ÷ N + 1
        for a_idx in 1:b
            k1a, k2a, ca = even_pairs[a_idx]
            ia, ja = mod1(k1a, N), (k1a - 1) ÷ N + 1
            t11 = (ja == jb ? T1[ia, ib] : 0.0) + (ia == ib ? T1[ja, jb] : 0.0)
            if ca && cb
                val = t11
            elseif ca
                t12 = (ja == jb2 ? T1[ia, ib2] : 0.0) + (ia == ib2 ? T1[ja, jb2] : 0.0)
                val = (t11 + t12) * inv(sqrt(2.0))
            elseif cb
                ia2, ja2 = mod1(k2a, N), (k2a - 1) ÷ N + 1
                t21 = (ja2 == jb ? T1[ia2, ib] : 0.0) + (ia2 == ib ? T1[ja2, jb] : 0.0)
                val = (t11 + t21) * inv(sqrt(2.0))
            else
                t12 = (ja == jb2 ? T1[ia, ib2] : 0.0) + (ia == ib2 ? T1[ja, jb2] : 0.0)
                val = t11 + t12
            end
            He[a_idx, b] += val
            a_idx < b && (He[b, a_idx] = He[a_idx, b])
        end
    end

    Ho = zeros(Float64, no, no)
    for b in 1:no
        k1b, k2b = odd_pairs[b]
        ib, jb = mod1(k1b, N), (k1b - 1) ÷ N + 1
        ib2, jb2 = mod1(k2b, N), (k2b - 1) ÷ N + 1
        Ho[b, b] += Vgrid[ib, jb]
        for a_idx in 1:b
            k1a, _ = odd_pairs[a_idx]
            ia, ja = mod1(k1a, N), (k1a - 1) ÷ N + 1
            t11 = (ja == jb ? T1[ia, ib] : 0.0) + (ia == ib ? T1[ja, jb] : 0.0)
            t12 = (ja == jb2 ? T1[ia, ib2] : 0.0) + (ia == ib2 ? T1[ja, jb2] : 0.0)
            val = t11 - t12
            Ho[a_idx, b] += val
            a_idx < b && (Ho[b, a_idx] = Ho[a_idx, b])
        end
    end

    F_even = symmetric_eigen(He)
    F_odd = symmetric_eigen(Ho)

    # Map each grid point (i, j) to its parity representation: (even_idx, even_weight, odd_idx, odd_weight).
    e_idx = zeros(Int, N, N)
    e_wt = zeros(Float64, N, N)
    o_idx = zeros(Int, N, N)
    o_wt = zeros(Float64, N, N)
    inv_s2 = inv(sqrt(2.0))
    for (idx, (k1, k2, is_c)) in enumerate(even_pairs)
        i1, j1 = mod1(k1, N), (k1 - 1) ÷ N + 1
        if is_c
            e_idx[i1, j1] = idx
            e_wt[i1, j1] = 1.0
        else
            i2, j2 = mod1(k2, N), (k2 - 1) ÷ N + 1
            e_idx[i1, j1] = idx
            e_wt[i1, j1] = inv_s2
            e_idx[i2, j2] = idx
            e_wt[i2, j2] = inv_s2
        end
    end
    for (idx, (k1, k2)) in enumerate(odd_pairs)
        i1, j1 = mod1(k1, N), (k1 - 1) ÷ N + 1
        i2, j2 = mod1(k2, N), (k2 - 1) ÷ N + 1
        o_idx[i1, j1] = idx
        o_wt[i1, j1] = inv_s2
        o_idx[i2, j2] = idx
        o_wt[i2, j2] = -inv_s2
    end

    nlevels = length(taus)
    u0_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    du0_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    d2u0_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    u2a_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    du2a_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    d2u2a_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    u2b_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    du2b_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)
    d2u2b_c = Array{Float64, 3}(undef, n + 2, n + 2, nlevels)

    # Helper to evaluate exact spectral ρ, ∂_τ ρ, ∂²_τ ρ between active points (i1, j1) and (i2, j2).
    eval_rho(i1, j1, i2, j2, exp_e, dexp_e, d2exp_e, exp_o, dexp_o, d2exp_o) = begin
        ρ, dρ, d2ρ = 0.0, 0.0, 0.0
        ei1, ei2 = e_idx[i1, j1], e_idx[i2, j2]
        if ei1 > 0 && ei2 > 0
            we = e_wt[i1, j1] * e_wt[i2, j2]
            @inbounds for m in 1:ne # bounds: F_even.vectors is ne × ne, exp_e has length ne
                prod = we * F_even.vectors[ei1, m] * F_even.vectors[ei2, m]
                ρ += prod * exp_e[m]
                dρ += prod * dexp_e[m]
                d2ρ += prod * d2exp_e[m]
            end
        end
        oi1, oi2 = o_idx[i1, j1], o_idx[i2, j2]
        if oi1 > 0 && oi2 > 0
            wo = o_wt[i1, j1] * o_wt[i2, j2]
            @inbounds for m in 1:no # bounds: F_odd.vectors is no × no, exp_o has length no
                prod = wo * F_odd.vectors[oi1, m] * F_odd.vectors[oi2, m]
                ρ += prod * exp_o[m]
                dρ += prod * dexp_o[m]
                d2ρ += prod * d2exp_o[m]
            end
        end
        return ρ, dρ, d2ρ
    end

    # Evaluate all τ levels from the ONE eigendecomposition (F_even, F_odd).
    inv_4h2 = inv(4.0 * h * h)
    for l in 1:nlevels
        τl = taus[l]
        σl = 2.0 * λ * τl
        u2_cap = inv(8.0 * σl)
        exp_e = [exp(-τl * F_even.values[m]) for m in 1:ne]
        dexp_e = [-F_even.values[m] * exp_e[m] for m in 1:ne]
        d2exp_e = [F_even.values[m]^2 * exp_e[m] for m in 1:ne]
        exp_o = [exp(-τl * F_odd.values[m]) for m in 1:no]
        dexp_o = [-F_odd.values[m] * exp_o[m] for m in 1:no]
        d2exp_o = [F_odd.values[m]^2 * exp_o[m] for m in 1:no]

        # Precompute 1D free diagonal and step-2 elements on the DVR grid.
        f0_diag = [sine_dvr_free_1d(Φ1, E1, p, p, τl) for p in 1:N]
        f0_step = [sine_dvr_free_1d(Φ1, E1, p - 1, p + 1, τl) for p in 2:(N - 1)]

        # Diagonal u₀ on extended (n + 2) × (n + 2) subgrid covering [npad : npad + n + 1]
        # so off-diagonal differences at table edges are immediately available.
        u0_ext = fill(ACTION_FLOOR, n + 2, n + 2)
        du0_ext = zeros(Float64, n + 2, n + 2)
        d2u0_ext = zeros(Float64, n + 2, n + 2)
        for j in 0:(n + 1), i in 0:(n + 1)
            pi, pj = i + npad, j + npad
            active[pi, pj] || continue
            ρ, dρ, d2ρ = eval_rho(pi, pj, pi, pj, exp_e, dexp_e, d2exp_e, exp_o, dexp_o, d2exp_o)
            rx0, drx0, d2rx0 = f0_diag[pi]
            ry0, dry0, d2ry0 = f0_diag[pj]
            ρ0 = rx0 * ry0
            dρ0 = drx0 * ry0 + rx0 * dry0
            d2ρ0 = d2rx0 * ry0 + 2.0 * drx0 * dry0 + rx0 * d2ry0
            u0_ext[i + 1, j + 1], du0_ext[i + 1, j + 1], d2u0_ext[i + 1, j + 1] =
                spectral_log_ratio(ρ, dρ, d2ρ, ρ0, dρ0, d2ρ0)
        end

        u0_mat = u0_ext[2:(n + 1), 2:(n + 1)]
        du0_mat = du0_ext[2:(n + 1), 2:(n + 1)]
        d2u0_mat = d2u0_ext[2:(n + 1), 2:(n + 1)]
        valid_u0 = BitMatrix(undef, n, n)
        for j in 1:n, i in 1:n
            valid_u0[i, j] = active[i + npad, j + npad] && u0_mat[i, j] > ACTION_FLOOR
        end
        u2x_mat = zeros(Float64, n, n)
        du2x_mat = zeros(Float64, n, n)
        d2u2x_mat = zeros(Float64, n, n)
        u2y_mat = zeros(Float64, n, n)
        du2y_mat = zeros(Float64, n, n)
        d2u2y_mat = zeros(Float64, n, n)
        valid_u2x = falses(n, n)
        valid_u2y = falses(n, n)

        for j in 1:n, i in 1:n
            pi, pj = i + npad, j + npad
            # Off-diagonal x step: (pi - 1, pj) -> (pi + 1, pj)
            if active[pi - 1, pj] && active[pi + 1, pj]
                ρ, dρ, d2ρ = eval_rho(pi - 1, pj, pi + 1, pj, exp_e, dexp_e, d2exp_e, exp_o, dexp_o, d2exp_o)
                rx0, drx0, d2rx0 = f0_step[pi - 1]
                ry0, dry0, d2ry0 = f0_diag[pj]
                ρ0 = rx0 * ry0
                dρ0 = drx0 * ry0 + rx0 * dry0
                d2ρ0 = d2rx0 * ry0 + 2.0 * drx0 * dry0 + rx0 * d2ry0
                ux, dux, d2ux = spectral_log_ratio(ρ, dρ, d2ρ, ρ0, dρ0, d2ρ0)
                if ux > ACTION_FLOOR && u0_ext[i, j + 1] > ACTION_FLOOR && u0_ext[i + 2, j + 1] > ACTION_FLOOR
                    valid_u2x[i, j] = true
                    val = (ux - 0.5 * (u0_ext[i, j + 1] + u0_ext[i + 2, j + 1])) * inv_4h2
                    if val <= u2_cap
                        u2x_mat[i, j] = val
                        du2x_mat[i, j] = (dux - 0.5 * (du0_ext[i, j + 1] + du0_ext[i + 2, j + 1])) * inv_4h2
                        d2u2x_mat[i, j] = (d2ux - 0.5 * (d2u0_ext[i, j + 1] + d2u0_ext[i + 2, j + 1])) * inv_4h2
                    else
                        u2x_mat[i, j] = u2_cap
                    end
                end
            end
            # Off-diagonal y step: (pi, pj - 1) -> (pi, pj + 1)
            if active[pi, pj - 1] && active[pi, pj + 1]
                ρ, dρ, d2ρ = eval_rho(pi, pj - 1, pi, pj + 1, exp_e, dexp_e, d2exp_e, exp_o, dexp_o, d2exp_o)
                rx0, drx0, d2rx0 = f0_diag[pi]
                ry0, dry0, d2ry0 = f0_step[pj - 1]
                ρ0 = rx0 * ry0
                dρ0 = drx0 * ry0 + rx0 * dry0
                d2ρ0 = d2rx0 * ry0 + 2.0 * drx0 * dry0 + rx0 * d2ry0
                uy, duy, d2uy = spectral_log_ratio(ρ, dρ, d2ρ, ρ0, dρ0, d2ρ0)
                if uy > ACTION_FLOOR && u0_ext[i + 1, j] > ACTION_FLOOR && u0_ext[i + 1, j + 2] > ACTION_FLOOR
                    valid_u2y[i, j] = true
                    val = (uy - 0.5 * (u0_ext[i + 1, j] + u0_ext[i + 1, j + 2])) * inv_4h2
                    if val <= u2_cap
                        u2y_mat[i, j] = val
                        du2y_mat[i, j] = (duy - 0.5 * (du0_ext[i + 1, j] + du0_ext[i + 1, j + 2])) * inv_4h2
                        d2u2y_mat[i, j] = (d2uy - 0.5 * (d2u0_ext[i + 1, j] + d2u0_ext[i + 1, j + 2])) * inv_4h2
                    else
                        u2y_mat[i, j] = u2_cap
                    end
                end
            end
        end

        # Smoothly fill excluded hard-core interior nodes before global B-spline fitting
        # (points with r < core are short-circuited to -Inf before reading the spline).
        if !all(valid_u0)
            harmonic_infill_2d!(u0_mat, valid_u0)
            harmonic_infill_2d!(du0_mat, valid_u0)
            harmonic_infill_2d!(d2u0_mat, valid_u0)
        end
        if a > 0.0
            harmonic_infill_2d!(u2x_mat, valid_u2x)
            harmonic_infill_2d!(du2x_mat, valid_u2x)
            harmonic_infill_2d!(d2u2x_mat, valid_u2x)
            harmonic_infill_2d!(u2y_mat, valid_u2y)
            harmonic_infill_2d!(du2y_mat, valid_u2y)
            harmonic_infill_2d!(d2u2y_mat, valid_u2y)
        end

        u0_c[:, :, l] = fit_cubic_bspline_2d(u0_mat)
        du0_c[:, :, l] = fit_cubic_bspline_2d(du0_mat)
        d2u0_c[:, :, l] = fit_cubic_bspline_2d(d2u0_mat)
        u2a_c[:, :, l] = fit_cubic_bspline_2d(u2x_mat)
        du2a_c[:, :, l] = fit_cubic_bspline_2d(du2x_mat)
        d2u2a_c[:, :, l] = fit_cubic_bspline_2d(d2u2x_mat)
        u2b_c[:, :, l] = fit_cubic_bspline_2d(u2y_mat)
        du2b_c[:, :, l] = fit_cubic_bspline_2d(du2y_mat)
        d2u2b_c[:, :, l] = fit_cubic_bspline_2d(d2u2y_mat)
    end
    for A in (u0_c, du0_c, d2u0_c, u2a_c, du2a_c, d2u2a_c, u2b_c, du2b_c, d2u2b_c)
        symmetrize_2d_spline!(A)
    end
    return u0_c, du0_c, d2u0_c, u2a_c, du2a_c, d2u2a_c, u2b_c, du2b_c, d2u2b_c
end

# ---------------------------------------------------------------------------------------
# 3D Exact Coupled-Partial-Wave Two-Body Propagator (Sine-DVR × Associated Legendre)

# Orthonormal associated Legendre functions P̃_{l, m}(μ) for l = m:lmax at a vector of μ ∈ [0, 1].
# Returns matrix P of size (lmax - m + 1, length(μs)).
function normalized_assoc_legendre(m::Int, lmax::Int, μs::Vector{Float64})
    nμ = length(μs)
    nl = lmax - m + 1
    P = zeros(Float64, nl, nμ)
    # Normalization constant c_m = sqrt((2m+1)/(2 * (2m)!)) * (2m-1)!! = sqrt(1/2) * ∏_{k=1}^m sqrt((2k+1)/(2k))
    cm = inv(sqrt(2.0))
    for k in 1:m
        cm *= sqrt((2.0 * k + 1.0) / (2.0 * k))
    end
    for j in 1:nμ
        μ = μs[j]
        s2 = max(0.0, 1.0 - μ * μ)
        p_prev2 = 0.0
        p_prev1 = m == 0 ? cm : cm * s2^(0.5 * m)
        P[1, j] = p_prev1
        for l in (m + 1):lmax
            a = sqrt(((2.0 * l - 1.0) * (2.0 * l + 1.0)) / ((l - m) * (l + m)))
            b = l == m + 1 ? 0.0 : sqrt(((2.0 * l + 1.0) * (l - 1 - m) * (l - 1 + m)) / ((2.0 * l - 3.0) * (l - m) * (l + m)))
            p_cur = a * μ * p_prev1 - b * p_prev2
            P[l - m + 1, j] = p_cur
            p_prev2 = p_prev1
            p_prev1 = p_cur
        end
    end
    return P
end

function build_anisotropic_3d_tables(U::AnisotropicPairInteraction, taus::Vector{Float64}, λ::Float64)
    V = U.potential
    a = core_radius(V)
    rmax = U.rmax
    nr = U.ngrid
    nw = U.nangle
    hr = (rmax - a) / (nr - 1)
    σ_max = 2.0 * λ * taus[end]
    σ_min = 2.0 * λ * taus[1]
    pad_sigmas = a > 0.0 ? 5.5 : 4.5
    npad = max(2, ceil(Int, pad_sigmas * sqrt(σ_max) / hr))
    # Interior radial DVR nodes r_p = a + p * hr, p = 1:Nr, so table node i ∈ 2:nr sits at p = i - 1.
    Nr = (nr - 1) + npad
    rs_dvr = [a + p * hr for p in 1:Nr]
    ws_tab = collect(range(0.0, 1.0; length = nw))
    μs_tab = [sqrt(w) for w in ws_tab]

    # Number of partial waves lmax needed for convergence at σ_min.
    lmax = max(channel_count(3, rmax * rmax / (2.0 * σ_min)), 2 * nw)
    # Gauss-Legendre quadrature on [0, 1] exact for even polynomials up to 2 * lmax + 4.
    nq = max(lmax + 2, 16)
    μ_gl, w_gl = gauss_legendre_half(nq)

    nx, ny, nz = U.axis
    ex, ey, ez = perpendicular_unit(nx, ny, nz)
    vcap = 60.0 / taus[1]

    # Sample V(r_p, μ_q) for p = 1:(nr - 1) (inside rmax; V = 0 for p > nr - 1, half at r = rmax).
    V_gl = zeros(Float64, Nr, nq)
    for p in 1:(nr - 1)
        r = rs_dvr[p]
        edge = p == nr - 1
        for q in 1:nq
            μ = μ_gl[q]
            s = sqrt(max(0.0, 1.0 - μ * μ))
            dx, dy, dz = r * (s * ex + μ * nx), r * (s * ey + μ * ny), r * (s * ez + μ * nz)
            v = anisotropic_pair_potential(V, dx, dy, dz)
            isfinite(v) || throw(ArgumentError("3D anisotropic pair potential must be finite above core radius, got $v at r = $r"))
            v_neg = anisotropic_pair_potential(V, -dx, -dy, -dz)
            abs(v - v_neg) <= 1.0e-8 * max(abs(v), 1.0) ||
                throw(ArgumentError("3D anisotropic pair potential must be inversion-symmetric, V(-r) == V(r)"))
            v = min(v, vcap)
            V_gl[p, q] = edge ? 0.5 * v : v
        end
    end

    T_r, _, _ = sine_dvr_kinetic(Nr, hr, λ)
    nlevels = length(taus)
    inv_hr = inv(hr)

    # Free radial propagators R^0_l(p, p; τ_lv) and R^0_l(p-1, p+1; τ_lv) for p ∈ 1:(nr - 1),
    # l ∈ 0:lmax, lv ∈ 1:nlevels (independent of m and parity, so precomputed once).
    # For a == 0, DVR H0 on [0, R_max] cancels outer-wall reflections; for a > 0, H0 on [a, R_max]
    # carries a Dirichlet wall at r = a, so we evaluate exact continuum partial waves instead.
    f_diag_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    df_diag_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    d2f_diag_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    f_rad_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    df_rad_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    d2f_rad_all = zeros(Float64, nr - 1, lmax + 1, nlevels)
    if a == 0.0
        H0 = Matrix{Float64}(undef, Nr, Nr)
        e0 = Vector{Float64}(undef, Nr)
        for l in 0:lmax
            copyto!(H0, T_r)
            cent = 2.0 * λ * l * (l + 1)
            for p in 1:Nr
                H0[p, p] += cent / (rs_dvr[p] * rs_dvr[p])
            end
            F0 = symmetric_eigen(H0)
            ev0 = F0.values
            vc0 = F0.vectors
            for lv in 1:nlevels
                τl = taus[lv]
                for k in 1:Nr
                    e0[k] = exp(-τl * ev0[k])
                end
                for p in 1:(nr - 1)
                    s0, s1, s2 = 0.0, 0.0, 0.0
                    @inbounds for k in 1:Nr # bounds: vc0 is Nr × Nr, e0 and ev0 have length Nr
                        c = vc0[p, k] * vc0[p, k] * e0[k]
                        ek = ev0[k]
                        s0 += c
                        s1 -= ek * c
                        s2 += ek * ek * c
                    end
                    f_diag_all[p, l + 1, lv] = s0 * inv_hr
                    df_diag_all[p, l + 1, lv] = s1 * inv_hr
                    d2f_diag_all[p, l + 1, lv] = s2 * inv_hr
                end
                for p in 2:(nr - 1)
                    s0, s1, s2 = 0.0, 0.0, 0.0
                    @inbounds for k in 1:Nr # bounds: vc0 is Nr × Nr, p - 1 >= 1, p + 1 <= Nr
                        c = vc0[p - 1, k] * vc0[p + 1, k] * e0[k]
                        ek = ev0[k]
                        s0 += c
                        s1 -= ek * c
                        s2 += ek * ek * c
                    end
                    f_rad_all[p, l + 1, lv] = s0 * inv_hr
                    df_rad_all[p, l + 1, lv] = s1 * inv_hr
                    d2f_rad_all[p, l + 1, lv] = s2 * inv_hr
                end
            end
        end
    else
        for lv in 1:nlevels
            τl = taus[lv]
            σl = 2.0 * λ * τl
            inv_τl = inv(τl)
            inv_τl2 = inv_τl * inv_τl
            η_rad = (hr * hr) / σl
            E_rad = exp(-η_rad)
            for l in 0:lmax
                for p in 1:(nr - 1)
                    r = rs_dvr[p]
                    R0, LR0, L2R0 = free_radial_derivatives(3, l, r, r, σl)
                    f_diag_all[p, l + 1, lv] = R0
                    df_diag_all[p, l + 1, lv] = LR0 * inv_τl
                    d2f_diag_all[p, l + 1, lv] = (L2R0 - LR0) * inv_τl2
                end
                for p in 2:(nr - 1)
                    R0, LR0, L2R0 = free_radial_derivatives(3, l, rs_dvr[p - 1], rs_dvr[p + 1], σl)
                    Lg = (LR0 + η_rad * R0) * E_rad
                    L2g = (L2R0 + 2.0 * η_rad * LR0 + (η_rad * η_rad - η_rad) * R0) * E_rad
                    f_rad_all[p, l + 1, lv] = R0 * E_rad
                    df_rad_all[p, l + 1, lv] = Lg * inv_τl
                    d2f_rad_all[p, l + 1, lv] = (L2g - Lg) * inv_τl2
                end
            end
        end
    end

    # Accumulators for δρ = ρ - ρ₀ on the (nr, nw) table grid for each τ level:
    # - diag: (r_i, μ_j) -> (r_i, μ_j)
    # - rad:  (r_{i-1}, μ_j) -> (r_{i+1}, μ_j) for i ∈ 2:nr (p ∈ 1:(nr-1))
    # - azi:  (r_i, μ_j, 0) -> (r_i, μ_j, δφ) for w_j < 1
    # - pol:  (r_i, θ_j - δθ) -> (r_i, θ_j + δθ) for all j < nw, and pole (δθ, 0) -> (δθ, π) for j == nw
    # Note: we also track endpoints of the polar step so u₀(r_i, θ_j ± δθ) is exact!
    δρ_diag = zeros(Float64, nr, nw, nlevels)
    d_δρ_diag = zeros(Float64, nr, nw, nlevels)
    d2_δρ_diag = zeros(Float64, nr, nw, nlevels)

    δρ_rad = zeros(Float64, nr, nw, nlevels)
    d_δρ_rad = zeros(Float64, nr, nw, nlevels)
    d2_δρ_rad = zeros(Float64, nr, nw, nlevels)

    δρ_azi = zeros(Float64, nr, nw, nlevels)
    d_δρ_azi = zeros(Float64, nr, nw, nlevels)
    d2_δρ_azi = zeros(Float64, nr, nw, nlevels)

    δρ_pol = zeros(Float64, nr, nw, nlevels)
    d_δρ_pol = zeros(Float64, nr, nw, nlevels)
    d2_δρ_pol = zeros(Float64, nr, nw, nlevels)

    δρ_pol_m = zeros(Float64, nr, nw, nlevels)
    d_δρ_pol_m = zeros(Float64, nr, nw, nlevels)
    d2_δρ_pol_m = zeros(Float64, nr, nw, nlevels)

    δρ_pol_p = zeros(Float64, nr, nw, nlevels)
    d_δρ_pol_p = zeros(Float64, nr, nw, nlevels)
    d2_δρ_pol_p = zeros(Float64, nr, nw, nlevels)

    # Precompute small polar/azimuthal angles for off-diagonal extraction at each (i, j).
    # For i = 2..nr, r_i = rs_dvr[i - 1]. Polar steps are evaluated for all j ∈ 1:nw and i ∈ 3:nr
    # so that u2_par = u2_r + u2_θ - u2_perp is smooth across [0, 1] and preserves the exact trace.
    dphi_grid = zeros(Float64, nr, nw)
    dtheta_grid = zeros(Float64, nr, nw)
    μ_pol_m = zeros(Float64, nr, nw)
    μ_pol_p = zeros(Float64, nr, nw)
    s_pol_m_sign = ones(Float64, nr, nw)
    for i in 2:nr
        r = rs_dvr[i - 1]
        dθ_base = min(0.08, 0.5 * hr / r)
        for j in 1:nw
            w = ws_tab[j]
            sθ = sqrt(max(0.0, 1.0 - w))
            dphi_grid[i, j] = sθ > 0.0 ? min(0.2, 0.5 * hr / (r * sθ)) : 0.0
            if j == nw
                # Pole w == 1: endpoints at θ = dθ_base, φ = 0 and φ = π
                dtheta_grid[i, j] = dθ_base
                μ_pol_m[i, j] = cos(dθ_base)
                μ_pol_p[i, j] = cos(dθ_base)
            else
                θ = acos(μs_tab[j])
                dθ = min(dθ_base, 0.5 * θ)
                dtheta_grid[i, j] = dθ
                μm = cos(θ - dθ)
                μp = cos(θ + dθ)
                μ_pol_m[i, j] = abs(μm)
                μ_pol_p[i, j] = abs(μp)
                s_pol_m_sign[i, j] = μp < 0.0 ? -1.0 : 1.0
            end
        end
    end

    # Pack all polar step μ values for i ∈ 3:nr, j ∈ 1:nw once so associated Legendre functions
    # are evaluated once per m (outside both the parity and τ-level loops).
    n_pol_rows = max(0, nr - 2)
    μ_pol_all = Vector{Float64}(undef, 2 * n_pol_rows * nw)
    for j in 1:nw, i in 3:nr
        base = 2 * ((j - 1) * n_pol_rows + (i - 3))
        μ_pol_all[base + 1] = μ_pol_m[i, j]
        μ_pol_all[base + 2] = μ_pol_p[i, j]
    end

    for m in 0:lmax
        m_factor = (m == 0 ? 1.0 : 2.0) / (2π)
        P_gl = normalized_assoc_legendre(m, lmax, μ_gl)
        P_tab = normalized_assoc_legendre(m, lmax, μs_tab)
        P_pol_all = normalized_assoc_legendre(m, lmax, μ_pol_all)

        for parity in 0:1
            ls = [l for l in m:lmax if iseven(l) == (parity == 0)]
            nl = length(ls)
            nl == 0 && continue
            dimH = Nr * nl
            Hm = zeros(Float64, dimH, dimH)
            # Kinetic + centrifugal block-diagonal in l
            for (al, l) in enumerate(ls)
                off = (al - 1) * Nr
                cent = 2.0 * λ * l * (l + 1)
                for q in 1:Nr, p in 1:Nr
                    Hm[off + p, off + q] = T_r[p, q]
                end
                for p in 1:Nr
                    Hm[off + p, off + p] += cent / (rs_dvr[p] * rs_dvr[p])
                end
            end
            # Potential coupling diagonal in r_p, coupled in (al, bl)
            for p in 1:(nr - 1)
                for bl in 1:nl, al in 1:bl
                    la, lb = ls[al], ls[bl]
                    ia, ib = la - m + 1, lb - m + 1
                    acc = 0.0
                    @inbounds for q in 1:nq # bounds: P_gl is (lmax-m+1) × nq, V_gl is Nr × nq
                        acc += w_gl[q] * P_gl[ia, q] * V_gl[p, q] * P_gl[ib, q]
                    end
                    v_ab = 2.0 * acc   # factor 2 from symmetric half-interval [0, 1]
                    idx_a = (al - 1) * Nr + p
                    idx_b = (bl - 1) * Nr + p
                    Hm[idx_a, idx_b] += v_ab
                    al < bl && (Hm[idx_b, idx_a] += v_ab)
                end
            end

            Fm = symmetric_eigen(Hm)
            evals = Fm.values
            evecs = Fm.vectors

            # Precompute Boltzmann weights for all τ levels and angular-projected eigenvectors Ψ
            # once per (m, parity) (independent of lv).
            exp_ms = Matrix{Float64}(undef, dimH, nlevels)
            dexp_ms = Matrix{Float64}(undef, dimH, nlevels)
            d2exp_ms = Matrix{Float64}(undef, dimH, nlevels)
            for lv in 1:nlevels
                τl = taus[lv]
                # bounds: evals has length dimH; matrices are dimH × nlevels
                @inbounds for k in 1:dimH
                    ek = evals[k]
                    em = exp(-τl * ek)
                    exp_ms[k, lv] = em
                    dexp_ms[k, lv] = -ek * em
                    d2exp_ms[k, lv] = (ek * ek) * em
                end
            end

            # Build angular-projected eigenvector rows Ψ[p, j, k] = Σ_al P̃_{ls[al], m}(μ_j) evecs[(al-1)*Nr + p, k]
            # for p = 1:nr (table radii r_2..r_nr plus r_{nr+1} = rs_dvr[nr] for radial step at edge).
            pmax = nr
            Ψ = zeros(Float64, pmax, nw, dimH)
            for k in 1:dimH
                for (al, l) in enumerate(ls)
                    off = (al - 1) * Nr
                    il = l - m + 1
                    # bounds: P_tab is (lmax-m+1) × nw, Ψ is pmax × nw × dimH, evecs is (length(ls)*Nr) × dimH
                    @inbounds for j in 1:nw
                        pl = P_tab[il, j]
                        pl == 0.0 && continue
                        for p in 1:pmax
                            Ψ[p, j, k] += pl * evecs[off + p, k]
                        end
                    end
                end
            end

            for lv in 1:nlevels
                # Accumulate diagonal, azimuthal, and radial δρ at table points i = 2..nr (p = i - 1).
                for i in 2:nr
                    p = i - 1
                    r = rs_dvr[p]
                    inv_r2 = inv(r * r)
                    for j in 1:nw
                        # Interacting diagonal
                        r_int, dr_int, d2r_int = 0.0, 0.0, 0.0
                        # bounds: Ψ is pmax × nw × dimH and exp_ms, dexp_ms, d2exp_ms are dimH × nlevels
                        @inbounds for k in 1:dimH
                            w2 = Ψ[p, j, k] * Ψ[p, j, k]
                            r_int += w2 * exp_ms[k, lv]
                            dr_int += w2 * dexp_ms[k, lv]
                            d2r_int += w2 * d2exp_ms[k, lv]
                        end
                        r_int *= inv_hr
                        dr_int *= inv_hr
                        d2r_int *= inv_hr
                        # Free diagonal
                        r_free, dr_free, d2r_free = 0.0, 0.0, 0.0
                        for l in ls
                            p2 = P_tab[l - m + 1, j]^2
                            r_free += p2 * f_diag_all[p, l + 1, lv]
                            dr_free += p2 * df_diag_all[p, l + 1, lv]
                            d2r_free += p2 * d2f_diag_all[p, l + 1, lv]
                        end
                        δ = m_factor * inv_r2 * (r_int - r_free)
                        dδ = m_factor * inv_r2 * (dr_int - dr_free)
                        d2δ = m_factor * inv_r2 * (d2r_int - d2r_free)
                        δρ_diag[i, j, lv] += δ
                        d_δρ_diag[i, j, lv] += dδ
                        d2_δρ_diag[i, j, lv] += d2δ
                        if j < nw
                            cφ = cos(m * dphi_grid[i, j])
                            δρ_azi[i, j, lv] += cφ * δ
                            d_δρ_azi[i, j, lv] += cφ * dδ
                            d2_δρ_azi[i, j, lv] += cφ * d2δ
                        end
                        # Radial step: p - 1 -> p + 1 (exists for p >= 2, i.e. i >= 3)
                        if p >= 2
                            rm_rp_inv = inv(rs_dvr[p - 1] * rs_dvr[p + 1])
                            rr_int, drr_int, d2rr_int = 0.0, 0.0, 0.0
                            @inbounds for k in 1:dimH # bounds: p-1 >= 1, p+1 <= pmax
                                w2 = Ψ[p - 1, j, k] * Ψ[p + 1, j, k]
                                rr_int += w2 * exp_ms[k, lv]
                                drr_int += w2 * dexp_ms[k, lv]
                                d2rr_int += w2 * d2exp_ms[k, lv]
                            end
                            rr_int *= inv_hr
                            drr_int *= inv_hr
                            d2rr_int *= inv_hr
                            rr_free, drr_free, d2rr_free = 0.0, 0.0, 0.0
                            for l in ls
                                p2 = P_tab[l - m + 1, j]^2
                                rr_free += p2 * f_rad_all[p, l + 1, lv]
                                drr_free += p2 * df_rad_all[p, l + 1, lv]
                                d2rr_free += p2 * d2f_rad_all[p, l + 1, lv]
                            end
                            δρ_rad[i, j, lv] += m_factor * rm_rp_inv * (rr_int - rr_free)
                            d_δρ_rad[i, j, lv] += m_factor * rm_rp_inv * (drr_int - drr_free)
                            d2_δρ_rad[i, j, lv] += m_factor * rm_rp_inv * (d2rr_int - d2rr_free)
                        end
                    end
                end
            end

            # Accumulate polar step for all i ∈ 3:nr and j ∈ 1:nw, projecting eigenvectors once
            # per (i, j) across all τ levels.
            # Parity sign for P̃_{l, m}(-μ) = (-1)^(l - m) P̃_{l, m}(μ) is uniform across `ls`.
            neg_parity = iseven(ls[1] - m) ? 1.0 : -1.0
            pole_phi_sign = iseven(m) ? 1.0 : -1.0
            ψm_buf = Vector{Float64}(undef, dimH)
            ψp_buf = Vector{Float64}(undef, dimH)
            for j in 1:nw, i in 3:nr
                p = i - 1
                r = rs_dvr[p]
                inv_r2 = inv(r * r)
                col_m = 2 * ((j - 1) * n_pol_rows + (i - 3)) + 1
                col_p = col_m + 1
                sgn_p = (j < nw && s_pol_m_sign[i, j] < 0.0) ? neg_parity : 1.0
                # Project eigenvectors at p for μ_m and μ_p once across all τ levels.
                # bounds: evecs is (length(ls)*Nr) × dimH, P_pol_all is (lmax-m+1) × (2*n_pol_rows*nw),
                # ψm_buf and ψp_buf have length dimH.
                @inbounds for k in 1:dimH
                    ψm, ψp = 0.0, 0.0
                    for (al, l) in enumerate(ls)
                        v = evecs[(al - 1) * Nr + p, k]
                        il = l - m + 1
                        ψm += P_pol_all[il, col_m] * v
                        ψp += P_pol_all[il, col_p] * v
                    end
                    ψm_buf[k] = ψm
                    ψp_buf[k] = sgn_p * ψp
                end
                fac = m_factor * inv_r2
                pol_fac = j == nw ? (fac * pole_phi_sign) : fac
                for lv in 1:nlevels
                    r_int, dr_int, d2r_int = 0.0, 0.0, 0.0
                    rm_int, drm_int, d2rm_int = 0.0, 0.0, 0.0
                    rp_int, drp_int, d2rp_int = 0.0, 0.0, 0.0
                    # bounds: ψm_buf, ψp_buf have length dimH; exp_ms, dexp_ms, d2exp_ms are dimH × nlevels
                    @inbounds for k in 1:dimH
                        ψm, ψp = ψm_buf[k], ψp_buf[k]
                        em, dem, d2em = exp_ms[k, lv], dexp_ms[k, lv], d2exp_ms[k, lv]
                        r_int += (ψm * ψp) * em
                        dr_int += (ψm * ψp) * dem
                        d2r_int += (ψm * ψp) * d2em
                        rm_int += (ψm * ψm) * em
                        drm_int += (ψm * ψm) * dem
                        d2rm_int += (ψm * ψm) * d2em
                        rp_int += (ψp * ψp) * em
                        drp_int += (ψp * ψp) * dem
                        d2rp_int += (ψp * ψp) * d2em
                    end
                    r_int *= inv_hr; dr_int *= inv_hr; d2r_int *= inv_hr
                    rm_int *= inv_hr; drm_int *= inv_hr; d2rm_int *= inv_hr
                    rp_int *= inv_hr; drp_int *= inv_hr; d2rp_int *= inv_hr
                    r_free, dr_free, d2r_free = 0.0, 0.0, 0.0
                    rm_free, drm_free, d2rm_free = 0.0, 0.0, 0.0
                    rp_free, drp_free, d2rp_free = 0.0, 0.0, 0.0
                    for l in ls
                        il = l - m + 1
                        pm = P_pol_all[il, col_m]
                        pp = sgn_p * P_pol_all[il, col_p]
                        fd = f_diag_all[p, l + 1, lv]
                        dfd = df_diag_all[p, l + 1, lv]
                        d2fd = d2f_diag_all[p, l + 1, lv]
                        r_free += (pm * pp) * fd
                        dr_free += (pm * pp) * dfd
                        d2r_free += (pm * pp) * d2fd
                        rm_free += (pm * pm) * fd
                        drm_free += (pm * pm) * dfd
                        d2rm_free += (pm * pm) * d2fd
                        rp_free += (pp * pp) * fd
                        drp_free += (pp * pp) * dfd
                        d2rp_free += (pp * pp) * d2fd
                    end
                    δρ_pol[i, j, lv] += pol_fac * (r_int - r_free)
                    d_δρ_pol[i, j, lv] += pol_fac * (dr_int - dr_free)
                    d2_δρ_pol[i, j, lv] += pol_fac * (d2r_int - d2r_free)
                    δρ_pol_m[i, j, lv] += fac * (rm_int - rm_free)
                    d_δρ_pol_m[i, j, lv] += fac * (drm_int - drm_free)
                    d2_δρ_pol_m[i, j, lv] += fac * (d2rm_int - d2rm_free)
                    δρ_pol_p[i, j, lv] += fac * (rp_int - rp_free)
                    d_δρ_pol_p[i, j, lv] += fac * (drp_int - drp_free)
                    d2_δρ_pol_p[i, j, lv] += fac * (d2rp_int - d2rp_free)
                end
            end
        end
    end

    # Convert δρ sums to (u₀, u₂_par, u₂_perp) and their τ-derivatives, extrapolate i = 1, and fit 2D B-splines.
    u0_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    du0_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    d2u0_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    u2a_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    du2a_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    d2u2a_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    u2b_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    du2b_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)
    d2u2b_c = Array{Float64, 3}(undef, nr + 2, nw + 2, nlevels)

    # Free 3D continuum propagator ρ₀(s²; τ) = (4πσ)^(-3/2) exp(-s²/(4σ)) and its τ-derivatives.
    free_3d(s2, τl) = begin
        σl = 2.0 * λ * τl
        ρ0 = (4π * σl)^(-1.5) * exp(-s2 / (4.0 * σl))
        # ∂_τ ln ρ₀ = -3/(2τ) + s²/(4σ τ)
        a1 = (-1.5 + s2 / (4.0 * σl)) / τl
        a2 = (1.5 - s2 / (2.0 * σl)) / (τl * τl)
        return ρ0, a1 * ρ0, (a2 + a1 * a1) * ρ0
    end

    from_delta(δ, dδ, d2δ, s2, τl, r1, r2) = begin
        ρ0, dρ0, d2ρ0 = free_3d(s2, τl)
        u, du, d2u = spectral_log_ratio(ρ0 + δ, dρ0 + dδ, d2ρ0 + d2δ, ρ0, dρ0, d2ρ0)
        if a > 0.0 && u > ACTION_FLOOR
            σl = 2.0 * λ * τl
            invτ = inv(τl)
            Wl, dlnW, d2lnW = wall_factor(a, r1, r2, σl)
            u -= log(Wl)
            du -= invτ * dlnW
            d2u -= (invτ * invτ) * (d2lnW - dlnW)
        end
        return u, du, d2u
    end

    inv_4hr2 = inv(4.0 * hr * hr)
    for lv in 1:nlevels
        τl = taus[lv]
        σl = 2.0 * λ * τl
        u2_cap = inv(8.0 * σl)
        u0_mat = zeros(Float64, nr, nw)
        du0_mat = zeros(Float64, nr, nw)
        d2u0_mat = zeros(Float64, nr, nw)
        u2par_mat = zeros(Float64, nr, nw)
        du2par_mat = zeros(Float64, nr, nw)
        d2u2par_mat = zeros(Float64, nr, nw)
        u2perp_mat = zeros(Float64, nr, nw)
        du2perp_mat = zeros(Float64, nr, nw)
        d2u2perp_mat = zeros(Float64, nr, nw)

        for i in 2:nr, j in 1:nw
            r = rs_dvr[i - 1]
            u0_mat[i, j], du0_mat[i, j], d2u0_mat[i, j] =
                from_delta(δρ_diag[i, j, lv], d_δρ_diag[i, j, lv], d2_δρ_diag[i, j, lv], 0.0, τl, r, r)
        end

        for i in 3:nr, j in 1:nw
            r = rs_dvr[i - 1]
            w = ws_tab[j]
            # 1. u2_perp from azimuthal (j < nw) or pole polar step (j == nw)
            if j < nw
                s2_azi = (2.0 * r * sqrt(1.0 - w) * sin(0.5 * dphi_grid[i, j]))^2
                ua, dua, d2ua = from_delta(δρ_azi[i, j, lv], d_δρ_azi[i, j, lv], d2_δρ_azi[i, j, lv], s2_azi, τl, r, r)
                if ua > ACTION_FLOOR && u0_mat[i, j] > ACTION_FLOOR
                    u2perp_mat[i, j] = (ua - u0_mat[i, j]) / s2_azi
                    du2perp_mat[i, j] = (dua - du0_mat[i, j]) / s2_azi
                    d2u2perp_mat[i, j] = (d2ua - d2u0_mat[i, j]) / s2_azi
                end
            else
                s2_pole = (2.0 * r * sin(dtheta_grid[i, j]))^2
                up, dup, d2up = from_delta(δρ_pol[i, j, lv], d_δρ_pol[i, j, lv], d2_δρ_pol[i, j, lv], s2_pole, τl, r, r)
                um, du_m, d2um = from_delta(δρ_pol_m[i, j, lv], d_δρ_pol_m[i, j, lv], d2_δρ_pol_m[i, j, lv], 0.0, τl, r, r)
                if up > ACTION_FLOOR && um > ACTION_FLOOR
                    u2perp_mat[i, j] = (up - um) / s2_pole
                    du2perp_mat[i, j] = (dup - du_m) / s2_pole
                    d2u2perp_mat[i, j] = (d2up - d2um) / s2_pole
                end
            end

            # 2. u2_par from the exact trace identity u2_par + 2 u2_perp = u2_r + u2_θ + u2_φ:
            #    since u2_perp = u2_φ (and u2_θ == u2_perp at the pole j == nw), u2_par = u2_r + u2_θ - u2_perp
            #    is smooth across w ∈ [0, 1], exact for uniaxial oscillators, and exact in the trace everywhere.
            if i < nr
                r_m, r_p = rs_dvr[i - 2], rs_dvr[i]
                ur, dur, d2ur = from_delta(δρ_rad[i, j, lv], d_δρ_rad[i, j, lv], d2_δρ_rad[i, j, lv], 4.0 * hr * hr, τl, r_m, r_p)
                if ur > ACTION_FLOOR && u0_mat[i - 1, j] > ACTION_FLOOR && u0_mat[i + 1, j] > ACTION_FLOOR
                    u2r = (ur - 0.5 * (u0_mat[i - 1, j] + u0_mat[i + 1, j])) * inv_4hr2
                    du2r = (dur - 0.5 * (du0_mat[i - 1, j] + du0_mat[i + 1, j])) * inv_4hr2
                    d2u2r = (d2ur - 0.5 * (d2u0_mat[i - 1, j] + d2u0_mat[i + 1, j])) * inv_4hr2
                    if j == nw
                        u2par_mat[i, j] = u2r
                        du2par_mat[i, j] = du2r
                        d2u2par_mat[i, j] = d2u2r
                    else
                        s2_pol = (2.0 * r * sin(dtheta_grid[i, j]))^2
                        up, dup, d2up = from_delta(δρ_pol[i, j, lv], d_δρ_pol[i, j, lv], d2_δρ_pol[i, j, lv], s2_pol, τl, r, r)
                        um, du_m, d2um = from_delta(δρ_pol_m[i, j, lv], d_δρ_pol_m[i, j, lv], d2_δρ_pol_m[i, j, lv], 0.0, τl, r, r)
                        up2, dup2, d2up2 = from_delta(δρ_pol_p[i, j, lv], d_δρ_pol_p[i, j, lv], d2_δρ_pol_p[i, j, lv], 0.0, τl, r, r)
                        if up > ACTION_FLOOR && um > ACTION_FLOOR && up2 > ACTION_FLOOR
                            u2th = (up - 0.5 * (um + up2)) / s2_pol
                            du2th = (dup - 0.5 * (du_m + dup2)) / s2_pol
                            d2u2th = (d2up - 0.5 * (d2um + d2up2)) / s2_pol
                            u2par_mat[i, j] = u2r + u2th - u2perp_mat[i, j]
                            du2par_mat[i, j] = du2r + du2th - du2perp_mat[i, j]
                            d2u2par_mat[i, j] = d2u2r + d2u2th - d2u2perp_mat[i, j]
                        end
                    end
                end
            end

            # Clamp off-diagonal quadratic coefficients for absolute stability.
            if u2par_mat[i, j] > u2_cap
                u2par_mat[i, j] = u2_cap
                du2par_mat[i, j] = 0.0
                d2u2par_mat[i, j] = 0.0
            end
            if u2perp_mat[i, j] > u2_cap
                u2perp_mat[i, j] = u2_cap
                du2perp_mat[i, j] = 0.0
                d2u2perp_mat[i, j] = 0.0
            end
        end

        # Extrapolate boundary radial rows: i = 1 (core/origin) for u0; i = 1, 2 and i = nr for u2.
        for j in 1:nw
            if ACTION_FLOOR in view(u0_mat, 2:5, j)
                u0_mat[1, j] = ACTION_FLOOR
                du0_mat[1, j] = 0.0
                d2u0_mat[1, j] = 0.0
            else
                for T in (u0_mat, du0_mat, d2u0_mat)
                    T[1, j] = 4.0 * T[2, j] - 6.0 * T[3, j] + 4.0 * T[4, j] - T[5, j]
                end
            end
            for T in (u2par_mat, du2par_mat, d2u2par_mat)
                T[nr, j] = 2.0 * T[nr - 1, j] - T[nr - 2, j]
            end
            for T in (u2par_mat, du2par_mat, d2u2par_mat, u2perp_mat, du2perp_mat, d2u2perp_mat)
                T[2, j] = 2.0 * T[3, j] - T[4, j]
                T[1, j] = 2.0 * T[2, j] - T[3, j]
            end
            # Clamp extrapolated u2 values as well.
            for idx in (1, 2, nr)
                if u2par_mat[idx, j] > u2_cap
                    u2par_mat[idx, j] = u2_cap; du2par_mat[idx, j] = 0.0; d2u2par_mat[idx, j] = 0.0
                end
                if u2perp_mat[idx, j] > u2_cap
                    u2perp_mat[idx, j] = u2_cap; du2perp_mat[idx, j] = 0.0; d2u2perp_mat[idx, j] = 0.0
                end
            end
        end
        # At r = 0 without a core, all fields at r = 0 are direction-independent: average across w for exact continuity.
        if a == 0.0
            for T in (u0_mat, du0_mat, d2u0_mat, u2par_mat, du2par_mat, d2u2par_mat, u2perp_mat, du2perp_mat, d2u2perp_mat)
                avg = sum(view(T, 1, :)) / nw
                for j in 1:nw
                    T[1, j] = avg
                end
            end
        end

        u0_c[:, :, lv] = fit_cubic_bspline_2d(u0_mat)
        du0_c[:, :, lv] = fit_cubic_bspline_2d(du0_mat)
        d2u0_c[:, :, lv] = fit_cubic_bspline_2d(d2u0_mat)
        u2a_c[:, :, lv] = fit_cubic_bspline_2d(u2par_mat)
        du2a_c[:, :, lv] = fit_cubic_bspline_2d(du2par_mat)
        d2u2a_c[:, :, lv] = fit_cubic_bspline_2d(d2u2par_mat)
        u2b_c[:, :, lv] = fit_cubic_bspline_2d(u2perp_mat)
        du2b_c[:, :, lv] = fit_cubic_bspline_2d(du2perp_mat)
        d2u2b_c[:, :, lv] = fit_cubic_bspline_2d(d2u2perp_mat)
    end
    return u0_c, du0_c, d2u0_c, u2a_c, du2a_c, d2u2a_c, u2b_c, du2b_c, d2u2b_c
end

# ---------------------------------------------------------------------------------------
# prepare_interaction for AnisotropicPairInteraction

function prepare_interaction(U::AnisotropicPairInteraction, dim::Int, τ::Float64, λ::Float64)
    if U.cutoff == CutoffMode.TailCorrected
        throw(ArgumentError("CutoffMode.TailCorrected requires a periodic cell of finite volume: call prepare_interaction(U, dim, τ, λ, L)"))
    end
    return prepare_anisotropic_propagator(U, dim, τ, λ, 0.0)
end

function prepare_interaction(U::AnisotropicPairInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    U.cutoff == CutoffMode.TailCorrected || return prepare_anisotropic_propagator(U, dim, τ, λ, 0.0)
    check_tail_box(U.rmax, cell)
    return prepare_anisotropic_propagator(U, dim, τ, λ, volume(cell))
end
prepare_interaction(U::AnisotropicPairInteraction, dim::Int, τ::Float64, λ::Float64, L::Float64) =
    prepare_interaction(U, dim, τ, λ, Box(Periodic(L); dim))

function prepare_anisotropic_propagator(U::AnisotropicPairInteraction, dim::Int, τ::Float64, λ::Float64, tail_volume::Float64)
    (dim == 2 || dim == 3) || throw(ArgumentError("AnisotropicPairInteraction supports dim = 2 or 3, got $dim"))
    0.0 < τ < Inf && 0.0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    taus = [f * τ for f in U.tau_factors]
    primary = find_tau_level(taus, τ)
    primary > 0 || throw(ArgumentError("primary τ missing from tau_factors"))
    a = core_radius(U.potential)
    taper = U.cutoff == CutoffMode.ShiftedForce
    tail_energy, tail_virial = 0.0, 0.0
    if U.cutoff == CutoffMode.TailCorrected
        I_U, I_W = anisotropic_tail_integrals(U.potential, U.rmax, dim, U.axis)
        tail_energy = I_U / tail_volume
        tail_virial = I_W / tail_volume
    end
    if dim == 2
        u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b = build_anisotropic_2d_tables(U, taus, λ)
        n1, n2 = U.ngrid, U.ngrid
        x1_min, inv_dx1 = -U.rmax, (n1 - 1) / (2.0 * U.rmax)
        x2_min, inv_dx2 = -U.rmax, (n2 - 1) / (2.0 * U.rmax)
    else
        u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b = build_anisotropic_3d_tables(U, taus, λ)
        n1, n2 = U.ngrid, U.nangle
        x1_min, inv_dx1 = a, (n1 - 1) / (U.rmax - a)
        x2_min, inv_dx2 = 0.0, Float64(n2 - 1)
    end
    src = tail_volume > 0.0 ? parameter_hash((U, dim, τ, λ, tail_volume), UInt64(0)) : parameter_hash((U, dim, τ, λ), UInt64(0))
    return build_anisotropic_propagator(
        dim, λ, a, U.rmax, taper, x1_min, inv_dx1, n1, x2_min, inv_dx2, n2,
        U.axis, taus, primary,
        u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b,
        true, tail_energy, tail_virial, tail_volume, src,
    )
end

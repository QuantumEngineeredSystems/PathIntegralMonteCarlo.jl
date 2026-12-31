# Long-range 3D orthorhombic and 2D+1D slab Ewald interactions for Coulomb and aligned dipolar
# bosons, with Gaussian Ewald and Natoli-Ceperley optimised breakup (ADR 0115, ADR 0175, ADR 0181;
# docs/derivations.md §30, §50, §56).

const INV_SQRT_PI = 1.0 / sqrt(π)
const EWALD_DEFAULT_ALPHA_L = 2.5

# Canonicalize (dx, dy, dz) to the lexicographically non-negative half-space so that
# inversion-symmetric pair sums V(r) = V(-r) are bit-identical when particles p and q are
# swapped (required by the bit-identical pair-cache invariant in `check_invariants`).
@inline function canonical_halfspace(dx::Float64, dy::Float64, dz::Float64)
    if dx < 0.0 || (dx == 0.0 && (dy < 0.0 || (dy == 0.0 && dz < 0.0)))
        return -dx + 0.0, -dy + 0.0, -dz + 0.0, -1.0
    end
    return dx + 0.0, dy + 0.0, dz + 0.0, 1.0
end

# (exp(-z²), √π erfcx(z)) for z ≥ 0 using the pure-Base Chebyshev/asymptotic representation
# from `interactions.jl` (trim-safe, GPU-compatible, accurate to 1.1·10⁻¹⁵ relative).
@inline function ewald_exp_erfcx(z::Float64)
    e = exp(-z * z)
    q = z < SERIES_ONSET ? scaled_erfcx(z) : reflection_terms(z)[1]
    return e, q
end

# Pure-Base, trim-safe, GPU-compatible erfcx(z) for z ≥ 0 (accurate to 1.1·10⁻¹⁵ relative).
@inline function ewald_erfcx(z::Float64)
    q = z < SERIES_ONSET ? scaled_erfcx(z) : reflection_terms(z)[1]
    return INV_SQRT_PI * q
end

# Pure-Base, trim-safe, GPU-compatible erf(u) for all finite u ∈ ℝ.
@inline function ewald_erf(u::Float64)
    au = abs(u)
    if au <= 0.5
        z = -u * u
        s = 1.0 / (479_001_600.0 * 25.0)
        s = s * z + 1.0 / (39_916_800.0 * 23.0)
        s = s * z + 1.0 / (3_628_800.0 * 21.0)
        s = s * z + 1.0 / (362_880.0 * 19.0)
        s = s * z + 1.0 / (40_320.0 * 17.0)
        s = s * z + 1.0 / (5_040.0 * 15.0)
        s = s * z + 1.0 / (720.0 * 13.0)
        s = s * z + 1.0 / (120.0 * 11.0)
        s = s * z + 1.0 / (24.0 * 9.0)
        s = s * z + 1.0 / (6.0 * 7.0)
        s = s * z + 1.0 / (2.0 * 5.0)
        s = s * z + 1.0 / (1.0 * 3.0)
        s = s * z + 1.0
        return (2.0 * INV_SQRT_PI) * u * s
    end
    au > 28.0 && return copysign(1.0, u)
    e, q = ewald_exp_erfcx(au)
    return copysign(1.0 - INV_SQRT_PI * e * q, u)
end

# ---------------------------------------------------------------------------------------------
# Cell classification and axis permutation helpers for 3D orthorhombic vs 2D+1D slab Ewald

function ewald_open_axis(cell::Box, name::AbstractString)
    cell.dim == 3 || throw(ArgumentError("$name needs dim = 3, got $(cell.dim)"))
    nper = n_periodic_axes(cell)
    nper == 3 && return 0
    if nper == 2
        isfinite(cell.length[1]) || return 1
        isfinite(cell.length[2]) || return 2
        return 3
    end
    throw(ArgumentError("$name requires a 3D all-periodic or 2D+1D slab cell, got $cell"))
end

# Map 3D Cartesian (x, y, z) to slab coordinates (u, v, w) where u, v are the two periodic axes
# and w is the open axis (`open_axis ∈ {1, 2, 3}`).
@inline function to_slab_coords(open_axis::Int, x::Float64, y::Float64, z::Float64)
    open_axis == 3 && return x, y, z
    open_axis == 2 && return x, z, y
    return y, z, x
end

@inline function to_slab_periodic(open_axis::Int, t::NTuple{3, T}) where {T}
    open_axis == 3 && return t[1], t[2]
    open_axis == 2 && return t[1], t[3]
    return t[2], t[3]
end

# Map slab vector (u, v, w) back to Cartesian (x, y, z).
@inline function from_slab_vec(open_axis::Int, u::T, v::T, w::T) where {T}
    open_axis == 3 && return u, v, w
    open_axis == 2 && return u, w, v
    return w, u, v
end

# Map symmetric slab Hessian (huu, hvv, hww, huv, huw, hvw) back to Cartesian (hxx, hyy, hzz, hxy, hxz, hyz).
@inline function from_slab_hess(
        open_axis::Int,
        huu::Float64, hvv::Float64, hww::Float64, huv::Float64, huw::Float64, hvw::Float64,
    )
    open_axis == 3 && return (huu, hvv, hww, huv, huw, hvw)
    open_axis == 2 && return (huu, hww, hvv, huw, huv, hvw)
    return (hww, huu, hvv, huw, hvw, huv)
end

# Overflow-free evaluation of the 2D+1D slab reciprocal kernel F₀(k, z; α) and its z-derivatives
# strictly via `erfcx` at non-negative arguments and non-positive exponentials (docs/derivations.md §56.1):
#     F₀(k, z; α) = e^{k z} erfc(k/(2α) + α z) + e^{-k z} erfc(k/(2α) - α z).
# Valid and free of overflow/NaN for every z ∈ (-∞, ∞).
@inline function slab_kernel_f0_f1(k::Float64, z::Float64, α::Float64, inv_2α::Float64)
    za = abs(z)
    sz = z < 0.0 ? -1.0 : 1.0
    k_over_2α = k * inv_2α
    αz = α * za
    E = k_over_2α * k_over_2α + αz * αz
    G = E > 745.0 ? 0.0 : exp(-E)
    p_plus = G == 0.0 ? 0.0 : G * ewald_erfcx(k_over_2α + αz)
    u_minus = k_over_2α - αz
    p_minus = if u_minus >= 0.0
        G == 0.0 ? 0.0 : G * ewald_erfcx(u_minus)
    else
        kz = k * za
        e_kz = kz > 745.0 ? 0.0 : exp(-kz)
        2.0 * e_kz - (G == 0.0 ? 0.0 : G * ewald_erfcx(-u_minus))
    end
    f0 = p_plus + p_minus
    df0 = sz * k * (p_plus - p_minus)
    return f0, df0, G
end

@inline function slab_kernel_f0_f1_f2(k::Float64, z::Float64, α::Float64, inv_2α::Float64)
    f0, df0, G = slab_kernel_f0_f1(k, z, α, inv_2α)
    g_fac = G == 0.0 ? 0.0 : (4.0 * α * INV_SQRT_PI) * k * G
    d2f0 = k * k * f0 - g_fac
    return f0, df0, d2f0, g_fac
end

@inline function slab_kernel_f0_to_d4(k::Float64, z::Float64, α::Float64, inv_2α::Float64)
    f0, df0, d2f0, g_fac = slab_kernel_f0_f1_f2(k, z, α, inv_2α)
    k2 = k * k
    α2 = α * α
    d3f0 = k2 * df0 + (g_fac == 0.0 ? 0.0 : 2.0 * α2 * z * g_fac)
    d4f0 = k2 * d2f0 + (g_fac == 0.0 ? 0.0 : 2.0 * α2 * (1.0 - 2.0 * α2 * z * z) * g_fac)
    return f0, df0, d2f0, d3f0, d4f0
end

# ---------------------------------------------------------------------------------------------
# Breakup policies: GaussianBreakup (standard Ewald) and OptimisedBreakup (Natoli-Ceperley 1995)

"""
    AbstractEwaldBreakup

Breakup policy splitting a long-range pair interaction `v(r) = v_short(r) + v_long(r)` inside
[`EwaldCoulombInteraction`](@ref) and [`EwaldDipolarInteraction`](@ref):

- [`GaussianBreakup`](@ref): standard Ewald Gaussian error-function splitting (`erfc(αr)/r` and
  `erf(αr)/r`), supporting both 3D orthorhombic periodic cells and 2D+1D slab cells;
- [`OptimisedBreakup`](@ref): Natoli-Ceperley L₂-optimised smooth polynomial breakup on `[0, r_c]`
  with exact finite range `v_short(r) = 0` for `r >= r_c` and a compact `k`-space table.
"""
abstract type AbstractEwaldBreakup end

"""
    GaussianBreakup()

Standard Gaussian Ewald breakup (`erfc(αr)/r` in real space, Gaussian-damped Fourier sum in
reciprocal space). This is the default breakup for [`EwaldCoulombInteraction`](@ref) and
[`EwaldDipolarInteraction`](@ref) and supports both 3D all-periodic and 2D+1D slab cells.
"""
struct GaussianBreakup <: AbstractEwaldBreakup end

"""
    OptimisedBreakup(; rcut = 0.0, kcut = 0.0, order = 6, smoothness = 0)

Natoli-Ceperley L₂-optimised breakup policy (`docs/derivations.md` §56, ADR 0181) for 3D
all-periodic [`EwaldCoulombInteraction`](@ref) and [`EwaldDipolarInteraction`](@ref). Splits
`1/r = φ_s(r) + φ_ℓ(r)` on `[0, r_c]` using an even polynomial in `u = 1 - (r/r_c)²` constrained
to match `1/r` and its first `p` radial derivatives at `r = r_c` (`φ_s(r) = 0` identically for
`r >= r_c`), with `order` free variational basis terms chosen to minimize the `|k| > k_c` Fourier
tail error in L₂.

- `rcut = 0.0` (default) sets `r_c = 0.45 * min(Lx, Ly, Lz)` (strictly below `L_min/2`, so only
  the minimum image enters the short-range sum); a positive `rcut` fixes `r_c` explicitly.
- `kcut = 0.0` (default) selects `k_c` from `tol`, `order`, and the interaction family by a fixed
  rule for the dimensionless product `k_c * r_c`, which is therefore scale-invariant; a positive
  `kcut` fixes `k_c` explicitly. The error falls as a power of `k_c`, not exponentially as with
  [`GaussianBreakup`](@ref), so `tol` does not bound it: at `tol = 1e-12` and `order = 6` the RMS
  error of the potential in a cubic cell is about `1e-9 g / L` for Coulomb and `4e-7 D / L³` for
  dipoles. [`optimised_breakup`](@ref) returns the estimate `rms_error` for Coulomb. Exact isotropic box-scaling homogeneity (`Pressure`) holds when both `rcut == 0.0`
  and `kcut == 0.0`.
- `order` (`1 <= order <= 12`, default `6`) is the number of free variational basis functions.
- `smoothness` (`0 <= smoothness <= 6`, default `0`) is the boundary continuity order `p` at
  `r = r_c`; `0` selects `p = 2` for Coulomb (continuous value, gradient, and Hessian) and
  `p = 4` for Dipolar (continuous dipolar value, gradient, and Hessian).
"""
struct OptimisedBreakup <: AbstractEwaldBreakup
    rcut::Float64
    kcut::Float64
    order::Int
    smoothness::Int
    function OptimisedBreakup(; rcut::Real = 0.0, kcut::Real = 0.0, order::Integer = 6, smoothness::Integer = 0)
        rc = Float64(rcut)
        kc = Float64(kcut)
        0.0 <= rc < Inf || throw(ArgumentError("rcut must be non-negative and finite, got $rcut"))
        0.0 <= kc < Inf || throw(ArgumentError("kcut must be non-negative and finite, got $kcut"))
        ord = Int(order)
        1 <= ord <= 12 || throw(ArgumentError("order must lie in 1:12, got $order"))
        sm = Int(smoothness)
        0 <= sm <= 6 || throw(ArgumentError("smoothness must lie in 0:6, got $smoothness"))
        return new(rc, kc, ord, sm)
    end
end

ewald_scaling_invariant(::GaussianBreakup) = true
ewald_scaling_invariant(b::OptimisedBreakup) = b.rcut == 0.0 && b.kcut == 0.0

# ---------------------------------------------------------------------------------------------
# Natoli-Ceperley optimised breakup solver (spherical Bessel, Gauss-Legendre, pivoted QR)

# 8-point Gauss-Legendre positive nodes and weights on [-1, 1] (symmetric pairs ±x_i).
const GL8_NODES = (
    0.1834346424956498,
    0.52553240991632899,
    0.79666647741362674,
    0.96028985649753623,
)
const GL8_WEIGHTS = (
    0.36268378337836198,
    0.31370664587788729,
    0.22238103445337447,
    0.10122853629037626,
)

# Double factorial (2m - 1)!! for m >= 0 (with (-1)!! = 1).
@inline function double_factorial_odd(m::Int)
    f = 1.0
    for k in 1:m
        f *= Float64(2 * k - 1)
    end
    return f
end

# 2^m * m! for m >= 0.
@inline function pow2_factorial(m::Int)
    f = 1.0
    for k in 1:m
        f *= Float64(2 * k)
    end
    return f
end

# Fill `out[1:(nmax + 1)]` with spherical Bessel functions j_0(q), j_1(q), ..., j_nmax(q) for q > 0
# to full Float64 precision via power series (small q) or downward Miller recurrence (q > 1.5).
function spherical_bessel_j!(out::Vector{Float64}, q::Float64, nmax::Int)
    if q <= 1.5
        q2_half = -0.5 * q * q
        qn = 1.0
        df = 1.0
        for n in 0:nmax
            term = 1.0
            s = 1.0
            for k in 1:18
                term *= q2_half / Float64(k * (2 * n + 2 * k + 1))
                s += term
                abs(term) <= 1.0e-17 * abs(s) && break
            end
            out[n + 1] = (qn / df) * s
            qn *= q
            df *= Float64(2 * n + 3)
        end
        return out
    end
    ntop = max(nmax, ceil(Int, q)) + 45 + ceil(Int, 2.0 * sqrt(q))
    inv_q = inv(q)
    y_next = 0.0
    y_cur = 1.0e-100
    for n in ntop:-1:1
        y_prev = Float64(2 * n + 1) * inv_q * y_cur - y_next
        if abs(y_prev) > 1.0e100
            y_prev *= 1.0e-100
            y_cur *= 1.0e-100
            for m in n:nmax
                out[m + 1] *= 1.0e-100
            end
        end
        if n - 1 <= nmax
            out[n] = y_prev
        end
        y_next = y_cur
        y_cur = y_prev
    end
    s, c = sincos(q)
    j0_exact = s * inv_q
    j1_exact = (s * inv_q - c) * inv_q
    scale = abs(j0_exact) >= abs(j1_exact) ? (j0_exact / out[1]) : (j1_exact / out[2])
    for m in 0:nmax
        out[m + 1] *= scale
    end
    return out
end

# Dimensionless 3D Fourier transform of the fixed C^p base function and variational basis terms
# at q = k * r_c > 0:
#     f₀(q) = (2p + 1)!! j_p(q) / q^{p + 2},
#     ψ_n(q) = 2^{p+n} (p+n)! j_{p+n+1}(q) / q^{p+n+1}  (n = 1..K).
# So φ̃_ℓ(k) = 4π r_c² [f₀(q) + Σ_{n=1}^K t_n ψ_n(q)].
@inline function breakup_fourier_basis!(
        ψ::Vector{Float64}, jbuf::Vector{Float64}, q::Float64, p::Int, K::Int,
    )
    nmax = p + K + 1
    spherical_bessel_j!(jbuf, q, nmax)
    inv_q = inv(q)
    # inv_q^{p+2}
    inv_qp2 = inv_q
    for _ in 1:(p + 1)
        inv_qp2 *= inv_q
    end
    f0 = double_factorial_odd(p + 1) * jbuf[p + 1] * inv_qp2
    # ψ_n(q) = 2^{p+n} (p+n)! j_{p+n+1}(q) / q^{p+n+1}
    pf = pow2_factorial(p)
    inv_qm = inv_qp2 # = inv_q^{p+2} for n = 1
    for n in 1:K
        m = p + n
        pf *= Float64(2 * m)
        ψ[n] = pf * jbuf[m + 2] * inv_qm
        inv_qm *= inv_q
    end
    return f0
end

# Column-equilibrated, column-pivoted Householder QR solver for min_t ||M t - b||_2.
# Overwrites `M` and `b` in place and returns `(t, residual_norm2)` where `residual_norm2` is
# the squared L₂ residual ||M t - b||_2² from the trailing orthogonal components.
# Pure Julia, zero BLAS/LAPACK calls, trim-safe, never squares the condition number.
function solve_pivoted_least_squares!(M::Matrix{Float64}, b::Vector{Float64})
    nrows, ncols = size(M)
    scales = zeros(Float64, ncols)
    for j in 1:ncols
        s2 = 0.0
        for i in 1:nrows
            s2 += M[i, j] * M[i, j]
        end
        nrm = sqrt(s2)
        scales[j] = nrm
        if nrm > 0.0
            inv_nrm = inv(nrm)
            for i in 1:nrows
                M[i, j] *= inv_nrm
            end
        end
    end

    perm = collect(1:ncols)
    rank = 0
    norm0 = 0.0
    for k in 1:min(nrows, ncols)
        best_j = k
        best_n2 = -1.0
        for j in k:ncols
            s2 = 0.0
            for i in k:nrows
                s2 += M[i, j] * M[i, j]
            end
            if s2 > best_n2
                best_n2 = s2
                best_j = j
            end
        end
        best_n = sqrt(max(best_n2, 0.0))
        if k == 1
            norm0 = best_n
        end
        if norm0 == 0.0 || best_n <= 1.0e-11 * norm0
            break
        end
        if best_j != k
            perm[k], perm[best_j] = perm[best_j], perm[k]
            for i in 1:nrows
                M[i, k], M[i, best_j] = M[i, best_j], M[i, k]
            end
        end

        # Householder reflector for column M[k:nrows, k]
        x1 = M[k, k]
        α = x1 >= 0.0 ? -best_n : best_n
        v1 = x1 - α
        M[k, k] = v1
        v_norm2 = v1 * v1
        for i in (k + 1):nrows
            v_norm2 += M[i, k] * M[i, k]
        end
        if v_norm2 > 0.0
            β = 2.0 / v_norm2
            for j in (k + 1):ncols
                dot_vj = 0.0
                for i in k:nrows
                    dot_vj += M[i, k] * M[i, j]
                end
                fac = β * dot_vj
                for i in k:nrows
                    M[i, j] -= fac * M[i, k]
                end
            end
            dot_vb = 0.0
            for i in k:nrows
                dot_vb += M[i, k] * b[i]
            end
            fac_b = β * dot_vb
            for i in k:nrows
                b[i] -= fac_b * M[i, k]
            end
        end
        M[k, k] = α
        rank = k
    end

    # Back-substitution on R[1:rank, 1:rank] * y = b[1:rank]
    y = zeros(Float64, ncols)
    for k in rank:-1:1
        rhs = b[k]
        for j in (k + 1):rank
            rhs -= M[k, j] * y[j]
        end
        y[k] = rhs / M[k, k]
    end
    t = zeros(Float64, ncols)
    for k in 1:ncols
        orig = perm[k]
        t[orig] = scales[orig] > 0.0 ? y[k] / scales[orig] : 0.0
    end
    residual_norm2 = 0.0
    for i in (rank + 1):nrows
        residual_norm2 += b[i] * b[i]
    end
    return t, residual_norm2
end

# Solve the Natoli-Ceperley L₂ tail minimization for dimensionless cutoff q_c = k_c * r_c,
# smoothness order p, variational basis count K, and Fourier weighting γ (0 for Coulomb, 2 for Dipolar).
# Returns `(poly, tail_l2)` where `poly[m + 1]` is the coefficient c_m of (1 - (r/r_c)²)^m
# for m = 0:(p + K), and `tail_l2 = ∫_{q_c}^∞ q^{2 + 2γ} |f₀(q) + Σ t_n ψ_n(q)|² dq`.
function solve_optimised_breakup(q_c::Float64, p::Int, K::Int, γ::Int)
    # Composite 8-point Gauss-Legendre on [q_c, q_c + 24π] (24 panels of width π)
    # plus 8 wider panels of width 2π out to q_c + 40π.
    n_fine = 24
    n_coarse = 8
    n_panels = n_fine + n_coarse
    n_pts = 8 * n_panels

    M = zeros(Float64, n_pts, K)
    rhs = zeros(Float64, n_pts)
    ψ = zeros(Float64, K)
    jbuf = zeros(Float64, p + K + 3)

    row = 0
    q_left = q_c
    for panel in 1:n_panels
        width = panel <= n_fine ? Float64(π) : 2.0 * Float64(π)
        q_right = q_left + width
        mid = 0.5 * (q_left + q_right)
        half = 0.5 * width
        for gi in 1:4
            xi = GL8_NODES[gi]
            wi = GL8_WEIGHTS[gi]
            for sgn in (-1.0, 1.0)
                row += 1
                q = mid + sgn * half * xi
                wq = half * wi
                f0 = breakup_fourier_basis!(ψ, jbuf, q, p, K)
                q_pow = γ == 0 ? q : q * q * q # q^{1 + γ}
                sw = sqrt(wq) * q_pow
                rhs[row] = -sw * f0
                for n in 1:K
                    M[row, n] = sw * ψ[n]
                end
            end
        end
        q_left = q_right
    end

    t, tail_l2 = solve_pivoted_least_squares!(M, rhs)

    # Assemble full polynomial c_0 .. c_{p+K} of (1 - (r/r_c)²)^m:
    # c_j = β_j = (2j-1)!! / (2j)!! for j = 0..p, and c_{p+n} = t_n for n = 1..K.
    poly = zeros(Float64, p + K + 1)
    β = 1.0
    poly[1] = β
    for j in 1:p
        β *= Float64(2 * j - 1) / Float64(2 * j)
        poly[j + 1] = β
    end
    for n in 1:K
        poly[p + n + 1] = t[n]
    end
    return poly, tail_l2
end

# Exact 3D Fourier transform φ̃_ℓ(k) of the optimised breakup polynomial at q = k * r_c > 0.
function breakup_phi_long_k(
        poly::Vector{Float64}, ψ::Vector{Float64}, jbuf::Vector{Float64},
        q::Float64, rcut::Float64, p::Int, K::Int,
    )
    val = breakup_fourier_basis!(ψ, jbuf, q, p, K)
    for n in 1:K
        val += poly[p + n + 1] * ψ[n]
    end
    return 4π * rcut * rcut * val
end

# Exact q → 0 limit of φ̃_s(k) = ∫_{|r|<=r_c} (1/r - φ_ℓ(r)) d³r:
#     φ̃_s(0) = r_c² [2π / (2p + 3) - 4π Σ_{n=1}^K t_n 2^{p+n} (p+n)! / (2(p+n) + 3)!!].
function breakup_phi_short_zero(poly::Vector{Float64}, rcut::Float64, p::Int, K::Int)
    s = 2π / Float64(2 * p + 3)
    for n in 1:K
        m = p + n
        im0 = 4π * pow2_factorial(m) / double_factorial_odd(m + 2)
        s -= poly[m + 1] * im0
    end
    return rcut * rcut * s
end

# Default dimensionless q_c = k_c * r_c when `OptimisedBreakup.kcut == 0.0`, depending only on
# (tol, order, γ) so that isotropic box scaling preserves q_c identically.
function default_breakup_qc(tol::Float64, order::Int, γ::Int)
    log_inv_tol = -log(tol)
    # A tighter `tol` raises q_c and so lowers the error, which decays as a power of q_c and is not bounded by `tol`.
    base = 5.0 + 0.9 * log_inv_tol + 1.5 * Float64(γ)
    scale = clamp(6.0 / Float64(max(order, 2)), 0.75, 1.8)
    return max(8.0, base * scale)
end

# Horner evaluation of P(u) = Σ_{m=0}^M c_m u^m and its derivatives P', P'', P''', P''''.
@inline function horner_val(c::AbstractVector{Float64}, u::Float64)
    ax = axes(c, 1)
    isempty(ax) && return 0.0
    lo, hi = first(ax), last(ax)
    # bounds: lo = first(ax) <= hi = last(ax) for non-empty ax = axes(c, 1), so hi and every i in (hi - 1):-1:lo lie in eachindex(c)
    p0 = @inbounds c[hi]
    @inbounds for i in (hi - 1):-1:lo
        p0 = p0 * u + c[i]
    end
    return p0
end

@inline function horner_val_d1(c::AbstractVector{Float64}, u::Float64)
    ax = axes(c, 1)
    isempty(ax) && return (0.0, 0.0)
    lo, hi = first(ax), last(ax)
    # bounds: lo = first(ax) <= hi = last(ax) for non-empty ax = axes(c, 1), so hi and every i in (hi - 1):-1:lo lie in eachindex(c)
    p0 = @inbounds c[hi]
    p1 = 0.0
    @inbounds for i in (hi - 1):-1:lo
        p1 = p1 * u + p0
        p0 = p0 * u + c[i]
    end
    return p0, p1
end

@inline function horner_val_d2(c::AbstractVector{Float64}, u::Float64)
    ax = axes(c, 1)
    isempty(ax) && return (0.0, 0.0, 0.0)
    lo, hi = first(ax), last(ax)
    # bounds: lo = first(ax) <= hi = last(ax) for non-empty ax = axes(c, 1), so hi and every i in (hi - 1):-1:lo lie in eachindex(c)
    p0 = @inbounds c[hi]
    p1 = 0.0
    p2 = 0.0
    @inbounds for i in (hi - 1):-1:lo
        p2 = p2 * u + p1
        p1 = p1 * u + p0
        p0 = p0 * u + c[i]
    end
    return p0, p1, 2.0 * p2
end

@inline function horner_val_d3(c::AbstractVector{Float64}, u::Float64)
    ax = axes(c, 1)
    isempty(ax) && return (0.0, 0.0, 0.0, 0.0)
    lo, hi = first(ax), last(ax)
    # bounds: lo = first(ax) <= hi = last(ax) for non-empty ax = axes(c, 1), so hi and every i in (hi - 1):-1:lo lie in eachindex(c)
    p0 = @inbounds c[hi]
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    @inbounds for i in (hi - 1):-1:lo
        p3 = p3 * u + p2
        p2 = p2 * u + p1
        p1 = p1 * u + p0
        p0 = p0 * u + c[i]
    end
    return p0, p1, 2.0 * p2, 6.0 * p3
end

@inline function horner_val_d4(c::AbstractVector{Float64}, u::Float64)
    ax = axes(c, 1)
    isempty(ax) && return (0.0, 0.0, 0.0, 0.0, 0.0)
    lo, hi = first(ax), last(ax)
    # bounds: lo = first(ax) <= hi = last(ax) for non-empty ax = axes(c, 1), so hi and every i in (hi - 1):-1:lo lie in eachindex(c)
    p0 = @inbounds c[hi]
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    p4 = 0.0
    @inbounds for i in (hi - 1):-1:lo
        p4 = p4 * u + p3
        p3 = p3 * u + p2
        p2 = p2 * u + p1
        p1 = p1 * u + p0
        p0 = p0 * u + c[i]
    end
    return p0, p1, 2.0 * p2, 6.0 * p3, 24.0 * p4
end

# Shared 3D reciprocal-space cosine/sincos/Hessian loops (exact accumulation order preserved).
@inline function ewald_3d_recip_sum(
        kx::AbstractVector{Float64}, ky::AbstractVector{Float64}, kz::AbstractVector{Float64},
        wk::AbstractVector{Float64}, dx::Float64, dy::Float64, dz::Float64,
    )
    recip_sum = 0.0
    # bounds: shared_axis intersects the axes of wk, kx, ky, kz
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        recip_sum += wk[m] * cos(kx[m] * dx + ky[m] * dy + kz[m] * dz)
    end
    return recip_sum
end

@inline function ewald_3d_recip_add_val_grad(
        kx::AbstractVector{Float64}, ky::AbstractVector{Float64}, kz::AbstractVector{Float64},
        wk::AbstractVector{Float64}, dx::Float64, dy::Float64, dz::Float64,
        val::Float64, gx::Float64, gy::Float64, gz::Float64,
    )
    # bounds: shared_axis intersects the axes of wk, kx, ky, kz
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        kxm, kym, kzm, wm = kx[m], ky[m], kz[m], wk[m]
        s, c = sincos(kxm * dx + kym * dy + kzm * dz)
        val += wm * c
        ws = wm * s
        gx -= ws * kxm
        gy -= ws * kym
        gz -= ws * kzm
    end
    return val, gx, gy, gz
end

@inline function ewald_3d_recip_add_hessian(
        kx::AbstractVector{Float64}, ky::AbstractVector{Float64}, kz::AbstractVector{Float64},
        wk::AbstractVector{Float64}, dx::Float64, dy::Float64, dz::Float64,
        hxx::Float64, hyy::Float64, hzz::Float64, hxy::Float64, hxz::Float64, hyz::Float64,
    )
    # bounds: shared_axis intersects the axes of wk, kx, ky, kz
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        kxm, kym, kzm = kx[m], ky[m], kz[m]
        wc = wk[m] * cos(kxm * dx + kym * dy + kzm * dz)
        hxx -= wc * kxm * kxm
        hyy -= wc * kym * kym
        hzz -= wc * kzm * kzm
        hxy -= wc * kxm * kym
        hxz -= wc * kxm * kzm
        hyz -= wc * kym * kzm
    end
    return (hxx, hyy, hzz, hxy, hxz, hyz)
end

# Shared dipolar real-space radial factors, gradient and Hessian tensor assembly for a single
# image R = (rx, ry, rz).
@inline function gaussian_dipolar_bc(R2::Float64, α::Float64, two_α::Float64, four_α3::Float64)
    R = sqrt(R2)
    invR = 1.0 / R
    invR2 = invR * invR
    e, q = ewald_exp_erfcx(α * R)
    c = INV_SQRT_PI * e * invR2
    B = c * (q * invR + two_α)
    C = c * (3.0 * q * invR * invR2 + 6.0 * α * invR2 + four_α3)
    return B, C
end

@inline function gaussian_dipolar_bcd(
        R2::Float64, α::Float64, two_α::Float64, four_α3::Float64, twenty_α3::Float64, eight_α5::Float64,
    )
    R = sqrt(R2)
    invR = 1.0 / R
    invR2 = invR * invR
    invR3 = invR * invR2
    invR4 = invR2 * invR2
    e, q = ewald_exp_erfcx(α * R)
    c = INV_SQRT_PI * e * invR2
    B = c * (q * invR + two_α)
    C = c * (3.0 * q * invR3 + 6.0 * α * invR2 + four_α3)
    Dew = c * (15.0 * q * invR3 * invR2 + 30.0 * α * invR4 + twenty_α3 * invR2 + eight_α5)
    return B, C, Dew
end

@inline function gaussian_dipolar_cde(
        R2::Float64, α::Float64, two_α::Float64, four_α3::Float64, eight_α5::Float64, sixteen_α7::Float64,
    )
    R = sqrt(R2)
    invR = 1.0 / R
    invR2 = invR * invR
    e, q = ewald_exp_erfcx(α * R)
    c = INV_SQRT_PI * e * invR2
    B = c * (q * invR + two_α)
    C = 3.0 * B * invR2 + four_α3 * c
    Dew = 5.0 * C * invR2 + eight_α5 * c
    E = 7.0 * Dew * invR2 + sixteen_α7 * c
    return C, Dew, E
end

@inline function optimised_dipolar_bc(
        poly::AbstractVector{Float64}, R2::Float64, inv_rc2::Float64, two_inv_rc3::Float64, four_inv_rc5::Float64,
    )
    invR = inv(sqrt(R2))
    invR2 = invR * invR
    invR3 = invR * invR2
    u = 1.0 - R2 * inv_rc2
    _, p1, p2 = horner_val_d2(poly, u)
    B = invR3 - two_inv_rc3 * p1
    C = 3.0 * invR3 * invR2 - four_inv_rc5 * p2
    return B, C
end

@inline function dipolar_real_val_grad_term(
        rx::Float64, ry::Float64, rz::Float64,
        nx::Float64, ny::Float64, nz::Float64,
        B::Float64, C::Float64, Dew::Float64,
    )
    rn = rx * nx + ry * ny + rz * nz
    rn2 = rn * rn
    dv = B - rn2 * C
    coeff_R = rn2 * Dew - C
    coeff_n = -2.0 * rn * C
    return dv, coeff_R * rx + coeff_n * nx, coeff_R * ry + coeff_n * ny, coeff_R * rz + coeff_n * nz
end

@inline function dipolar_real_hessian_term(
        rx::Float64, ry::Float64, rz::Float64,
        nx::Float64, ny::Float64, nz::Float64,
        C::Float64, Dew::Float64, E::Float64,
    )
    rn = rx * nx + ry * ny + rz * nz
    rn2 = rn * rn
    δ = rn2 * Dew - C
    RR = Dew - rn2 * E
    Rn = 2.0 * rn * Dew
    nn = -2.0 * C
    return (
        δ + RR * rx * rx + 2.0 * Rn * rx * nx + nn * nx * nx,
        δ + RR * ry * ry + 2.0 * Rn * ry * ny + nn * ny * ny,
        δ + RR * rz * rz + 2.0 * Rn * rz * nz + nn * nz * nz,
        RR * rx * ry + Rn * (nx * ry + rx * ny) + nn * nx * ny,
        RR * rx * rz + Rn * (nx * rz + rx * nz) + nn * nx * nz,
        RR * ry * rz + Rn * (ny * rz + ry * nz) + nn * ny * nz,
    )
end

# ---------------------------------------------------------------------------------------------
# Short-range finite-range pair potential from Natoli-Ceperley optimised breakup

"""
    BreakupShortRangePotential <: AbstractPairPotential

Strictly finite-range isotropic short-range Coulomb potential
`v_s(r) = g (1/r - P(1 - (r/r_c)²) / r_c)` for `0 < r < r_c` and `0.0` identically for
`r >= r_c`, constructed by [`optimised_breakup`](@ref). Continuous with vanishing first and
second radial derivatives at `r = r_c` (for smoothness order `p >= 2`), so it enters
[`PairPotentialInteraction`](@ref) (exact matrix-squaring pair propagator, with `CellList`
pruning when used standalone and O(1) range skips inside [`InteractionSum`](@ref)) or
[`PrimitivePairInteraction`](@ref) with zero boundary discontinuity.
"""
struct BreakupShortRangePotential{V <: AbstractVector{Float64}} <: AbstractPairPotential
    g::Float64
    rcut::Float64
    poly::V
    source::UInt64
end

# The splitting α of the Ewald sums of `cell` (chosen when `α` is 0), the cutoff s = α r_cut = k_cut / 2α of both sums
# at the truncation target `tol`, and the volume of the periodic axes (the area of a slab).
function ewald_splitting(cell::Box, open_axis::Int, α::Float64, tol::Float64)
    if open_axis == 0
        Lx, Ly, Lz = cell.length
        V = Lx * Ly * Lz
        L = is_cubic(cell) ? Lx : cbrt(V)
    else
        Lu, Lv = to_slab_periodic(open_axis, cell.length)
        V = Lu * Lv
        L = Lu == Lv ? Lu : sqrt(V)
    end
    α > 0.0 || (α = EWALD_DEFAULT_ALPHA_L / L)
    return α, sqrt(-log(tol)) + 0.5, V
end

# A prepared Ewald sum serves only the cell of side lengths `L` it was built for (`Inf` on an open axis).
function check_ewald_cell(L::NTuple{3, Float64}, cell::Box)
    cell.dim == 3 && all(isapprox.(cell.length, L; rtol = 1.0e-12)) ||
        throw(ArgumentError("the Ewald sums were prepared for cell lengths $L; the system has the cell $cell"))
    return nothing
end

@inline function pair_potential(V::BreakupShortRangePotential, r::Float64)
    r >= V.rcut && return 0.0
    r <= 0.0 && return Inf
    x = r / V.rcut
    u = 1.0 - x * x
    return V.g * (inv(r) - horner_val(V.poly, u) / V.rcut)
end

@inline function pair_potential_and_derivative(V::BreakupShortRangePotential, r::Float64)
    r >= V.rcut && return (0.0, 0.0)
    r <= 0.0 && return (Inf, -Inf)
    inv_rc = inv(V.rcut)
    x = r * inv_rc
    u = 1.0 - x * x
    p0, p1 = horner_val_d1(V.poly, u)
    inv_r = inv(r)
    v = V.g * (inv_r - p0 * inv_rc)
    dv = V.g * (-inv_r * inv_r + 2.0 * r * (inv_rc * inv_rc * inv_rc) * p1)
    return (v, dv)
end

@inline pair_potential_derivative(V::BreakupShortRangePotential, r::Float64) =
    pair_potential_and_derivative(V, r)[2]

@inline function pair_potential_second_derivative(V::BreakupShortRangePotential, r::Float64)
    r >= V.rcut && return 0.0
    r <= 0.0 && return Inf
    inv_rc = inv(V.rcut)
    inv_rc2 = inv_rc * inv_rc
    inv_rc3 = inv_rc2 * inv_rc
    x = r * inv_rc
    u = 1.0 - x * x
    _, p1, p2 = horner_val_d2(V.poly, u)
    inv_r = inv(r)
    inv_r3 = inv_r * inv_r * inv_r
    return V.g * (2.0 * inv_r3 + 2.0 * inv_rc3 * p1 - 4.0 * (r * r) * (inv_rc3 * inv_rc2) * p2)
end

has_gradient(::BreakupShortRangePotential) = true
has_hessian(::BreakupShortRangePotential) = true
repulsion_order(::BreakupShortRangePotential) = 1.0
core_radius(::BreakupShortRangePotential) = 0.0

# Shared grid/cutoff setup and prepared-cell checks for Coulomb and Dipolar Ewald interactions.
function ewald_3d_gaussian_grid(cell::Box, α_in::Float64, tol::Float64)
    Lx, Ly, Lz = cell.length
    α, s, V = ewald_splitting(cell, 0, α_in, tol)
    rcut = s / α
    rcut2 = rcut * rcut
    nmax_x, nmax_y, nmax_z = ceil.(Int, rcut ./ cell.length .+ 0.5)
    kcut = 2.0 * α * s
    kcut2 = kcut * kcut
    k0x, k0y, k0z = 2π / Lx, 2π / Ly, 2π / Lz
    mmax_x, mmax_y, mmax_z = ceil.(Int, kcut ./ (k0x, k0y, k0z))
    inv_4α2 = 1.0 / (4.0 * α * α)
    return (;
        Lx, Ly, Lz, V, α, rcut, rcut2, nmax = (nmax_x, nmax_y, nmax_z),
        kcut, kcut2, k0 = (k0x, k0y, k0z), mmax = (mmax_x, mmax_y, mmax_z), inv_4α2,
    )
end

function ewald_slab_gaussian_grid(cell::Box, open_axis::Int, α_in::Float64, tol::Float64)
    Lu, Lv = to_slab_periodic(open_axis, cell.length)
    α, s, A = ewald_splitting(cell, open_axis, α_in, tol)
    rcut = s / α
    rcut2 = rcut * rcut
    nmax_u = ceil(Int, rcut / Lu + 0.5)
    nmax_v = ceil(Int, rcut / Lv + 0.5)
    nmax = from_slab_vec(open_axis, nmax_u, nmax_v, 0)
    kcut = 2.0 * α * s
    kcut2 = kcut * kcut
    k0u, k0v = 2π / Lu, 2π / Lv
    mmax_u = ceil(Int, kcut / k0u)
    mmax_v = ceil(Int, kcut / k0v)
    inv_2α = 0.5 / α
    return (;
        Lu, Lv, A, α, inv_2α, rcut, rcut2, nmax_u, nmax_v, nmax,
        kcut, kcut2, k0u, k0v, mmax_u, mmax_v,
    )
end

function ewald_require_3d_periodic(cell::Box, name::AbstractString)
    open_axis = ewald_open_axis(cell, name)
    open_axis == 0 || throw(
        ArgumentError("OptimisedBreakup requires a 3D all-periodic cell; use GaussianBreakup() for 2D+1D slab cell $cell"),
    )
    return nothing
end

function ewald_optimised_grid(
        cell::Box, b::OptimisedBreakup, tol::Float64, p_min::Int, γ::Int, name::AbstractString,
    )
    Lx, Ly, Lz = cell.length
    Lmin = min(Lx, min(Ly, Lz))
    V = Lx * Ly * Lz
    p = b.smoothness == 0 ? p_min : b.smoothness
    p >= p_min || throw(
        ArgumentError("OptimisedBreakup for $name requires smoothness >= $p_min (or 0 for auto), got $p"),
    )
    K = b.order
    rcut = b.rcut > 0.0 ? b.rcut : 0.45 * Lmin
    kcut = b.kcut > 0.0 ? b.kcut : default_breakup_qc(tol, K, γ) / rcut
    q_c = kcut * rcut

    poly, tail_l2 = solve_optimised_breakup(q_c, p, K, γ)
    rcut2 = rcut * rcut
    nmax_x = rcut < 0.5 * Lx ? 0 : ceil(Int, rcut / Lx + 0.5)
    nmax_y = rcut < 0.5 * Ly ? 0 : ceil(Int, rcut / Ly + 0.5)
    nmax_z = rcut < 0.5 * Lz ? 0 : ceil(Int, rcut / Lz + 0.5)

    kcut2 = kcut * kcut
    k0x, k0y, k0z = 2π / Lx, 2π / Ly, 2π / Lz
    mmax_x = ceil(Int, kcut / k0x)
    mmax_y = ceil(Int, kcut / k0y)
    mmax_z = ceil(Int, kcut / k0z)
    ψ = zeros(Float64, K)
    jbuf = zeros(Float64, p + K + 3)
    return (;
        Lx, Ly, Lz, V, p, K, rcut, rcut2, kcut, kcut2, poly, tail_l2,
        nmax = (nmax_x, nmax_y, nmax_z), k0 = (k0x, k0y, k0z),
        mmax = (mmax_x, mmax_y, mmax_z), ψ, jbuf,
    )
end

# ---------------------------------------------------------------------------------------------
# 3D and 2D+1D Slab Coulomb Ewald interaction

"""
    EwaldCoulombInteraction(g; α = 0.0, tol = 1e-12, breakup = GaussianBreakup())

Three-dimensional Coulomb pair interaction `v(r) = g / r` (`g > 0`), evaluated by Ewald summation in either:

- a 3D all-periodic orthorhombic cell `Box(Periodic(Lx), Periodic(Ly), Periodic(Lz))` of volume
  `V = Lx * Ly * Lz` with a uniform neutralizing background (`docs/derivations.md` §30, §50);
- a 2D+1D slab cell with two periodic axes and one [`Open`](@ref) axis in any permutation
  (such as `Box(Periodic(Lx), Periodic(Ly), Open())`), using exact Parry/Mazars slab summation
  evaluated overflow-free through `erfcx` (`docs/derivations.md` §56.1). Here the sum holds the
  interaction of the particles alone, which falls as `-2π g |z| / A` at large separation `z` along the
  open axis; a neutralising sheet at `z0` is the external potential `2π g N |z - z0| / A`.

The default `breakup = GaussianBreakup()` uses standard Gaussian Ewald splitting (`erfc(αr)/r`
and `erf(αr)/r`), where `α = 0` chooses the balanced splitting `2.5 / V^(1/3)` (3D) or
`2.5 / A^(1/2)` (slab) and `tol` sets the truncation target (default `1e-12`). Passing
`breakup = OptimisedBreakup(...)` on a 3D all-periodic cell uses the Natoli-Ceperley L₂-optimised
polynomial breakup (`docs/derivations.md` §56.2), giving a strictly finite-range short-range term
(`v_short(r) = 0` for `r >= r_c`) and a compact `k`-space table with much lower error at the same
`(r_c, k_c)`.

The constant per-particle Madelung self-energy
`v_self = (g / 2) lim_{r→0} [V(r) / g - 1 / r]` enters every bead potential so the total
N-particle potential energy is `Σ_{p<q} V(r_p - r_q) + N v_self` in both [`Canonical`](@ref)
and [`GrandCanonical`](@ref).
"""
struct EwaldCoulombInteraction{B <: AbstractEwaldBreakup} <: AbstractInteraction
    g::Float64
    α::Float64
    tol::Float64
    breakup::B
    function EwaldCoulombInteraction(
            g::Real; α::Real = 0.0, tol::Real = 1.0e-12, breakup::AbstractEwaldBreakup = GaussianBreakup(),
        )
        0 < g < Inf || throw(ArgumentError("g must be positive and finite, got $g"))
        0 <= α < Inf || throw(ArgumentError("α must be non-negative and finite, got $α"))
        (breakup isa GaussianBreakup || α == 0.0) || throw(
            ArgumentError("α is only used by GaussianBreakup; omit α (or set α = 0) with $(typeof(breakup))"),
        )
        0 < tol < 1 || throw(ArgumentError("tol must lie in (0, 1), got $tol"))
        return new{typeof(breakup)}(Float64(g), Float64(α), Float64(tol), breakup)
    end
end

"""
    EwaldCoulomb

Prepared three-dimensional or 2D+1D slab Coulomb Ewald interaction, built by
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) from
[`EwaldCoulombInteraction`](@ref). Independent of `τ` and `λ`, so one prepared table can be
shared across temperatures in [`Tempering`](@ref) and [`Replicas`](@ref).
"""
struct EwaldCoulomb{V <: AbstractVector{Float64}, B <: AbstractEwaldBreakup} <: AbstractInteraction
    g::Float64
    L::NTuple{3, Float64}
    open_axis::Int
    α::Float64
    rcut::Float64
    rcut2::Float64
    nmax::NTuple{3, Int}
    bg::Float64
    v_self::Float64
    kx::V
    ky::V
    kz::V
    wk::V
    poly::V
    breakup::B
    grid_source::UInt64 # coupling-independent hash of cell, splitting, cutoff, and breakup
    source::UInt64      # `parameter_hash` of the interaction and cell the sums were computed from
end

function prepare_interaction(::EwaldCoulombInteraction, ::Int, ::Float64, ::Float64)
    throw(ArgumentError("EwaldCoulombInteraction requires a 3D periodic or 2D+1D slab cell: call prepare_interaction(U, dim, τ, λ, cell)"))
end

function prepare_interaction(U::EwaldCoulombInteraction{GaussianBreakup}, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldCoulombInteraction needs dim = 3, got $dim"))
    open_axis = ewald_open_axis(cell, "EwaldCoulombInteraction")
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    if open_axis == 0
        g = ewald_3d_gaussian_grid(cell, U.α, U.tol)
        Lx, Ly, Lz, V, α, rcut, rcut2 = g.Lx, g.Ly, g.Lz, g.V, g.α, g.rcut, g.rcut2
        nmax_x, nmax_y, nmax_z = g.nmax
        kcut, kcut2 = g.kcut, g.kcut2
        k0x, k0y, k0z = g.k0
        mmax_x, mmax_y, mmax_z = g.mmax
        inv_4α2 = g.inv_4α2
        pref = 2.0 * U.g * (4π / V)

        kx = Float64[]
        ky = Float64[]
        kz = Float64[]
        wk = Float64[]
        recip_sum_0 = 0.0
        for mx in 0:mmax_x
            my_lo = mx == 0 ? 0 : -mmax_y
            for my in my_lo:mmax_y
                mz_lo = (mx == 0 && my == 0) ? 1 : -mmax_z
                for mz in mz_lo:mmax_z
                    kxv = k0x * mx
                    kyv = k0y * my
                    kzv = k0z * mz
                    k2 = kxv * kxv + kyv * kyv + kzv * kzv
                    k2 <= kcut2 || continue
                    w = pref * exp(-k2 * inv_4α2) / k2
                    push!(kx, kxv)
                    push!(ky, kyv)
                    push!(kz, kzv)
                    push!(wk, w)
                    recip_sum_0 += w
                end
            end
        end

        real_sum_0 = 0.0
        for nx in (-nmax_x):nmax_x, ny in (-nmax_y):nmax_y, nz in (-nmax_z):nmax_z
            (nx == 0 && ny == 0 && nz == 0) && continue
            rx = nx * Lx
            ry = ny * Ly
            rz = nz * Lz
            R2 = rx * rx + ry * ry + rz * rz
            R2 <= rcut2 || continue
            R = sqrt(R2)
            e, q = ewald_exp_erfcx(α * R)
            real_sum_0 += INV_SQRT_PI * e * q / R
        end
        bg = -U.g * π / (α * α * V)
        v_self = 0.5 * (U.g * real_sum_0 + recip_sum_0 - 2.0 * U.g * α * INV_SQRT_PI + bg)
        grid_src = parameter_hash((cell, 0, α, rcut, kcut, GaussianBreakup(), true), UInt64(0))
        return EwaldCoulomb(
            U.g, (Lx, Ly, Lz), 0, α, rcut, rcut2, (nmax_x, nmax_y, nmax_z), bg, v_self,
            kx, ky, kz, wk, Float64[], GaussianBreakup(), grid_src, parameter_hash((U, cell), UInt64(0)),
        )
    end

    # 2D+1D slab Coulomb Ewald (Parry 1975 / Mazars 2011; docs/derivations.md §56.1)
    g = ewald_slab_gaussian_grid(cell, open_axis, U.α, U.tol)
    Lu, Lv, A, α, inv_2α = g.Lu, g.Lv, g.A, g.α, g.inv_2α
    rcut, rcut2, nmax_u, nmax_v, nmax = g.rcut, g.rcut2, g.nmax_u, g.nmax_v, g.nmax
    kcut, kcut2, k0u, k0v, mmax_u, mmax_v = g.kcut, g.kcut2, g.k0u, g.k0v, g.mmax_u, g.mmax_v
    pref = 2.0 * π * U.g / A

    ku = Float64[]
    kv = Float64[]
    kmag = Float64[]
    wk = Float64[]
    recip_sum_0 = 0.0
    for mu in 0:mmax_u
        mv_lo = mu == 0 ? 1 : -mmax_v
        for mv in mv_lo:mmax_v
            kuv = k0u * mu
            kvv = k0v * mv
            k2 = kuv * kuv + kvv * kvv
            k2 <= kcut2 || continue
            k = sqrt(k2)
            w0 = pref / k
            push!(ku, kuv)
            push!(kv, kvv)
            push!(kmag, k)
            push!(wk, w0)
            e, q = ewald_exp_erfcx(k * inv_2α)
            recip_sum_0 += w0 * (2.0 * INV_SQRT_PI * e * q)
        end
    end

    real_sum_0 = 0.0
    for nu in (-nmax_u):nmax_u, nv in (-nmax_v):nmax_v
        (nu == 0 && nv == 0) && continue
        ru = nu * Lu
        rv = nv * Lv
        R2 = ru * ru + rv * rv
        R2 <= rcut2 || continue
        R = sqrt(R2)
        e, q = ewald_exp_erfcx(α * R)
        real_sum_0 += INV_SQRT_PI * e * q / R
    end
    # k_∥ = 0 slab term at z = 0 is -2√π g / (α A); bg stores -2π g / A for reuse at z != 0.
    bg = -2.0 * π * U.g / A
    v_k0_at_0 = bg * INV_SQRT_PI / α
    v_self = 0.5 * (U.g * real_sum_0 + recip_sum_0 - 2.0 * U.g * α * INV_SQRT_PI + v_k0_at_0)
    grid_src = parameter_hash((cell, open_axis, α, rcut, kcut, GaussianBreakup(), true), UInt64(0))
    return EwaldCoulomb(
        U.g, cell.length, open_axis, α, rcut, rcut2, nmax, bg, v_self,
        ku, kv, kmag, wk, Float64[], GaussianBreakup(), grid_src, parameter_hash((U, cell), UInt64(0)),
    )
end

function prepare_coulomb_optimised(
        U::EwaldCoulombInteraction{OptimisedBreakup}, cell::Box; include_short::Bool = true,
    )
    ewald_require_3d_periodic(cell, "EwaldCoulombInteraction")
    b = U.breakup
    g = ewald_optimised_grid(cell, b, U.tol, 2, 0, "EwaldCoulombInteraction")
    Lx, Ly, Lz, V, p, K = g.Lx, g.Ly, g.Lz, g.V, g.p, g.K
    rcut, rcut2, kcut, kcut2, poly, tail_l2 = g.rcut, g.rcut2, g.kcut, g.kcut2, g.poly, g.tail_l2
    nmax_x, nmax_y, nmax_z = g.nmax
    k0x, k0y, k0z = g.k0
    mmax_x, mmax_y, mmax_z = g.mmax
    ψ, jbuf = g.ψ, g.jbuf
    pref = 2.0 * U.g / V
    phi_slice = fill(NaN, mmax_y + 1, mmax_z + 1)

    kx = Float64[]
    ky = Float64[]
    kz = Float64[]
    wk = Float64[]
    recip_sum_0 = 0.0
    for mx in 0:mmax_x
        fill!(phi_slice, NaN)
        my_lo = mx == 0 ? 0 : -mmax_y
        for my in my_lo:mmax_y
            row = abs(my) + 1
            mz_lo = (mx == 0 && my == 0) ? 1 : -mmax_z
            for mz in mz_lo:mmax_z
                kxv = k0x * mx
                kyv = k0y * my
                kzv = k0z * mz
                k2 = kxv * kxv + kyv * kyv + kzv * kzv
                k2 <= kcut2 || continue
                col = abs(mz) + 1
                phi_k = phi_slice[row, col]
                if isnan(phi_k)
                    phi_k = breakup_phi_long_k(poly, ψ, jbuf, sqrt(k2) * rcut, rcut, p, K)
                    phi_slice[row, col] = phi_k
                end
                w = pref * phi_k
                push!(kx, kxv)
                push!(ky, kyv)
                push!(kz, kzv)
                push!(wk, w)
                recip_sum_0 += w
            end
        end
    end

    real_sum_0 = 0.0
    for nx in (-nmax_x):nmax_x, ny in (-nmax_y):nmax_y, nz in (-nmax_z):nmax_z
        (nx == 0 && ny == 0 && nz == 0) && continue
        rx = nx * Lx
        ry = ny * Ly
        rz = nz * Lz
        R2 = rx * rx + ry * ry + rz * rz
        R2 < rcut2 || continue
        R = sqrt(R2)
        u = 1.0 - R2 / rcut2
        real_sum_0 += inv(R) - horner_val(poly, u) / rcut
    end
    phi_s_0 = breakup_phi_short_zero(poly, rcut, p, K)
    bg = -U.g * phi_s_0 / V
    phi_l_at_0 = horner_val(poly, 1.0) / rcut
    v_self = 0.5 * (U.g * real_sum_0 + recip_sum_0 - U.g * phi_l_at_0 + bg)

    # Continuum estimate of cell RMS potential error: √[(1 / (V (2π)³)) ∫_{k>k_c} 4π k² (g φ̃_ℓ(k))² dk]
    # With φ̃_ℓ(k) = 4π r_c² [f₀(q) + Σ t_n ψ_n(q)] and q = k r_c:
    # ∫_{k>k_c} 4π k² φ̃_ℓ(k)² dk = 64 π³ r_c * tail_l2, divided by 8 π³ V gives 8 r_c / V * tail_l2.
    rms_error = U.g * sqrt(max(0.0, (8.0 * rcut / V) * tail_l2))

    ewald_rcut = include_short ? rcut : 0.0
    ewald_rcut2 = include_short ? rcut2 : 0.0
    ewald_nmax = include_short ? (nmax_x, nmax_y, nmax_z) : (0, 0, 0)
    ewald_poly = include_short ? poly : Float64[]
    grid_src = parameter_hash((cell, 0, 0.0, rcut, kcut, b, include_short), UInt64(0))
    src = parameter_hash((U, cell, include_short), UInt64(0))
    U_prep = EwaldCoulomb(
        U.g, (Lx, Ly, Lz), 0, 0.0, ewald_rcut, ewald_rcut2, ewald_nmax, bg, v_self,
        kx, ky, kz, wk, ewald_poly, b, grid_src, src,
    )
    return U_prep, poly, rcut, kcut, rms_error
end

function prepare_interaction(U::EwaldCoulombInteraction{OptimisedBreakup}, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldCoulombInteraction needs dim = 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    U_prep, _, _, _, _ = prepare_coulomb_optimised(U, cell; include_short = true)
    return U_prep
end

"""
    optimised_breakup(U::EwaldCoulombInteraction, cell::Box; rcut = 0.0, kcut = 0.0, order = 6, smoothness = 2)

Compute the Natoli-Ceperley optimised breakup of a 3D all-periodic Coulomb interaction `U` in
`cell`, returning a named tuple `(short, long, rcut, kcut, rms_error)`:

- `short::BreakupShortRangePotential`: strictly finite-range isotropic pair potential vanishing
  smoothly with its derivatives at `rcut < min(Lx, Ly, Lz)/2`, ready for
  [`PairPotentialInteraction`](@ref) (exact matrix-squaring pair action, with `CellList` pruning
  when used standalone and O(1) range skips inside [`InteractionSum`](@ref)) or
  [`PrimitivePairInteraction`](@ref);
- `long::EwaldCoulomb`: smooth reciprocal-space long-range interaction carrying the `|k| <= kcut`
  Fourier table, neutralising background, and Madelung self-energy, to combine with `short` via
  [`InteractionSum`](@ref);
- `rcut::Float64`, `kcut::Float64`: real-space and reciprocal-space cutoffs;
- `rms_error::Float64`: estimated L₂ root-mean-square potential error over the cell from the
  omitted `|k| > kcut` tail.
"""
function optimised_breakup(
        U::EwaldCoulombInteraction, cell::Box;
        rcut::Real = U.breakup isa OptimisedBreakup ? U.breakup.rcut : 0.0,
        kcut::Real = U.breakup isa OptimisedBreakup ? U.breakup.kcut : 0.0,
        order::Integer = U.breakup isa OptimisedBreakup ? U.breakup.order : 6,
        smoothness::Integer = (U.breakup isa OptimisedBreakup && U.breakup.smoothness > 0) ? U.breakup.smoothness : 2,
    )
    open_axis = ewald_open_axis(cell, "optimised_breakup")
    open_axis == 0 || throw(ArgumentError("optimised_breakup requires a 3D all-periodic cell, got $cell"))
    Lmin = min_periodic_length(cell)
    rc = Float64(rcut)
    if rc > 0.0 && 2.0 * rc >= Lmin
        throw(ArgumentError("optimised_breakup requires rcut < min(Lx, Ly, Lz)/2 = $(0.5 * Lmin) so the short-range potential fits in one minimum image, got $rc"))
    end
    b = OptimisedBreakup(; rcut = rc, kcut, order, smoothness)
    U_opt = EwaldCoulombInteraction(U.g; U.α, U.tol, breakup = b)
    U_long, poly, rc_eff, kc_eff, rms_error = prepare_coulomb_optimised(U_opt, cell; include_short = false)
    short = BreakupShortRangePotential(U.g, rc_eff, poly, name_hash("BreakupShortRangePotential", parameter_hash((U_opt, cell), UInt64(0))))
    return (; short, long = U_long, rcut = rc_eff, kcut = kc_eff, rms_error)
end

function prepare_interaction(U::EwaldCoulomb, dim::Int, τ::Float64, λ::Float64)
    dim == 3 || throw(ArgumentError("EwaldCoulomb needs dim = 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    return U
end

function prepare_interaction(U::EwaldCoulomb, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldCoulomb needs dim = 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    check_ewald_cell(U.L, cell)
    return U
end

has_bead_terms(::EwaldCoulomb) = true
is_anisotropic(::EwaldCoulomb) = true
has_vector_gradient(::EwaldCoulomb) = true
has_vector_gradient_parameter_derivative(::EwaldCoulomb) = true
has_vector_hessian(::EwaldCoulomb) = true
has_cell_scaling(U::EwaldCoulomb) = U.open_axis == 0 && U.rcut2 > 0.0 && ewald_scaling_invariant(U.breakup)
cell_scaling_degree(::EwaldCoulomb) = -1.0
repulsion_order(U::EwaldCoulomb) = U.rcut2 > 0.0 ? 1.0 : 0.0
has_parameter_derivative(::EwaldCoulomb) = true
has_linear_parameter_derivative(::EwaldCoulomb) = true
@inline derivative_interaction(U::EwaldCoulomb) = (U, inv(U.g))
has_pair_action_mixed_derivative(::EwaldCoulomb) = true
has_centroid_virial_parameter_derivative(::EwaldCoulomb) = true
has_virial(::EwaldCoulomb) = true
has_pair_virial_parameter_derivative(::EwaldCoulomb) = true
interaction_self_energy(U::EwaldCoulomb) = U.v_self
interaction_self_energy_parameter_derivative(U::EwaldCoulomb) = U.v_self / U.g

@inline function pair_value_and_gradient_vec_parameter_derivative(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64)
    v, gx, gy, gz = pair_value_and_gradient_vec(U, dx, dy, dz)
    invg = inv(U.g)
    return (v * invg, gx * invg, gy * invg, gz * invg)
end

@inline bead_pair_action(::EwaldCoulomb, g, g′, τ) = -τ / 2 * (g + g′)
@inline bead_pair_action_derivative(::EwaldCoulomb, g, g′, τ) = -(g + g′) / 2

# 2D+1D slab Coulomb evaluation helpers (open_axis ∈ {1, 2, 3})
function slab_coulomb_bead_term(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    real_sum = 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                R = sqrt(R2)
                e, q = ewald_exp_erfcx(α * R)
                real_sum += INV_SQRT_PI * e * q / R
            end
        end
    end
    recip_sum = 0.0
    inv_2α = 0.5 / α
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        f0, _, _ = slab_kernel_f0_f1(kmag[m], z, α, inv_2α)
        recip_sum += wk[m] * cos(ku[m] * u + kv[m] * v) * f0
    end
    αz = α * z
    e_z = αz * αz > 745.0 ? 0.0 : exp(-αz * αz)
    k0_term = U.bg * (z * ewald_erf(αz) + e_z * INV_SQRT_PI / α)
    return U.g * real_sum + recip_sum + k0_term
end

function slab_coulomb_value_and_gradient(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64, sgn::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    two_α = 2.0 * α
    real_sum = 0.0
    gu_r, gv_r, gz_r = 0.0, 0.0, 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e
                real_sum += c * q * invR
                B = c * invR2 * (q * invR + two_α)
                gu_r -= B * ru
                gv_r -= B * rv
                gz_r -= B * z
            end
        end
    end
    g = U.g
    val = g * real_sum
    gu, gv, gz = g * gu_r, g * gv_r, g * gz_r
    inv_2α = 0.5 / α
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        kum, kvm, km, wm = ku[m], kv[m], kmag[m], wk[m]
        s, c = sincos(kum * u + kvm * v)
        f0, df0, _ = slab_kernel_f0_f1(km, z, α, inv_2α)
        val += wm * c * f0
        ws = wm * s * f0
        gu -= ws * kum
        gv -= ws * kvm
        gz += wm * c * df0
    end
    αz = α * z
    erf_αz = ewald_erf(αz)
    e_z = αz * αz > 745.0 ? 0.0 : exp(-αz * αz)
    val += U.bg * (z * erf_αz + e_z * INV_SQRT_PI / α)
    gz += U.bg * erf_αz
    gx, gy, gzc = from_slab_vec(oa, gu, gv, gz)
    return (val, sgn * gx, sgn * gy, sgn * gzc)
end

function slab_coulomb_hessian(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α * α
    huu, hvv, hzz, huv, huz, hvz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_α)
                C = 3.0 * B * invR2 + four_α3 * c
                huu += C * ru * ru - B
                hvv += C * rv * rv - B
                hzz += C * z2 - B
                huv += C * ru * rv
                huz += C * ru * z
                hvz += C * rv * z
            end
        end
    end
    g = U.g
    huu, hvv, hzz, huv, huz, hvz = g * huu, g * hvv, g * hzz, g * huv, g * huz, g * hvz
    inv_2α = 0.5 / α
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        kum, kvm, km, wm = ku[m], kv[m], kmag[m], wk[m]
        s, c = sincos(kum * u + kvm * v)
        f0, df0, d2f0, _ = slab_kernel_f0_f1_f2(km, z, α, inv_2α)
        wcf0 = wm * c * f0
        huu -= wcf0 * kum * kum
        hvv -= wcf0 * kvm * kvm
        huv -= wcf0 * kum * kvm
        wsdf0 = wm * s * df0
        huz -= wsdf0 * kum
        hvz -= wsdf0 * kvm
        hzz += wm * c * d2f0
    end
    αz = α * z
    e_z = αz * αz > 745.0 ? 0.0 : exp(-αz * αz)
    hzz += U.bg * (2.0 * α * INV_SQRT_PI) * e_z
    return from_slab_hess(oa, huu, hvv, hzz, huv, huz, hvz)
end

# GaussianBreakup Coulomb evaluation (3D path bit-identical to original)
function bead_term_vec(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return Inf
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_coulomb_bead_term(U, dx, dy, dz)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    real_sum = 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                R = sqrt(R2)
                e, q = ewald_exp_erfcx(α * R)
                real_sum += INV_SQRT_PI * e * q / R
            end
        end
    end
    recip_sum = ewald_3d_recip_sum(U.kx, U.ky, U.kz, U.wk, dx, dy, dz)
    return U.g * real_sum + recip_sum + U.bg
end

function pair_value_and_gradient_vec(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return (Inf, 0.0, 0.0, 0.0)
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_coulomb_value_and_gradient(U, dx, dy, dz, sgn)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    real_sum = 0.0
    gx_r, gy_r, gz_r = 0.0, 0.0, 0.0
    two_α = 2.0 * α
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e
                real_sum += c * q * invR
                B = c * invR2 * (q * invR + two_α)
                gx_r -= B * rx
                gy_r -= B * ry
                gz_r -= B * rz
            end
        end
    end
    g = U.g
    val, gx, gy, gz = ewald_3d_recip_add_val_grad(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, g * real_sum + U.bg, g * gx_r, g * gy_r, g * gz_r,
    )
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

function pair_hessian_vec(U::EwaldCoulomb{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_coulomb_hessian(U, dx, dy, dz)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α * α
    hxx, hyy, hzz, hxy, hxz, hyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_α)
                C = 3.0 * B * invR2 + four_α3 * c
                hxx += C * rx * rx - B
                hyy += C * ry * ry - B
                hzz += C * rz * rz - B
                hxy += C * rx * ry
                hxz += C * rx * rz
                hyz += C * ry * rz
            end
        end
    end
    g = U.g
    return ewald_3d_recip_add_hessian(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, g * hxx, g * hyy, g * hzz, g * hxy, g * hxz, g * hyz,
    )
end

# OptimisedBreakup Coulomb evaluation (both full v_s + v_l when rcut2 > 0 and pure long-range v_l when rcut2 == 0)
function bead_term_vec(U::EwaldCoulomb{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    rcut2 = U.rcut2
    if rcut2 > 0.0 && dx == 0.0 && dy == 0.0 && dz == 0.0
        return Inf
    end
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    real_sum = 0.0
    if rcut2 > 0.0
        Lx, Ly, Lz = U.L
        nmax_x, nmax_y, nmax_z = U.nmax
        inv_rc = inv(U.rcut)
        inv_rc2 = inv_rc * inv_rc
        poly = U.poly
        for nx in (-nmax_x):nmax_x
            rx = dx + nx * Lx
            rx2 = rx * rx
            rx2 >= rcut2 && continue
            for ny in (-nmax_y):nmax_y
                ry = dy + ny * Ly
                rxy2 = rx2 + ry * ry
                rxy2 >= rcut2 && continue
                for nz in (-nmax_z):nmax_z
                    rz = dz + nz * Lz
                    R2 = rxy2 + rz * rz
                    R2 < rcut2 || continue
                    u = 1.0 - R2 * inv_rc2
                    real_sum += inv(sqrt(R2)) - horner_val(poly, u) * inv_rc
                end
            end
        end
    end
    recip_sum = ewald_3d_recip_sum(U.kx, U.ky, U.kz, U.wk, dx, dy, dz)
    return U.g * real_sum + recip_sum + U.bg
end

function pair_value_and_gradient_vec(U::EwaldCoulomb{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    rcut2 = U.rcut2
    if rcut2 > 0.0 && dx == 0.0 && dy == 0.0 && dz == 0.0
        return (Inf, 0.0, 0.0, 0.0)
    end
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
    real_sum = 0.0
    gx_r, gy_r, gz_r = 0.0, 0.0, 0.0
    if rcut2 > 0.0
        Lx, Ly, Lz = U.L
        nmax_x, nmax_y, nmax_z = U.nmax
        inv_rc = inv(U.rcut)
        inv_rc2 = inv_rc * inv_rc
        two_inv_rc3 = 2.0 * inv_rc2 * inv_rc
        poly = U.poly
        for nx in (-nmax_x):nmax_x
            rx = dx + nx * Lx
            rx2 = rx * rx
            rx2 >= rcut2 && continue
            for ny in (-nmax_y):nmax_y
                ry = dy + ny * Ly
                rxy2 = rx2 + ry * ry
                rxy2 >= rcut2 && continue
                for nz in (-nmax_z):nmax_z
                    rz = dz + nz * Lz
                    R2 = rxy2 + rz * rz
                    R2 < rcut2 || continue
                    invR = inv(sqrt(R2))
                    invR3 = invR * invR * invR
                    u = 1.0 - R2 * inv_rc2
                    p0, p1 = horner_val_d1(poly, u)
                    real_sum += invR - p0 * inv_rc
                    B = invR3 - two_inv_rc3 * p1
                    gx_r -= B * rx
                    gy_r -= B * ry
                    gz_r -= B * rz
                end
            end
        end
    end
    g = U.g
    val, gx, gy, gz = ewald_3d_recip_add_val_grad(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, g * real_sum + U.bg, g * gx_r, g * gy_r, g * gz_r,
    )
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

function pair_hessian_vec(U::EwaldCoulomb{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    rcut2 = U.rcut2
    if rcut2 > 0.0 && dx == 0.0 && dy == 0.0 && dz == 0.0
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    hxx, hyy, hzz, hxy, hxz, hyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if rcut2 > 0.0
        Lx, Ly, Lz = U.L
        nmax_x, nmax_y, nmax_z = U.nmax
        inv_rc = inv(U.rcut)
        inv_rc2 = inv_rc * inv_rc
        two_inv_rc3 = 2.0 * inv_rc2 * inv_rc
        four_inv_rc5 = 4.0 * inv_rc2 * inv_rc2 * inv_rc
        poly = U.poly
        for nx in (-nmax_x):nmax_x
            rx = dx + nx * Lx
            rx2 = rx * rx
            rx2 >= rcut2 && continue
            for ny in (-nmax_y):nmax_y
                ry = dy + ny * Ly
                rxy2 = rx2 + ry * ry
                rxy2 >= rcut2 && continue
                for nz in (-nmax_z):nmax_z
                    rz = dz + nz * Lz
                    R2 = rxy2 + rz * rz
                    R2 < rcut2 || continue
                    invR = inv(sqrt(R2))
                    invR2 = invR * invR
                    invR3 = invR * invR2
                    u = 1.0 - R2 * inv_rc2
                    _, p1, p2 = horner_val_d2(poly, u)
                    B = invR3 - two_inv_rc3 * p1
                    C = 3.0 * invR3 * invR2 - four_inv_rc5 * p2
                    hxx += C * rx * rx - B
                    hyy += C * ry * ry - B
                    hzz += C * rz * rz - B
                    hxy += C * rx * ry
                    hxz += C * rx * rz
                    hyz += C * ry * rz
                end
            end
        end
    end
    g = U.g
    return ewald_3d_recip_add_hessian(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, g * hxx, g * hyy, g * hzz, g * hxy, g * hxz, g * hyz,
    )
end

bead_term(::EwaldCoulomb, rr) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))
pair_action(::EwaldCoulomb, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))
pair_action_derivative(::EwaldCoulomb, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))

# ---------------------------------------------------------------------------------------------
# 3D and 2D+1D Slab Dipolar Ewald interaction (aligned dipoles)

"""
    EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0), rcore = 0.0, α = 0.0, tol = 1e-12, breakup = GaussianBreakup())

Three-dimensional aligned dipolar pair interaction

    v_dd(r) = D [1 - 3 (r̂ · n̂)²] / r³

(`D > 0`, polarization unit vector `n̂ = axis / |axis|`), evaluated by Ewald summation in either:

- a 3D all-periodic orthorhombic cell `Box(Periodic(Lx), Periodic(Ly), Periodic(Lz))` with
  spherical-shell (vacuum) boundary conditions (`docs/derivations.md` §30, §50);
- a 2D+1D slab cell with two periodic axes and one [`Open`](@ref) axis in any permutation
  (such as `Box(Periodic(Lx), Periodic(Ly), Open())`), where the 2D lattice sum is absolutely
  convergent and evaluated overflow-free through `erfcx` (`docs/derivations.md` §56.1).

In both geometries the dipolar tensor is identically traceless
(`V(r; x̂) + V(r; ŷ) + V(r; ẑ) = 0` and `v_self(x̂) + v_self(ŷ) + v_self(ẑ) = 0`).
Passing `breakup = OptimisedBreakup(...)` on a 3D all-periodic cell uses the Natoli-Ceperley
L₂-optimised smooth polynomial breakup (`docs/derivations.md` §56.2) with default `smoothness = 4`
so dipolar potential, gradient, and Hessian vanish continuously at `r = r_c`.

Because bare 3D dipoles are head-to-tail attractive (`-2D/r³ → -∞`), primitive-action PIMC
simulations require a non-zero short-range hard-core radius `rcore > 0` (`V = +∞` for
`|r| < rcore`, with `2 * rcore < min_periodic_length(cell)`) to prevent collapse; `rcore = 0.0`
(the default) evaluates the exact unregularized dipolar Ewald sum (supported by fourth-order
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions).
"""
struct EwaldDipolarInteraction{B <: AbstractEwaldBreakup} <: AbstractInteraction
    D::Float64
    nx::Float64
    ny::Float64
    nz::Float64
    rcore::Float64
    α::Float64
    tol::Float64
    breakup::B
    function EwaldDipolarInteraction(
            D::Real; axis = (0.0, 0.0, 1.0), rcore::Real = 0.0, α::Real = 0.0, tol::Real = 1.0e-12,
            breakup::AbstractEwaldBreakup = GaussianBreakup(),
        )
        0 < D < Inf || throw(ArgumentError("D must be positive and finite, got $D"))
        length(axis) == 3 || throw(ArgumentError("axis must have length 3, got $(length(axis))"))
        ax, ay, az = Float64(axis[1]), Float64(axis[2]), Float64(axis[3])
        isfinite(ax) && isfinite(ay) && isfinite(az) || throw(ArgumentError("axis components must be finite"))
        nrm = sqrt(ax * ax + ay * ay + az * az)
        nrm > 0.0 || throw(ArgumentError("axis must be non-zero"))
        0 <= rcore < Inf || throw(ArgumentError("rcore must be non-negative and finite, got $rcore"))
        0 <= α < Inf || throw(ArgumentError("α must be non-negative and finite, got $α"))
        (breakup isa GaussianBreakup || α == 0.0) || throw(
            ArgumentError("α is only used by GaussianBreakup; omit α (or set α = 0) with $(typeof(breakup))"),
        )
        0 < tol < 1 || throw(ArgumentError("tol must lie in (0, 1), got $tol"))
        return new{typeof(breakup)}(Float64(D), ax / nrm, ay / nrm, az / nrm, Float64(rcore), Float64(α), Float64(tol), breakup)
    end
end

"""
    EwaldDipolar

Prepared three-dimensional or 2D+1D slab aligned dipolar Ewald interaction, built by
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) from
[`EwaldDipolarInteraction`](@ref). Independent of `τ` and `λ`.
"""
struct EwaldDipolar{V <: AbstractVector{Float64}, B <: AbstractEwaldBreakup} <: AbstractInteraction
    D::Float64
    nx::Float64
    ny::Float64
    nz::Float64
    rcore::Float64
    rcore2::Float64
    L::NTuple{3, Float64}
    open_axis::Int
    α::Float64
    rcut::Float64
    rcut2::Float64
    nmax::NTuple{3, Int}
    surface::Float64
    v_self::Float64
    kx::V
    ky::V
    kz::V
    wk::V
    poly::V
    breakup::B
    grid_source::UInt64 # coupling-independent hash of cell, splitting, cutoff, and breakup
    source::UInt64      # `parameter_hash` of the interaction and cell the sums were computed from
end

function prepare_interaction(::EwaldDipolarInteraction, ::Int, ::Float64, ::Float64)
    throw(ArgumentError("EwaldDipolarInteraction requires a 3D periodic or 2D+1D slab cell: call prepare_interaction(U, dim, τ, λ, cell)"))
end

function prepare_interaction(U::EwaldDipolarInteraction{GaussianBreakup}, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldDipolarInteraction needs dim = 3, got $dim"))
    open_axis = ewald_open_axis(cell, "EwaldDipolarInteraction")
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    Lmin = min_periodic_length(cell)
    2.0 * U.rcore < Lmin ||
        throw(ArgumentError("rcore = $(U.rcore) must be below half the shortest periodic axis L/2 = $(Lmin / 2)"))
    dnx, dny, dnz = U.nx, U.ny, U.nz

    if open_axis == 0
        g = ewald_3d_gaussian_grid(cell, U.α, U.tol)
        Lx, Ly, Lz, V, α, rcut, rcut2 = g.Lx, g.Ly, g.Lz, g.V, g.α, g.rcut, g.rcut2
        nmax_x, nmax_y, nmax_z = g.nmax
        kcut, kcut2 = g.kcut, g.kcut2
        k0x, k0y, k0z = g.k0
        mmax_x, mmax_y, mmax_z = g.mmax
        inv_4α2 = g.inv_4α2
        pref = 2.0 * U.D * (4π / V)

        kx = Float64[]
        ky = Float64[]
        kz = Float64[]
        wk = Float64[]
        recip_sum_0 = 0.0
        for mx in 0:mmax_x
            my_lo = mx == 0 ? 0 : -mmax_y
            for my in my_lo:mmax_y
                mz_lo = (mx == 0 && my == 0) ? 1 : -mmax_z
                for mz in mz_lo:mmax_z
                    kxv = k0x * mx
                    kyv = k0y * my
                    kzv = k0z * mz
                    k2 = kxv * kxv + kyv * kyv + kzv * kzv
                    k2 <= kcut2 || continue
                    kn = kxv * dnx + kyv * dny + kzv * dnz
                    kn == 0.0 && continue
                    w = pref * (kn * kn / k2) * exp(-k2 * inv_4α2)
                    push!(kx, kxv)
                    push!(ky, kyv)
                    push!(kz, kzv)
                    push!(wk, w)
                    recip_sum_0 += w
                end
            end
        end

        real_sum_0 = 0.0
        two_α = 2.0 * α
        four_α3 = 4.0 * α * α * α
        for nx in (-nmax_x):nmax_x, ny in (-nmax_y):nmax_y, nz in (-nmax_z):nmax_z
            (nx == 0 && ny == 0 && nz == 0) && continue
            rx = nx * Lx
            ry = ny * Ly
            rz = nz * Lz
            R2 = rx * rx + ry * ry + rz * rz
            R2 <= rcut2 || continue
            B, C = gaussian_dipolar_bc(R2, α, two_α, four_α3)
            rn = rx * dnx + ry * dny + rz * dnz
            real_sum_0 += B - rn * rn * C
        end
        surface = U.D * (4π / (3.0 * V))
        v_self = 0.5 * (U.D * real_sum_0 + recip_sum_0 - U.D * (4.0 * α * α * α / 3.0) * INV_SQRT_PI + surface)
        grid_src = parameter_hash((cell, 0, dnx, dny, dnz, U.rcore, α, rcut, kcut, GaussianBreakup()), UInt64(0))
        return EwaldDipolar(
            U.D, dnx, dny, dnz, U.rcore, U.rcore * U.rcore, (Lx, Ly, Lz), 0, α, rcut, rcut2,
            (nmax_x, nmax_y, nmax_z), surface, v_self, kx, ky, kz, wk, Float64[],
            GaussianBreakup(), grid_src, parameter_hash((U, cell), UInt64(0)),
        )
    end

    # 2D+1D slab Dipolar Ewald (docs/derivations.md §56.1)
    nu_d, nv_d, nw_d = to_slab_coords(open_axis, dnx, dny, dnz)
    g = ewald_slab_gaussian_grid(cell, open_axis, U.α, U.tol)
    Lu, Lv, A, α, inv_2α = g.Lu, g.Lv, g.A, g.α, g.inv_2α
    rcut, rcut2, nmax_u, nmax_v, nmax = g.rcut, g.rcut2, g.nmax_u, g.nmax_v, g.nmax
    kcut, kcut2, k0u, k0v, mmax_u, mmax_v = g.kcut, g.kcut2, g.k0u, g.k0v, g.mmax_u, g.mmax_v
    pref = 2.0 * π * U.D / A
    nw2 = nw_d * nw_d
    four_α_invsqpi = 4.0 * α * INV_SQRT_PI

    ku = Float64[]
    kv = Float64[]
    kmag = Float64[]
    wk = Float64[]
    recip_sum_0 = 0.0
    for mu in 0:mmax_u
        mv_lo = mu == 0 ? 1 : -mmax_v
        for mv in mv_lo:mmax_v
            kuv = k0u * mu
            kvv = k0v * mv
            k2 = kuv * kuv + kvv * kvv
            k2 <= kcut2 || continue
            kn = kuv * nu_d + kvv * nv_d
            (kn == 0.0 && nw_d == 0.0) && continue
            k = sqrt(k2)
            w0 = pref / k
            push!(ku, kuv)
            push!(kv, kvv)
            push!(kmag, k)
            push!(wk, w0)
            e, q = ewald_exp_erfcx(k * inv_2α)
            f0 = 2.0 * INV_SQRT_PI * e * q
            d2f0 = k2 * f0 - four_α_invsqpi * k * e
            recip_sum_0 += w0 * (kn * kn * f0 - nw2 * d2f0)
        end
    end

    real_sum_0 = 0.0
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α * α
    for nu in (-nmax_u):nmax_u, nv in (-nmax_v):nmax_v
        (nu == 0 && nv == 0) && continue
        ru = nu * Lu
        rv = nv * Lv
        R2 = ru * ru + rv * rv
        R2 <= rcut2 || continue
        B, C = gaussian_dipolar_bc(R2, α, two_α, four_α3)
        rn = ru * nu_d + rv * nv_d
        real_sum_0 += B - rn * rn * C
    end
    # k_∥ = 0 slab dipolar term: surface * exp(-α² z²), where surface = 4 α √π D n_w² / A.
    surface = 4.0 * α * sqrt(π) * U.D * nw2 / A
    v_self = 0.5 * (U.D * real_sum_0 + recip_sum_0 - U.D * (4.0 * α * α * α / 3.0) * INV_SQRT_PI + surface)
    grid_src = parameter_hash((cell, open_axis, dnx, dny, dnz, U.rcore, α, rcut, kcut, GaussianBreakup()), UInt64(0))
    return EwaldDipolar(
        U.D, dnx, dny, dnz, U.rcore, U.rcore * U.rcore, cell.length, open_axis, α, rcut, rcut2,
        nmax, surface, v_self, ku, kv, kmag, wk, Float64[],
        GaussianBreakup(), grid_src, parameter_hash((U, cell), UInt64(0)),
    )
end

function prepare_interaction(U::EwaldDipolarInteraction{OptimisedBreakup}, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldDipolarInteraction needs dim = 3, got $dim"))
    ewald_require_3d_periodic(cell, "EwaldDipolarInteraction")
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    Lmin = min_periodic_length(cell)
    2.0 * U.rcore < Lmin ||
        throw(ArgumentError("rcore = $(U.rcore) must be below half the shortest periodic axis L/2 = $(Lmin / 2)"))
    b = U.breakup
    g = ewald_optimised_grid(cell, b, U.tol, 4, 2, "EwaldDipolarInteraction")
    Lx, Ly, Lz, V, p, K = g.Lx, g.Ly, g.Lz, g.V, g.p, g.K
    rcut, rcut2, kcut, kcut2, poly = g.rcut, g.rcut2, g.kcut, g.kcut2, g.poly
    nmax_x, nmax_y, nmax_z = g.nmax
    k0x, k0y, k0z = g.k0
    mmax_x, mmax_y, mmax_z = g.mmax
    ψ, jbuf = g.ψ, g.jbuf
    pref = 2.0 * U.D / V
    dnx, dny, dnz = U.nx, U.ny, U.nz
    phi_slice = fill(NaN, mmax_y + 1, mmax_z + 1)

    kx = Float64[]
    ky = Float64[]
    kz = Float64[]
    wk = Float64[]
    recip_sum_0 = 0.0
    for mx in 0:mmax_x
        fill!(phi_slice, NaN)
        my_lo = mx == 0 ? 0 : -mmax_y
        for my in my_lo:mmax_y
            row = abs(my) + 1
            mz_lo = (mx == 0 && my == 0) ? 1 : -mmax_z
            for mz in mz_lo:mmax_z
                kxv = k0x * mx
                kyv = k0y * my
                kzv = k0z * mz
                k2 = kxv * kxv + kyv * kyv + kzv * kzv
                k2 <= kcut2 || continue
                kn = kxv * dnx + kyv * dny + kzv * dnz
                kn == 0.0 && continue
                col = abs(mz) + 1
                phi_k = phi_slice[row, col]
                if isnan(phi_k)
                    phi_k = breakup_phi_long_k(poly, ψ, jbuf, sqrt(k2) * rcut, rcut, p, K)
                    phi_slice[row, col] = phi_k
                end
                w = pref * (kn * kn) * phi_k
                push!(kx, kxv)
                push!(ky, kyv)
                push!(kz, kzv)
                push!(wk, w)
                recip_sum_0 += w
            end
        end
    end

    real_sum_0 = 0.0
    inv_rc = inv(rcut)
    inv_rc2 = inv_rc * inv_rc
    two_inv_rc3 = 2.0 * inv_rc2 * inv_rc
    four_inv_rc5 = 4.0 * inv_rc2 * inv_rc2 * inv_rc
    for nx in (-nmax_x):nmax_x, ny in (-nmax_y):nmax_y, nz in (-nmax_z):nmax_z
        (nx == 0 && ny == 0 && nz == 0) && continue
        rx = nx * Lx
        ry = ny * Ly
        rz = nz * Lz
        R2 = rx * rx + ry * ry + rz * rz
        R2 < rcut2 || continue
        B, C = optimised_dipolar_bc(poly, R2, inv_rc2, two_inv_rc3, four_inv_rc5)
        rn = rx * dnx + ry * dny + rz * dnz
        real_sum_0 += B - rn * rn * C
    end
    # Self term: lim_{r→0} (v_{dd,s}(r) - v_{dd}(r)) = D φ_ℓ''(0) = -2 D P'(1) / r_c³.
    _, p1_at_1 = horner_val_d1(poly, 1.0)
    phi_l_dd0 = -two_inv_rc3 * p1_at_1
    surface = U.D * (4π / (3.0 * V))
    v_self = 0.5 * (U.D * real_sum_0 + recip_sum_0 + U.D * phi_l_dd0 + surface)
    grid_src = parameter_hash((cell, 0, dnx, dny, dnz, U.rcore, 0.0, rcut, kcut, b), UInt64(0))
    return EwaldDipolar(
        U.D, dnx, dny, dnz, U.rcore, U.rcore * U.rcore, (Lx, Ly, Lz), 0, 0.0, rcut, rcut2,
        (nmax_x, nmax_y, nmax_z), surface, v_self, kx, ky, kz, wk, poly,
        b, grid_src, parameter_hash((U, cell), UInt64(0)),
    )
end

function prepare_interaction(U::EwaldDipolar, dim::Int, τ::Float64, λ::Float64)
    dim == 3 || throw(ArgumentError("EwaldDipolar needs dim = 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    return U
end

function prepare_interaction(U::EwaldDipolar, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldDipolar needs dim = 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    check_ewald_cell(U.L, cell)
    return U
end

has_bead_terms(::EwaldDipolar) = true
is_anisotropic(::EwaldDipolar) = true
has_vector_gradient(U::EwaldDipolar) = U.rcore == 0.0
has_vector_gradient_parameter_derivative(U::EwaldDipolar) = U.rcore == 0.0
# the force of a hard core jumps at its radius, where the tensor has a delta of the surface
has_vector_hessian(U::EwaldDipolar) = U.rcore == 0.0
has_cell_scaling(U::EwaldDipolar) = U.open_axis == 0 && U.rcore == 0.0 && ewald_scaling_invariant(U.breakup)
cell_scaling_degree(::EwaldDipolar) = -3.0
attraction_order(U::EwaldDipolar) = U.rcore == 0.0 ? 3.0 : 0.0
has_unbounded_attraction(U::EwaldDipolar) = U.rcore == 0.0
has_parameter_derivative(::EwaldDipolar) = true
has_linear_parameter_derivative(::EwaldDipolar) = true
@inline derivative_interaction(U::EwaldDipolar) = (U, inv(U.D))
has_pair_action_mixed_derivative(::EwaldDipolar) = true
has_centroid_virial_parameter_derivative(U::EwaldDipolar) = U.rcore == 0.0
has_virial(U::EwaldDipolar) = U.rcore == 0.0
has_pair_virial_parameter_derivative(U::EwaldDipolar) = U.rcore == 0.0
core_radius(U::EwaldDipolar) = U.rcore
interaction_self_energy(U::EwaldDipolar) = U.v_self
interaction_self_energy_parameter_derivative(U::EwaldDipolar) = U.v_self / U.D

@inline function pair_value_and_gradient_vec_parameter_derivative(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64)
    v, gx, gy, gz = pair_value_and_gradient_vec(U, dx, dy, dz)
    invD = inv(U.D)
    return (v * invD, gx * invD, gy * invD, gz * invD)
end

@inline bead_pair_action(::EwaldDipolar, g, g′, τ) = -τ / 2 * (g + g′)
@inline bead_pair_action_derivative(::EwaldDipolar, g, g′, τ) = -(g + g′) / 2

# 2D+1D slab Dipolar evaluation helpers (open_axis ∈ {1, 2, 3})
function slab_dipolar_bead_term(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    nu_d, nv_d, nw_d = to_slab_coords(oa, U.nx, U.ny, U.nz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α * α
    real_sum = 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                B, C = gaussian_dipolar_bc(R2, α, two_α, four_α3)
                rn = ru * nu_d + rv * nv_d + z * nw_d
                real_sum += B - rn * rn * C
            end
        end
    end
    recip_sum = 0.0
    inv_2α = 0.5 / α
    nw2 = nw_d * nw_d
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        kum, kvm, km, wm = ku[m], kv[m], kmag[m], wk[m]
        s, c = sincos(kum * u + kvm * v)
        f0, df0, d2f0, _ = slab_kernel_f0_f1_f2(km, z, α, inv_2α)
        kn = kum * nu_d + kvm * nv_d
        A0 = kn * kn * f0 - nw2 * d2f0
        B0 = 2.0 * kn * nw_d * df0
        recip_sum += wm * (A0 * c + B0 * s)
    end
    αz2 = α * α * z2
    k0_term = αz2 > 745.0 ? 0.0 : U.surface * exp(-αz2)
    return U.D * real_sum + recip_sum + k0_term
end

function slab_dipolar_value_and_gradient(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64, sgn::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    nu_d, nv_d, nw_d = to_slab_coords(oa, U.nx, U.ny, U.nz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    α2 = α * α
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α2
    eight_α5 = 8.0 * α * α2 * α2
    twenty_α3 = 20.0 * α * α2
    real_sum = 0.0
    gu_r, gv_r, gz_r = 0.0, 0.0, 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                B, C, Dew = gaussian_dipolar_bcd(R2, α, two_α, four_α3, twenty_α3, eight_α5)
                dv, dgu, dgv, dgz = dipolar_real_val_grad_term(ru, rv, z, nu_d, nv_d, nw_d, B, C, Dew)
                real_sum += dv
                gu_r += dgu
                gv_r += dgv
                gz_r += dgz
            end
        end
    end
    D = U.D
    val = D * real_sum
    gu, gv, gz = D * gu_r, D * gv_r, D * gz_r
    inv_2α = 0.5 / α
    nw2 = nw_d * nw_d
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        kum, kvm, km, wm = ku[m], kv[m], kmag[m], wk[m]
        s, c = sincos(kum * u + kvm * v)
        f0, df0, d2f0, d3f0, _ = slab_kernel_f0_to_d4(km, z, α, inv_2α)
        kn = kum * nu_d + kvm * nv_d
        kn2 = kn * kn
        two_kn_nw = 2.0 * kn * nw_d
        A0 = kn2 * f0 - nw2 * d2f0
        B0 = two_kn_nw * df0
        A1 = kn2 * df0 - nw2 * d3f0
        B1 = two_kn_nw * d2f0
        val += wm * (A0 * c + B0 * s)
        dθ = wm * (-A0 * s + B0 * c)
        gu += dθ * kum
        gv += dθ * kvm
        gz += wm * (A1 * c + B1 * s)
    end
    αz2 = α2 * z2
    if αz2 <= 745.0
        k0_term = U.surface * exp(-αz2)
        val += k0_term
        gz -= 2.0 * α2 * z * k0_term
    end
    gx, gy, gzc = from_slab_vec(oa, gu, gv, gz)
    return (val, sgn * gx, sgn * gy, sgn * gzc)
end

function slab_dipolar_hessian(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    oa = U.open_axis
    u, v, z = to_slab_coords(oa, dx, dy, dz)
    nu_d, nv_d, nw_d = to_slab_coords(oa, U.nx, U.ny, U.nz)
    Lu, Lv = to_slab_periodic(oa, U.L)
    nmax_u, nmax_v = to_slab_periodic(oa, U.nmax)
    α, rcut2 = U.α, U.rcut2
    z2 = z * z
    α2 = α * α
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α2
    eight_α5 = 8.0 * α * α2 * α2
    sixteen_α7 = 16.0 * α * α2 * α2 * α2
    huu, hvv, hzz, huv, huz, hvz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if z2 <= rcut2
        for nu in (-nmax_u):nmax_u
            ru = u + nu * Lu
            ru2 = ru * ru
            ru2 + z2 > rcut2 && continue
            for nv in (-nmax_v):nmax_v
                rv = v + nv * Lv
                R2 = ru2 + rv * rv + z2
                R2 <= rcut2 || continue
                C, Dew, E = gaussian_dipolar_cde(R2, α, two_α, four_α3, eight_α5, sixteen_α7)
                dhuu, dhvv, dhzz, dhuv, dhuz, dhvz = dipolar_real_hessian_term(ru, rv, z, nu_d, nv_d, nw_d, C, Dew, E)
                huu += dhuu
                hvv += dhvv
                hzz += dhzz
                huv += dhuv
                huz += dhuz
                hvz += dhvz
            end
        end
    end
    D = U.D
    huu, hvv, hzz, huv, huz, hvz = D * huu, D * hvv, D * hzz, D * huv, D * huz, D * hvz
    inv_2α = 0.5 / α
    nw2 = nw_d * nw_d
    ku, kv, kmag, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: shared_axis intersects the axes of wk, ku, kv, kmag
    @inbounds for m in shared_axis(wk, ku, kv, kmag)
        kum, kvm, km, wm = ku[m], kv[m], kmag[m], wk[m]
        s, c = sincos(kum * u + kvm * v)
        f0, df0, d2f0, d3f0, d4f0 = slab_kernel_f0_to_d4(km, z, α, inv_2α)
        kn = kum * nu_d + kvm * nv_d
        kn2 = kn * kn
        two_kn_nw = 2.0 * kn * nw_d
        A0 = kn2 * f0 - nw2 * d2f0
        B0 = two_kn_nw * df0
        A1 = kn2 * df0 - nw2 * d3f0
        B1 = two_kn_nw * d2f0
        A2 = kn2 * d2f0 - nw2 * d4f0
        B2 = two_kn_nw * d3f0
        vk = wm * (A0 * c + B0 * s)
        dθdz = wm * (-A1 * s + B1 * c)
        huu -= kum * kum * vk
        hvv -= kvm * kvm * vk
        huv -= kum * kvm * vk
        huz += kum * dθdz
        hvz += kvm * dθdz
        hzz += wm * (A2 * c + B2 * s)
    end
    αz2 = α2 * z2
    if αz2 <= 745.0
        hzz += 2.0 * α2 * (2.0 * αz2 - 1.0) * U.surface * exp(-αz2)
    end
    return from_slab_hess(oa, huu, hvv, hzz, huv, huz, hvz)
end

# GaussianBreakup Dipolar evaluation (3D path bit-identical to original)
function bead_term_vec(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return Inf
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_dipolar_bead_term(U, dx, dy, dz)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    dnx, dny, dnz = U.nx, U.ny, U.nz
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α * α
    real_sum = 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                B, C = gaussian_dipolar_bc(R2, α, two_α, four_α3)
                rn = rx * dnx + ry * dny + rz * dnz
                real_sum += B - rn * rn * C
            end
        end
    end
    recip_sum = ewald_3d_recip_sum(U.kx, U.ky, U.kz, U.wk, dx, dy, dz)
    return U.D * real_sum + recip_sum + U.surface
end

function pair_value_and_gradient_vec(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (Inf, 0.0, 0.0, 0.0)
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_dipolar_value_and_gradient(U, dx, dy, dz, sgn)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    dnx, dny, dnz = U.nx, U.ny, U.nz
    α2 = α * α
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α2
    eight_α5 = 8.0 * α * α2 * α2
    twenty_α3 = 20.0 * α * α2
    real_sum = 0.0
    gx_r, gy_r, gz_r = 0.0, 0.0, 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                B, C, Dew = gaussian_dipolar_bcd(R2, α, two_α, four_α3, twenty_α3, eight_α5)
                dv, dgx, dgy, dgz = dipolar_real_val_grad_term(rx, ry, rz, dnx, dny, dnz, B, C, Dew)
                real_sum += dv
                gx_r += dgx
                gy_r += dgy
                gz_r += dgz
            end
        end
    end
    D = U.D
    val, gx, gy, gz = ewald_3d_recip_add_val_grad(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, D * real_sum + U.surface, D * gx_r, D * gy_r, D * gz_r,
    )
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

function pair_hessian_vec(U::EwaldDipolar{V, GaussianBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    U.open_axis != 0 && return slab_dipolar_hessian(U, dx, dy, dz)
    Lx, Ly, Lz = U.L
    α, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    nx_, ny_, nz_ = U.nx, U.ny, U.nz
    α2 = α * α
    two_α = 2.0 * α
    four_α3 = 4.0 * α * α2
    eight_α5 = 8.0 * α * α2 * α2
    sixteen_α7 = 16.0 * α * α2 * α2 * α2
    hxx, hyy, hzz, hxy, hxz, hyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 > rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 > rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 <= rcut2 || continue
                C, Dew, E = gaussian_dipolar_cde(R2, α, two_α, four_α3, eight_α5, sixteen_α7)
                dhxx, dhyy, dhzz, dhxy, dhxz, dhyz = dipolar_real_hessian_term(rx, ry, rz, nx_, ny_, nz_, C, Dew, E)
                hxx += dhxx
                hyy += dhyy
                hzz += dhzz
                hxy += dhxy
                hxz += dhxz
                hyz += dhyz
            end
        end
    end
    D = U.D
    return ewald_3d_recip_add_hessian(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, D * hxx, D * hyy, D * hzz, D * hxy, D * hxz, D * hyz,
    )
end

# OptimisedBreakup Dipolar evaluation
function bead_term_vec(U::EwaldDipolar{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return Inf
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    Lx, Ly, Lz = U.L
    rcut2 = U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    dnx, dny, dnz = U.nx, U.ny, U.nz
    inv_rc = inv(U.rcut)
    inv_rc2 = inv_rc * inv_rc
    two_inv_rc3 = 2.0 * inv_rc2 * inv_rc
    four_inv_rc5 = 4.0 * inv_rc2 * inv_rc2 * inv_rc
    poly = U.poly
    real_sum = 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 < rcut2 || continue
                B, C = optimised_dipolar_bc(poly, R2, inv_rc2, two_inv_rc3, four_inv_rc5)
                rn = rx * dnx + ry * dny + rz * dnz
                real_sum += B - rn * rn * C
            end
        end
    end
    recip_sum = ewald_3d_recip_sum(U.kx, U.ky, U.kz, U.wk, dx, dy, dz)
    return U.D * real_sum + recip_sum + U.surface
end

function pair_value_and_gradient_vec(U::EwaldDipolar{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (Inf, 0.0, 0.0, 0.0)
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
    Lx, Ly, Lz = U.L
    rcut2 = U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    dnx, dny, dnz = U.nx, U.ny, U.nz
    inv_rc = inv(U.rcut)
    inv_rc2 = inv_rc * inv_rc
    inv_rc3 = inv_rc2 * inv_rc
    two_inv_rc3 = 2.0 * inv_rc3
    four_inv_rc5 = 4.0 * inv_rc3 * inv_rc2
    eight_inv_rc7 = 8.0 * inv_rc3 * inv_rc2 * inv_rc2
    poly = U.poly
    real_sum = 0.0
    gx_r, gy_r, gz_r = 0.0, 0.0, 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 < rcut2 || continue
                invR = inv(sqrt(R2))
                invR2 = invR * invR
                invR3 = invR * invR2
                invR5 = invR3 * invR2
                u = 1.0 - R2 * inv_rc2
                _, p1, p2, p3 = horner_val_d3(poly, u)
                B = invR3 - two_inv_rc3 * p1
                C = 3.0 * invR5 - four_inv_rc5 * p2
                Dew = 15.0 * invR5 * invR2 - eight_inv_rc7 * p3
                dv, dgx, dgy, dgz = dipolar_real_val_grad_term(rx, ry, rz, dnx, dny, dnz, B, C, Dew)
                real_sum += dv
                gx_r += dgx
                gy_r += dgy
                gz_r += dgz
            end
        end
    end
    D = U.D
    val, gx, gy, gz = ewald_3d_recip_add_val_grad(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, D * real_sum + U.surface, D * gx_r, D * gy_r, D * gz_r,
    )
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

function pair_hessian_vec(U::EwaldDipolar{V, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64) where {V}
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    Lx, Ly, Lz = U.L
    rcut2 = U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    nx_, ny_, nz_ = U.nx, U.ny, U.nz
    inv_rc = inv(U.rcut)
    inv_rc2 = inv_rc * inv_rc
    inv_rc3 = inv_rc2 * inv_rc
    four_inv_rc5 = 4.0 * inv_rc3 * inv_rc2
    eight_inv_rc7 = 8.0 * inv_rc3 * inv_rc2 * inv_rc2
    sixteen_inv_rc9 = 16.0 * inv_rc3 * inv_rc2 * inv_rc2 * inv_rc2
    poly = U.poly
    hxx, hyy, hzz, hxy, hxz, hyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                R2 = rxy2 + rz * rz
                R2 < rcut2 || continue
                invR = inv(sqrt(R2))
                invR2 = invR * invR
                invR3 = invR * invR2
                invR5 = invR3 * invR2
                invR7 = invR5 * invR2
                u = 1.0 - R2 * inv_rc2
                _, _, p2, p3, p4 = horner_val_d4(poly, u)
                C = 3.0 * invR5 - four_inv_rc5 * p2
                Dew = 15.0 * invR7 - eight_inv_rc7 * p3
                E = 105.0 * invR7 * invR2 - sixteen_inv_rc9 * p4
                dhxx, dhyy, dhzz, dhxy, dhxz, dhyz = dipolar_real_hessian_term(rx, ry, rz, nx_, ny_, nz_, C, Dew, E)
                hxx += dhxx
                hyy += dhyy
                hzz += dhzz
                hxy += dhxy
                hxz += dhxz
                hyz += dhyz
            end
        end
    end
    D = U.D
    return ewald_3d_recip_add_hessian(
        U.kx, U.ky, U.kz, U.wk, dx, dy, dz, D * hxx, D * hyy, D * hzz, D * hxy, D * hxz, D * hyz,
    )
end

bead_term(::EwaldDipolar, rr) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))
pair_action(::EwaldDipolar, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))
pair_action_derivative(::EwaldDipolar, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))

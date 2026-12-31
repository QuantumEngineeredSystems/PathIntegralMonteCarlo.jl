# Long-range 3D Ewald interactions for Coulomb and aligned dipolar bosons in an orthorhombic
# periodic cell (ADR 0115, ADR 0175; docs/derivations.md §30, §50).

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

# ---------------------------------------------------------------------------------------------
# 3D Coulomb Ewald interaction (neutralizing uniform background)

"""
    EwaldCoulombInteraction(g; α = 0.0, tol = 1e-12)

Three-dimensional Coulomb pair interaction `v(r) = g / r` (`g > 0`) with a uniform neutralizing
background in a 3D orthorhombic periodic cell of side lengths `(Lx, Ly, Lz)` and volume
`V = Lx * Ly * Lz`, evaluated by Ewald summation (`docs/derivations.md` §30, §50):

    V(r) = g [ Σₙ erfc(α |r + Rₙ|) / |r + Rₙ|
             + (4π / V) Σ_{k≠0} (e^{-k²/(4α²)} / k²) cos(k·r)
             - π / (α² V) ],

with `Rₙ = (n_x Lx, n_y Ly, n_z Lz)` and `k = (2π m_x / Lx, 2π m_y / Ly, 2π m_z / Lz)`,
together with the constant per-particle Madelung self-energy
`v_self = (g / 2) lim_{r→0} [V(r) / g - 1 / r]` (which equals `(g / 2) ξ_SC / L` with
`ξ_SC ≈ -2.83729747948062` on a cubic cell of side `L`), entering every bead potential
so that the total N-particle potential energy is `Σ_{p<q} V(r_p - r_q) + N v_self` in both
the [`Canonical`](@ref) and [`GrandCanonical`](@ref) ensembles.

`prepare_interaction` builds the prepared [`EwaldCoulomb`](@ref PathIntegralMonteCarlo.EwaldCoulomb) table for
a system's 3D all-periodic [`Box`](@ref). Setting
`α = 0` (the default) chooses the balanced splitting `α = 2.5 / V^(1/3)`; a positive finite
`α` fixes the splitting explicitly. `tol` sets the truncation target for both real- and
reciprocal-space sums (default `1e-12`).
"""
struct EwaldCoulombInteraction <: AbstractInteraction
    g::Float64
    α::Float64
    tol::Float64
    function EwaldCoulombInteraction(g::Real; α::Real = 0.0, tol::Real = 1.0e-12)
        0 < g < Inf || throw(ArgumentError("g must be positive and finite, got $g"))
        0 <= α < Inf || throw(ArgumentError("α must be non-negative and finite, got $α"))
        0 < tol < 1 || throw(ArgumentError("tol must lie in (0, 1), got $tol"))
        return new(Float64(g), Float64(α), Float64(tol))
    end
end

"""
    EwaldCoulomb

Prepared three-dimensional Coulomb Ewald interaction for one 3D orthorhombic periodic cell,
built by [`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) from
[`EwaldCoulombInteraction`](@ref). Independent of the time step `τ` and kinetic scale `λ`, so
one prepared table can be shared across temperatures in [`Tempering`](@ref) and
[`Replicas`](@ref).
"""
struct EwaldCoulomb{V <: AbstractVector{Float64}} <: AbstractInteraction
    g::Float64
    L::NTuple{3, Float64}
    α::Float64
    rcut2::Float64
    nmax::NTuple{3, Int}
    bg::Float64
    v_self::Float64
    kx::V
    ky::V
    kz::V
    wk::V
    source::UInt64   # `parameter_hash` of the interaction and cell the sums were computed from
end

# The splitting α of the Ewald sums of `cell` (chosen when `α` is 0), the cutoff s = α r_cut = k_cut / 2α of both sums
# at the truncation target `tol`, and the volume.
function ewald_splitting(cell::Box, α::Float64, tol::Float64)
    Lx, Ly, Lz = cell.length
    V = Lx * Ly * Lz
    α > 0.0 || (α = EWALD_DEFAULT_ALPHA_L / (is_cubic(cell) ? Lx : cbrt(V)))
    return α, sqrt(-log(tol)) + 0.5, V
end

# A prepared Ewald sum serves only the cell of side lengths `L` it was built for.
function check_ewald_cell(L::NTuple{3, Float64}, cell::Box)
    cell.dim == 3 && all(isapprox.(cell.length, L; rtol = 1.0e-12)) ||
        throw(ArgumentError("the Ewald sums were prepared for cell lengths $L; the system has the cell $cell"))
    return nothing
end

function prepare_interaction(::EwaldCoulombInteraction, ::Int, ::Float64, ::Float64)
    throw(ArgumentError("EwaldCoulombInteraction requires a 3D periodic cell: call prepare_interaction(U, dim, τ, λ, cell)"))
end

function prepare_interaction(U::EwaldCoulombInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldCoulombInteraction needs dim = 3, got $dim"))
    cell.dim == 3 && is_all_periodic(cell) ||
        throw(ArgumentError("EwaldCoulombInteraction requires a 3D all-periodic cell, got $cell"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    Lx, Ly, Lz = cell.length
    α, s, V = ewald_splitting(cell, U.α, U.tol)
    rcut2 = (s / α) * (s / α)
    nmax_x, nmax_y, nmax_z = ceil.(Int, (s / α) ./ cell.length .+ 0.5)
    kcut = 2.0 * α * s
    kcut2 = kcut * kcut
    k0x, k0y, k0z = 2π / Lx, 2π / Ly, 2π / Lz
    mmax_x, mmax_y, mmax_z = ceil.(Int, kcut ./ (k0x, k0y, k0z))
    inv_4α2 = 1.0 / (4.0 * α * α)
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

    # Self-energy per particle: (g/2) * lim_{r→0} [V_Ewald(r)/g - 1/r] (Madelung self-energy).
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
    return EwaldCoulomb(
        U.g, (Lx, Ly, Lz), α, rcut2, (nmax_x, nmax_y, nmax_z), bg, v_self,
        kx, ky, kz, wk, parameter_hash((U, cell), UInt64(0)),
    )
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
has_cell_scaling(::EwaldCoulomb) = true
cell_scaling_degree(::EwaldCoulomb) = -1.0
repulsion_order(::EwaldCoulomb) = 1.0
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

function bead_term_vec(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64)
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return Inf
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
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
    recip_sum = 0.0
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        recip_sum += wk[m] * cos(kx[m] * dx + ky[m] * dy + kz[m] * dz)
    end
    return U.g * real_sum + recip_sum + U.bg
end

function pair_value_and_gradient_vec(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64)
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return (Inf, 0.0, 0.0, 0.0)
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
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
    val = g * real_sum + U.bg
    gx, gy, gz = g * gx_r, g * gy_r, g * gz_r
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        kxm, kym, kzm, wm = kx[m], ky[m], kz[m], wk[m]
        s, c = sincos(kxm * dx + kym * dy + kzm * dz)
        val += wm * c
        ws = wm * s
        gx -= ws * kxm
        gy -= ws * kym
        gz -= ws * kzm
    end
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

# The Hessian tensor of the Coulomb Ewald sum (docs/derivations.md §30.5), over the images and the reciprocal vectors
# of `pair_value_and_gradient_vec` and with its cutoffs. Each image adds g (C R_a R_b - B δ_ab), with C = -B′/R, and
# each reciprocal vector -w cos(k·r) k_a k_b. The tensor is even in r, so the half-space reflection takes no sign.
function pair_hessian_vec(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64)
    (dx == 0.0 && dy == 0.0 && dz == 0.0) && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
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
    hxx, hyy, hzz, hxy, hxz, hyz = g * hxx, g * hyy, g * hzz, g * hxy, g * hxz, g * hyz
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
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

bead_term(::EwaldCoulomb, rr) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))
pair_action(::EwaldCoulomb, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))
pair_action_derivative(::EwaldCoulomb, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldCoulomb is anisotropic in a periodic cell; use bead_term_vec(U, dx, dy, dz)"))

# ---------------------------------------------------------------------------------------------
# 3D Dipolar Ewald interaction (aligned dipoles, spherical-shell / vacuum boundary conditions)

"""
    EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0), rcore = 0.0, α = 0.0, tol = 1e-12)

Three-dimensional aligned dipolar pair interaction

    v_dd(r) = D [1 - 3 (r̂ · n̂)²] / r³

(`D > 0`, polarization unit vector `n̂ = axis / |axis|`) in a 3D orthorhombic periodic cell
of side lengths `(Lx, Ly, Lz)` and volume `V = Lx * Ly * Lz`, evaluated by Ewald summation
with spherical-shell (vacuum) boundary conditions (`docs/derivations.md` §30, §50):

    V(r) = D [ Σₙ (B(α, Rₙ) - (n̂ · Rₙ)² C(α, Rₙ))
             + (4π / V) Σ_{k≠0} ((k · n̂)² / k²) e^{-k²/(4α²)} cos(k · r)
             + 4π / (3 V) ],

where `Rₙ = r + (n_x Lx, n_y Ly, n_z Lz)`, `B(α, R) = erfc(αR)/R³ + (2α/√π) e^{-α²R²}/R²`, and
`C(α, R) = 3 erfc(αR)/R⁵ + (2α/√π)(2α² + 3/R²) e^{-α²R²}/R²`. With spherical-shell boundary
conditions the dipole tensor is exactly traceless (`V(r; x̂) + V(r; ŷ) + V(r; ẑ) = 0`), its
spatial average over the cell vanishes, and the per-particle self-energy
`v_self = (D / 2) lim_{r→0} [V(r) / D - (1 - 3 (r̂ · n̂)²) / r³]` satisfies
`v_self(x̂) + v_self(ŷ) + v_self(ẑ) = 0` (vanishing identically on a cubic cell and nonzero on
an anisotropic orthorhombic cell).

Because bare 3D dipoles are head-to-tail attractive (`-2D/r³ → -∞`), PIMC simulations require
a non-zero short-range hard-core radius `rcore > 0` (`V = +∞` for `|r| < rcore`, with
`2 * rcore < min(Lx, Ly, Lz)`) to prevent collapse; `rcore = 0.0` (the default) evaluates the
exact unregularized dipolar Ewald sum. [`CentroidVirialEnergy`](@ref) requires `rcore == 0.0`
because a hard core carries a boundary impulse. `α = 0` selects the balanced splitting
`α = 2.5 / V^(1/3)`; `tol` sets the truncation target (default `1e-12`).
"""
struct EwaldDipolarInteraction <: AbstractInteraction
    D::Float64
    nx::Float64
    ny::Float64
    nz::Float64
    rcore::Float64
    α::Float64
    tol::Float64
    function EwaldDipolarInteraction(
            D::Real; axis = (0.0, 0.0, 1.0), rcore::Real = 0.0, α::Real = 0.0, tol::Real = 1.0e-12,
        )
        0 < D < Inf || throw(ArgumentError("D must be positive and finite, got $D"))
        length(axis) == 3 || throw(ArgumentError("axis must have length 3, got $(length(axis))"))
        ax, ay, az = Float64(axis[1]), Float64(axis[2]), Float64(axis[3])
        isfinite(ax) && isfinite(ay) && isfinite(az) || throw(ArgumentError("axis components must be finite"))
        nrm = sqrt(ax * ax + ay * ay + az * az)
        nrm > 0.0 || throw(ArgumentError("axis must be non-zero"))
        0 <= rcore < Inf || throw(ArgumentError("rcore must be non-negative and finite, got $rcore"))
        0 <= α < Inf || throw(ArgumentError("α must be non-negative and finite, got $α"))
        0 < tol < 1 || throw(ArgumentError("tol must lie in (0, 1), got $tol"))
        return new(Float64(D), ax / nrm, ay / nrm, az / nrm, Float64(rcore), Float64(α), Float64(tol))
    end
end

"""
    EwaldDipolar

Prepared three-dimensional aligned dipolar Ewald interaction for one 3D orthorhombic periodic
cell, built by [`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) from
[`EwaldDipolarInteraction`](@ref). Independent of `τ` and `λ`.
"""
struct EwaldDipolar{V <: AbstractVector{Float64}} <: AbstractInteraction
    D::Float64
    nx::Float64
    ny::Float64
    nz::Float64
    rcore::Float64
    rcore2::Float64
    L::NTuple{3, Float64}
    α::Float64
    rcut2::Float64
    nmax::NTuple{3, Int}
    surface::Float64
    v_self::Float64
    kx::V
    ky::V
    kz::V
    wk::V
    source::UInt64   # `parameter_hash` of the interaction and cell the sums were computed from
end

function prepare_interaction(::EwaldDipolarInteraction, ::Int, ::Float64, ::Float64)
    throw(ArgumentError("EwaldDipolarInteraction requires a 3D periodic cell: call prepare_interaction(U, dim, τ, λ, cell)"))
end

function prepare_interaction(U::EwaldDipolarInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    dim == 3 || throw(ArgumentError("EwaldDipolarInteraction needs dim = 3, got $dim"))
    cell.dim == 3 && is_all_periodic(cell) ||
        throw(ArgumentError("EwaldDipolarInteraction requires a 3D all-periodic cell, got $cell"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    Lx, Ly, Lz = cell.length
    Lmin = min_periodic_length(cell)
    2.0 * U.rcore < Lmin ||
        throw(ArgumentError("rcore = $(U.rcore) must be below half the shortest periodic axis L/2 = $(Lmin / 2)"))
    α, s, V = ewald_splitting(cell, U.α, U.tol)
    rcut2 = (s / α) * (s / α)
    nmax_x, nmax_y, nmax_z = ceil.(Int, (s / α) ./ cell.length .+ 0.5)
    kcut = 2.0 * α * s
    kcut2 = kcut * kcut
    k0x, k0y, k0z = 2π / Lx, 2π / Ly, 2π / Lz
    mmax_x, mmax_y, mmax_z = ceil.(Int, kcut ./ (k0x, k0y, k0z))
    inv_4α2 = 1.0 / (4.0 * α * α)
    pref = 2.0 * U.D * (4π / V)
    dnx, dny, dnz = U.nx, U.ny, U.nz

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

    # Self-energy per particle: (D/2) * lim_{r→0} [V_Ewald(r)/D - (1 - 3(r̂·n̂)²)/r³].
    # Vanishes identically on a cubic box and is nonzero with zero trace on an anisotropic cell.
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
        R = sqrt(R2)
        invR = 1.0 / R
        invR2 = invR * invR
        e, q = ewald_exp_erfcx(α * R)
        c = INV_SQRT_PI * e * invR2
        B = c * (q * invR + two_α)
        C = c * (3.0 * q * invR * invR2 + 6.0 * α * invR2 + four_α3)
        rn = rx * dnx + ry * dny + rz * dnz
        real_sum_0 += B - rn * rn * C
    end
    surface = U.D * (4π / (3.0 * V))
    v_self = 0.5 * (U.D * real_sum_0 + recip_sum_0 - U.D * (4.0 * α * α * α / 3.0) * INV_SQRT_PI + surface)
    return EwaldDipolar(
        U.D, dnx, dny, dnz, U.rcore, U.rcore * U.rcore, (Lx, Ly, Lz), α, rcut2,
        (nmax_x, nmax_y, nmax_z), surface, v_self, kx, ky, kz, wk,
        parameter_hash((U, cell), UInt64(0)),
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
has_cell_scaling(U::EwaldDipolar) = U.rcore == 0.0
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

function bead_term_vec(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64)
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return Inf
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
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
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_α)
                C = c * (3.0 * q * invR * invR2 + 6.0 * α * invR2 + four_α3)
                rn = rx * dnx + ry * dny + rz * dnz
                real_sum += B - rn * rn * C
            end
        end
    end
    recip_sum = 0.0
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        recip_sum += wk[m] * cos(kx[m] * dx + ky[m] * dy + kz[m] * dz)
    end
    return U.D * real_sum + recip_sum + U.surface
end

function pair_value_and_gradient_vec(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64)
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (Inf, 0.0, 0.0, 0.0)
    dx, dy, dz, sgn = canonical_halfspace(dx, dy, dz)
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
                rn = rx * dnx + ry * dny + rz * dnz
                rn2 = rn * rn
                real_sum += B - rn2 * C
                # ∇[B - (n̂·R)² C] = ((n̂·R)² Dew - C) R - 2 (n̂·R) C n̂
                coeff_R = rn2 * Dew - C
                coeff_n = -2.0 * rn * C
                gx_r += coeff_R * rx + coeff_n * dnx
                gy_r += coeff_R * ry + coeff_n * dny
                gz_r += coeff_R * rz + coeff_n * dnz
            end
        end
    end
    D = U.D
    val = D * real_sum + U.surface
    gx, gy, gz = D * gx_r, D * gy_r, D * gz_r
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
    @inbounds for m in shared_axis(wk, kx, ky, kz)
        kxm, kym, kzm, wm = kx[m], ky[m], kz[m], wk[m]
        s, c = sincos(kxm * dx + kym * dy + kzm * dz)
        val += wm * c
        ws = wm * s
        gx -= ws * kxm
        gy -= ws * kym
        gz -= ws * kzm
    end
    return (val, sgn * gx, sgn * gy, sgn * gz)
end

# The Hessian tensor of the dipolar Ewald sum without a core (docs/derivations.md §30.5), over the images and the
# reciprocal vectors of `pair_value_and_gradient_vec` and with its cutoffs. With rn = n̂·R, each image adds
#     D [(rn² Dew - C) δ_ab + (Dew - rn² E) R_a R_b + 2 rn Dew (n_a R_b + R_a n_b) - 2 C n_a n_b],
# E = -Dew′/R = 7 Dew/R² + 16 α⁷ e^{-α²R²}/(√π R²), and each reciprocal vector -w cos(k·r) k_a k_b. Even in r.
function pair_hessian_vec(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64)
    r2 = dx * dx + dy * dy + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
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
                R = sqrt(R2)
                invR = 1.0 / R
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(α * R)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_α)
                C = 3.0 * B * invR2 + four_α3 * c
                Dew = 5.0 * C * invR2 + eight_α5 * c
                E = 7.0 * Dew * invR2 + sixteen_α7 * c
                rn = rx * nx_ + ry * ny_ + rz * nz_
                rn2 = rn * rn
                δ = rn2 * Dew - C
                RR = Dew - rn2 * E
                Rn = 2.0 * rn * Dew
                nn = -2.0 * C
                hxx += δ + RR * rx * rx + 2.0 * Rn * rx * nx_ + nn * nx_ * nx_
                hyy += δ + RR * ry * ry + 2.0 * Rn * ry * ny_ + nn * ny_ * ny_
                hzz += δ + RR * rz * rz + 2.0 * Rn * rz * nz_ + nn * nz_ * nz_
                hxy += RR * rx * ry + Rn * (nx_ * ry + rx * ny_) + nn * nx_ * ny_
                hxz += RR * rx * rz + Rn * (nx_ * rz + rx * nz_) + nn * nx_ * nz_
                hyz += RR * ry * rz + Rn * (ny_ * rz + ry * nz_) + nn * ny_ * nz_
            end
        end
    end
    D = U.D
    hxx, hyy, hzz, hxy, hxz, hyz = D * hxx, D * hyy, D * hzz, D * hxy, D * hxz, D * hyz
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    # bounds: kx, ky, kz, wk are constructed with identical length by prepare_interaction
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

bead_term(::EwaldDipolar, rr) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))
pair_action(::EwaldDipolar, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))
pair_action_derivative(::EwaldDipolar, rr, rr′, dd, τ, λ) =
    throw(ArgumentError("EwaldDipolar is anisotropic; use bead_term_vec(U, dx, dy, dz)"))

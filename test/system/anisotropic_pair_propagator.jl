# Exact finite-M tests for:
# 1. AnisotropicPairInteraction / AnisotropicPairPropagator (2D Cartesian & 3D cylindrical)
# 2. Analytical long-range tail corrections (CutoffMode.TailCorrected)
# 3. Multi-τ propagator tables (PairPotentialPropagator & AnisotropicPairPropagator)
using KernelAbstractions: CPU
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, AbstractPairPotential,
    anisotropic_pair_potential, pair_potential, pair_potential_derivative, pair_potential_second_derivative,
    core_radius, prepare_interaction, is_anisotropic, is_exact_propagator, interaction_range,
    pair_action, pair_action_derivative,
    pair_action_vec, pair_action_derivative_vec, pair_action_second_derivative_vec,
    pair_action_virial_vec, pair_action_gradients_vec, pair_action_derivative_and_gradients_vec,
    pair_action_scaling_vec,
    has_pair_action_virial, has_pair_action_gradients, has_pair_action_second_derivative,
    interaction_tail_energy, interaction_tail_virial, action_parameter_derivative, local_energy,
    propagator_taus, tau_level, pair_action_at_tau, pair_action_derivative_at_tau,
    log_weight, log_weight_ratio, log_ratios, copy_configuration!, propose!, accept!, reject!, is_possible, log_acceptance, Solo,
    PairPotentialPropagator, HostLoop, check_invariants, chain, nchains, parameter_hash, observable_sample_and_derivative
using Test

# ---------------------------------------------------------------------------------------
# Test potentials

# Anisotropic harmonic pair potential V(r) = 1/2 (kx x^2 + ky y^2 + kz z^2)
# Exact two-body propagator is the separable Mehler kernel with reduced mass μ = m/2 (ω_α = √(4λ k_α)).
struct AnisoHarmonicPair <: AbstractAnisotropicPairPotential
    kx::Float64
    ky::Float64
    kz::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoHarmonicPair, rx::Float64, ry::Float64, rz::Float64) =
    0.5 * (V.kx * rx * rx + V.ky * ry * ry + V.kz * rz * rz)

# Exact 1D Mehler pair action ratio u(x, x'; τ, λ, k) = ln(ρ_HO / ρ_0)
function mehler_1d(x::Float64, xp::Float64, τ::Float64, λ::Float64, k::Float64)
    k == 0.0 && return 0.0
    ω = sqrt(4.0 * λ * k)
    wt = ω * τ
    sh = sinh(wt)
    ch = cosh(wt)
    return 0.5 * log(wt / sh) - ω * ((x * x + xp * xp) * ch - 2.0 * x * xp) / (8.0 * λ * sh) + (x - xp)^2 / (8.0 * λ * τ)
end

function mehler_1d_dtau(x::Float64, xp::Float64, τ::Float64, λ::Float64, k::Float64)
    h = 1.0e-6
    return (mehler_1d(x, xp, τ + h, λ, k) - mehler_1d(x, xp, τ - h, λ, k)) / (2.0 * h)
end

function mehler_1d_d2tau(x::Float64, xp::Float64, τ::Float64, λ::Float64, k::Float64)
    h = 1.0e-5
    return (mehler_1d(x, xp, τ + h, λ, k) - 2.0 * mehler_1d(x, xp, τ, λ, k) + mehler_1d(x, xp, τ - h, λ, k)) / (h * h)
end

# Regularized 2D tilted dipole potential: V(x, y) = D (r^2 - 3 (r·d)^2) / (r^2 + a^2)^(5/2)
struct RegularizedTiltedDipole2D <: AbstractAnisotropicPairPotential
    D::Float64
    dx::Float64
    dy::Float64
    a2::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::RegularizedTiltedDipole2D, rx::Float64, ry::Float64, ::Float64)
    r2 = rx * rx + ry * ry
    rd = rx * V.dx + ry * V.dy
    return V.D * (r2 - 3.0 * rd * rd) / (r2 + V.a2)^2.5
end

# Regularized 3D uniaxial dipole potential along axis n: V(r) = D (1 - 3 cos^2 θ) / (r^2 + a^2)^(3/2)
struct RegularizedDipole3D <: AbstractAnisotropicPairPotential
    D::Float64
    nx::Float64
    ny::Float64
    nz::Float64
    a2::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::RegularizedDipole3D, rx::Float64, ry::Float64, rz::Float64)
    r2 = rx * rx + ry * ry + rz * rz
    c2 = r2 > 0.0 ? (rx * V.nx + ry * V.ny + rz * V.nz)^2 / r2 : 0.0
    return V.D * (1.0 - 3.0 * c2) / (r2 + V.a2)^1.5
end

# Smooth anisotropic Gaussian pair potential (positive, fast decay)
struct AnisoGaussianPair <: AbstractAnisotropicPairPotential
    v0::Float64
    ax::Float64
    ay::Float64
    az::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoGaussianPair, rx::Float64, ry::Float64, rz::Float64) =
    V.v0 * exp(-(V.ax * rx * rx + V.ay * ry * ry + V.az * rz * rz))

# Pure inverse-power radial potential V(r) = -C / r^p (for exact closed-form tail checks)
struct InversePowerTailPotential <: AbstractPairPotential
    C::Float64
    p::Int
    core::Float64
end
PathIntegralMonteCarlo.pair_potential(V::InversePowerTailPotential, r::Float64) = -V.C / r^V.p
PathIntegralMonteCarlo.pair_potential_derivative(V::InversePowerTailPotential, r::Float64) = V.p * V.C / r^(V.p + 1)
PathIntegralMonteCarlo.pair_potential_second_derivative(V::InversePowerTailPotential, r::Float64) = -V.p * (V.p + 1) * V.C / r^(V.p + 2)
PathIntegralMonteCarlo.core_radius(V::InversePowerTailPotential) = V.core

# Anisotropic inverse-power potential in 2D: V(x, y) = -(c0 + c2 cos(2φ)) / (r^2 + a^2)^2
# For r >> a (or a = 0): exact angular average is -c0 / r^4.
struct AnisoInversePower2D <: AbstractAnisotropicPairPotential
    c0::Float64
    c2::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoInversePower2D, rx::Float64, ry::Float64, ::Float64)
    r2 = rx * rx + ry * ry
    r2 == 0.0 && return 0.0
    cos2phi = (rx * rx - ry * ry) / r2
    return -(V.c0 + V.c2 * cos2phi) / (r2 * r2)
end
PathIntegralMonteCarlo.core_radius(::AnisoInversePower2D) = 0.4

# Anisotropic inverse-power potential in 3D: V(r, θ) = -(c0 + c2 cos^2 θ) / r^6
struct AnisoInversePower3D <: AbstractAnisotropicPairPotential
    c0::Float64
    c2::Float64
    nx::Float64
    ny::Float64
    nz::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoInversePower3D, rx::Float64, ry::Float64, rz::Float64)
    r2 = rx * rx + ry * ry + rz * rz
    r2 == 0.0 && return 0.0
    c2 = (rx * V.nx + ry * V.ny + rz * V.nz)^2 / r2
    return -(V.c0 + V.c2 * c2) / (r2 * r2 * r2)
end
PathIntegralMonteCarlo.core_radius(::AnisoInversePower3D) = 0.4

# Slow-decay potential V(r) = -1 / r^2 (divergent tail in 3D and 2D)
struct DivergentTailPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::DivergentTailPotential, r::Float64) = -1.0 / (r * r)
PathIntegralMonteCarlo.pair_potential_derivative(::DivergentTailPotential, r::Float64) = 2.0 / (r * r * r)

# ---------------------------------------------------------------------------------------
# 1. AnisotropicPairPropagator: exact 2D Mehler kernel verification

@testset "2D AnisotropicPairPropagator vs exact Mehler kernel" begin
    kx, ky = 0.6, 1.8
    λ, τ = 0.5, 0.15
    V = AnisoHarmonicPair(kx, ky, 0.0)
    spec = AnisotropicPairInteraction(V; rmax = 3.2, ngrid = 24, cutoff = CutoffMode.Hard)
    U = prepare_interaction(spec, 2, τ, λ, Box(Periodic(12.0); dim = 2))

    @test U isa AnisotropicPairPropagator
    @test is_anisotropic(U)
    @test is_exact_propagator(U)
    @test has_pair_action_virial(U)
    @test has_pair_action_gradients(U)
    @test has_pair_action_second_derivative(U)
    @test interaction_range(U) == 3.2

    # Check u, ∂_τ u, ∂²_τ u against exact 2D Mehler kernel at interior diagonal and off-diagonal points
    for (r, rp) in (
            ((0.4, -0.3), (0.4, -0.3)),
            ((0.8, 0.5), (0.8, 0.5)),
            ((-0.6, 0.7), (-0.45, 0.55)),
            ((0.3, -0.5), (0.45, -0.3)),
        )
        u_exact = mehler_1d(r[1], rp[1], τ, λ, kx) + mehler_1d(r[2], rp[2], τ, λ, ky)
        du_exact = mehler_1d_dtau(r[1], rp[1], τ, λ, kx) + mehler_1d_dtau(r[2], rp[2], τ, λ, ky)
        d2u_exact = mehler_1d_d2tau(r[1], rp[1], τ, λ, kx) + mehler_1d_d2tau(r[2], rp[2], τ, λ, ky)

        u_tab = pair_action_vec(U, r[1], r[2], 0.0, rp[1], rp[2], 0.0, τ, λ)
        du_tab = pair_action_derivative_vec(U, r[1], r[2], 0.0, rp[1], rp[2], 0.0, τ, λ)
        d2u_tab = pair_action_second_derivative_vec(U, r[1], r[2], 0.0, rp[1], rp[2], 0.0, τ, λ)

        @test isapprox(u_tab, u_exact; atol = 2.0e-4, rtol = 5.0e-4)
        @test isapprox(du_tab, du_exact; atol = 2.0e-3, rtol = 2.0e-3)
        @test isapprox(d2u_tab, d2u_exact; atol = 2.0e-2, rtol = 2.0e-2)
        # Symmetry under swapping r <-> r' and inversion (r, r') -> (-r, -r')
        @test pair_action_vec(U, rp[1], rp[2], 0.0, r[1], r[2], 0.0, τ, λ) ≈ u_tab atol = 1.0e-13
        @test pair_action_vec(U, -r[1], -r[2], 0.0, -rp[1], -rp[2], 0.0, τ, λ) ≈ u_tab atol = 1.0e-12
    end
    # Strictly zero beyond rmax
    @test pair_action_vec(U, 3.5, 0.0, 0.0, 0.5, 0.5, 0.0, τ, λ) === 0.0
    @test pair_action_derivative_vec(U, 0.5, 0.5, 0.0, 3.5, 0.0, 0.0, τ, λ) === 0.0
    @test pair_action_virial_vec(U, 3.5, 0.0, 0.0, 3.6, 0.0, 0.0, τ, λ) === 0.0
end

# ---------------------------------------------------------------------------------------
# 2. AnisotropicPairPropagator: exact 3D uniaxial Mehler kernel (including tilted axis)

@testset "3D uniaxial AnisotropicPairPropagator vs exact Mehler kernel" begin
    kperp, kpar = 0.5, 1.4
    λ, τ = 0.5, 0.15
    spec = AnisotropicPairInteraction(
        AnisoHarmonicPair(kperp, kperp, kpar); rmax = 3.2, ngrid = 22, nangle = 12, axis = (0.0, 0.0, 1.0), cutoff = CutoffMode.Hard,
    )
    U = prepare_interaction(spec, 3, τ, λ, Box(Periodic(12.0); dim = 3))
    for (r, rp) in (
            ((0.4, -0.3, 0.5), (0.4, -0.3, 0.5)),
            ((0.6, 0.2, -0.7), (0.5, 0.3, -0.55)),
        )
        u_exact = mehler_1d(r[1], rp[1], τ, λ, kperp) + mehler_1d(r[2], rp[2], τ, λ, kperp) + mehler_1d(r[3], rp[3], τ, λ, kpar)
        du_exact = mehler_1d_dtau(r[1], rp[1], τ, λ, kperp) + mehler_1d_dtau(r[2], rp[2], τ, λ, kperp) + mehler_1d_dtau(r[3], rp[3], τ, λ, kpar)
        u_tab = pair_action_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ)
        du_tab = pair_action_derivative_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ)
        @test isapprox(u_tab, u_exact; atol = 5.0e-4, rtol = 2.0e-3)
        @test isapprox(du_tab, du_exact; atol = 5.0e-3, rtol = 5.0e-3)
        @test pair_action_vec(U, rp[1], rp[2], rp[3], r[1], r[2], r[3], τ, λ) ≈ u_tab atol = 1.0e-13
        @test pair_action_vec(U, -r[1], -r[2], -r[3], -rp[1], -rp[2], -rp[3], τ, λ) ≈ u_tab atol = 1.0e-12
    end

    # Tilted axis invariance: rotating both axis and coordinates leaves u identically invariant
    n_tilt = (1.0, 2.0, 2.0) ./ 3.0
    V_z = RegularizedDipole3D(0.6, 0.0, 0.0, 1.0, 0.36)
    V_t = RegularizedDipole3D(0.6, n_tilt[1], n_tilt[2], n_tilt[3], 0.36)
    Uz = prepare_interaction(AnisotropicPairInteraction(V_z; rmax = 2.5, ngrid = 14, nangle = 8, axis = (0.0, 0.0, 1.0)), 3, 0.2, 0.5, Box(Periodic(10.0); dim = 3))
    Ut = prepare_interaction(AnisotropicPairInteraction(V_t; rmax = 2.5, ngrid = 14, nangle = 8, axis = n_tilt), 3, 0.2, 0.5, Box(Periodic(10.0); dim = 3))
    # Build orthonormal frame with e3 = n_tilt
    e3 = collect(n_tilt)
    e1 = [-2.0, 1.0, 0.0] ./ sqrt(5.0)
    e2 = [e3[2] * e1[3] - e3[3] * e1[2], e3[3] * e1[1] - e3[1] * e1[3], e3[1] * e1[2] - e3[2] * e1[1]]
    R = hcat(e1, e2, e3)
    r0 = [0.4, -0.3, 0.7]
    rp0 = [0.5, -0.1, 0.55]
    rt = R * r0
    rpt = R * rp0
    @test pair_action_vec(Ut, rt[1], rt[2], rt[3], rpt[1], rpt[2], rpt[3], 0.2, 0.5) ≈
        pair_action_vec(Uz, r0[1], r0[2], r0[3], rp0[1], rp0[2], rp0[3], 0.2, 0.5) atol = 1.0e-12
    @test pair_action_derivative_vec(Ut, rt[1], rt[2], rt[3], rpt[1], rpt[2], rpt[3], 0.2, 0.5) ≈
        pair_action_derivative_vec(Uz, r0[1], r0[2], r0[3], rp0[1], rp0[2], rp0[3], 0.2, 0.5) atol = 1.0e-12
    @test pair_action_virial_vec(Ut, rt[1], rt[2], rt[3], rpt[1], rpt[2], rpt[3], 0.2, 0.5) ≈
        pair_action_virial_vec(Uz, r0[1], r0[2], r0[3], rp0[1], rp0[2], rp0[3], 0.2, 0.5) atol = 1.0e-12
end

# ---------------------------------------------------------------------------------------
# 3. Exact central finite-difference checks of log_weight for anisotropic propagators

@testset "AnisotropicPairPropagator exact finite-difference checks (2D dipole & 3D dipole)" begin
    # 2D tilted dipole with ShiftedForce taper (globally C^2 across cutoff)
    d_tilt = (cos(0.6), sin(0.6))
    V2 = RegularizedTiltedDipole2D(0.8, d_tilt[1], d_tilt[2], 0.25)
    U2 = prepare_interaction(
        AnisotropicPairInteraction(V2; rmax = 2.4, ngrid = 16, cutoff = CutoffMode.ShiftedForce),
        2, 0.2, 0.5, Box(Periodic(10.0); dim = 2),
    )
    # 3D regularized dipole with ShiftedForce taper
    V3 = RegularizedDipole3D(0.7, 0.0, 0.0, 1.0, 0.36)
    U3 = prepare_interaction(
        AnisotropicPairInteraction(V3; rmax = 2.4, ngrid = 16, nangle = 10, cutoff = CutoffMode.ShiftedForce),
        3, 0.2, 0.5, Box(Periodic(10.0); dim = 3),
    )

    h = 1.0e-6
    for (dim, U) in ((2, U2), (3, U3))
        τ, λ = 0.2, 0.5
        # Test points inside interior AND inside taper region (0.85 * 2.4 = 2.04 < r < 2.4)
        pts = dim == 2 ?
            (((0.5, -0.4, 0.0), (0.65, -0.25, 0.0)), ((1.6, 1.4, 0.0), (1.5, 1.5, 0.0))) :
            (((0.5, -0.4, 0.6), (0.6, -0.25, 0.45)), ((1.2, 1.1, 1.3), (1.1, 1.2, 1.35)))
        for (r, rp) in pts
            grx, gry, grz, gpx, gpy, gpz = pair_action_gradients_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ)
            u(a, b, c, ap, bp, cp) = pair_action_vec(U, a, b, c, ap, bp, cp, τ, λ)
            @test grx ≈ (u(r[1] + h, r[2], r[3], rp[1], rp[2], rp[3]) - u(r[1] - h, r[2], r[3], rp[1], rp[2], rp[3])) / 2h atol = 1.0e-7 rtol = 1.0e-6
            @test gry ≈ (u(r[1], r[2] + h, r[3], rp[1], rp[2], rp[3]) - u(r[1], r[2] - h, r[3], rp[1], rp[2], rp[3])) / 2h atol = 1.0e-7 rtol = 1.0e-6
            @test gpx ≈ (u(r[1], r[2], r[3], rp[1] + h, rp[2], rp[3]) - u(r[1], r[2], r[3], rp[1] - h, rp[2], rp[3])) / 2h atol = 1.0e-7 rtol = 1.0e-6
            @test gpy ≈ (u(r[1], r[2], r[3], rp[1], rp[2] + h, rp[3]) - u(r[1], r[2], r[3], rp[1], rp[2] - h, rp[3])) / 2h atol = 1.0e-7 rtol = 1.0e-6
            if dim == 3
                @test grz ≈ (u(r[1], r[2], r[3] + h, rp[1], rp[2], rp[3]) - u(r[1], r[2], r[3] - h, rp[1], rp[2], rp[3])) / 2h atol = 1.0e-7 rtol = 1.0e-6
                @test gpz ≈ (u(r[1], r[2], r[3], rp[1], rp[2], rp[3] + h) - u(r[1], r[2], r[3], rp[1], rp[2], rp[3] - h)) / 2h atol = 1.0e-7 rtol = 1.0e-6
            end
            # Virial identity: -∂_τ u - (1 / 2τ) ∂_{ln s} u(s r, s r')
            u_sc(s) = u(s * r[1], s * r[2], s * r[3], s * rp[1], s * rp[2], s * rp[3])
            dscale_fd = (u_sc(exp(h)) - u_sc(exp(-h))) / 2h
            @test pair_action_scaling_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ) ≈ dscale_fd atol = 1.0e-7 rtol = 1.0e-6
            du = pair_action_derivative_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ)
            @test pair_action_virial_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ) ≈ -du - dscale_fd / (2.0 * τ) atol = 1.0e-7 rtol = 1.0e-6
            du2, grx2, gry2, grz2, gpx2, gpy2, gpz2 = pair_action_derivative_and_gradients_vec(U, r[1], r[2], r[3], rp[1], rp[2], rp[3], τ, λ)
            @test du2 === du
            @test (grx2, gry2, grz2, gpx2, gpy2, gpz2) === (grx, gry, grz, gpx, gpy, gpz)
        end

        # System-level log_weight finite difference for Pressure scaling (d_V log_weight)
        L = 8.0
        s0 = System(NoPotential(), U; N = 3, M = 4, β = 0.8, cell = Box(Periodic(L); dim), λ = 0.5, seed = 42)
        thermalise!(s0, (Displace(0.6), Reshape(2)); steps = 200)
        P_obs = Pressure(s0)
        PathIntegralMonteCarlo.observe!(P_obs, s0)
        PathIntegralMonteCarlo.observe!(P_obs, s0)
        P_sample = estimate(P_obs).mean
        # Scale coordinates and box L -> exp(±h) L and take central finite difference of log_weight
        r_save = copy(positions(s0))
        next_save = copy(permutation(s0))
        function logw_scaled(eps)
            sc = exp(eps)
            s_sc = System(NoPotential(), U; N = 3, M = 4, β = 0.8, cell = Box(Periodic(L * sc); dim), λ = 0.5, seed = 42)
            copy_configuration!(s_sc, r_save .* sc, next_save)
            return log_weight(s_sc)
        end
        # Note: d/dV = (1 / (dim * V)) d/d(ln s); also include Jacobian N*M*dim*ln(s) from measure d^{NMd}R!
        # Wait: in P = (1/(β dim V)) [ N M dim (free kinetic) + ... ], scaling coordinates R -> s R
        # gives d(ln(s^{N M dim} W(s R; s L))) / d(ln s) = N M dim + d(ln W(s R; s L)) / d(ln s),
        # Wait: kinetic free propagator already carries (4πλτ)^{-d/2} (independent of L), so the
        # coordinate Jacobian d^{NMd}(s R) = s^{NMd} d^{NMd}R adds +N*M*dim to d(ln Z)/d(ln s)!
        V_box = L^dim
        dlnZ_dlns = 3 * 4 * dim + (logw_scaled(h) - logw_scaled(-h)) / (2.0 * h)
        P_fd = dlnZ_dlns / (0.8 * dim * V_box)
        @test isapprox(P_sample, P_fd; atol = 1.0e-6, rtol = 1.0e-6)
    end
end

# ---------------------------------------------------------------------------------------
# 4. Exact finite-M MCMC stationarity for 2D anisotropic pair propagator across moves & actions

@testset "AnisotropicPairPropagator exact finite-M MCMC stationarity and move compatibility" begin
    # 2D two-body trapped anisotropic Gaussian: compare MCMC energy across Primitive,
    # TakahashiImada, Chin, and EventChainDisplace + worm moves against exact finite-M
    # transfer-matrix / quadrature reference? Even cleaner: for N = 2 bosons in 2D HarmonicTrap(k0)
    # with AnisoHarmonicPair(kx, ky, 0.0) and large rmax, the exact finite-M partition function
    # with the exact pair propagator IS the exact continuum-relative + finite-M-COM energy!
    # Specifically, COM coordinate R = (r1 + r2)/2 feels harmonic trap V_COM = 2 * (1/2) k0 R^2 = k0 R^2
    # with mass 2m (λ_COM = λ/2) at finite Trotter step M (exact finite-M HO energy per axis),
    # while relative coordinate r = r1 - r2 feels trap (1/4) k0 r^2 (primitive Trotter) + exact
    # pair propagator (kx, ky)! For N = 2 distinguishable / bosonic particles with zero trap
    # in a trap with k0 = 1.0, compare ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy
    # (all three MUST agree identically in expectation at finite M!) and compare EventChainDisplace
    # against Displace+Reshape+Permute+Worm moves!
    V2 = AnisoGaussianPair(2.0, 0.7, 1.5, 0.0)
    U2 = prepare_interaction(
        AnisotropicPairInteraction(V2; rmax = 2.5, ngrid = 14, cutoff = CutoffMode.ShiftedForce),
        2, 0.25, 0.5, Box(Periodic(14.0); dim = 2),
    )
    # Exact estimator consistency: ThermodynamicEnergy == VirialEnergy == CentroidVirialEnergy
    # and Displace vs EventChainDisplace vs Worm moves all give the same finite-M expectation!
    s_can = System(HarmonicTrap(1.0), U2; N = 2, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 2), λ = 0.5, seed = 101, initial_extent = 1.2)
    m_can = (Displace(0.8), Reshape(3), Permute(3))
    o_can = (ThermodynamicEnergy(s_can), VirialEnergy(s_can), CentroidVirialEnergy(s_can), SpecificHeat(s_can))
    thermalise!(s_can, m_can; steps = 5_000)
    measure!(s_can, m_can, o_can; steps = 40_000, every = 5)
    e_th = estimate(o_can[1])
    e_vir = estimate(o_can[2])
    e_cv = estimate(o_can[3])
    @test abs(e_th.mean - e_vir.mean) < 4.0 * hypot(e_th.error, e_vir.error)
    @test abs(e_th.mean - e_cv.mean) < 4.0 * hypot(e_th.error, e_cv.error)

    # EventChainDisplace + Reshape + Permute must sample the exact same stationary distribution
    s_ec = System(HarmonicTrap(1.0), U2; N = 2, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 2), λ = 0.5, seed = 202, initial_extent = 1.2)
    m_ec = (EventChainDisplace(1.2), Reshape(3), Permute(3))
    o_ec = (ThermodynamicEnergy(s_ec), CentroidVirialEnergy(s_ec))
    thermalise!(s_ec, m_ec; steps = 5_000)
    PathIntegralMonteCarlo.check_invariants(s_ec)
    measure!(s_ec, m_ec, o_ec; steps = 40_000, every = 5)
    PathIntegralMonteCarlo.check_invariants(s_ec)
    e_ec = estimate(o_ec[2])
    @test abs(e_ec.mean - e_cv.mean) < 4.0 * hypot(e_ec.error, e_cv.error)

    # Worm moves (OpenClose, AdvanceRecede, Swap) exact detailed balance via log_ratios vs log_weight
    s_w = System(HarmonicTrap(1.0), U2; N = 2, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 2), λ = 0.5, seed = 303, initial_extent = 1.2)
    m_w = (Displace(0.8), Reshape(3), OpenClose(3; sector_weight = 0.2), AdvanceRecede(2), Swap(3))
    thermalise!(s_w, m_w; steps = 2_000)
    sw_w = sector_weight(m_w[3])
    for _ in 1:60
        for mv in m_w
            PathIntegralMonteCarlo.is_applicable(mv, sector(s_w)) || continue
            lw_before = log_weight(s_w; sector_weight = sw_w, largest_gap = 3)
            plan = propose!(mv, s_w, Solo(s_w))
            is_possible(plan) || continue
            lacc = log_acceptance(plan)
            lr = log_ratios(mv, s_w, plan)
            if isfinite(lacc)
                accept!(mv, s_w, plan)
                lw_after = log_weight(s_w; sector_weight = sw_w, largest_gap = 3)
                @test isapprox(lw_after - lw_before, lr.target; atol = 1.0e-11, rtol = 1.0e-11)
            else
                reject!(mv, s_w, plan)
            end
        end
    end

    # Compatibility with TakahashiImada and Chin actions
    for act in (TakahashiImada(), Chin(; α = 0.3))
        s_ho = System(HarmonicTrap(1.0), U2; N = 2, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 2), λ = 0.5, action = act, seed = 404, initial_extent = 1.2)
        m_ho = (Displace(0.8), Reshape(3), Permute(3))
        o_ho = (ThermodynamicEnergy(s_ho), VirialEnergy(s_ho), CentroidVirialEnergy(s_ho), SpecificHeat(s_ho))
        thermalise!(s_ho, m_ho; steps = 1_000)
        measure!(s_ho, m_ho, o_ho; steps = 5_000, every = 5)
        @test isfinite(estimate(o_ho[1]).mean)
        @test isfinite(estimate(o_ho[2]).mean)
        @test isfinite(estimate(o_ho[3]).mean)
    end
end

# ---------------------------------------------------------------------------------------
# 5. User-supplied AnisotropicPairPropagator constructors and validation

@testset "User-supplied AnisotropicPairPropagator tables" begin
    rmax = 2.0
    λ = 0.5
    taus = [0.1, 0.2]
    n1, n2 = 11, 11
    xs = collect(range(-rmax, rmax; length = n1))
    ys = collect(range(-rmax, rmax; length = n2))
    # Exact primitive-like table u0(x, y; τ) = -τ V(x, y), du0 = -V(x, y)
    u0 = zeros(n1, n2, 2)
    du0 = zeros(n1, n2, 2)
    for l in 1:2, j in 1:n2, i in 1:n1
        v = 1.2 * exp(-(0.5 * xs[i]^2 + 1.1 * ys[j]^2))
        u0[i, j, l] = -taus[l] * v
        du0[i, j, l] = -v
    end
    U_multi = AnisotropicPairPropagator(u0, du0; dim = 2, rmax, taus, λ, taper = false)
    @test propagator_taus(U_multi) == taus
    @test tau_level(U_multi, 0.1) == 1
    @test tau_level(U_multi, 0.2) == 2
    @test_throws ArgumentError tau_level(U_multi, 0.3)

    # Check exact evaluation at a grid point for both levels
    v_pt = 1.2 * exp(-(0.5 * 0.4^2 + 1.1 * (-0.8)^2))
    @test pair_action_at_tau(U_multi, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, 0.1, λ) ≈ -0.1 * v_pt atol = 1.0e-12
    @test pair_action_at_tau(U_multi, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, 0.2, λ) ≈ -0.2 * v_pt atol = 1.0e-12
    @test pair_action_derivative_at_tau(U_multi, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, 0.2, λ) ≈ -v_pt atol = 1.0e-12

    # Single-τ constructor
    U_single = AnisotropicPairPropagator(u0[:, :, 1], du0[:, :, 1]; dim = 2, rmax, τ = 0.1, λ)
    @test pair_action_vec(U_single, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, 0.1, λ) ≈ -0.1 * v_pt atol = 1.0e-12

    # Validation errors
    @test_throws ArgumentError AnisotropicPairPropagator(zeros(3, 6), zeros(3, 6); dim = 2, rmax = 2.0, τ = 0.1, λ = 0.5)
    @test_throws ArgumentError AnisotropicPairPropagator(zeros(6, 6), zeros(6, 6); dim = 1, rmax = 2.0, τ = 0.1, λ = 0.5)
    @test_throws ArgumentError AnisotropicPairPropagator(zeros(6, 6, 2), zeros(6, 6, 2); dim = 2, rmax = 2.0, taus = [0.2, 0.1], λ = 0.5)
    @test_throws ArgumentError AnisotropicPairInteraction(AnisoGaussianPair(1.0, 1.0, 2.0, 0.0); rmax = -1.0)
    @test_throws ArgumentError AnisotropicPairInteraction(AnisoGaussianPair(1.0, 1.0, 2.0, 0.0); rmax = 2.0, tau_factors = (0.0, 2.0))
end

# ---------------------------------------------------------------------------------------
# 6. Analytical Tail Correction: exact integrals, r_cut convergence, log_weight FDs, Open refusal

@testset "Analytical tail correction: exact integrals and Open refusal" begin
    # 3D inverse-power V(r) = -C6 / r^6:
    #   I_U = -4π C6 / (3 r_cut^3),  I_W = +8π C6 / r_cut^3
    C6, rcut3, L3 = 2.5, 2.0, 10.0
    V6_prim = InversePowerTailPotential(C6, 6, 0.0)
    V6 = InversePowerTailPotential(C6, 6, 0.2)
    U6_prim = prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = rcut3, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(L3); dim = 3))
    IU3_exact = -4.0 * π * C6 / (3.0 * rcut3^3)
    IW3_exact = 8.0 * π * C6 / rcut3^3
    @test interaction_tail_energy(U6_prim) ≈ IU3_exact / L3^3 rtol = 1.0e-12
    @test interaction_tail_virial(U6_prim) ≈ IW3_exact / L3^3 rtol = 1.0e-12

    # 2D inverse-power V(r) = -C4 / r^4:
    #   I_U = -π C4 / r_cut^2,  I_W = +4π C4 / r_cut^2
    C4, rcut2, L2 = 1.8, 2.5, 12.0
    V4_prim = InversePowerTailPotential(C4, 4, 0.0)
    U4_prim = prepare_interaction(PrimitivePairInteraction(V4_prim; rmax = rcut2, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Periodic(L2); dim = 2))
    IU2_exact = -π * C4 / rcut2^2
    IW2_exact = 4.0 * π * C4 / rcut2^2
    @test interaction_tail_energy(U4_prim) ≈ IU2_exact / L2^2 rtol = 1.0e-12
    @test interaction_tail_virial(U4_prim) ≈ IW2_exact / L2^2 rtol = 1.0e-12

    # PairPotentialInteraction with CutoffMode.TailCorrected matches PrimitivePairInteraction tail identically
    U6_prop = prepare_interaction(
        PairPotentialInteraction(V6; rmax = rcut3, ngrid = 12, nangle = 6, nsquare = 3, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(L3); dim = 3),
    )
    @test interaction_tail_energy(U6_prop) ≈ IU3_exact / L3^3 rtol = 1.0e-12
    @test interaction_tail_virial(U6_prop) ≈ IW3_exact / L3^3 rtol = 1.0e-12

    # Anisotropic 2D & 3D tail integrals: angular cos(2φ) integrates to 0; cos^2(θ) averages to 1/3
    Ua2 = prepare_interaction(
        AnisotropicPairInteraction(AnisoInversePower2D(1.5, 0.9); rmax = 2.0, ngrid = 10, cutoff = CutoffMode.TailCorrected),
        2, 0.1, 0.5, Box(Periodic(10.0); dim = 2),
    )
    @test interaction_tail_energy(Ua2) ≈ (-π * 1.5 / 2.0^2) / 10.0^2 rtol = 1.0e-10
    @test interaction_tail_virial(Ua2) ≈ (4.0 * π * 1.5 / 2.0^2) / 10.0^2 rtol = 1.0e-10

    Ua3 = prepare_interaction(
        AnisotropicPairInteraction(AnisoInversePower3D(1.2, 0.9, 0.0, 0.0, 1.0); rmax = 2.0, ngrid = 10, nangle = 6, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(10.0); dim = 3),
    )
    c_avg3 = 1.2 + 0.9 / 3.0
    @test interaction_tail_energy(Ua3) ≈ (-4.0 * π * c_avg3 / (3.0 * 2.0^3)) / 10.0^3 rtol = 1.0e-10
    @test interaction_tail_virial(Ua3) ≈ (8.0 * π * c_avg3 / 2.0^3) / 10.0^3 rtol = 1.0e-10

    # Refusal on Open / infinite-volume cells or without a cell
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5)
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Open(); dim = 3))
    @test_throws ArgumentError prepare_interaction(PairPotentialInteraction(V6; rmax = 2.0, ngrid = 10, nangle = 6, nsquare = 2, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Open(); dim = 3))
    @test_throws ArgumentError prepare_interaction(AnisotropicPairInteraction(AnisoInversePower2D(1.0, 0.2); rmax = 2.0, ngrid = 10, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Open(); dim = 2))
    @test_throws ArgumentError System(NoPotential(), PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected); N = 2, M = 4, β = 1.0, cell = Box(Open(); dim = 3), seed = 1)

    # Divergent tail integral refused with ArgumentError
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(DivergentTailPotential(); rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(10.0); dim = 3))
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(DivergentTailPotential(); rmax = 2.0, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Periodic(10.0); dim = 2))
end

@testset "Analytical tail correction: AzizPotential r_cut convergence and log_weight FDs (1e-11)" begin
    # 1. Exact finite-difference checks of ∂_β log_weight and ∂_V log_weight to 1e-11
    L = 10.0
    rmax = 3.5
    β = 0.8
    M = 4
    N = 4
    λ = 6.0596
    U_spec = PrimitivePairInteraction(AzizPotential(); rmax, cutoff = CutoffMode.TailCorrected)
    s = System(NoPotential(), U_spec; N, M, β, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
    thermalise!(s, (Displace(0.5), Reshape(2)); steps = 200)
    r_cfg = copy(positions(s))
    next_cfg = copy(permutation(s))

    # Measure single-configuration ThermodynamicEnergy and Pressure (twice so estimate works via public API)
    E_obs = ThermodynamicEnergy(s)
    P_obs = Pressure(s)
    PathIntegralMonteCarlo.observe!(E_obs, s)
    PathIntegralMonteCarlo.observe!(E_obs, s)
    PathIntegralMonteCarlo.observe!(P_obs, s)
    PathIntegralMonteCarlo.observe!(P_obs, s)
    E_sample = estimate(E_obs).mean
    P_sample = estimate(P_obs).mean

    # Central FD of -∂_β log_weight at fixed configuration (including τ^{-NMd/2} free normalization)
    # Wait: log_weight(s) already includes -NMd/2 ln(4πλτ)! So E_th == -∂_β log_weight(s) identically!
    h_β = 1.0e-6
    function logw_at_beta(β_val)
        st = System(NoPotential(), U_spec; N, M, β = β_val, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg, next_cfg)
        return log_weight(st)
    end
    E_fd = -(logw_at_beta(β + h_β) - logw_at_beta(β - h_β)) / (2.0 * h_β)
    @test isapprox(E_sample, E_fd; atol = 1.0e-9, rtol = 1.0e-11)

    # Central FD of (1/β) ∂_V log_weight under simultaneous box+cutoff scaling (x, L, rmax) -> s (x, L, rmax)
    # This isolates the exact thermodynamic pressure including the tail virial ΔP_tail!
    h_s = 1.0e-6
    function logw_at_scale(eps)
        sc = exp(eps)
        Us = PrimitivePairInteraction(AzizPotential(); rmax = rmax * sc, cutoff = CutoffMode.TailCorrected)
        st = System(NoPotential(), Us; N, M, β, cell = Box(Periodic(L * sc); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg .* sc, next_cfg)
        return log_weight(st)
    end
    V_box = L^3
    dlnZ_dlns = N * M * 3 + (logw_at_scale(h_s) - logw_at_scale(-h_s)) / (2.0 * h_s)
    P_fd = dlnZ_dlns / (β * 3 * V_box)
    # Note: for Hard cutoff + TailCorrected, at r_cut * sc no pair in r_cfg crosses rmax during ±1e-6 scaling
    @test isapprox(P_sample, P_fd; atol = 1.0e-9, rtol = 1.0e-11)

    # Verify Hard cutoff without tail is refused by Pressure, while tail energy & pressure match exact formulas
    U_hard = PrimitivePairInteraction(AzizPotential(); rmax, cutoff = CutoffMode.Hard)
    s_hard = System(NoPotential(), U_hard; N, M, β, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
    copy_configuration!(s_hard, r_cfg, next_cfg)
    @test_throws ArgumentError Pressure(s_hard)
    E_hard = ThermodynamicEnergy(s_hard)
    PathIntegralMonteCarlo.observe!(E_hard, s_hard)
    PathIntegralMonteCarlo.observe!(E_hard, s_hard)
    function logw_hard_at_scale(eps)
        sc = exp(eps)
        Uh = PrimitivePairInteraction(AzizPotential(); rmax = rmax * sc, cutoff = CutoffMode.Hard)
        st = System(NoPotential(), Uh; N, M, β, cell = Box(Periodic(L * sc); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg .* sc, next_cfg)
        return log_weight(st)
    end
    P_hard_bare = (N * M * 3 + (logw_hard_at_scale(h_s) - logw_hard_at_scale(-h_s)) / (2.0 * h_s)) / (β * 3 * V_box)
    U_prep = prepare_interaction(U_spec, 3, β / M, λ, Box(Periodic(L); dim = 3))
    @test (E_sample - estimate(E_hard).mean) ≈ 0.5 * N * (N - 1) * interaction_tail_energy(U_prep) atol = 1.0e-13
    @test (P_sample - P_hard_bare) ≈ -(0.5 * N * (N - 1) / (3.0 * V_box)) * interaction_tail_virial(U_prep) atol = 1.0e-9

    # 2. AzizPotential r_cut convergence: truncated + tail converges dramatically faster than truncated-only
    # Compute exact uniform-g(r) energy per particle u(r_cut) = (ρ/2) [∫_{r0}^{r_cut} 4π r^2 V(r) dr + I_U(r_cut)]
    # vs full integral to ∞: for uniform pair distribution beyond r0 = 3.2 Å, tail-corrected energy is EXACT
    # (zero truncation error) whereas truncated-only has O(r_cut^{-3}) error!
    # Also verify with realistic g(r) perturbation g(r) = 1 + 0.1 * exp(-1.5 * (r - 3.2)) * cos(2 * (r - 3.2)):
    V_az = AzizPotential()
    g_model(r) = 1.0 + 0.1 * exp(-1.5 * (r - 3.2)) * cos(2.0 * (r - 3.2))
    # Reference integral out to r = 100 Å via composite Simpson rule on [3.2, 100]
    function integral_aziz(r_hi; with_g = true)
        # Integrate 4π r^2 g(r) V(r) from 3.2 to r_hi using substituted t = 3.2 / r -> r = 3.2 / t
        t_lo = 3.2 / r_hi
        n_pts = 4000
        dt = (1.0 - t_lo) / n_pts
        acc = 0.0
        for i in 0:n_pts
            t = t_lo + i * dt
            r = 3.2 / t
            w = (i == 0 || i == n_pts) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
            g = with_g ? g_model(r) : 1.0
            acc += w * 4.0 * π * r^2 * g * pair_potential(V_az, r) * (3.2 / (t * t))
        end
        return acc * dt / 3.0
    end
    ref_full = integral_aziz(200.0)
    err_trunc_35 = abs(integral_aziz(3.5) - ref_full)
    U_tc_35 = prepare_interaction(PrimitivePairInteraction(V_az; rmax = 3.5, cutoff = CutoffMode.TailCorrected), 3, 0.1, λ, Box(Periodic(20.0); dim = 3))
    err_tail_35 = abs(integral_aziz(3.5) + interaction_tail_energy(U_tc_35) * 20.0^3 - ref_full)
    U_tc_50 = prepare_interaction(PrimitivePairInteraction(V_az; rmax = 5.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, λ, Box(Periodic(20.0); dim = 3))
    err_trunc_50 = abs(integral_aziz(5.0) - ref_full)
    err_tail_50 = abs(integral_aziz(5.0) + interaction_tail_energy(U_tc_50) * 20.0^3 - ref_full)
    @test err_tail_35 < 0.05 * err_trunc_35
    @test err_tail_50 < 0.01 * err_trunc_50

    # 3. GrandCanonical worm detailed balance with CutoffMode.TailCorrected
    s_gc = System(
        NoPotential(), U_spec; N = 3, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 3), λ, seed = 88,
        ensemble = GrandCanonical(0.5; capacity = 8),
    )
    m_gc = (Displace(0.5), Reshape(2), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    thermalise!(s_gc, m_gc; steps = 500)
    sw_gc = sector_weight(m_gc[3])
    checked = 0
    for _ in 1:80
        for mv in m_gc
            PathIntegralMonteCarlo.is_applicable(mv, sector(s_gc)) || continue
            lw0 = log_weight(s_gc; sector_weight = sw_gc, largest_gap = 3)
            plan = propose!(mv, s_gc, Solo(s_gc))
            is_possible(plan) || continue
            lacc = log_acceptance(plan)
            lr = log_ratios(mv, s_gc, plan)
            if isfinite(lacc)
                accept!(mv, s_gc, plan)
                lw1 = log_weight(s_gc; sector_weight = sw_gc, largest_gap = 3)
                @test isapprox(lw1 - lw0, lr.target; atol = 1.0e-9, rtol = 1.0e-10)
                checked += 1
            else
                reject!(mv, s_gc, plan)
            end
        end
    end
    @test checked >= 20
end

# ---------------------------------------------------------------------------------------
# 7. Multi-τ Propagator Tables: PairPotentialPropagator & AnisotropicPairPropagator

@testset "Multi-τ propagator tables: τ, 2τ, 4τ and Chin substeps" begin
    λ = 6.0596
    τ_base = 0.05
    L = 12.0

    # A. Isotropic PairPotentialPropagator with dyadic + Chin substep factors
    # Dyadic chains are (2/3, 4/3) and (1, 2, 4), so extra squarings k = (0, 0, 1, 1, 2) match τ_hi.
    factors = (2 / 3, 1.0, 4 / 3, 2.0, 4.0)
    dyadic_k = (0, 0, 1, 1, 2)
    U_spec_multi = PairPotentialInteraction(
        AzizPotential(); rmax = 3.5, ngrid = 16, nangle = 8, nsquare = 4, cutoff = CutoffMode.ShiftedForce, tau_factors = factors,
    )
    U_multi = prepare_interaction(U_spec_multi, 3, τ_base, λ, Box(Periodic(L); dim = 3))
    @test U_multi isa PairPotentialPropagator
    ts = propagator_taus(U_multi)
    @test length(ts) == 5
    @test issorted(ts)
    for (idx, (f, k)) in enumerate(zip(factors, dyadic_k))
        τl = f * τ_base
        @test ts[idx] ≈ τl rtol = 1.0e-12
        @test tau_level(U_multi, τl) == idx
        # Compare against independently prepared single-τ propagator with the same starting τ_hi
        U_ref = prepare_interaction(
            PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 16, nangle = 8, nsquare = 4 + k, cutoff = CutoffMode.ShiftedForce),
            3, τl, λ, Box(Periodic(L); dim = 3),
        )
        for (rr, rrp, dd) in ((2.6^2, 2.8^2, 0.05), (3.0^2, 3.1^2, 0.02))
            @test pair_action_at_tau(U_multi, rr, rrp, dd, τl, λ) ≈ pair_action(U_ref, rr, rrp, dd, τl, λ) atol = 1.0e-10 rtol = 1.0e-10
            @test pair_action_derivative_at_tau(U_multi, rr, rrp, dd, τl, λ) ≈ pair_action_derivative(U_ref, rr, rrp, dd, τl, λ) atol = 1.0e-10 rtol = 1.0e-10
        end
        # Switching active level via prepare_interaction shares table arrays without re-squaring
        U_sw = prepare_interaction(U_multi, 3, τl, λ, Box(Periodic(L); dim = 3))
        @test propagator_taus(U_sw) === propagator_taus(U_multi)
        @test pair_action(U_sw, 2.8^2, 2.9^2, 0.04, τl, λ) ≈ pair_action_at_tau(U_multi, 2.8^2, 2.9^2, 0.04, τl, λ) atol = 1.0e-13
        @test pair_action_derivative(U_sw, 2.8^2, 2.9^2, 0.04, τl, λ) ≈ pair_action_derivative_at_tau(U_multi, 2.8^2, 2.9^2, 0.04, τl, λ) atol = 1.0e-13
    end
    @test_throws ArgumentError tau_level(U_multi, 1.5 * τ_base)
    @test_throws ArgumentError prepare_interaction(U_multi, 3, 1.5 * τ_base, λ, Box(Periodic(L); dim = 3))

    # B. AnisotropicPairPropagator (2D & 3D) with τ, 2τ, and Chin substeps (2/3, 1, 4/3, 2)
    aniso_factors = (2 / 3, 1.0, 4 / 3, 2.0)
    τ_a = 0.15
    λ_a = 0.5
    for (dim, V, kw) in (
            (2, AnisoGaussianPair(1.5, 0.8, 1.6, 0.0), (; rmax = 2.5, ngrid = 12)),
            (3, AnisoGaussianPair(1.5, 1.0, 1.0, 2.0), (; rmax = 2.5, ngrid = 10, nangle = 6)),
        )
        U_am = prepare_interaction(AnisotropicPairInteraction(V; kw..., cutoff = CutoffMode.ShiftedForce, tau_factors = aniso_factors), dim, τ_a, λ_a, Box(Periodic(10.0); dim))
        @test length(propagator_taus(U_am)) == 4
        for f in aniso_factors
            τl = f * τ_a
            U_aref = prepare_interaction(AnisotropicPairInteraction(V; kw..., cutoff = CutoffMode.ShiftedForce), dim, τl, λ_a, Box(Periodic(10.0); dim))
            rx, ry, rz = 0.4, -0.5, dim == 3 ? 0.6 : 0.0
            rxp, ryp, rzp = 0.55, -0.3, dim == 3 ? 0.45 : 0.0
            # Multi-τ sizes the outer DVR padding box for τ_max = 2 τ_a (strictly larger than single-τ
            # padding at smaller τl, giving ~1e-5 agreement at smaller τl and 1e-12 at τ_max).
            tol = f == 2.0 ? 1.0e-12 : 1.0e-4
            @test pair_action_at_tau(U_am, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) ≈
                pair_action_vec(U_aref, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) atol = tol rtol = tol
            @test pair_action_derivative_at_tau(U_am, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) ≈
                pair_action_derivative_vec(U_aref, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) atol = tol rtol = tol
            U_asw = prepare_interaction(U_am, dim, τl, λ_a, Box(Periodic(10.0); dim))
            @test propagator_taus(U_asw) === propagator_taus(U_am)
            @test pair_action_vec(U_asw, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) ≈
                pair_action_at_tau(U_am, rx, ry, rz, rxp, ryp, rzp, τl, λ_a) atol = 1.0e-13
        end
        @test_throws ArgumentError tau_level(U_am, 3.0 * τ_a)
    end
end

# ---------------------------------------------------------------------------------------
# 8. Hard-core (core_radius > 0) 2D & 3D AnisotropicPairPropagator: exact HS oracle, FDs, EventChain

struct AnisoHardCorePotential <: AbstractAnisotropicPairPotential
    a::Float64
    g::Float64
    aniso::Float64
end
PathIntegralMonteCarlo.core_radius(V::AnisoHardCorePotential) = V.a
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoHardCorePotential, rx::Float64, ry::Float64, rz::Float64)
    r2 = rx * rx + ry * ry + rz * rz
    r2 == 0.0 && return 0.0
    ang = rz == 0.0 ? (rx * rx - ry * ry) / r2 : (3.0 * rz * rz / r2 - 1.0)
    return V.g * (1.0 + V.aniso * ang) * exp(-0.8 * r2)
end

@testset "Hard-core 2D and 3D AnisotropicPairPropagator" begin
    a = 0.5
    rmax = 2.6
    τ = 0.15
    λ = 0.5
    L = 10.0

    # 3D pure hard sphere (g = 0): exact agreement with isotropic HardCorePotential propagator!
    U_hs_aniso = prepare_interaction(
        AnisotropicPairInteraction(AnisoHardCorePotential(a, 0.0, 0.0); rmax, ngrid = 18, nangle = 6, cutoff = CutoffMode.Hard),
        3, τ, λ, Box(Periodic(L); dim = 3),
    )
    U_hs_iso = prepare_interaction(
        PairPotentialInteraction(HardCorePotential(a); rmax, ngrid = 24, nangle = 8, cutoff = CutoffMode.Hard),
        3, τ, λ, Box(Periodic(L); dim = 3),
    )
    for (r1, r2) in (
            ((0.7, 0.0, 0.0), (0.7, 0.0, 0.0)),
            ((0.6, 0.4, 0.5), (0.6, 0.4, 0.5)),
            ((0.75, 0.2, 0.4), (0.85, 0.1, 0.5)),
            ((1.1, -0.3, 0.7), (1.0, -0.2, 0.8)),
        )
        rr = sum(abs2, r1)
        rrp = sum(abs2, r2)
        dd = sum((r1[k] - r2[k])^2 for k in 1:3)
        u_a = pair_action_vec(U_hs_aniso, r1..., r2..., τ, λ)
        u_i = pair_action(U_hs_iso, rr, rrp, dd, τ, λ)
        du_a = pair_action_derivative_vec(U_hs_aniso, r1..., r2..., τ, λ)
        du_i = pair_action_derivative(U_hs_iso, rr, rrp, dd, τ, λ)
        @test isfinite(u_a) && isfinite(du_a)
        @test isapprox(u_a, u_i; atol = 5.0e-3, rtol = 2.0e-2)
        @test isapprox(du_a, du_i; atol = 2.0e-2, rtol = 5.0e-2)
    end

    # 2D and 3D hard-core anisotropic potential: exclusion, taper boundary continuity, FDs (including |q| < core in 3D)
    V_hc = AnisoHardCorePotential(a, 1.5, 0.4)
    h = 1.0e-6
    for (dim, cutoff) in ((2, CutoffMode.Hard), (2, CutoffMode.ShiftedForce), (3, CutoffMode.Hard), (3, CutoffMode.ShiftedForce))
        U_hc = prepare_interaction(
            AnisotropicPairInteraction(V_hc; rmax, ngrid = 16, nangle = 6, cutoff),
            dim, τ, λ, Box(Periodic(L); dim),
        )
        @test core_radius(U_hc) == a
        # Hard-core exclusion and outer cutoff
        @test pair_action_vec(U_hc, 0.2, 0.1, 0.0, 0.8, 0.2, 0.0, τ, λ) == -Inf
        @test pair_action_vec(U_hc, 0.8, 0.2, 0.0, 0.2, 0.1, 0.0, τ, λ) == -Inf
        @test pair_action_vec(U_hc, rmax + 0.1, 0.0, 0.0, 0.8, 0.0, 0.0, τ, λ) == 0.0
        # 3D hard cores factor out wall_log_weight and vanish continuously at |r| = core, so
        # ShiftedForce accepts VirialEnergy, CentroidVirialEnergy, and Pressure. 2D hard cores
        # lack a circular Dirichlet wall factor and refuse all three estimators.
        if cutoff == CutoffMode.ShiftedForce
            s_sf = System(HarmonicTrap(1.0), U_hc; N = 2, M = 6, β = 6 * τ, cell = Box(Periodic(20.0); dim), seed = 51)
            s_sf_p = System(NoPotential(), U_hc; N = 2, M = 6, β = 6 * τ, cell = Box(Periodic(10.0); dim), seed = 51)
            if dim == 3
                @test VirialEnergy(s_sf) isa VirialEnergy
                @test CentroidVirialEnergy(s_sf) isa CentroidVirialEnergy
                @test Pressure(s_sf_p) isa Pressure
            else
                @test_throws ArgumentError VirialEnergy(s_sf)
                @test_throws ArgumentError CentroidVirialEnergy(s_sf)
                @test_throws ArgumentError Pressure(s_sf_p)
            end
        end
        # Test interior link AND (in 3D) a link straddling the core so midpoint |q| < core (clamped u1 < 0)
        links = dim == 2 ?
            (((0.7, -0.5, 0.0), (0.85, -0.35, 0.0)), ((1.8, 1.4, 0.0), (1.7, 1.5, 0.0))) :
            (
                ((0.6, -0.4, 0.5), (0.75, -0.25, 0.65)),
                ((1.5, 0.8, 1.4), (1.6, 0.7, 1.5)),
                ((0.55, 0.1, 0.2), (-0.52, -0.05, -0.15)), # |q| ≈ 0.03 < core = 0.5
            )
        for (p1, p2) in links
            rx, ry, rz = p1
            rxp, ryp, rzp = p2
            gx, gy, gz, gxp, gyp, gzp = pair_action_gradients_vec(U_hc, rx, ry, rz, rxp, ryp, rzp, τ, λ)
            f = (x1, y1, z1, x2, y2, z2) -> pair_action_vec(U_hc, x1, y1, z1, x2, y2, z2, τ, λ)
            @test isapprox(gx, (f(rx + h, ry, rz, rxp, ryp, rzp) - f(rx - h, ry, rz, rxp, ryp, rzp)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
            @test isapprox(gy, (f(rx, ry + h, rz, rxp, ryp, rzp) - f(rx, ry - h, rz, rxp, ryp, rzp)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
            @test isapprox(gxp, (f(rx, ry, rz, rxp + h, ryp, rzp) - f(rx, ry, rz, rxp - h, ryp, rzp)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
            @test isapprox(gyp, (f(rx, ry, rz, rxp, ryp + h, rzp) - f(rx, ry, rz, rxp, ryp - h, rzp)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
            if dim == 3
                @test isapprox(gz, (f(rx, ry, rz + h, rxp, ryp, rzp) - f(rx, ry, rz - h, rxp, ryp, rzp)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
                @test isapprox(gzp, (f(rx, ry, rz, rxp, ryp, rzp + h) - f(rx, ry, rz, rxp, ryp, rzp - h)) / (2h); atol = 1.0e-7, rtol = 1.0e-6)
            end
            # Scaling virial identity
            eps_s = 1.0e-6
            d_ln_s = (
                f((1 + eps_s) * rx, (1 + eps_s) * ry, (1 + eps_s) * rz, (1 + eps_s) * rxp, (1 + eps_s) * ryp, (1 + eps_s) * rzp) -
                    f((1 - eps_s) * rx, (1 - eps_s) * ry, (1 - eps_s) * rz, (1 - eps_s) * rxp, (1 - eps_s) * ryp, (1 - eps_s) * rzp)
            ) / (2 * eps_s)
            du = pair_action_derivative_vec(U_hc, rx, ry, rz, rxp, ryp, rzp, τ, λ)
            w_ana = pair_action_virial_vec(U_hc, rx, ry, rz, rxp, ryp, rzp, τ, λ)
            @test isapprox(w_ana, -du - d_ln_s / (2 * τ); atol = 1.0e-6, rtol = 1.0e-6)
        end
    end

    # EventChainDisplace on 3D hard-core AnisotropicPairPropagator (both Hard and ShiftedForce)
    for cutoff in (CutoffMode.Hard, CutoffMode.ShiftedForce)
        U_ec = AnisotropicPairInteraction(V_hc; rmax, ngrid = 12, nangle = 5, cutoff)
        s_ec = System(NoPotential(), U_ec; N = 3, M = 6, β = 0.9, cell = Box(Periodic(10.0); dim = 3), seed = 52)
        m_ec = (EventChainDisplace(0.8), Reshape(3), Permute(3))
        thermalise!(s_ec, m_ec; steps = 200)
        @test check_invariants(s_ec)
    end
end

# ---------------------------------------------------------------------------------------
# 9. Multi-lane KernelEx (lanes_per_chain = 4) + CutoffMode.TailCorrected GrandCanonical worm moves

@testset "Multi-lane KernelEx worm moves with CutoffMode.TailCorrected" begin
    U_tail = PairPotentialInteraction(
        AzizPotential(); rmax = 3.2, ngrid = 12, nangle = 6, nsquare = 2, cutoff = CutoffMode.TailCorrected,
    )
    ens = GrandCanonical(-2.0; capacity = 10)
    s_serial = System(NoPotential(), U_tail; N = 3, M = 6, β = 0.3, cell = Box(Periodic(10.0); dim = 3), λ = 6.0596, ensemble = ens, seed = 61)
    s_wg = System(NoPotential(), U_tail; N = 3, M = 6, β = 0.3, cell = Box(Periodic(10.0); dim = 3), λ = 6.0596, ensemble = ens, seed = 61)
    m_serial = worm_moves(s_serial)
    m_wg = worm_moves(s_wg)

    ex_wg = KernelEx(CPU(); lanes_per_chain = 4)
    r_serial = Replicas(s_serial, m_serial; count = 4, executor = SerialEx())
    r_wg = Replicas(s_wg, m_wg; count = 4, executor = ex_wg)
    thermalise!(r_serial; steps = 4_000, executor = SerialEx())
    thermalise!(r_wg; steps = 4_000, executor = ex_wg)
    E_serial, N_serial = ThermodynamicEnergy(s_serial), ParticleNumber(s_serial)
    E_wg, N_wg = ThermodynamicEnergy(s_wg), ParticleNumber(s_wg)
    measure!(r_serial, (E_serial, N_serial); steps = 8_000, every = 10, executor = SerialEx())
    measure!(r_wg, (E_wg, N_wg); steps = 8_000, every = 10, executor = ex_wg)
    @test check_invariants(r_wg)
    e1, se1 = estimate(E_serial)
    e2, se2 = estimate(E_wg)
    n1, sn1 = estimate(N_serial)
    n2, sn2 = estimate(N_wg)
    @test abs(e1 - e2) <= 4.0 * hypot(se1, se2) + 1.0e-6
    @test abs(n1 - n2) <= 4.0 * hypot(sn1, sn2) + 1.0e-6
end

# ---------------------------------------------------------------------------------------
# 10. Multi-τ log_weight_ratio and TemperingBatch regression tests

@testset "Multi-τ log_weight_ratio and TemperingBatch" begin
    # A. Isotropic multi-τ PairPotentialPropagator
    U_iso_mt = PairPotentialInteraction(
        AzizPotential(); rmax = 3.2, ngrid = 12, nangle = 6, nsquare = 2,
        cutoff = CutoffMode.TailCorrected, tau_factors = (1.0, 1.5, 2.0),
    )
    U_iso_prep = prepare_interaction(U_iso_mt, 3, 0.3 / 6, 6.0596, Box(Periodic(12.0); dim = 3))
    s_iso = System(NoPotential(), U_iso_prep; N = 3, M = 6, β = 0.3, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 71)
    thermalise!(s_iso, canonical_moves(s_iso); steps = 200)
    lw0 = log_weight(s_iso)
    for factor in (1.5, 2.0)
        τ_new = factor * timestep(s_iso)
        @test isapprox(log_weight_ratio(s_iso, τ_new), log_weight(s_iso; τ = τ_new) - lw0; atol = 1.0e-11, rtol = 1.0e-12)
    end
    # TemperingBatch on multi-τ PairPotentialPropagator with BetaRungs
    betas_iso = [0.3, 0.45, 0.6]
    tb_iso = TemperingBatch(s_iso, canonical_moves(s_iso), betas_iso; ladders = 2)
    thermalise!(tb_iso; steps = 100, swap_every = 10, executor = KernelEx(HostLoop()))
    @test all(c -> check_invariants(chain(tb_iso, c)), 1:nchains(tb_iso))
    for (k, βk) in enumerate(betas_iso)
        sk = chain(tb_iso, k)
        s_ref = System(NoPotential(), U_iso_prep; N = 3, M = 6, β = βk, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 710 + k)
        copy_configuration!(s_ref, positions(sk), permutation(sk))
        lw_k = log_weight(sk)
        @test isapprox(lw_k, log_weight(s_ref); atol = 1.0e-11, rtol = 1.0e-12)
        if k > 1
            s_base = System(NoPotential(), U_iso_prep; N = 3, M = 6, β = betas_iso[1], cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 720 + k)
            copy_configuration!(s_base, positions(sk), permutation(sk))
            @test !isapprox(lw_k, log_weight(s_base); atol = 1.0e-6, rtol = 1.0e-6)
        end
        if k < length(betas_iso)
            s_next = chain(tb_iso, k + 1)
            τ_next = timestep(s_next)
            @test isapprox(log_weight_ratio(sk, τ_next), log_weight(sk; τ = τ_next) - lw_k; atol = 1.0e-11, rtol = 1.0e-12)
            @test isapprox(log_weight_ratio(s_next, timestep(sk)), log_weight(s_next; τ = timestep(sk)) - log_weight(s_next); atol = 1.0e-11, rtol = 1.0e-12)
        end
    end

    # B. Anisotropic multi-τ AnisotropicPairPropagator (2D)
    U_aniso_mt = AnisotropicPairInteraction(
        AnisoGaussianPair(1.5, 0.8, 1.6, 0.0); rmax = 2.5, ngrid = 11,
        cutoff = CutoffMode.ShiftedForce, tau_factors = (1.0, 1.5, 2.0),
    )
    U_aniso_prep = prepare_interaction(U_aniso_mt, 2, 0.6 / 6, 0.5, Box(Periodic(10.0); dim = 2))
    s_aniso = System(NoPotential(), U_aniso_prep; N = 3, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), seed = 72)
    thermalise!(s_aniso, canonical_moves(s_aniso); steps = 200)
    lw0_a = log_weight(s_aniso)
    for factor in (1.5, 2.0)
        τ_new = factor * timestep(s_aniso)
        @test isapprox(log_weight_ratio(s_aniso, τ_new), log_weight(s_aniso; τ = τ_new) - lw0_a; atol = 1.0e-11, rtol = 1.0e-12)
    end
    betas_aniso = [0.6, 0.9, 1.2]
    tb_aniso = TemperingBatch(s_aniso, canonical_moves(s_aniso), betas_aniso; ladders = 2)
    thermalise!(tb_aniso; steps = 100, swap_every = 10, executor = KernelEx(HostLoop()))
    @test all(c -> check_invariants(chain(tb_aniso, c)), 1:nchains(tb_aniso))
    for (k, βk) in enumerate(betas_aniso)
        sk = chain(tb_aniso, k)
        s_ref = System(NoPotential(), U_aniso_prep; N = 3, M = 6, β = βk, cell = Box(Periodic(10.0); dim = 2), seed = 730 + k)
        copy_configuration!(s_ref, positions(sk), permutation(sk))
        lw_k = log_weight(sk)
        @test isapprox(lw_k, log_weight(s_ref); atol = 1.0e-11, rtol = 1.0e-12)
        if k > 1
            s_base = System(NoPotential(), U_aniso_prep; N = 3, M = 6, β = betas_aniso[1], cell = Box(Periodic(10.0); dim = 2), seed = 740 + k)
            copy_configuration!(s_base, positions(sk), permutation(sk))
            @test !isapprox(lw_k, log_weight(s_base); atol = 1.0e-6, rtol = 1.0e-6)
        end
        if k < length(betas_aniso)
            s_next = chain(tb_aniso, k + 1)
            τ_next = timestep(s_next)
            @test isapprox(log_weight_ratio(sk, τ_next), log_weight(sk; τ = τ_next) - lw_k; atol = 1.0e-11, rtol = 1.0e-12)
            @test isapprox(log_weight_ratio(s_next, timestep(sk)), log_weight(s_next; τ = timestep(sk)) - log_weight(s_next); atol = 1.0e-11, rtol = 1.0e-12)
        end
    end
end

# ---------------------------------------------------------------------------------------
# 11. 2D mixed InteractionSum(AnisotropicPairInteraction, isotropic primitive) under 4th-order actions

@testset "2D mixed InteractionSum with TakahashiImada and Chin" begin
    U_mix = InteractionSum(
        AnisotropicPairInteraction(AnisoGaussianPair(1.2, 0.8, 1.5, 0.0); rmax = 2.5, ngrid = 11, cutoff = CutoffMode.ShiftedForce),
        HarmonicInteraction(0.4),
    )
    for act in (TakahashiImada(), Chin())
        s = System(HarmonicTrap(1.0), U_mix; N = 3, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), action = act, seed = 81, initial_extent = 1.5)
        moves = canonical_moves(s)
        obs = (
            ThermodynamicEnergy(s),
            VirialEnergy(s),
            CentroidVirialEnergy(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction),
            FreeEnergyDerivative(s; parameter = Parameter.Potential),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Potential),
            ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
        )
        thermalise!(s, moves; steps = 300)
        measure!(s, moves, obs; steps = 400, every = 5)
        @test check_invariants(s)
        for o in obs
            val, err = estimate(o)
            @test isfinite(val) && isfinite(err)
        end

        # Verify exact ∂_α VirialEnergy and ∂_α CentroidVirialEnergy (including ∂_α H pair-Hessian
        # term on the isotropic primitive term) against central finite differences in scale α.
        eps_α = 1.0e-6
        U_prep = prepare_interaction(U_mix, 2, timestep(s), 0.5, Box(Periodic(16.0); dim = 2))
        x_cfg = copy(positions(s))
        perm_cfg = copy(permutation(s))
        for obs_ctor in (VirialEnergy, CentroidVirialEnergy)
            o_base = obs_ctor(s)
            _, _, dA, _ = observable_sample_and_derivative(o_base, s, Parameter.Interaction)
            s_p = System(HarmonicTrap(1.0), ScaledInteraction(U_prep, 1.0 + eps_α); N = 3, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), action = act, seed = 81)
            s_m = System(HarmonicTrap(1.0), ScaledInteraction(U_prep, 1.0 - eps_α); N = 3, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), action = act, seed = 81)
            copy_configuration!(s_p, x_cfg, perm_cfg)
            copy_configuration!(s_m, x_cfg, perm_cfg)
            val_p, _, _, _ = observable_sample_and_derivative(obs_ctor(s_p), s_p, Parameter.ChemicalPotential)
            val_m, _, _, _ = observable_sample_and_derivative(obs_ctor(s_m), s_m, Parameter.ChemicalPotential)
            @test isapprox(dA, (val_p - val_m) / (2.0 * eps_α); atol = 1.0e-5, rtol = 1.0e-5)
        end
    end
end

# ---------------------------------------------------------------------------------------
# 12. Audit regression tests: 3D u2par smoothness/trace, off-diagonal boundary jump,
#     mixed-sum Pressure guard, TailCorrected rmax < L/2, switch_tau_level idempotency,
#     antipode-crossing InteractionSum(AnisotropicPairPropagator, EwaldCoulomb), and
#     weak divergent / nonzero-endpoint tabulated tails.

struct WeakDivergentTailPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::WeakDivergentTailPotential, r::Float64) = -1.0e-4 / r^3

@testset "Audit regression tests" begin
    # 1. 3D u2par continuity across w = cos^2(theta) = 0.5 and short-time Laplacian trace
    #    on an isotropic non-quadratic Gaussian V(r) = exp(-r^2).
    τ_g, λ_g = 0.05, 0.5
    U_3d_iso = prepare_interaction(
        AnisotropicPairInteraction(AnisoGaussianPair(1.0, 1.0, 1.0, 1.0); rmax = 3.0, ngrid = 18, nangle = 10, cutoff = CutoffMode.Hard),
        3, τ_g, λ_g, Box(Periodic(10.0); dim = 3),
    )
    # Extract u2_par(r, w) via small z-displacement around midpoint (r sin θ, 0, r cos θ) across w = 0.5.
    r0 = 1.0
    δs = 1.0e-3
    u2par_at_w(w) = begin
        c = sqrt(w)
        s = sqrt(max(0.0, 1.0 - w))
        x, y, z = r0 * s, 0.0, r0 * c
        u_off = pair_action_vec(U_3d_iso, x, y, z - δs, x, y, z + δs, τ_g, λ_g)
        u_m = pair_action_vec(U_3d_iso, x, y, z - δs, x, y, z - δs, τ_g, λ_g)
        u_p = pair_action_vec(U_3d_iso, x, y, z + δs, x, y, z + δs, τ_g, λ_g)
        return (u_off - 0.5 * (u_m + u_p)) / (4.0 * δs * δs)
    end
    u2perp_at_w(w) = begin
        c = sqrt(w)
        s = sqrt(max(0.0, 1.0 - w))
        x, y, z = r0 * s, 0.0, r0 * c
        u_off = pair_action_vec(U_3d_iso, x, y - δs, z, x, y + δs, z, τ_g, λ_g)
        u_m = pair_action_vec(U_3d_iso, x, y - δs, z, x, y - δs, z, τ_g, λ_g)
        u_p = pair_action_vec(U_3d_iso, x, y + δs, z, x, y + δs, z, τ_g, λ_g)
        return (u_off - 0.5 * (u_m + u_p)) / (4.0 * δs * δs)
    end
    # No jump across w = 0.5 (previous bug flipped sign with jump ≈ +0.025)
    @test abs(u2par_at_w(0.51) - u2par_at_w(0.49)) < 1.0e-3
    # For isotropic Gaussian V(r) = exp(-r^2), V''(1) = 2/e, V'(1)/1 = -2/e, so
    # trace u2_par + 2 u2_perp ≈ (τ/12)(V'' + 2 V'/r) = (τ/12)(-2/e) ≈ -0.003066 at every w.
    trace_short = (τ_g / 12.0) * (-2.0 / exp(1.0))
    for w in (0.1, 0.45, 0.55, 0.9)
        @test isapprox(u2par_at_w(w) + 2.0 * u2perp_at_w(w), trace_short; atol = 1.5e-3)
    end

    # 2. Off-diagonal anisotropic_boundary_jump: u0(rmax) = 0 but large interior u0(r_i) jumps on off-diagonal links
    u0_off = zeros(8, 5)
    du0_off = zeros(8, 5)
    u0_off[1:7, :] .= -2.0   # vanishes at outer node r = rmax (index 8), jumps on off-diagonal links
    U_off_jump = AnisotropicPairPropagator(u0_off, du0_off; dim = 3, rmax = 2.0, τ = 0.25, λ = 0.5, taper = false)
    s_off_jump = System(NoPotential(), U_off_jump; N = 2, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 3), seed = 91)
    @test_throws ArgumentError Pressure(s_off_jump)
    s_off_trap = System(HarmonicTrap(1.0), U_off_jump; N = 2, M = 4, β = 1.0, cell = Box(Periodic(20.0); dim = 3), seed = 91)
    @test_throws ArgumentError VirialEnergy(s_off_trap)

    # 3. Mixed InteractionSum(TailCorrected, Hard) must NOT bypass Pressure virial-boundary check
    U_mixed_tc = InteractionSum(
        PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected),
        U_off_jump,
    )
    s_mixed_tc = System(NoPotential(), U_mixed_tc; N = 2, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 3), λ = 0.5, seed = 92)
    @test_throws ArgumentError Pressure(s_mixed_tc)

    # 4. PrimitivePairInteraction with CutoffMode.TailCorrected validates 2 * rmax < L
    @test_throws ArgumentError prepare_interaction(
        PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 6.0596, Box(Periodic(6.0); dim = 3),
    )
    @test_throws ArgumentError prepare_interaction(
        PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 6.0596, Box(Periodic(5.5); dim = 3),
    )

    # 5. switch_tau_level idempotency: τ1 -> τ2 -> τ1 preserves parameter_hash
    U_iso_1 = prepare_interaction(
        PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, tau_factors = (1.0, 2.0)),
        3, 0.1, 6.0596, Box(Periodic(12.0); dim = 3),
    )
    U_iso_2 = prepare_interaction(U_iso_1, 3, 0.2, 6.0596, Box(Periodic(12.0); dim = 3))
    U_iso_rt = prepare_interaction(U_iso_2, 3, 0.1, 6.0596, Box(Periodic(12.0); dim = 3))
    @test parameter_hash(U_iso_1, UInt64(0)) == parameter_hash(U_iso_rt, UInt64(0))
    @test parameter_hash(U_iso_1, UInt64(0)) != parameter_hash(U_iso_2, UInt64(0))

    U_an_1 = prepare_interaction(
        AnisotropicPairInteraction(AnisoGaussianPair(1.0, 0.8, 1.4, 0.0); rmax = 2.0, ngrid = 9, tau_factors = (1.0, 2.0)),
        2, 0.1, 0.5, Box(Periodic(10.0); dim = 2),
    )
    U_an_2 = prepare_interaction(U_an_1, 2, 0.2, 0.5, Box(Periodic(10.0); dim = 2))
    U_an_rt = prepare_interaction(U_an_2, 2, 0.1, 0.5, Box(Periodic(10.0); dim = 2))
    @test parameter_hash(U_an_1, UInt64(0)) == parameter_hash(U_an_rt, UInt64(0))
    @test parameter_hash(U_an_1, UInt64(0)) != parameter_hash(U_an_2, UInt64(0))

    # 6. Antipode-crossing link detailed balance in InteractionSum(AnisotropicPairPropagator, EwaldCoulomb)
    U_an_ew = InteractionSum(
        AnisotropicPairInteraction(AnisoGaussianPair(1.0, 1.0, 1.0, 1.5); rmax = 2.0, ngrid = 8, nangle = 4, cutoff = CutoffMode.ShiftedForce),
        EwaldCoulombInteraction(1.0; tol = 1.0e-4),
    )
    L_ew = 6.0
    s_ew = System(NoPotential(), U_an_ew; N = 2, M = 4, β = 0.4, cell = Box(Periodic(L_ew); dim = 3), seed = 93)
    # Construct a configuration where particles 1 and 2 cross the antipode along x between slices 1 and 2
    x_ew = zeros(3, 4, 2)
    x_ew[:, :, 1] .= [0.0 2.6 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.1 0.0 0.0]
    x_ew[:, :, 2] .= [0.0 -2.6 0.0 0.0; 0.0 -0.1 0.0 0.0; 0.0 -0.1 0.0 0.0]
    copy_configuration!(s_ew, x_ew, [1, 2])
    m_ew = Displace(0.8)
    for _ in 1:40
        lw_before = log_weight(s_ew)
        p_plan = propose!(m_ew, s_ew, Solo(s_ew))
        if is_possible(p_plan)
            dlogw_move = log_acceptance(p_plan)
            accept!(m_ew, s_ew, p_plan)
            lw_after = log_weight(s_ew)
            @test isapprox(dlogw_move, lw_after - lw_before; atol = 1.0e-10, rtol = 1.0e-10)
        end
    end

    # 7. Weakly coupled divergent tail -1e-4 / r^3 refused by CutoffMode.TailCorrected
    @test_throws ArgumentError prepare_interaction(
        PrimitivePairInteraction(WeakDivergentTailPotential(); rmax = 2.0, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(10.0); dim = 3),
    )

    # 8. TabulatedPairPotential with nonzero outer endpoint satisfies exact divergence theorem
    r_tab = collect(range(0.0, 3.0; length = 61))
    v_tab = [exp(-0.5 * r) for r in r_tab]
    V_tab_nz = TabulatedPairPotential(r_tab, v_tab)
    rmax_t, L_t = 1.5, 10.0
    U_tab_tc = prepare_interaction(
        PrimitivePairInteraction(V_tab_nz; rmax = rmax_t, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(L_t); dim = 3),
    )
    I_U_t = interaction_tail_energy(U_tab_tc) * L_t^3
    I_W_t = interaction_tail_virial(U_tab_tc) * L_t^3
    @test isapprox(I_W_t, -3.0 * I_U_t - 4π * rmax_t^3 * pair_potential(V_tab_nz, rmax_t); atol = 1.0e-9, rtol = 1.0e-9)
end

# ---------------------------------------------------------------------------------------
# 11. Anisotropic propagators and tail corrections in the slice operators, open paths and delayed acceptance

@testset "Slice derivatives sum to the action derivative" begin
    aniso = AnisotropicPairInteraction(AnisoGaussianPair(1.5, 0.8, 1.6, 0.0); rmax = 2.5, ngrid = 12, cutoff = CutoffMode.ShiftedForce)
    tailed = ScaledInteraction(PrimitivePairInteraction(InversePowerTailPotential(1.0, 6, 0.0); rmax = 2.5, cutoff = CutoffMode.TailCorrected), 0.7)
    # Chin refuses the tail-corrected pair potential, whose cutoff leaves it without a gradient
    for (U, dim, action) in ((aniso, 2, Primitive()), (aniso, 2, Chin()), (tailed, 3, Primitive()))
        s = System(NoPotential(), U; N = 4, M = 6, β = 0.9, cell = Box(Periodic(6.0); dim), action, seed = 91)
        op = ParameterOperator(Parameter.Interaction)
        total = action_parameter_derivative(s, Parameter.Interaction)
        @test total != 0.0
        @test timestep(s) * sum(j -> op(s, j), 1:6) ≈ total rtol = 1.0e-11
    end
end

@testset "Tail correction on open paths" begin
    V = InversePowerTailPotential(1.0, 6, 0.0)
    open_system(cutoff) = System(
        NoPotential(), PrimitivePairInteraction(V; rmax = 2.5, cutoff); N = 4, M = 7, β = 0.6,
        cell = Box(Periodic(6.0); dim = 3), time = OpenTime(ConstantTrial()), seed = 92,
    )
    hard, tailed = open_system(CutoffMode.Hard), open_system(CutoffMode.TailCorrected)
    @test positions(hard) == positions(tailed)
    U = prepare_interaction(PrimitivePairInteraction(V; rmax = 2.5, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    E_tail = 6 * interaction_tail_energy(U)   # six pairs
    @test local_energy(tailed, 1) - local_energy(hard, 1) ≈ E_tail rtol = 1.0e-9
    # six links span β = 0.6
    @test log_weight(tailed) - log_weight(hard) ≈ -0.6 * E_tail rtol = 1.0e-9
    @test log_weight_ratio(tailed, 0.15) ≈ log_weight(tailed; τ = 0.15) - log_weight(tailed) atol = 1.0e-9
    # the energy is -∂_β ln W at fixed links
    for sample in (ThermodynamicEnergy, PotentialEnergy)
        o_hard, o_tailed = sample(hard), sample(tailed)
        measure!(hard, (Displace(1.0e-9),), (o_hard,); steps = 4, every = 1)
        measure!(tailed, (Displace(1.0e-9),), (o_tailed,); steps = 4, every = 1)
        @test estimate(o_tailed).mean - estimate(o_hard).mean ≈ E_tail rtol = 1.0e-5
    end
end

@testset "Delayed acceptance with an anisotropic propagator" begin
    U = AnisotropicPairInteraction(AnisoGaussianPair(1.5, 0.8, 1.6, 0.0); rmax = 2.5, ngrid = 12, cutoff = CutoffMode.ShiftedForce)
    s = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 1.6, cell = Box(Periodic(12.0); dim = 2), seed = 93, initial_extent = 1.5)
    moves = (
        DelayedAcceptance(Displace(0.8), CoarseSliceScreen(2)),
        DelayedAcceptance(Reshape(4), CoarseInteractionScreen(s, U; stride = 2)),
        DelayedAcceptance(Permute(4), ShortRangeScreen(1.5)),
    )
    reference = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 1.6, cell = Box(Periodic(12.0); dim = 2), seed = 94, initial_extent = 1.5)
    E, E_reference = ThermodynamicEnergy(s), ThermodynamicEnergy(reference)
    plain = canonical_moves(reference)
    thermalise!(s, moves; steps = 5_000)
    thermalise!(reference, plain; steps = 5_000)
    measure!(s, moves, (E,); steps = 200_000, every = 10)
    measure!(reference, plain, (E_reference,); steps = 200_000, every = 10)
    @test check_invariants(s)
    a, b = estimate(E), estimate(E_reference)
    @test abs(a.mean - b.mean) <= 4 * hypot(a.error, b.error)
    @test_throws ArgumentError CoarseInteractionScreen(U)
end

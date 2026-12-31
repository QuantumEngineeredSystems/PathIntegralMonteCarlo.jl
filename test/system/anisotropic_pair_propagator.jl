# Exact finite-M tests of AnisotropicPairInteraction and AnisotropicPairPropagator (2D Cartesian and 3D cylindrical).
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, prepare_interaction, is_anisotropic,
    is_exact_propagator, interaction_range, pair_action_vec, pair_action_derivative_vec,
    pair_action_second_derivative_vec, pair_action_virial_vec, pair_action_gradients_vec,
    pair_action_derivative_and_gradients_vec, pair_action_scaling_vec, has_pair_action_virial,
    has_pair_action_gradients, has_pair_action_second_derivative, propagator_taus, tau_level,
    pair_action_at_tau, pair_action_derivative_at_tau, log_weight, log_ratios, copy_configuration!, propose!,
    accept!, reject!, is_possible, log_acceptance, Solo
using Test

include(joinpath(@__DIR__, "..", "helpers", "anisotropic_potentials.jl"))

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

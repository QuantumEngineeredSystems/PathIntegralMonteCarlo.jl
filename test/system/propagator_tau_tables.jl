# Pair propagator tables at several τ (PairPotentialPropagator and AnisotropicPairPropagator) and anisotropic
# propagators of potentials with a hard core.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, core_radius, prepare_interaction, pair_action,
    pair_action_derivative, pair_action_vec, pair_action_derivative_vec, pair_action_virial_vec,
    pair_action_gradients_vec, propagator_taus, tau_level, pair_action_at_tau, pair_action_derivative_at_tau,
    log_weight, log_weight_ratio, copy_configuration!, PairPotentialPropagator, HostLoop, check_invariants,
    chain, nchains
using Test

include(joinpath(@__DIR__, "..", "helpers", "anisotropic_potentials.jl"))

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

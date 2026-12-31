# Anisotropic pair propagators in an InteractionSum, under the fourth-order actions and delayed acceptance, and
# the properties of the tables and the refusals such sums rely on.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractPairPotential, pair_potential, prepare_interaction, pair_action_vec,
    interaction_tail_energy, interaction_tail_virial, log_weight, copy_configuration!, propose!, accept!,
    is_possible, log_acceptance, Solo, check_invariants, parameter_hash, observable_sample_and_derivative
using Test

include(joinpath(@__DIR__, "..", "helpers", "anisotropic_potentials.jl"))

struct WeakDivergentTailPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::WeakDivergentTailPotential, r::Float64) = -1.0e-4 / r^3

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

# General-coordinate TemperingBatch, unified Tempering, and population annealing parity
# between KernelAbstractions CPU (PoCL/SPIR-V) and HostLoop (ADR 0156, ADR 0158).
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, chain, nchains, check_invariants, prepare_interaction

@testset "General-coordinate TemperingBatch: KernelAbstractions.CPU() matches HostLoop" begin
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    function check_ka_parity(build, moves, points, make_obs; seed, therm_steps = 200, meas_steps = 200)
        tb_host = TemperingBatch(build, moves, points; ladders = 2, seed)
        tb_ka = TemperingBatch(build, moves, points; ladders = 2, seed)
        thermalise!(tb_host; steps = therm_steps, swap_every = 10, executor = host_ex)
        thermalise!(tb_ka; steps = therm_steps, swap_every = 10, executor = ka_ex)
        obs_host = [make_obs(chain(tb_host, k)) for k in eachindex(points)]
        obs_ka = [make_obs(chain(tb_ka, k)) for k in eachindex(points)]
        measure!(tb_host, obs_host; steps = meas_steps, every = 10, swap_every = 10, executor = host_ex)
        measure!(tb_ka, obs_ka; steps = meas_steps, every = 10, swap_every = 10, executor = ka_ex)
        @test swap_rates(tb_ka) == swap_rates(tb_host)
        @test round_trips(tb_ka) == round_trips(tb_host)
        @test all(>(0.0), swap_rates(tb_ka))
        for k in eachindex(points)
            for (oh, ok) in zip(obs_host[k], obs_ka[k])
                @test sample_count(ok) == sample_count(oh)
                @test isapprox(estimate(ok).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
            end
        end
        @test all(c -> check_invariants(chain(tb_ka, c)), 1:nchains(tb_ka))
        return nothing
    end

    # (a) β ladder with per-τ ContactPropagator tables (including SpecificHeat and Pressure)
    build_contact(β, seed) = System(
        NoPotential(), ContactInteraction(1.0; rmax = 3.0, ngrid = 16);
        N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed,
    )
    check_ka_parity(
        build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.6, 1.0, 1.5],
        s -> (ThermodynamicEnergy(s), SpecificHeat(s), Pressure(s));
        seed = 101,
    )

    # (b) interaction-strength ladder with ScaledInteraction over an InteractionSum with a shared ContactPropagator
    U_prep = prepare_interaction(ContactInteraction(1.0; rmax = 2.4, ngrid = 16), 2, 1.0 / 6, 0.5)
    U_sum = InteractionSum(HarmonicInteraction(0.5), U_prep)
    build_scaled(α, seed) = System(HarmonicTrap(1.0), ScaledInteraction(U_sum, α); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    check_ka_parity(build_scaled, canonical_moves(build_scaled(0.5, Int128(1))), [0.0, 0.5, 1.0], s -> (ThermodynamicEnergy(s),); seed = 102)

    # (c) external-potential-depth ladder with OpticalLattice
    angles = lattice_angles(1)
    build_lat(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    check_ka_parity(build_lat, canonical_moves(build_lat(2.0, Int128(1))), [0.0, 2.0, 4.0], s -> (ThermodynamicEnergy(s),); seed = 103)

    # (d) grand-canonical μ ladder with worm moves and G-sector CondensateFraction
    build_mu(μ, seed) = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 6), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    check_ka_parity(
        build_mu, wm, [-1.2, -0.5, -0.15],
        s -> (ThermodynamicEnergy(s), ParticleNumber(s), CondensateFraction(s, wm));
        seed = 104, therm_steps = 400, meas_steps = 400,
    )
end

@testset "Tempering on KernelEx(CPU) and CheckerboardEx(CPU) matches HostLoop" begin
    host_k = KernelEx(HostLoop(); layout = ChainFirst())
    ka_k = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    # Grand-canonical μ Tempering on KernelEx(CPU) vs HostLoop
    build_mu(μ, seed) = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 6), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    t_h = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    t_d = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    thermalise!(t_h; steps = 300, swap_every = 10, executor = host_k)
    thermalise!(t_d; steps = 300, swap_every = 10, executor = ka_k)
    obs_h = [(ThermodynamicEnergy(t_h[i]), ParticleNumber(t_h[i])) for i in eachindex(t_h)]
    obs_d = [(ThermodynamicEnergy(t_d[i]), ParticleNumber(t_d[i])) for i in eachindex(t_d)]
    measure!(t_h, obs_h; steps = 300, every = 10, swap_every = 10, executor = host_k)
    measure!(t_d, obs_d; steps = 300, every = 10, swap_every = 10, executor = ka_k)
    @test swap_rates(t_d) == swap_rates(t_h)
    @test round_trips(t_d) == round_trips(t_h)
    @test all(i -> check_invariants(t_d[i]), eachindex(t_d))
    for i in eachindex(t_h), (oh, od) in zip(obs_h[i], obs_d[i])
        @test sample_count(od) == sample_count(oh)
        @test isapprox(estimate(od).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
    end

    # Per-τ ContactInteraction Tempering on CheckerboardEx(CPU) vs HostLoop
    host_cb = CheckerboardEx(HostLoop())
    ka_cb = CheckerboardEx(KernelAbstractions.CPU())
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    build_c(β, seed) = System(NoPotential(), U_c; N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed)
    cm = (Displace(0.5), Reshape(3))
    tc_h = Tempering(build_c, cm, [0.6, 1.0, 1.5]; seed = 202)
    tc_d = Tempering(build_c, cm, [0.6, 1.0, 1.5]; seed = 202)
    thermalise!(tc_h; steps = 40, swap_every = 4, executor = host_cb)
    thermalise!(tc_d; steps = 40, swap_every = 4, executor = ka_cb)
    oc_h = [(ThermodynamicEnergy(tc_h[i]),) for i in eachindex(tc_h)]
    oc_d = [(ThermodynamicEnergy(tc_d[i]),) for i in eachindex(tc_d)]
    measure!(tc_h, oc_h; steps = 40, every = 2, swap_every = 4, executor = host_cb)
    measure!(tc_d, oc_d; steps = 40, every = 2, swap_every = 4, executor = ka_cb)
    @test swap_rates(tc_d) == swap_rates(tc_h)
    @test round_trips(tc_d) == round_trips(tc_h)
    @test all(i -> check_invariants(tc_d[i]), eachindex(tc_d))
    for i in eachindex(tc_h)
        @test isapprox(estimate(oc_d[i][1]).mean, estimate(oc_h[i][1]).mean; rtol = 1.0e-10)
    end

    # Population annealing (GrandCanonical + per-τ ContactInteraction) on KernelEx(CPU) and CheckerboardEx(CPU)
    sg = build_mu(-0.5, Int128(203))
    rg_h = Replicas(sg, wm; count = 8, executor = host_k)
    rg_d = Replicas(sg, wm; count = 8, executor = ka_k)
    res_gh = anneal!(rg_h, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = host_k)
    res_gd = anneal!(rg_d, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = ka_k)
    @test isapprox(res_gd.log_Z_ratio, res_gh.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rg_d)

    sc = build_c(0.6, Int128(204))
    rc_h = Replicas(sc, cm; count = 4, executor = host_k)
    rc_d = Replicas(sc, cm; count = 4, executor = ka_k)
    res_ch = anneal!(rc_h, [0.6, 0.9, 1.2]; steps_per_stage = 20, thermalise_initial = 20, executor = host_k, interaction = U_c)
    res_cd = anneal!(rc_d, [0.6, 0.9, 1.2]; steps_per_stage = 20, thermalise_initial = 20, executor = ka_k, interaction = U_c)
    @test isapprox(res_cd.log_Z_ratio, res_ch.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rc_d)

    rcb_h = Replicas(sc, cm; count = 4, executor = host_cb)
    rcb_d = Replicas(sc, cm; count = 4, executor = ka_cb)
    res_cbh = anneal!(rcb_h, [0.6, 0.9]; steps_per_stage = 10, thermalise_initial = 10, executor = host_cb, interaction = U_c)
    res_cbd = anneal!(rcb_d, [0.6, 0.9]; steps_per_stage = 10, thermalise_initial = 10, executor = ka_cb, interaction = U_c)
    @test isapprox(res_cbd.log_Z_ratio, res_cbh.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rcb_d)
end

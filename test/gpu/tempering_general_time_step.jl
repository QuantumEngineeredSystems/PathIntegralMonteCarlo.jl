# β ladders and population annealing with a ContactPropagator table per time step on KernelAbstractions.CPU() against
# HostLoop. The sets share one system and one tuple of moves, whose kernel is the cost of the file.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

@testset "β ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # β ladder with per-τ ContactPropagator tables (including SpecificHeat and Pressure)
    build_contact(β, seed) = System(
        NoPotential(), ContactInteraction(1.0; rmax = 3.0, ngrid = 16);
        N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed,
    )
    test_kernel_ladder(
        build_contact, (Displace(0.5), Reshape(3)), [0.6, 1.0, 1.5],
        s -> (ThermodynamicEnergy(s), SpecificHeat(s), Pressure(s));
        seed = 101,
    )
end

@testset "Tempering on CheckerboardEx(CPU) and population annealing match HostLoop" begin
    host_k = KernelEx(HostLoop(); layout = ChainFirst())
    ka_k = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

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

    # Population annealing on KernelEx(CPU) and CheckerboardEx(CPU)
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

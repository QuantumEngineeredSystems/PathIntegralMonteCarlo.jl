# pocl-kernels
# GPU KernelEx tests for EventChainDisplace on workgroup-per-chain (lanes_per_chain = 4): deterministic
# reproducibility, invariants and stationarity on 2D hard disks and 2D ContactInteraction + CellList
# (He-4 and the worm are in event_chain_workgroup_bulk.jl). The budgets of a pair are keyed by the pair
# (ADR 0153), so the lanes, which visit the candidates in their own order with their own horizons, draw the
# budgets of the host loop and find its partners; the kernel evaluates `exp` and `log` with the library of the
# device, so its chain follows the host chain to rounding over a short horizon and its statistics over a long run.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants, CellPath
include(joinpath(@__DIR__, "..", "helpers", "workgroup_agreement.jl"))

@testset "EventChainDisplace on KernelEx: workgroup-per-chain (W = 4) stationarity & invariants" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 2D hard disks: HostLoop vs 4w stationarity + determinism
    U_hc2 = PathIntegralMonteCarlo.prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 0.25, 0.5,
    )
    s_1 = System(NoPotential(), U_hc2; N = 6, M = 4, β = 1.0, cell = Box(Periodic(5.0); dim = 2), seed = 601, cache_pairs = false)
    s_w = System(NoPotential(), U_hc2; N = 6, M = 4, β = 1.0, cell = Box(Periodic(5.0); dim = 2), seed = 602, cache_pairs = false)
    s_w2 = System(NoPotential(), U_hc2; N = 6, M = 4, β = 1.0, cell = Box(Periodic(5.0); dim = 2), seed = 602, cache_pairs = false)
    r_1 = Replicas(s_1, (EventChainDisplace(2.5; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = host_ex)
    r_w = Replicas(s_w, (EventChainDisplace(2.5; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = ka4_ex)
    r_w2 = Replicas(s_w2, (EventChainDisplace(2.5; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = ka4_ex)
    thermalise!(r_1; steps = 2_000, executor = host_ex)
    thermalise!(r_w; steps = 2_000, executor = ka4_ex)
    thermalise!(r_w2; steps = 2_000, executor = ka4_ex)
    o_1 = (E = ThermodynamicEnergy(s_1), R = PairDistance(s_1))
    o_w = (E = ThermodynamicEnergy(s_w), R = PairDistance(s_w))
    o_w2 = (E = ThermodynamicEnergy(s_w2), R = PairDistance(s_w2))
    measure!(r_1, o_1; steps = 5_000, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 5_000, every = 10, executor = ka4_ex)
    measure!(r_w2, o_w2; steps = 5_000, every = 10, executor = ka4_ex)
    @test check_invariants(r_w)
    @test estimate(o_w.E).mean == estimate(o_w2.E).mean
    @test estimate(o_w.R).mean == estimate(o_w2.R).mean
    for k in keys(o_1)
        e1, ew = estimate(o_1[k]), estimate(o_w[k])
        @test abs(e1.mean - ew.mean) / hypot(e1.error, ew.error) < 3.5
    end

    # 2D ContactInteraction + active CellList: HostLoop vs 4w stationarity
    U_c2 = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(1.5; rmax = 1.2, ngrid = 24), 2, 0.25, 0.5)
    s_c1 = System(NoPotential(), U_c2; N = 10, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 607, cache_pairs = false)
    s_cw = System(NoPotential(), U_c2; N = 10, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 608, cache_pairs = false)
    r_c1 = Replicas(s_c1, (EventChainDisplace(3.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = host_ex)
    r_cw = Replicas(s_cw, (EventChainDisplace(3.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = ka4_ex)
    thermalise!(r_c1; steps = 1_500, executor = host_ex)
    thermalise!(r_cw; steps = 1_500, executor = ka4_ex)
    o_c1 = (E = ThermodynamicEnergy(s_c1), R = PairDistance(s_c1))
    o_cw = (E = ThermodynamicEnergy(s_cw), R = PairDistance(s_cw))
    measure!(r_c1, o_c1; steps = 3_000, every = 10, executor = host_ex)
    measure!(r_cw, o_cw; steps = 3_000, every = 10, executor = ka4_ex)
    @test check_invariants(r_cw)
    for k in keys(o_c1)
        e1, ew = estimate(o_c1[k]), estimate(o_cw[k])
        @test abs(e1.mean - ew.mean) / hypot(e1.error, ew.error) < 3.5
    end
end

@testset "EventChainDisplace on KernelEx: workgroup-per-chain (W = 4) follows HostLoop to rounding" begin
    moves = s -> (EventChainDisplace(2.5; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2))
    U_hc2 = PathIntegralMonteCarlo.prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 0.25, 0.5,
    )
    disks = () -> System(NoPotential(), U_hc2; N = 6, M = 4, β = 1.0, cell = Box(Periodic(5.0); dim = 2), seed = 601, cache_pairs = false)
    @test agrees_with_host(disks, moves; lanes_per_chain = 4, thermalisation = 10, steps = 10)
    U_c2 = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(1.5; rmax = 1.2, ngrid = 24), 2, 0.25, 0.5)
    contact = () -> System(NoPotential(), U_c2; N = 10, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 607, cache_pairs = false, cell_path = CellPath.Cells)
    @test agrees_with_host(contact, moves; lanes_per_chain = 4, thermalisation = 10, steps = 10)
    trapped = () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 4, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 611, cache_pairs = false, initial_extent = 1.5)
    @test agrees_with_host(trapped, moves; lanes_per_chain = 4, thermalisation = 10, steps = 10)
    ti_coupled = () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 4, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 612, cache_pairs = false, initial_extent = 1.5)
    @test agrees_with_host(ti_coupled, moves; lanes_per_chain = 4, thermalisation = 10, steps = 10)
    chin_uncoupled = () -> System(HarmonicTrap(1.0), U_c2; N = 4, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.4), seed = 613, cache_pairs = false, initial_extent = 1.5)
    @test agrees_with_host(chin_uncoupled, moves; lanes_per_chain = 4, thermalisation = 10, steps = 10)
end

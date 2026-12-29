# Workgroup/warp-per-chain execution (`KernelEx(...; lanes_per_chain = W)`):
# verifies argument validation, exact numerical agreement against `HostLoop` and
# 1-thread-per-chain `KernelEx` across cached/uncached pairs and dense/pruned+CellList
# interactions (hard core, TakahashiImada and the exact energy are in warp_per_chain_hard_core.jl).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop, check_invariants

@testset "lanes_per_chain argument validation" begin
    for bad in (0, -1, 3, 5, 12, 128)
        @test_throws ArgumentError KernelEx(HostLoop(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(), identity, [1]; lanes_per_chain = bad)
    end
    for good in (1, 2, 4, 8, 16, 32, 64)
        @test KernelEx(HostLoop(); lanes_per_chain = good) isa KernelEx
        @test KernelEx(KernelAbstractions.CPU(); lanes_per_chain = good) isa KernelEx
    end
end

@testset "workgroup-per-chain matches HostLoop and 1-thread-per-chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # 1. Dense Harmonic interaction, both cache_pairs = false (W = 4 and W = 8) and cache_pairs = true (W = 4)
    for (cache_pairs, kaW_ex) in ((false, ka4_ex), (false, ka8_ex), (true, ka4_ex))
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, canonical_moves(s_1); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = kaW_ex)
        thermalise!(r_h; steps = 100, executor = host_ex)
        thermalise!(r_1; steps = 100, executor = ka1_ex)
        thermalise!(r_w; steps = 100, executor = kaW_ex)
        o_h = (ThermodynamicEnergy(s_h), VirialEnergy(s_h))
        o_1 = (ThermodynamicEnergy(s_1), VirialEnergy(s_1))
        o_w = (ThermodynamicEnergy(s_w), VirialEnergy(s_w))
        measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 200, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 200, every = 10, executor = kaW_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_1[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end

    # 2. Short-range ContactInteraction with active CellList and cache_pairs = false
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 72, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 72, cache_pairs = false)
    r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
    r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = ka4_ex)
    o_h = (ThermodynamicEnergy(s_h), PairDistance(s_h; rmax = 5.0))
    o_w = (ThermodynamicEnergy(s_w), PairDistance(s_w; rmax = 5.0))
    measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 200, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)
end

# GPU workgroup-per-chain worm: exact numerical agreement (HostLoop vs 1t vs W-lane) on a GrandCanonical
# harmonic trap with HarmonicInteraction, cache_pairs = false and true, W = 4 and 8.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "Workgroup-per-chain worm + GrandCanonical, harmonic trap: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # GrandCanonical harmonic trap + HarmonicInteraction (both cache_pairs = false and true)
    for (cache_pairs, kaW_ex) in ((false, ka4_ex), (false, ka8_ex), (true, ka4_ex))
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(1.5; capacity = 8), seed = 101, initial_extent = 1.5, cache_pairs)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(1.5; capacity = 8), seed = 101, initial_extent = 1.5, cache_pairs)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(1.5; capacity = 8), seed = 101, initial_extent = 1.5, cache_pairs)
        r_h = Replicas(s_h, worm_moves(s_h); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, worm_moves(s_1); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, worm_moves(s_w); count = 4, executor = kaW_ex)
        thermalise!(r_h; steps = 2_000, executor = host_ex)
        thermalise!(r_1; steps = 2_000, executor = ka1_ex)
        thermalise!(r_w; steps = 2_000, executor = kaW_ex)
        o_h = (ThermodynamicEnergy(s_h), ParticleNumber(s_h))
        o_1 = (ThermodynamicEnergy(s_1), ParticleNumber(s_1))
        o_w = (ThermodynamicEnergy(s_w), ParticleNumber(s_w))
        measure!(r_h, o_h; steps = 1_000, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 1_000, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 1_000, every = 10, executor = kaW_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_1[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end
end

# GPU warp-parallel MultiTryDisplace: exact numerical agreement (HostLoop vs 1t vs W-lane) on a dense
# harmonic system, cache_pairs = false and true, trials = 4 and 8, W = 4 and 8.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "MultiTryDisplace: HostLoop vs 1t vs W-lane agreement (dense)" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # Dense Harmonic (cache_pairs = false/true, trials = 4 and 8, W = 4 and 8)
    for (cache_pairs, trials, kaW_ex) in ((false, 4, ka4_ex), (false, 8, ka4_ex), (false, 8, ka8_ex), (true, 4, ka4_ex))
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 108, initial_extent = 2.0, cache_pairs)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 108, initial_extent = 2.0, cache_pairs)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 108, initial_extent = 2.0, cache_pairs)
        m_dense() = (MultiTryDisplace(1.0; trials), Reshape(4), Permute(4))
        r_h = Replicas(s_h, m_dense(); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, m_dense(); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, m_dense(); count = 4, executor = kaW_ex)
        thermalise!(r_h; steps = 100, executor = host_ex)
        thermalise!(r_1; steps = 100, executor = ka1_ex)
        thermalise!(r_w; steps = 100, executor = kaW_ex)
        o_h = (ThermodynamicEnergy(s_h),)
        o_1 = (ThermodynamicEnergy(s_1),)
        o_w = (ThermodynamicEnergy(s_w),)
        measure!(r_h, o_h; steps = 150, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 150, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 150, every = 10, executor = kaW_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_1[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end
end

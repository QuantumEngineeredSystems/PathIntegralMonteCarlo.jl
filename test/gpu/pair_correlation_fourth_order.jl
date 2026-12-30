# GPU PairCorrelation g(r) on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) under
# TakahashiImada and Chin on the workgroup kernel, with the Chin energies.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "PairCorrelation g(r) on KernelEx, TakahashiImada and Chin: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # TakahashiImada path for PairCorrelation on workgroup kernel
    s_ti_h = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = TakahashiImada(), seed = 207, initial_extent = 1.5, cache_pairs = false)
    s_ti_w = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = TakahashiImada(), seed = 207, initial_extent = 1.5, cache_pairs = false)
    r_ti_h = Replicas(s_ti_h, (Displace(0.8), Reshape(3)); count = 4, executor = host_ex)
    r_ti_w = Replicas(s_ti_w, (Displace(0.8), Reshape(3)); count = 4, executor = ka4_ex)
    thermalise!(r_ti_h; steps = 60, executor = host_ex)
    thermalise!(r_ti_w; steps = 60, executor = ka4_ex)
    o_ti_h = (PairCorrelation(s_ti_h; nbins = 30, rmax = 5.0),)
    o_ti_w = (PairCorrelation(s_ti_w; nbins = 30, rmax = 5.0),)
    measure!(r_ti_h, o_ti_h; steps = 60, every = 10, executor = host_ex)
    measure!(r_ti_w, o_ti_w; steps = 60, every = 10, executor = ka4_ex)
    @test isapprox(distribution(o_ti_h[1]).mean, distribution(o_ti_w[1]).mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test check_invariants(r_ti_w)

    # Chin path for PairCorrelation (per-slice slice_position_weight), CentroidVirialEnergy and ThermodynamicEnergy
    # (Chin slice weights of the pair-action derivative) on the workgroup kernel
    s_ch_h = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = Chin(), seed = 208, initial_extent = 1.5, cache_pairs = false)
    s_ch_1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = Chin(), seed = 208, initial_extent = 1.5, cache_pairs = false)
    s_ch_w = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = Chin(), seed = 208, initial_extent = 1.5, cache_pairs = false)
    r_ch_h = Replicas(s_ch_h, (Displace(0.8), Reshape(3)); count = 4, executor = host_ex)
    r_ch_1 = Replicas(s_ch_1, (Displace(0.8), Reshape(3)); count = 4, executor = ka1_ex)
    r_ch_w = Replicas(s_ch_w, (Displace(0.8), Reshape(3)); count = 4, executor = ka4_ex)
    thermalise!(r_ch_h; steps = 60, executor = host_ex)
    thermalise!(r_ch_1; steps = 60, executor = ka1_ex)
    thermalise!(r_ch_w; steps = 60, executor = ka4_ex)
    o_ch_h = (PairCorrelation(s_ch_h; nbins = 30, rmax = 5.0), ThermodynamicEnergy(s_ch_h), CentroidVirialEnergy(s_ch_h))
    o_ch_1 = (PairCorrelation(s_ch_1; nbins = 30, rmax = 5.0), ThermodynamicEnergy(s_ch_1), CentroidVirialEnergy(s_ch_1))
    o_ch_w = (PairCorrelation(s_ch_w; nbins = 30, rmax = 5.0), ThermodynamicEnergy(s_ch_w), CentroidVirialEnergy(s_ch_w))
    measure!(r_ch_h, o_ch_h; steps = 60, every = 10, executor = host_ex)
    measure!(r_ch_1, o_ch_1; steps = 60, every = 10, executor = ka1_ex)
    measure!(r_ch_w, o_ch_w; steps = 60, every = 10, executor = ka4_ex)
    d_ch_h, d_ch_1, d_ch_w = distribution(o_ch_h[1]), distribution(o_ch_1[1]), distribution(o_ch_w[1])
    @test isapprox(d_ch_h.mean, d_ch_1.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_ch_h.mean, d_ch_w.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_ch_1.mean, d_ch_w.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_ch_h.error, d_ch_w.error; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(estimate(o_ch_h[2]).mean, estimate(o_ch_1[2]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_ch_h[2]).mean, estimate(o_ch_w[2]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_ch_h[3]).mean, estimate(o_ch_1[3]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_ch_h[3]).mean, estimate(o_ch_w[3]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ch_w)
end

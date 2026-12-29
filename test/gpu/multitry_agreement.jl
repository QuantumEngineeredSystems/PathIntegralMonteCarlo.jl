# GPU warp-parallel MultiTryDisplace: exact numerical agreement (HostLoop vs W-lane) on contact with
# CellList, hard-core and TakahashiImada systems.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "MultiTryDisplace: HostLoop vs W-lane agreement (CellList, HardCore, TI)" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # Short-range Contact + CellList + cache_pairs = false
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 109, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 109, cache_pairs = false)
    m_contact() = (MultiTryDisplace(0.8; trials = 8), Reshape(4), Permute(4))
    r_h = Replicas(s_h, m_contact(); count = 4, executor = host_ex)
    r_w = Replicas(s_w, m_contact(); count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = ka4_ex)
    o_h = (ThermodynamicEnergy(s_h),)
    o_w = (ThermodynamicEnergy(s_w),)
    measure!(r_h, o_h; steps = 150, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 150, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)

    # Hard-core (-Inf rejection in forward and reference trials)
    U_hc = PairPotentialInteraction(HardCorePotential(0.25); rmax = 0.8, ngrid = 16)
    s_hc_h = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 110, cache_pairs = false)
    s_hc_w = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 110, cache_pairs = false)
    r_hc_h = Replicas(s_hc_h, (MultiTryDisplace(0.8; trials = 8), Reshape(3)); count = 4, executor = host_ex)
    r_hc_w = Replicas(s_hc_w, (MultiTryDisplace(0.8; trials = 8), Reshape(3)); count = 4, executor = ka4_ex)
    thermalise!(r_hc_h; steps = 100, executor = host_ex)
    thermalise!(r_hc_w; steps = 100, executor = ka4_ex)
    o_hc_h = (ThermodynamicEnergy(s_hc_h),)
    o_hc_w = (ThermodynamicEnergy(s_hc_w),)
    measure!(r_hc_h, o_hc_h; steps = 150, every = 10, executor = host_ex)
    measure!(r_hc_w, o_hc_w; steps = 150, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_hc_h[1]).mean, estimate(o_hc_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_hc_w)

    # TakahashiImada fallback on workgroup kernel
    s_ti_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 111, initial_extent = 2.0, cache_pairs = false)
    s_ti_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 111, initial_extent = 2.0, cache_pairs = false)
    r_ti_h = Replicas(s_ti_h, (MultiTryDisplace(1.0; trials = 4), Reshape(4)); count = 4, executor = host_ex)
    r_ti_w = Replicas(s_ti_w, (MultiTryDisplace(1.0; trials = 4), Reshape(4)); count = 4, executor = ka4_ex)
    thermalise!(r_ti_h; steps = 100, executor = host_ex)
    thermalise!(r_ti_w; steps = 100, executor = ka4_ex)
    o_ti_h = (ThermodynamicEnergy(s_ti_h),)
    o_ti_w = (ThermodynamicEnergy(s_ti_w),)
    measure!(r_ti_h, o_ti_h; steps = 150, every = 10, executor = host_ex)
    measure!(r_ti_w, o_ti_w; steps = 150, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_ti_h[1]).mean, estimate(o_ti_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ti_w)
end

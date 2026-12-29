# GPU workgroup-per-chain worm: exact numerical agreement (HostLoop vs W-lane) on 3D Aziz He-4 with worm
# moves and a CellList.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "Workgroup-per-chain worm, 3D Aziz He-4: HostLoop vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 3D Aziz He-4 with worm moves + CellList + cache_pairs = false
    U_he = PrimitivePairInteraction(AzizPotential(); rmax = 4.0)
    s_he_h = System(NoPotential(), U_he; N = 8, M = 8, β = 0.5, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 103, cache_pairs = false)
    s_he_w = System(NoPotential(), U_he; N = 8, M = 8, β = 0.5, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 103, cache_pairs = false)
    m_he_h = (Displace(0.4), Reshape(3), OpenClose(4; sector_weight = 3.0), AdvanceRecede(2), Swap(3))
    m_he_w = (Displace(0.4), Reshape(3), OpenClose(4; sector_weight = 3.0), AdvanceRecede(2), Swap(3))
    r_he_h = Replicas(s_he_h, m_he_h; count = 4, executor = host_ex)
    r_he_w = Replicas(s_he_w, m_he_w; count = 4, executor = ka4_ex)
    thermalise!(r_he_h; steps = 3_000, executor = host_ex)
    thermalise!(r_he_w; steps = 3_000, executor = ka4_ex)
    o_he_h = (ThermodynamicEnergy(s_he_h),)
    o_he_w = (ThermodynamicEnergy(s_he_w),)
    measure!(r_he_h, o_he_h; steps = 500, every = 10, executor = host_ex)
    measure!(r_he_w, o_he_w; steps = 500, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_he_h[1]).mean, estimate(o_he_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_he_w)
end

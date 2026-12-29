# GPU CentroidVirialEnergy on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) on 3D bulk He-4
# (AzizPotential, CutoffMode.ShiftedForce, CellList) with worm moves.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "CentroidVirialEnergy on KernelEx, 3D bulk He-4: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 3D bulk He-4: AzizPotential + CutoffMode.ShiftedForce + CellList + worm moves (1t vs 4w)
    U_he = PrimitivePairInteraction(AzizPotential(); rmax = 4.0, cutoff = CutoffMode.ShiftedForce)
    s_he_h = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 203, cache_pairs = false)
    s_he_1 = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 203, cache_pairs = false)
    s_he_w = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 203, cache_pairs = false)
    m_he() = (Displace(0.4), Reshape(4), OpenClose(4; sector_weight = 3.0), AdvanceRecede(2), Swap(3))
    r_he_h = Replicas(s_he_h, m_he(); count = 4, executor = host_ex)
    r_he_1 = Replicas(s_he_1, m_he(); count = 4, executor = ka1_ex)
    r_he_w = Replicas(s_he_w, m_he(); count = 4, executor = ka4_ex)
    thermalise!(r_he_h; steps = 400, executor = host_ex)
    thermalise!(r_he_1; steps = 400, executor = ka1_ex)
    thermalise!(r_he_w; steps = 400, executor = ka4_ex)
    # 800 steps: the worm of this chain is open for most attempts, and the energies need closed samples
    o_he_h = (ThermodynamicEnergy(s_he_h), CentroidVirialEnergy(s_he_h))
    o_he_1 = (ThermodynamicEnergy(s_he_1), CentroidVirialEnergy(s_he_1))
    o_he_w = (ThermodynamicEnergy(s_he_w), CentroidVirialEnergy(s_he_w))
    measure!(r_he_h, o_he_h; steps = 800, every = 10, executor = host_ex)
    measure!(r_he_1, o_he_1; steps = 800, every = 10, executor = ka1_ex)
    measure!(r_he_w, o_he_w; steps = 800, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_he_h[1]).mean, estimate(o_he_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_he_h[2]).mean, estimate(o_he_1[2]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_he_h[2]).mean, estimate(o_he_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_he_w)
end

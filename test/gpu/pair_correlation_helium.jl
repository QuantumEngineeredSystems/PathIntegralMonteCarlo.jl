# GPU PairCorrelation g(r) on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) on 3D bulk He-4
# (AzizPotential, ShiftedForce, CellList) with multi-tile binning at W = 32.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "PairCorrelation g(r) on KernelEx, 3D bulk He-4: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka32_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 32)

    # 3D bulk He-4 (AzizPotential, ShiftedForce, CellList) + multi-tile nbins = 200 at W = 32
    U_he = PrimitivePairInteraction(AzizPotential(); rmax = 4.0, cutoff = CutoffMode.ShiftedForce)
    s_he_h = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 206, cache_pairs = false)
    s_he_1 = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 206, cache_pairs = false)
    s_he_w = System(NoPotential(), U_he; N = 12, M = 8, β = 0.5, cell = Box(Periodic(11.0); dim = 3), λ = 6.0596, seed = 206, cache_pairs = false)
    m_he() = (Displace(0.4), Reshape(4), Permute(4))
    r_he_h = Replicas(s_he_h, m_he(); count = 2, executor = host_ex)
    r_he_1 = Replicas(s_he_1, m_he(); count = 2, executor = ka1_ex)
    r_he_w = Replicas(s_he_w, m_he(); count = 2, executor = ka32_ex)
    o_he_h = (CentroidVirialEnergy(s_he_h), PairCorrelation(s_he_h; nbins = 200, rmax = 5.0))
    o_he_1 = (CentroidVirialEnergy(s_he_1), PairCorrelation(s_he_1; nbins = 200, rmax = 5.0))
    o_he_w = (CentroidVirialEnergy(s_he_w), PairCorrelation(s_he_w; nbins = 200, rmax = 5.0))
    measure!(r_he_h, o_he_h; steps = 30, every = 10, executor = host_ex)
    measure!(r_he_1, o_he_1; steps = 30, every = 10, executor = ka1_ex)
    measure!(r_he_w, o_he_w; steps = 30, every = 10, executor = ka32_ex)
    @test isapprox(estimate(o_he_h[1]).mean, estimate(o_he_w[1]).mean; rtol = 1.0e-12)
    d_h, d_1, d_w = distribution(o_he_h[2]), distribution(o_he_1[2]), distribution(o_he_w[2])
    @test isapprox(d_h.mean, d_1.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_h.mean, d_w.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test check_invariants(r_he_w)
end

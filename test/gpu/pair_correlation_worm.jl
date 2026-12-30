# GPU PairCorrelation g(r) on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) on a grand
# canonical 2D ContactInteraction gas with an active CellList and the worm moves.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "PairCorrelation g(r) on KernelEx, grand canonical 2D contact gas: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 600 steps of measurement: the worm is open for most attempts, and a histogram of one or two
    # closed samples has no error to compare
    ens, nbins, therm_steps, meas_steps = GrandCanonical(0.5; capacity = 24), 40, 200, 600
    make_moves(s) = worm_moves(s)
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 205, cache_pairs = false)
    s_1 = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 205, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 205, cache_pairs = false)
    r_h = Replicas(s_h, make_moves(s_h); count = 4, executor = host_ex)
    r_1 = Replicas(s_1, make_moves(s_1); count = 4, executor = ka1_ex)
    r_w = Replicas(s_w, make_moves(s_w); count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = therm_steps, executor = host_ex)
    thermalise!(r_1; steps = therm_steps, executor = ka1_ex)
    thermalise!(r_w; steps = therm_steps, executor = ka4_ex)
    o_h = (PairCorrelation(s_h; nbins, rmax = 3.0),)
    o_1 = (PairCorrelation(s_1; nbins, rmax = 3.0),)
    o_w = (PairCorrelation(s_w; nbins, rmax = 3.0),)
    measure!(r_h, o_h; steps = meas_steps, every = 10, executor = host_ex)
    measure!(r_1, o_1; steps = meas_steps, every = 10, executor = ka1_ex)
    measure!(r_w, o_w; steps = meas_steps, every = 10, executor = ka4_ex)
    d_h, d_1, d_w = distribution(o_h[1]), distribution(o_1[1]), distribution(o_w[1])
    @test isapprox(d_h.mean, d_1.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_h.mean, d_w.mean; rtol = 1.0e-12, atol = 1.0e-12)
    @test isapprox(d_h.error, d_w.error; rtol = 1.0e-12, atol = 1.0e-12)
    @test check_invariants(r_w)
end

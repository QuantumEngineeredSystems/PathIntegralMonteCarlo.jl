# Uncached pair evaluation (cache_pairs = false) and linked cell lists on KernelEx:
# KernelAbstractions.CPU() matches HostLoop and preserves all invariants on writeback. The
# comparison with cache_pairs = true and the exact energy on HostLoop are in test/moves/sparse_pairs.jl.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "KernelAbstractions.CPU() matches HostLoop with cache_pairs = false and CellList" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast())

    # Short-range interactions with active cell lists and uncached pairs in 1D, 2D, and 3D
    U_hc = PairPotentialInteraction(HardCorePotential(0.15); rmax = 0.8, ngrid = 16)
    U_ct = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    for (dim, N, L, U) in ((1, 16, 20.0, U_hc), (2, 16, 14.0, U_ct), (3, 16, 10.0, U_hc))
        sh = System(NoPotential(), U; N, M = 6, β = 1.0, cell = Box(Periodic(L); dim), seed = 40 + dim, cache_pairs = false)
        sk = System(NoPotential(), U; N, M = 6, β = 1.0, cell = Box(Periodic(L); dim), seed = 40 + dim, cache_pairs = false)
        rh = Replicas(sh, canonical_moves(sh); count = 4, executor = host_ex)
        rk = Replicas(sk, canonical_moves(sk); count = 4, executor = ka_ex)
        thermalise!(rh; steps = 100, executor = host_ex)
        thermalise!(rk; steps = 100, executor = ka_ex)
        oh = (ThermodynamicEnergy(sh), PairDistance(sh; rmax = 4.0))
        ok = (ThermodynamicEnergy(sk), PairDistance(sk; rmax = 4.0))
        measure!(rh, oh; steps = 200, every = 10, executor = host_ex)
        measure!(rk, ok; steps = 200, every = 10, executor = ka_ex)
        @test isapprox(estimate(oh[1]).mean, estimate(ok[1]).mean; rtol = 1.0e-10)
        @test isapprox(estimate(oh[2]).mean, estimate(ok[2]).mean; rtol = 1.0e-10)
        @test check_invariants(rh)
        @test check_invariants(rk)
    end

    # Harmonic uncached pairs on KernelAbstractions.CPU()
    sh = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 50, initial_extent = 2.0, cache_pairs = false)
    sk = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 50, initial_extent = 2.0, cache_pairs = false)
    rh = Replicas(sh, canonical_moves(sh); count = 4, executor = host_ex)
    rk = Replicas(sk, canonical_moves(sk); count = 4, executor = ka_ex)
    thermalise!(rh; steps = 100, executor = host_ex)
    thermalise!(rk; steps = 100, executor = ka_ex)
    oh = (ThermodynamicEnergy(sh),)
    ok = (ThermodynamicEnergy(sk),)
    measure!(rh, oh; steps = 200, every = 10, executor = host_ex)
    measure!(rk, ok; steps = 200, every = 10, executor = ka_ex)
    @test isapprox(estimate(oh[1]).mean, estimate(ok[1]).mean; rtol = 1.0e-10)
    @test check_invariants(rk)
end

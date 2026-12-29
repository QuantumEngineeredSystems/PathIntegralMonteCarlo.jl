# GPU workgroup-per-chain worm: exact numerical agreement (HostLoop vs W-lane) on a GrandCanonical contact
# gas with an active CellList, with and without Permute.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "Workgroup-per-chain worm + GrandCanonical, contact gas: HostLoop vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # GrandCanonical ContactInteraction + active CellList + cache_pairs = false
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(0.5; capacity = 24), seed = 102, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(0.5; capacity = 24), seed = 102, cache_pairs = false)
    m_h, m_w = worm_moves(s_h), worm_moves(s_w)
    r_h = Replicas(s_h, m_h; count = 4, executor = host_ex)
    r_w = Replicas(s_w, m_w; count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = 2_000, executor = host_ex)
    thermalise!(r_w; steps = 2_000, executor = ka4_ex)
    o_h = (ThermodynamicEnergy(s_h), ParticleNumber(s_h), CondensateFraction(s_h, m_h))
    o_w = (ThermodynamicEnergy(s_w), ParticleNumber(s_w), CondensateFraction(s_w, m_w))
    measure!(r_h, o_h; steps = 1_000, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 1_000, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_h[3]).mean, estimate(o_w[3]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)

    # The same gas with Permute in the move set: its particle and slice come from the
    # chain's own stream when the particle number varies, on the host and in the kernel
    function with_permute(ex)
        s = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 12, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(0.5; capacity = 24), seed = 101, cache_pairs = false)
        m = (worm_moves(s)..., Permute(4))
        r = Replicas(s, m; count = 4, executor = ex)
        thermalise!(r; steps = 2_000, executor = ex)
        o = (ThermodynamicEnergy(s), ParticleNumber(s))
        measure!(r, o; steps = 1_000, every = 10, executor = ex)
        @test check_invariants(r)
        return [estimate(o[1]).mean, estimate(o[2]).mean]
    end
    @test isapprox(with_permute(host_ex), with_permute(ka4_ex); rtol = 1.0e-12)
end

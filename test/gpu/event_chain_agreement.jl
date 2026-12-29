# GPU KernelEx tests for EventChainDisplace with lanes_per_chain = 1: exact HostLoop vs KernelEx numerical
# agreement on 3D liquid He-4 and on the GrandCanonical worm.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "EventChainDisplace on KernelEx: HostLoop vs 1t exact agreement" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)

    # 3D liquid He-4 (AzizPotential, ShiftedForce): exact short-horizon agreement
    # (OpenCL/PoCL exp/log differs in the last ULP from libm, which diverges chaotically over
    # hundreds of steps; full statistical agreement is verified in event_chain_workgroup.jl).
    U_he = PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce)
    s_hh = System(NoPotential(), U_he; N = 6, M = 4, β = 0.25, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 503, cache_pairs = false)
    s_h1 = System(NoPotential(), U_he; N = 6, M = 4, β = 0.25, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 503, cache_pairs = false)
    r_hh = Replicas(s_hh, (EventChainDisplace(4.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 4, executor = host_ex)
    r_h1 = Replicas(s_h1, (EventChainDisplace(4.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 4, executor = ka1_ex)
    thermalise!(r_hh; steps = 5, executor = host_ex)
    thermalise!(r_h1; steps = 5, executor = ka1_ex)
    o_hh = (ThermodynamicEnergy(s_hh), CentroidVirialEnergy(s_hh))
    o_h1 = (ThermodynamicEnergy(s_h1), CentroidVirialEnergy(s_h1))
    measure!(r_hh, o_hh; steps = 10, every = 2, executor = host_ex)
    measure!(r_h1, o_h1; steps = 10, every = 2, executor = ka1_ex)
    @test isapprox(estimate(o_hh[1]).mean, estimate(o_h1[1]).mean; rtol = 1.0e-10)
    @test isapprox(estimate(o_hh[2]).mean, estimate(o_h1[2]).mean; rtol = 1.0e-10)
    @test check_invariants(r_h1)

    # GrandCanonical worm + EventChainDisplace (both cache_pairs = false and true)
    ens = GrandCanonical(0.8; capacity = 10)
    for cache_pairs in (false, true)
        s_gh = System(NoPotential(), HarmonicInteraction(0.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = ens, seed = 504, cache_pairs)
        s_g1 = System(NoPotential(), HarmonicInteraction(0.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = ens, seed = 504, cache_pairs)
        m_gh = (EventChainDisplace(2.5; weight = 4), Reshape(2; weight = 2), OpenClose(2; weight = 2), AdvanceRecede(2; weight = 2), Swap(2; weight = 2))
        m_g1 = (EventChainDisplace(2.5; weight = 4), Reshape(2; weight = 2), OpenClose(2; weight = 2), AdvanceRecede(2; weight = 2), Swap(2; weight = 2))
        r_gh = Replicas(s_gh, m_gh; count = 4, executor = host_ex)
        r_g1 = Replicas(s_g1, m_g1; count = 4, executor = ka1_ex)
        thermalise!(r_gh; steps = 800, executor = host_ex)
        thermalise!(r_g1; steps = 800, executor = ka1_ex)
        o_gh = (ThermodynamicEnergy(s_gh), ParticleNumber(s_gh), CondensateFraction(s_gh, m_gh))
        o_g1 = (ThermodynamicEnergy(s_g1), ParticleNumber(s_g1), CondensateFraction(s_g1, m_g1))
        measure!(r_gh, o_gh; steps = 500, every = 10, executor = host_ex)
        measure!(r_g1, o_g1; steps = 500, every = 10, executor = ka1_ex)
        @test isapprox(estimate(o_gh[1]).mean, estimate(o_g1[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[2]).mean, estimate(o_g1[2]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[3]).mean, estimate(o_g1[3]).mean; rtol = 1.0e-12)
        @test check_invariants(r_g1)
    end
end

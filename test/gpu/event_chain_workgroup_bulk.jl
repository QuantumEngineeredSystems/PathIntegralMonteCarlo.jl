# pocl-kernels
# GPU KernelEx tests for EventChainDisplace on workgroup-per-chain (lanes_per_chain = 4): stationarity and
# invariants on 3D liquid He-4 (AzizPotential, ShiftedForce) and on the GrandCanonical worm with
# EventChainDisplace and a CellList, and the chain of HostLoop followed to rounding over a short horizon
# (event_chain_workgroup.jl): He-4 parts within a few steps, its action evaluating `exp` on every link.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "workgroup_agreement.jl"))

@testset "EventChainDisplace on KernelEx: workgroup-per-chain (W = 4), He-4 and worm" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 3D liquid He-4 (AzizPotential, ShiftedForce): HostLoop vs 4w stationarity
    U_he = PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce)
    s_he1 = System(NoPotential(), U_he; N = 6, M = 4, β = 0.25, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 603, cache_pairs = false)
    s_hew = System(NoPotential(), U_he; N = 6, M = 4, β = 0.25, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed = 604, cache_pairs = false)
    r_he1 = Replicas(s_he1, (EventChainDisplace(4.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = host_ex)
    r_hew = Replicas(s_hew, (EventChainDisplace(4.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2)); count = 8, executor = ka4_ex)
    thermalise!(r_he1; steps = 2_000, executor = host_ex)
    thermalise!(r_hew; steps = 2_000, executor = ka4_ex)
    o_he1 = (E = ThermodynamicEnergy(s_he1), Ev = CentroidVirialEnergy(s_he1))
    o_hew = (E = ThermodynamicEnergy(s_hew), Ev = CentroidVirialEnergy(s_hew))
    measure!(r_he1, o_he1; steps = 5_000, every = 10, executor = host_ex)
    measure!(r_hew, o_hew; steps = 5_000, every = 10, executor = ka4_ex)
    @test check_invariants(r_hew)
    for k in keys(o_he1)
        e1, ew = estimate(o_he1[k]), estimate(o_hew[k])
        @test abs(e1.mean - ew.mean) / hypot(e1.error, ew.error) < 3.5
    end

    # GrandCanonical worm + EventChainDisplace + CellList: HostLoop vs 4w stationarity, on the hard
    # disks of event_chain_workgroup.jl
    U_hc2 = PathIntegralMonteCarlo.prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 0.25, 0.5,
    )
    ens = GrandCanonical(0.8; capacity = 16)
    s_g1 = System(NoPotential(), U_hc2; N = 4, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = ens, seed = 605, cache_pairs = false)
    s_gw = System(NoPotential(), U_hc2; N = 4, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = ens, seed = 606, cache_pairs = false)
    m_g1 = (EventChainDisplace(3.0; weight = 4), Reshape(2; weight = 2), OpenClose(2; weight = 2), AdvanceRecede(2; weight = 2), Swap(2; weight = 2))
    m_gw = (EventChainDisplace(3.0; weight = 4), Reshape(2; weight = 2), OpenClose(2; weight = 2), AdvanceRecede(2; weight = 2), Swap(2; weight = 2))
    r_g1 = Replicas(s_g1, m_g1; count = 8, executor = host_ex)
    r_gw = Replicas(s_gw, m_gw; count = 8, executor = ka4_ex)
    thermalise!(r_g1; steps = 6_000, executor = host_ex)
    thermalise!(r_gw; steps = 6_000, executor = ka4_ex)
    o_g1 = (E = ThermodynamicEnergy(s_g1), N = ParticleNumber(s_g1), CF = CondensateFraction(s_g1, m_g1), W = WindingSuperfluidFraction(s_g1))
    o_gw = (E = ThermodynamicEnergy(s_gw), N = ParticleNumber(s_gw), CF = CondensateFraction(s_gw, m_gw), W = WindingSuperfluidFraction(s_gw))
    measure!(r_g1, o_g1; steps = 16_000, every = 10, executor = host_ex)
    measure!(r_gw, o_gw; steps = 16_000, every = 10, executor = ka4_ex)
    @test check_invariants(r_gw)
    for k in keys(o_g1)
        e1, ew = estimate(o_g1[k]), estimate(o_gw[k])
        @test abs(e1.mean - ew.mean) / hypot(e1.error, ew.error) < 3.5
    end
end

@testset "EventChainDisplace on KernelEx: workgroup-per-chain (W = 4) follows HostLoop to rounding, worm" begin
    U_hc2 = PathIntegralMonteCarlo.prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 0.25, 0.5,
    )
    ens = GrandCanonical(0.8; capacity = 16)
    worm_disks = () -> System(NoPotential(), U_hc2; N = 4, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = ens, seed = 605, cache_pairs = false)
    m_g = s -> (EventChainDisplace(3.0; weight = 4), Reshape(2; weight = 2), OpenClose(2; weight = 2), AdvanceRecede(2; weight = 2), Swap(2; weight = 2))
    @test agrees_with_host(worm_disks, m_g; lanes_per_chain = 4, thermalisation = 10, steps = 10)
end

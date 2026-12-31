# `CheckerboardEx` on `KernelAbstractions.CPU()` against `HostLoop`, to rounding and with invariants, on rectangular,
# open and mixed cells, and with the other worldline moves next to Permute and to worm moves.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "axis_trap.jl"))

# The mean of an estimate, or of the bins of a distribution.
means(o) = estimate(o).mean
means(o::PairCorrelation) = distribution(o).mean
means(o::DensityITCF) = distribution(o).mean

@testset "CheckerboardEx HostLoop matches KernelAbstractions.CPU(): cells and combined moves" begin
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.5 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)

    # 1. The canonical moves with Permute, on one system type: all parallel observables on a rectangular box, a trap
    #    in an open cell, and a strip with one open axis
    all_observables(s) = (
        ThermodynamicEnergy(s), CentroidVirialEnergy(s),
        WindingNumber(s), WindingNumber(s; axis = 1), WindingNumber(s; axis = 2),
        WindingSuperfluidFraction(s), WindingSuperfluidFraction(s; axis = 1),
        PairCorrelation(s; rmax = 3.5, nbins = 16), DensityITCF(s; nmax = 1),
    )
    energies(s) = (ThermodynamicEnergy(s), CentroidVirialEnergy(s))
    windings(s) = (ThermodynamicEnergy(s), WindingNumber(s), WindingNumber(s; axis = 1), WindingSuperfluidFraction(s))
    host_ex = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    ka_ex = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    for (cell, trapped, observables, seed) in (
            (Box(Periodic(8.0), Periodic(12.0)), (false, false), all_observables, 171),
            (Box(Open(); dim = 2), (true, true), energies, 172),
            (Box(Periodic(8.0), Open()), (false, true), windings, 173),
        )
        samples = map((host_ex, ka_ex)) do executor
            s = System(AxisTrap(1.0, trapped), U_soft; N = 6, M = 6, β = 1.0, cell, seed, cache_pairs = false)
            r = Replicas(s, (Displace(0.4), Reshape(2), Permute(2)); count = 2, executor)
            thermalise!(r; steps = 15, executor)
            o = observables(s)
            measure!(r, o; steps = 30, every = 2, executor)
            @test check_invariants(r)
            map(means, o)
        end
        for (host, ka) in zip(samples...)
            @test host ≈ ka atol = 1.0e-11 rtol = 1.0e-11
        end
    end

    # 2. In a trap on an open cell: GrandCanonical + worm moves, and EventChainDisplace with Permute
    event_chain(s) = (EventChainDisplace(0.5), Reshape(2), Permute(2))
    for (U, ensemble, moves, permute_sweeps, seed) in (
            (NoInteraction(), GrandCanonical(0.5; capacity = 12), worm_moves, 0, 181),
            (U_soft, Canonical(), event_chain, 1, 182),
        )
        samples = map((HostLoop(), KernelAbstractions.CPU())) do backend
            executor = CheckerboardEx(backend; permute_sweeps, permute_slices = 2)
            s = System(HarmonicTrap(1.0), U; N = 4, M = 6, β = 1.0, cell = Box(Open(); dim = 2), ensemble, seed, cache_pairs = false)
            r = Replicas(s, moves(s); count = 2, executor)
            thermalise!(r; steps = 15, executor)
            o = energies(s)
            measure!(r, o; steps = 25, every = 2, executor)
            @test check_invariants(r)
            map(means, o)
        end
        for (host, ka) in zip(samples...)
            @test host ≈ ka atol = 1.0e-10 rtol = 1.0e-10
        end
    end

    # 3. MultiTryDisplace + Permute + TakahashiImada, and EventChainDisplace + GrandCanonical worm moves
    let
        r_tab = collect(range(0.1, 1.5; length = 32))
        U_mt = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
        h_mt = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        k_mt = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        s_mh = System(NoPotential(), U_mt; N = 6, M = 4, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 161, cache_pairs = false)
        s_mk = System(NoPotential(), U_mt; N = 6, M = 4, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 161, cache_pairs = false)
        r_mh = Replicas(s_mh, (MultiTryDisplace(0.5; trials = 4), Reshape(2), Permute(2)); count = 2, executor = h_mt)
        r_mk = Replicas(s_mk, (MultiTryDisplace(0.5; trials = 4), Reshape(2), Permute(2)); count = 2, executor = k_mt)
        thermalise!(r_mh; steps = 6, executor = h_mt)
        thermalise!(r_mk; steps = 6, executor = k_mt)
        o_mh = (ThermodynamicEnergy(s_mh),)
        o_mk = (ThermodynamicEnergy(s_mk),)
        measure!(r_mh, o_mh; steps = 10, every = 2, executor = h_mt)
        measure!(r_mk, o_mk; steps = 10, every = 2, executor = k_mt)
        @test isapprox(estimate(o_mh[1]).mean, estimate(o_mk[1]).mean; rtol = 1.0e-12)
        @test check_invariants(r_mh) && check_invariants(r_mk)

        h_ec = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
        k_ec = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1)
        s_eh = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 12), seed = 162, cache_pairs = false)
        s_ek = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 12), seed = 162, cache_pairs = false)
        moves_ec(s) = (EventChainDisplace(0.8), Reshape(2), OpenClose(2; sector_weight = 0.5), AdvanceRecede(2), Swap(2))
        r_eh = Replicas(s_eh, moves_ec(s_eh); count = 2, executor = h_ec)
        r_ek = Replicas(s_ek, moves_ec(s_ek); count = 2, executor = k_ec)
        thermalise!(r_eh; steps = 30, executor = h_ec)
        thermalise!(r_ek; steps = 30, executor = k_ec)
        o_eh = (ThermodynamicEnergy(s_eh), ParticleNumber(s_eh))
        o_ek = (ThermodynamicEnergy(s_ek), ParticleNumber(s_ek))
        measure!(r_eh, o_eh; steps = 40, every = 2, executor = h_ec)
        measure!(r_ek, o_ek; steps = 40, every = 2, executor = k_ec)
        @test isapprox(estimate(o_eh[1]).mean, estimate(o_ek[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_eh[2]).mean, estimate(o_ek[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_eh) && check_invariants(r_ek)
    end
end

# `CheckerboardEx` on `KernelAbstractions.CPU()` against `HostLoop`, to rounding and with invariants, on rectangular,
# open and mixed cells.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "axis_trap.jl"))

# The mean of an estimate, or of the bins of a distribution.
means(o) = estimate(o).mean
means(o::PairCorrelation) = distribution(o).mean
means(o::DensityITCF) = distribution(o).mean

@testset "CheckerboardEx HostLoop matches KernelAbstractions.CPU(): rectangular, open and mixed cells" begin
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
end

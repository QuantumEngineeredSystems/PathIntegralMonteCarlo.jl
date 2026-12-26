# The precompile workload, as a script of public calls: `src/precompile.jl` runs it while the package
# is precompiled, and `test/system/precompile_workload.jl` runs it where the workspace turns the
# workload off (docs/architecture/decisions/0145-precompile-workload-and-compilation-boundaries.md).
let
    steps = 3000
    PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 12, nangle = 8, nsquare = 4)
    LiebLinigerInteraction(2.0)
    HardRodInteraction(0.3)
    InverseSquareInteraction(1.0)
    System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6); N = 3, M = 8, β = 1.0, L = 6.0, dim = 3, seed = 1)
    System(NoPotential(), EwaldDipolarInteraction(0.5; tol = 1.0e-6); N = 3, M = 8, β = 1.0, L = 6.0, dim = 3, seed = 1)
    function run_workload(s::System, moves::Tuple, observables::Tuple)
        thermalise!(s, moves; steps)
        measure!(s, moves, observables; steps, every = 1)
        for o in observables
            hasmethod(estimate, Tuple{typeof(o)}) ? estimate(o) : distribution(o)
        end
        return nothing
    end
    s = System(HarmonicTrap(1.0); N = 3, M = 8, β = 1.0, L = 16.0, seed = 1, initial_extent = 1.0)
    run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 8), PermutationCycles(s)))
    s = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 16); N = 3, M = 8, β = 1.0, L = 16.0, seed = 1, initial_extent = 1.0)
    run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
    nothing
end

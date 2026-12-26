# The workload that precompiles the setups a first-time user writes (docs/architecture/decisions/0145-precompile-workload.md):
# each system below is built, thermalised, measured and read, so that the compiled code of its
# type, of the move tuple and of the observables is stored in the package image. The interaction
# tables are built in full, which compiles the quadrature once for every system that uses them.
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    @compile_workload begin
        steps = 2000
        run_workload(s::System, moves::Tuple, observables::Tuple) = begin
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
    end
end

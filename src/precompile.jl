# The workload that precompiles the setups a first-time user writes (docs/architecture/decisions/0145-precompile-workload.md):
# each system below is built, thermalised, measured and read, so that the compiled code of its
# type, of its move tuple and of its observables is stored in the package image. The interaction
# tables are built in full, which compiles the quadrature once for every system that uses them.
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    steps = 3000
    @compile_workload begin
        function read_all(observables::Tuple)
            for o in observables
                hasmethod(estimate, Tuple{typeof(o)}) ? estimate(o) : distribution(o)
            end
            return nothing
        end
        function run_workload(s::System, moves::Tuple, observables::Tuple)
            thermalise!(s, moves; steps)
            measure!(s, moves, observables; steps, every = 1)
            return read_all(observables)
        end
        # the same system as a set of replicas, which is how a production run is written
        function run_replicas(s::System, moves::Tuple, observables::Tuple)
            r = Replicas(s, moves; count = 2, executor = SerialEx())
            thermalise!(r; steps, executor = SerialEx())
            measure!(r, observables; steps, every = 1, executor = SerialEx())
            return read_all(observables)
        end
        trap(; kw...) = (N = 3, M = 8, β = 1.0, L = 16.0, seed = 1, initial_extent = 1.0, kw...)

        # a trap, with the three actions
        s = System(HarmonicTrap(1.0); trap()...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 8), PermutationCycles(s)))
        s = System(HarmonicTrap(1.0); trap(action = TakahashiImada())...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s)))
        s = System(HarmonicTrap(1.0); trap(action = Chin())...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s)))
        run_replicas(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 8), PermutationCycles(s)))

        # a periodic box and a lattice
        s = System(NoPotential(); N = 3, M = 8, β = 1.0, L = 4.0, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s), WindingSuperfluidFraction(s), Pressure(s), SpecificHeat(s)))
        s = System(OpticalLattice(4.0, lattice_angles(1); scale = 0.5); N = 3, M = 8, β = 1.0, L = 8.0, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), Density(s; nbins = 8), WindingSuperfluidFraction(s)))

        # the pair interactions, each with its table
        s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); trap()...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
        s = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 16); trap()...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
        run_replicas(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
        s = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 16); trap(action = TakahashiImada())...)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
        s = System(NoPotential(), LiebLinigerInteraction(2.0); N = 3, M = 8, β = 1.0, L = 4.0, dim = 1, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)))
        s = System(NoPotential(), HardRodInteraction(0.3); N = 3, M = 8, β = 1.0, L = 4.0, dim = 1, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)))
        s = System(HarmonicTrap(1.0), InverseSquareInteraction(1.0); N = 3, M = 8, β = 1.0, L = 16.0, λ = 0.5, dim = 1, seed = 1, initial_extent = 1.0)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s)))
        U = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 12, nangle = 8, nsquare = 4)
        s = System(NoPotential(), U; N = 3, M = 8, β = 0.5, L = 7.2, dim = 3, λ = 6.0596, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)))
        s = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6); N = 3, M = 8, β = 1.0, L = 6.0, dim = 3, seed = 1)
        run_workload(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s)))

        # worm moves, canonical and grand canonical
        s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); trap()...)
        moves = worm_moves(s)
        run_workload(s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 2.0), PermutationCycles(s), GreensFunction(s, moves)))
        s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); trap(ensemble = GrandCanonical(1.0; capacity = 6))...)
        moves = worm_moves(s)
        run_workload(s, moves, (ThermodynamicEnergy(s), Density(s; nbins = 8), ParticleNumber(s), GreensFunction(s, moves)))
    end
end

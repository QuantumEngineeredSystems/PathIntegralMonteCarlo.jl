# The steady-state Monte Carlo path allocates nothing, proven over every code path by
# AllocCheck through StrictModeTest. Covers the bridge sampler, the action terms of every
# potential and interaction, and a full sweep with every move and observable of each workload.
# Throw branches (argument validation) are exempt.
using PathIntegralMonteCarlo, StrictMode, StrictModeTest, Test
using PathIntegralMonteCarlo: measure_sweeps!, thermalise_sweeps!, spilled_worldlines, potential, virial, potential_and_gradient!, hessian!, pair_action, pair_action_derivative, levy_bridge!, torus_log_propagator, prepare_interaction
using Random: Xoshiro

# The most calls of an entry made to find three that start without a spilled worldline.
const WARMUP_CALLS = 40
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))
# CI splits this gate over jobs (Quality.yml): the shard `PIMC_SHARD` keeps every n-th workload,
# and shard 1 also the bridge sampler and the action terms.
include(joinpath(@__DIR__, "..", "helpers", "shard.jl"))

SHARD == 1 && @testset "bridge sampler" begin
    rng, bridge = Xoshiro(1), zeros(2, 11)
    @test (@test_noalloc levy_bridge!(rng, bridge, Box(Periodic(8.0); dim = 2), 0.1, 0.5); true)
    # a box that the segment crosses, where the other images are summed
    @test (@test_noalloc torus_log_propagator(view(bridge, :, 1), view(bridge, :, 11), Box(Periodic(1.0); dim = 2), 0.5, 1.0); true)
end

SHARD == 1 && @testset "action terms" begin
    x, g, H = [0.3, -0.2], zeros(2), zeros(2, 2)
    # an integer lattice is summed over half its beams, three beams at 120° in full
    for V in (NoPotential(), HarmonicTrap(1.0), OpticalLattice(4.0, lattice_angles(25)), OpticalLattice(4.0, [2π * k / 3 for k in 0:2]), PotentialSum(HarmonicTrap(1.0, 0.0), StandingWaves(4.0, (0:3) .* (π / 4))))
        @test (@test_noalloc potential(V, x); true)
        @test (@test_noalloc virial(V, x); true)
        @test (@test_noalloc potential_and_gradient!(g, V, x); true)
        @test (@test_noalloc hessian!(H, V, x); true)
    end
    for (specified, dim) in INTERACTIONS
        U = prepare_interaction(specified, dim, 0.1, 0.5, Box(Periodic(8.0); dim))
        if PathIntegralMonteCarlo.is_anisotropic(U)
            @test (@test_noalloc PathIntegralMonteCarlo.bead_term_vec(U, 0.5, -0.4, 0.6); true)
            PathIntegralMonteCarlo.has_vector_gradient(U) && @test (@test_noalloc PathIntegralMonteCarlo.pair_value_and_gradient_vec(U, 0.5, -0.4, 0.6); true)
            if PathIntegralMonteCarlo.is_exact_propagator(U)
                @test (@test_noalloc PathIntegralMonteCarlo.pair_action_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, 0.1, 0.5); true)
                @test (@test_noalloc PathIntegralMonteCarlo.pair_action_derivative_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, 0.1, 0.5); true)
                @test (@test_noalloc PathIntegralMonteCarlo.pair_action_virial_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, 0.1, 0.5); true)
                @test (@test_noalloc PathIntegralMonteCarlo.pair_action_gradients_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, 0.1, 0.5); true)
            end
        else
            @test (@test_noalloc pair_action(U, 0.5, 0.6, 0.02, 0.1, 0.5); true)
            @test (@test_noalloc pair_action_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5); true)
        end
    end
    # the four regions of the Bessel function of the inverse-square and squared pair actions
    for (ν, z) in ((1.3, 2.0), (1.3, 80.0), (20.0, 5.0), (1.3, 1.0e-6))
        @test (@test_noalloc PathIntegralMonteCarlo.scaled_besseli(ν, z); true)
        @test (@test_noalloc PathIntegralMonteCarlo.scaled_besseli_slope(ν, z); true)
    end
end

SHARD == 1 && @testset "fourth-order EventChainDisplace" begin
    for sc in (
            System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 101, initial_extent = 1.5),
            System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 1.5, ngrid = 16); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.4), seed = 102, initial_extent = 1.5),
            System(OpticalLattice(2.0, lattice_angles(1)), NoInteraction(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), action = TakahashiImada(), seed = 103),
            System(NoPotential(), EwaldDipolarInteraction(0.4; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 104),
        )
        alone = (EventChainDisplace(1.0),)
        @test (@test_noalloc measure_sweeps!(sc, alone, (), 20, 10); true)
    end
end

SHARD == 1 && @testset "AdaptiveTail OpenClose" begin
    for (s, x) in (
            (System(StandingWaves([4.0 => [π]]); N = 2, M = 6, β = 1.0, cell = Box(Periodic(2.0); dim = 1), λ = 1 / π^2, seed = 201, ensemble = GrandCanonical(1.5; capacity = 6)), [0.25]),
            (System(OpticalLattice(4.0, lattice_angles(1); scale = 0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 202, ensemble = GrandCanonical(0.5; capacity = 6)), [0.25, -0.5]),
            (System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 3), seed = 203, ensemble = GrandCanonical(-0.5; capacity = 6)), [0.25, -0.5, 0.1]),
        )
        moves = worm_moves(s; tail = AdaptiveTail(s; nbins = 8))
        thermalise!(s, moves; steps = 2_000)
        oc = moves[3]
        @test (@test_noalloc thermalise_sweeps!(s, moves, 100); true)
        @test (@test_noalloc measure_sweeps!(s, (oc,), (), 100, 10); true)
        @test (@test_noalloc measure_sweeps!(s, moves, (ParticleNumber(s),), 100, 10); true)
        @test (@test_noalloc PathIntegralMonteCarlo.tail_density(oc, s, x); true)
    end
end

SHARD == 1 && @testset "Renyi entanglement entropy" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    hs = HalfSpace()
    so1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 201, initial_extent = 1.0)
    so2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 202, initial_extent = 1.0)
    sp1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = cell1, seed = 203, initial_extent = 1.0)
    sp2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = cell1, seed = 204, initial_extent = 1.0)
    for (s1, s2, moves) in ((so1, so2, canonical_moves(so1)), (sp1, sp2, canonical_moves(sp1)))
        for part in (ParticlePartition(1), SpatialPartition(hs))
            est = SwapEstimator(s1, part)
            @test (@test_noalloc PathIntegralMonteCarlo.record_swap!(est, s1, s2); true)
            rs = RenyiSwap(s1, moves, part; seed = 205)
            thermalise!(rs; steps = 40, swap_every = 1)
            measure!(rs; steps = 20, every = 2, swap_every = 1)
            @test (@allocated measure!(rs; steps = 20, every = 2, swap_every = 1)) == 0
        end
    end
end

selected = [(name, build) for (i, (name, build)) in enumerate(pairs(WORKLOADS)) if in_shard(i)]
@testset "workload $name" for (name, build) in selected
    s, moves, measurements = thermalised(build; steps = 8_000)
    for m in measurements
        @test (@test_noalloc sample_count(m); true)
    end
    # The proof is static: it covers every move of the tuple in both sectors and `observe!` of every measurement,
    # whatever the chain does. The entries check and give the cell list room (`fit_cells!` allocates when it grows),
    # so it covers the loop after them, and the entries are measured below. Sampled every ten steps, so that the
    # stopping rule below has its samples whatever the sampling interval of a workload of this size
    @test (@test_noalloc measure_sweeps!(s, moves, measurements, 100, 10); true)
    # the stopping rule with a closure over its condition, read between chunks; a worm that
    # stays open through a chunk leaves fewer than the two samples an estimate needs
    target = 1.0e-3
    done = observables -> sample_count(first(observables)) >= 2 && estimate(first(observables)).error < target
    @test (@test_noalloc measure_sweeps!(s, moves, measurements, Until(done; chunk = 100, min_steps = 100), 300, 10); true)
    @test (@test_noalloc thermalise_sweeps!(s, moves, 100); true)
    # the entries themselves, after warm-up and on cells that do not grow: the checks, the fit that finds nothing
    # to do and the resumption of the tuning allocate nothing
    measured() = measure!(s, moves, measurements; steps = 100, every = 10)
    ruled() = measure!(s, moves, measurements, Until(done; chunk = 100, min_steps = 100); steps = 300, every = 10)
    thermalising() = thermalise!(s, moves; steps = 100)
    # an entry gives the cells room (`fit_cells!` allocates when the grid grows) only when a worldline is spilled at
    # its start, and which call that is follows the chain. So an entry is called until three calls that start without a
    # spilled worldline have run, within a cap of calls, and each of those allocates nothing
    for entry in (measured, ruled, thermalising)
        entry()
        checked = 0
        for _ in 1:WARMUP_CALLS
            room = spilled_worldlines(s) == 0
            allocated = @allocated entry()
            room && @test allocated == 0
            checked += room
            checked == 3 && break
        end
        @test checked == 3
    end
end

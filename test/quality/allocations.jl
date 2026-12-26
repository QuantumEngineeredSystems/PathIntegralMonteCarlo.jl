# The steady-state Monte Carlo path allocates nothing, proven over every code path by
# AllocCheck through StrictModeTest. Covers the bridge sampler, the action terms of every
# potential and interaction, each move alone, each observable, and a full sweep with
# observables, for every workload. Throw branches (argument validation) are exempt.
using PathIntegralMonteCarlo, StrictMode, StrictModeTest, Test
using PathIntegralMonteCarlo: measure_sweeps!, thermalise_sweeps!, observe!, potential, virial, potential_and_gradient!, hessian!, pair_action, pair_action_derivative, levy_bridge!, torus_log_propagator, prepare_interaction
using Random: Xoshiro

# Calls of an entry that may give the cells room before two in a row allocate nothing.
const WARMUP_CALLS = 6
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

@testset "bridge sampler" begin
    rng, bridge = Xoshiro(1), zeros(2, 11)
    @test (@test_noalloc levy_bridge!(rng, bridge, 8.0, 0.1, 0.5); true)
    # a box that the segment crosses, where the other images are summed
    @test (@test_noalloc torus_log_propagator(view(bridge, :, 1), view(bridge, :, 11), 1.0, 0.5, 1.0); true)
end

@testset "action terms" begin
    x, g, H = [0.3, -0.2], zeros(2), zeros(2, 2)
    # an integer lattice is summed over half its beams, three beams at 120° in full
    for V in (NoPotential(), HarmonicTrap(1.0), OpticalLattice(4.0, lattice_angles(25)), OpticalLattice(4.0, [2π * k / 3 for k in 0:2]), StandingWaves(4.0, (0:3) .* (π / 4)))
        @test (@test_noalloc potential(V, x); true)
        @test (@test_noalloc virial(V, x); true)
        @test (@test_noalloc potential_and_gradient!(g, V, x); true)
        @test (@test_noalloc hessian!(H, V, x); true)
    end
    for (specified, dim) in INTERACTIONS
        U = prepare_interaction(specified, dim, 0.1, 0.5, 8.0)
        if PathIntegralMonteCarlo.is_anisotropic(U)
            @test (@test_noalloc PathIntegralMonteCarlo.bead_term_vec(U, 0.5, -0.4, 0.6); true)
            PathIntegralMonteCarlo.has_vector_gradient(U) && @test (@test_noalloc PathIntegralMonteCarlo.pair_value_and_gradient_vec(U, 0.5, -0.4, 0.6); true)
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

@testset "workload $name" for (name, build) in pairs(WORKLOADS)
    s, moves, measurements = thermalised(build; steps = 8_000)
    for i in eachindex(moves)
        # a lone move runs only in the sector where it acts; the proof is static, so the
        # sector does not change what it covers
        to_sector!(s, moves, lone_sector(moves[i]))
        alone = (moves[i],)
        # the entries check and give the cell list room (`fit_cells!` allocates when it grows), so the static
        # proof covers the loop after them, and the entries are measured below
        @test (@test_noalloc measure_sweeps!(s, alone, (), 100, 10); true)
    end
    for m in measurements
        @test (@test_noalloc sample_count(m); true)
        @test (@test_noalloc observe!(m, s); true)
    end
    # sampled every ten steps, so that the stopping rule below has its samples whatever the
    # sampling interval of a workload of this size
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
    # a call may still give the cells room (`fit_cells!` allocates when it grows), so each entry is called until two
    # calls in a row allocate nothing, within a small cap, and must then allocate nothing
    for entry in (measured, ruled, thermalising)
        quiet = 0
        for _ in 1:WARMUP_CALLS
            quiet = (@allocated entry()) == 0 ? quiet + 1 : 0
            quiet == 2 && break
        end
        @test quiet == 2
        @test (@allocated entry()) == 0
    end
end

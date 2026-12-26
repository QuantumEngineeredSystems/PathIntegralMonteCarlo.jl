# The adapted tempering schedule against a model whose swap statistics are known exactly: one particle in a
# one-dimensional trap with M = 3 beads is a Gaussian, so the rejection rate of every pair, the barrier and
# the DEO round trip rate are one-dimensional integrals (test/helpers/gaussian_ladder.jl, docs/derivations.md
# §21). Equal rejection rates after the adaptation, the measured rates and barrier against the exact ones,
# round trips against the DEO prediction, the frozen schedule, and the host and device ladders against each other.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, adapted_ladder, nchains, chain
include(joinpath(@__DIR__, "..", "helpers", "gaussian_ladder.jl"))

const STIFFNESS = GaussianLadder(:stiffness, 3.0)
const STIFFNESS_ENDS = [0.05, 0.2, 0.8, 3.2, 12.8, 51.2]    # geometric: unequal rejection rates (0.41 to 0.68)

function adapted_stiffness_ladder(seed; adapt = 5, measure_steps = 400_000, executor = SerialEx())
    build(x, s) = gaussian_system(STIFFNESS, x, s)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), STIFFNESS_ENDS; seed)
    thermalise!(t; steps = 200_000, swap_every = 100, executor, adapt)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = measure_steps, swap_every = 100, every = 10, executor)
    return t
end

@testset "adapted_ladder, the schedule map" begin
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    # equal rates are a fixed point, whatever the spacing, in either orientation
    @test adapted_ladder([0.0, 0.3, 1.0, 4.0], fill(0.4, 3)) ≈ [0.0, 0.3, 1.0, 4.0]
    @test adapted_ladder([4.0, 1.0, 0.3, 0.0], fill(0.4, 3)) ≈ [4.0, 1.0, 0.3, 0.0]
    # Λ = (0, .1, .2, .6, 1) is inverted at .25, .5, .75 by linear interpolation
    @test adapted_ladder(x, [0.1, 0.1, 0.4, 0.4]) ≈ [0.0, 2.125, 2.75, 3.375, 4.0]
    # mirrored ladder and rates give the mirrored result: the map does not prefer a direction
    @test adapted_ladder(reverse(x), [0.4, 0.4, 0.1, 0.1]) ≈ reverse(adapted_ladder(x, [0.1, 0.1, 0.4, 0.4]))
    @test adapted_ladder(x, zeros(4)) == x
    @test_throws ArgumentError adapted_ladder(x, [0.1, 0.1, 0.4])
    @test_throws ArgumentError adapted_ladder(x, [0.1, 0.1, 0.4, 1.5])
    # a rung moves toward the side of the larger rejection rate's partner: more points where pairs reject
    y = adapted_ladder(x, [0.1, 0.1, 0.8, 0.8])
    @test issorted(y) && y[1] == 0.0 && y[end] == 4.0 && y[2] > x[2]
end

@testset "boundary checks and the frozen schedule" begin
    build(x, s) = gaussian_system(STIFFNESS, x, s)
    moves = canonical_moves(build(1.0, Int128(1)))
    @test_throws ArgumentError Tempering(build, moves, [1.0]; seed = 1)
    @test_throws ArgumentError Tempering(build, moves, [1.0, 3.0, 2.0]; seed = 1)
    @test_throws ArgumentError Tempering(build, moves, [1.0, 1.0, 2.0]; seed = 1)
    @test_throws ArgumentError Tempering(build, moves, [1.0, NaN, 2.0]; seed = 1)
    @test_throws ArgumentError Tempering((x, s) -> 1.0, moves, [1.0, 2.0]; seed = 1)
    # the rungs must share one concrete type
    mixed(x, s) = x < 2 ? gaussian_system(STIFFNESS, x, s) : System(HarmonicTrap(x), HarmonicInteraction(1.0); N = 1, M = 3, β = 3.0, L = 40.0, dim = 1, seed = s)
    @test_throws ArgumentError Tempering(mixed, moves, [1.0, 3.0]; seed = 1)

    t = Tempering(build, moves, [0.5, 2.0, 8.0]; seed = 5)
    @test ladder(t) == [0.5, 2.0, 8.0]
    @test_throws ArgumentError thermalise!(t; steps = 100, swap_every = 10, adapt = 3)   # too few rounds per stage
    @test_throws ArgumentError thermalise!(t; steps = 1000, adapt = -1)
    @test_throws ArgumentError rejection_rates(t)                                         # no attempt yet
    thermalise!(t; steps = 20_000, swap_every = 100, executor = SerialEx(), adapt = 2)
    @test ladder(t)[[1, end]] == [0.5, 8.0] && issorted(ladder(t))
    @test length(ladder(t)) == 3 && all(r -> 0 <= r <= 1, rejection_rates(t))
    @test sum(replica_round_trips(t)) == round_trips(t)
    for i in eachindex(t)
        @test check_invariants(t[i])
    end
    frozen = ladder(t)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = 5_000, swap_every = 100, every = 10, executor = SerialEx())
    @test ladder(t) == frozen                                                             # measure! never moves the points
    @test_throws ArgumentError thermalise!(t; steps = 20_000, swap_every = 100, adapt = 2)
    thermalise!(t; steps = 1_000, swap_every = 100, executor = SerialEx())               # plain thermalisation still runs
    @test ladder(t) == frozen

    fixed = Tempering([build(x, Int128(i)) for (i, x) in enumerate([0.5, 2.0])], moves)
    @test_throws ArgumentError thermalise!(fixed; steps = 20_000, swap_every = 100, adapt = 2)
    @test_throws ArgumentError ladder(fixed)
end

@testset "SerialEx and ThreadedEx adapt to the same ladder to the bit" begin
    a = adapted_stiffness_ladder(11; measure_steps = 20_000, executor = SerialEx())
    b = adapted_stiffness_ladder(11; measure_steps = 20_000, executor = ThreadedEx())
    @test ladder(a) == ladder(b)
    @test rejection_rates(a) == rejection_rates(b)
    @test replica_round_trips(a) == replica_round_trips(b)
end

# Eight independent adaptations of the same hand-set geometric ladder. A rejection rate is the mean of an
# acceptance probability over about 2500 attempts of a slowly varying state, and a run scatters by about 0.012
# around the exact rate of its own ladder; the bounds below are several times that (40 runs of this test's
# ladder gave: spread of exact rates 0.06 ± 0.03, rate error up to 0.026, barrier error up to 0.055, round trip
# ratio 0.99 ± 0.03 per run).
@testset "the adaptation equalises the rejection rates, and the barrier and round trips follow" begin
    ladders = [adapted_stiffness_ladder(seed) for seed in 21:28]
    initial = exact_rejection_rates(STIFFNESS, STIFFNESS_ENDS)
    @test maximum(initial) - minimum(initial) > 0.25                                    # the hand-set ladder is unequal
    spreads = Float64[]
    observed, predicted = 0.0, 0.0
    for t in ladders
        x = ladder(t)
        @test x[[1, end]] == [STIFFNESS_ENDS[1], STIFFNESS_ENDS[end]] && issorted(x)
        exact = exact_rejection_rates(STIFFNESS, x)
        @test maximum(exact) - minimum(exact) < 0.20                                     # equal up to the noise of the adaptation (mean 0.06, sd 0.03)
        push!(spreads, maximum(exact) - minimum(exact))
        @test all(abs.(rejection_rates(t) .- exact) .< 0.06)                             # measured against exact rates
        @test abs(communication_barrier(t) - sum(exact)) < 0.15
        @test abs(predicted_round_trip_rate(t) - deo_rate(exact)) < 0.01
        observed += round_trip_rate(t)
        predicted += deo_rate(exact)
    end
    @test sum(spreads) / length(spreads) < 0.10                                          # against 0.27 before
    # exact barrier of the model, ∫ λ dk over the end points, against the sum over a 6-rung ladder of exact rates
    Λ = global_barrier(STIFFNESS, STIFFNESS_ENDS[1], STIFFNESS_ENDS[end])
    mean_barrier = sum(t -> sum(exact_rejection_rates(STIFFNESS, ladder(t))), ladders) / length(ladders)
    @test 0.80 * Λ < mean_barrier < Λ                                                   # Σ r_i ≤ Λ, within the finite-step gap
    # round trips against the DEO prediction of the exact rates: the exploration decorrelates between swap rounds
    @test abs(observed / predicted - 1) < 0.10
end

# The swap rounds and the sweeps between them allocate nothing: a longer measurement costs the same memory as a shorter one.
@testset "the measurement loop does not allocate per swap round" begin
    build(x, s) = gaussian_system(STIFFNESS, x, s)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.2, 1.0, 5.0]; seed = 9)
    thermalise!(t; steps = 4_000, swap_every = 20, executor = SerialEx(), adapt = 2)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    run(steps) = measure!(t, obs; steps, swap_every = 20, every = 10, executor = SerialEx())
    run(2_000)
    short, long = @allocated(run(2_000)), @allocated(run(8_000))
    @test long - short < 1_000
end

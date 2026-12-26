# The interface of the adapted tempering schedule on the Gaussian model of test/helpers/gaussian_ladder.jl: the
# schedule map, the refusals, the frozen schedule, bit-identity of SerialEx and ThreadedEx, and swap rounds that
# allocate nothing. The statistics are in adaptive_tempering.jl.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, adapted_ladder, predicted_round_trip_rate
include(joinpath(@__DIR__, "..", "helpers", "gaussian_ladder.jl"))

const STIFFNESS = StiffnessLadder(3.0)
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
    @test ladder_points(t) == [0.5, 2.0, 8.0]
    @test_throws ArgumentError thermalise!(t; steps = 100, swap_every = 10, adapt = 3)   # too few rounds per stage
    @test_throws ArgumentError thermalise!(t; steps = 1000, adapt = -1)
    @test_throws ArgumentError rejection_rates(t)                                         # no attempt yet
    thermalise!(t; steps = 20_000, swap_every = 100, executor = SerialEx(), adapt = 2)
    @test ladder_points(t)[[1, end]] == [0.5, 8.0] && issorted(ladder_points(t))
    @test length(ladder_points(t)) == 3 && all(r -> 0 <= r <= 1, rejection_rates(t))
    @test sum(replica_round_trips(t)) == round_trips(t)
    for i in eachindex(t)
        @test check_invariants(t[i])
    end
    frozen = ladder_points(t)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = 5_000, swap_every = 100, every = 10, executor = SerialEx())
    @test ladder_points(t) == frozen                                                             # measure! never moves the points
    @test_throws ArgumentError thermalise!(t; steps = 20_000, swap_every = 100, adapt = 2)
    thermalise!(t; steps = 1_000, swap_every = 100, executor = SerialEx())               # plain thermalisation still runs
    @test ladder_points(t) == frozen

    fixed = Tempering([build(x, Int128(i)) for (i, x) in enumerate([0.5, 2.0])], moves)
    @test_throws ArgumentError thermalise!(fixed; steps = 20_000, swap_every = 100, adapt = 2)
    @test_throws ArgumentError ladder_points(fixed)
end

@testset "SerialEx and ThreadedEx adapt to the same ladder to the bit" begin
    a = adapted_stiffness_ladder(11; measure_steps = 20_000, executor = SerialEx())
    b = adapted_stiffness_ladder(11; measure_steps = 20_000, executor = ThreadedEx())
    @test ladder_points(a) == ladder_points(b)
    @test rejection_rates(a) == rejection_rates(b)
    @test replica_round_trips(a) == replica_round_trips(b)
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

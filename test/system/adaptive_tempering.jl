# The adapted tempering schedule on the Gaussian model of test/helpers/gaussian_ladder.jl (one particle, one dimension,
# M = 3 beads), so that every ladder here compiles one system type and one move tuple.
# Deterministic properties first, on ladders whose behaviour is known in advance: a ladder of rungs with one Hamiltonian
# accepts every swap, so the walks of the configurations are exact and a rebuilt rung that keeps what it should is
# invisible (the adapted ladder equals the same ladder thermalised in the same stages without rebuilding). Statistical
# properties last, only where no constructed case can prove them: the measured rates estimate the exact ones, the adapted
# ladder has equal exact rates, and round trips follow the DEO rate, on the host ladder and on the device ladder.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, adapted_ladder, adapt_ladder!, swap_rounds, swap_attempts, predicted_round_trip_rate
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))
include(joinpath(@__DIR__, "..", "helpers", "gaussian_ladder.jl"))

const MODEL = StiffnessLadder(3.0)
same_hamiltonian(x, seed) = gaussian_system(MODEL, 1.0, seed)
const SAME_MOVES = canonical_moves(same_hamiltonian(1.0, Int128(1)))

# The round trips of every configuration on K rungs when all swaps are accepted, following the walk of
# each configuration through the DEO rounds: a trip is a visit to rung 1, then to rung K, then to rung 1.
function deo_walk_trips(K, rounds, even)
    at = collect(1:K)                        # at[r] is the configuration on rung r
    state = zeros(Int, K)                    # 0 unlabelled, 1 has visited rung 1, 2 has visited K since
    state[1] = 1
    trips = zeros(Int, K)
    attempts = zeros(Int, K - 1)
    for _ in 1:rounds
        for r in (even ? 1 : 2):2:(K - 1)
            at[r], at[r + 1] = at[r + 1], at[r]
            attempts[r] += 1
        end
        even = !even
        w1, wK = at[1], at[K]
        state[w1] == 2 && (trips[w1] += 1)
        state[w1] = 1
        state[wK] == 1 && (state[wK] = 2)
    end
    return trips, attempts
end

function stage_steps(steps, swap_every, adapt)
    base = (steps ÷ swap_every ÷ 2) ÷ (2^adapt - 1)
    return [base * 2^(k - 1) * swap_every for k in 1:adapt]
end

@testset "a rebuilt rung keeps its configuration and generator" begin
    steps, every, adapt = 4_000, 20, 2
    pts = [1.0, 2.0, 3.0, 4.0]
    a = Tempering(same_hamiltonian, SAME_MOVES, pts; seed = 7)
    b = Tempering(same_hamiltonian, SAME_MOVES, pts; seed = 7)
    thermalise!(a; steps, swap_every = every, executor = SerialEx(), adapt)
    for n in [stage_steps(steps, every, adapt); steps - sum(stage_steps(steps, every, adapt))]
        thermalise!(b; steps = n, swap_every = every, executor = SerialEx())
    end
    for i in eachindex(a)
        @test positions(a[i]) == positions(b[i])
    end
    @test ladder_points(a) == pts                                  # no rejection: nothing to move
    # the statistics are those of the second half only, the ladder that measure! will freeze
    @test swap_rounds(a) == (steps - sum(stage_steps(steps, every, adapt))) ÷ every

    t = Tempering((x, s) -> gaussian_system(MODEL, x, s), canonical_moves(same_hamiltonian(1.0, Int128(1))), [0.05, 0.4, 3.2, 12.8]; seed = 3)
    thermalise!(t; steps = 6_000, swap_every = 20, executor = SerialEx())
    before = [copy(positions(t[i])) for i in eachindex(t)]
    @test swap_rounds(t) == 300 && sum(swap_attempts(t)) > 0
    adapt_ladder!(t)
    @test all(positions(t[i]) == before[i] for i in eachindex(t))   # configuration kept
    @test all(check_invariants(t[i]) for i in eachindex(t))         # caches rebuilt for the new Hamiltonian
    @test swap_rounds(t) == 0 && all(==(0), swap_attempts(t)) && round_trips(t) == 0
    @test all(==(0), swap_rates(t))
end

@testset "round trips follow the configuration, and a move of the points restarts the count" begin
    K, e = 4, 5
    host = Tempering(same_hamiltonian, SAME_MOVES, [1.0, 2.0, 3.0, 4.0]; seed = 1)
    thermalise!(host; steps = 30 * e, swap_every = e, executor = SerialEx())
    trips, attempts = deo_walk_trips(K, 30, true)
    @test sum(trips) > 0
    @test replica_round_trips(host) == trips && swap_attempts(host) == attempts && swap_rounds(host) == 30
    adapt_ladder!(host)
    thermalise!(host; steps = 17 * e, swap_every = e, executor = SerialEx())
    trips, attempts = deo_walk_trips(K, 17, true)                  # 30 rounds flipped the parity back
    @test replica_round_trips(host) == trips && swap_attempts(host) == attempts && swap_rounds(host) == 17

    near = [1.0, 1.0 + 1.0e-9, 1.0 + 2.0e-9, 1.0 + 3.0e-9]         # swaps accepted but for chance 1e-9
    beta_system = gaussian_system(BetaLadder(1.0), 1.0, Int128(2))
    batch = TemperingBatch(beta_system, (Displace(1.0), Reshape(2)), near; ladders = 2)
    thermalise!(batch; steps = 30 * e, swap_every = e)
    trips, attempts = deo_walk_trips(K, 30, true)
    @test replica_round_trips(batch) == hcat(trips, trips) && swap_attempts(batch) == 2 .* attempts
    adapt_ladder!(batch)
    thermalise!(batch; steps = 17 * e, swap_every = e)
    trips, attempts = deo_walk_trips(K, 17, true)
    @test replica_round_trips(batch) == hcat(trips, trips) && swap_rounds(batch) == 17
    @test swap_attempts(batch) == 2 .* attempts
end

@testset "the points move in the first half of thermalise! and never in measure!" begin
    calls = Ref(0)
    build(x, s) = (calls[] += 1; gaussian_system(MODEL, x, s))
    pts = [0.05, 0.4, 3.2, 12.8]
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), pts; seed = 5)
    @test calls[] == length(pts) + 1
    calls[] = 0
    steps, every = 4_000, 20
    thermalise!(t; steps, swap_every = every, executor = SerialEx(), adapt = 2)
    @test calls[] == 2 * (length(pts) - 2)                          # two adaptations, none afterwards
    @test swap_rounds(t) == (steps - sum(stage_steps(steps, every, 2))) ÷ every >= steps ÷ every ÷ 2
    frozen, rounds = ladder_points(t), swap_rounds(t)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = 2_000, swap_every = every, every = 10, executor = SerialEx())
    @test calls[] == 2 * (length(pts) - 2) && ladder_points(t) == frozen
    @test swap_rounds(t) == rounds + 100                            # the diagnostics run on
    @test_throws ArgumentError adapt_ladder!(t)
    @test_throws ArgumentError thermalise!(t; steps, swap_every = every, adapt = 2)

    ends = [0.3, 0.6, 1.2, 2.4]
    tb = TemperingBatch(gaussian_system(BetaLadder(1.0), 1.0, Int128(2)), (Displace(1.0), Reshape(2)), ends; ladders = 2)
    thermalise!(tb; steps, swap_every = every, adapt = 2)
    @test swap_rounds(tb) == (steps - sum(stage_steps(steps, every, 2))) ÷ every
    points = ladder_points(tb)
    measure!(tb, [(ThermodynamicEnergy(same_hamiltonian(1.0, Int128(1))),) for _ in 1:4]; steps = 2_000, every = 10, swap_every = every)
    @test ladder_points(tb) == points
    @test_throws ArgumentError adapt_ladder!(tb)
end

@testset "adapt_ladder! changes nothing when a rung cannot be built" begin
    calls, fail_at = Ref(0), Ref(0)
    other(s) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 1, M = 3, β = 3.0, cell = Box(Periodic(40.0); dim = 1), seed = s)
    build(x, s) = (calls[] += 1; calls[] == fail_at[] ? other(s) : gaussian_system(MODEL, x, s))
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.05, 0.4, 3.2, 12.8]; seed = 2)
    thermalise!(t; steps = 2_000, swap_every = 20, executor = SerialEx())
    rungs, pts, attempts, trips = [t[i] for i in eachindex(t)], ladder_points(t), swap_attempts(t), replica_round_trips(t)
    fail_at[] = calls[] + 2                                          # the second rebuilt rung is of another type
    @test_throws ArgumentError adapt_ladder!(t)
    @test all(t[i] === rungs[i] for i in eachindex(t))
    @test ladder_points(t) == pts && swap_attempts(t) == attempts && replica_round_trips(t) == trips
end

@testset "the schedule map is linear in the coordinate it is given" begin
    x, r = [1.0, 2.0, 4.0, 8.0], [0.1, 0.5, 0.2]
    @test adapted_ladder(x, r) != exp.(adapted_ladder(log.(x), r))
    @test adapted_ladder(x, fill(0.3, 3)) ≈ x && exp.(adapted_ladder(log.(x), fill(0.3, 3))) ≈ x   # one fixed point
    @test_throws ArgumentError adapted_ladder([1.0, 3.0, 2.0, 4.0], r)
    @test_throws ArgumentError adapted_ladder([1.0, 1.0, 2.0, 4.0], r)
    @test_throws ArgumentError adapted_ladder([1.0, NaN, 2.0, 4.0], r)
end

@testset "the schedule map" begin
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    # equal rates are a fixed point, whatever the spacing, in either orientation
    @test adapted_ladder([0.0, 0.3, 1.0, 4.0], fill(0.4, 3)) ≈ [0.0, 0.3, 1.0, 4.0]
    @test adapted_ladder([4.0, 1.0, 0.3, 0.0], fill(0.4, 3)) ≈ [4.0, 1.0, 0.3, 0.0]
    # Λ = (0, .1, .2, .6, 1) is inverted at .25, .5, .75 by linear interpolation
    @test adapted_ladder(x, [0.1, 0.1, 0.4, 0.4]) ≈ [0.0, 2.125, 2.75, 3.375, 4.0]
    @test adapted_ladder(reverse(x), [0.4, 0.4, 0.1, 0.1]) ≈ reverse(adapted_ladder(x, [0.1, 0.1, 0.4, 0.4]))
    @test adapted_ladder(x, zeros(4)) == x
    @test_throws ArgumentError adapted_ladder(x, [0.1, 0.1, 0.4])
    @test_throws ArgumentError adapted_ladder(x, [0.1, 0.1, 0.4, 1.5])
    y = adapted_ladder(x, [0.1, 0.1, 0.8, 0.8])
    @test issorted(y) && y[1] == 0.0 && y[end] == 4.0 && y[2] > x[2]
end

@testset "the constructors and the frozen schedule refuse what they cannot adapt" begin
    build(x, s) = gaussian_system(MODEL, x, s)
    moves = canonical_moves(build(1.0, Int128(1)))
    @test_throws ArgumentError Tempering(build, moves, [1.0]; seed = 1)
    @test_throws ArgumentError Tempering(build, moves, [1.0, 3.0, 2.0]; seed = 1)
    @test_throws ArgumentError Tempering(build, moves, [1.0, NaN, 2.0]; seed = 1)
    @test_throws ArgumentError Tempering((x, s) -> 1.0, moves, [1.0, 2.0]; seed = 1)
    mixed(x, s) = x < 2 ? build(x, s) : System(HarmonicTrap(x), HarmonicInteraction(1.0); N = 1, M = 3, β = 3.0, cell = Box(Periodic(40.0); dim = 1), seed = s)
    @test_throws ArgumentError Tempering(mixed, moves, [1.0, 3.0]; seed = 1)
    t = Tempering(build, moves, [0.5, 2.0, 8.0]; seed = 5)
    @test_throws ArgumentError thermalise!(t; steps = 100, swap_every = 10, adapt = 3)   # too few rounds per stage
    @test_throws ArgumentError thermalise!(t; steps = 1000, adapt = -1)
    @test_throws ArgumentError rejection_rates(t)                                         # no attempt yet
    fixed = Tempering([build(x, Int128(i)) for (i, x) in enumerate([0.5, 2.0])], moves)
    @test_throws ArgumentError thermalise!(fixed; steps = 20_000, swap_every = 100, adapt = 2)
    @test_throws ArgumentError ladder_points(fixed)
    @test_throws ArgumentError adapt_ladder!(fixed)
end

# The swap rounds and the sweeps between them allocate nothing: a longer measurement costs the same memory as a shorter one.
@testset "the measurement loop does not allocate per swap round" begin
    build(x, s) = gaussian_system(MODEL, x, s)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.2, 1.0, 5.0]; seed = 9)
    thermalise!(t; steps = 4_000, swap_every = 20, executor = SerialEx(), adapt = 2)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    run(steps) = measure!(t, obs; steps, swap_every = 20, every = 10, executor = SerialEx())
    run(2_000)
    short, long = @allocated(run(2_000)), @allocated(run(8_000))
    @test long - short < 1_000
end

# Statistical, against the exact integrals of the model (docs/derivations.md §21). One adaptation of a hand-set ladder per
# ladder type. A rejection rate is the mean of an acceptance probability over thousands of attempts of a slowly varying
# state. The bounds are at least 5 standard deviations beyond the mean of 16 calibration runs of this very test (host
# ladder / device ladder: spread of the exact rates 0.08 ± 0.04 / 0.05 ± 0.015, largest rate error 0.018 ± 0.007 / 0.011 ±
# 0.004, barrier error 0.022 ± 0.015 / 0.015 ± 0.010, DEO rate error 0.0022 ± 0.0014 / 0.0013 ± 0.0009, round trip ratio
# 1.00 ± 0.045 / 0.96 ± 0.035, log ladder disagreement 0.10 ± 0.06, sum of exact rates over the model barrier 0.943 ±
# 0.005), a false-failure probability of about 3e-7 per assertion if the tails are Gaussian.
@testset "host and device ladders adapt to equal exact rejection rates, and round trips follow" begin
    BETA = BetaLadder(1.0)
    ends = [0.3, 0.33, 0.4, 0.6, 2.0, 9.6]      # rejection rates 0.06 to 0.62
    build(x, s) = gaussian_system(BETA, x, s)
    moves = canonical_moves(build(1.0, Int128(1)))
    t = Tempering(build, moves, ends; seed = 3)
    thermalise!(t; steps = 80_000, swap_every = 100, executor = SerialEx(), adapt = 4)
    frozen = ladder_points(t)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = 100_000, swap_every = 100, every = 10, executor = SerialEx())
    tb = TemperingBatch(build(1.0, Int128(1)), moves, ends; ladders = 6)
    thermalise!(tb; steps = 40_000, swap_every = 100, adapt = 4)
    measure!(tb, [(ThermodynamicEnergy(build(1.0, Int128(1))),) for _ in 1:6]; steps = 30_000, every = 10, swap_every = 100)
    Λ = global_barrier(BETA, ends[1], ends[end])
    initial = exact_rejection_rates(BETA, ends)
    @test maximum(initial) - minimum(initial) > 0.4
    for ladder in (t, tb)
        x = ladder_points(ladder)
        @test x[[1, end]] == [ends[1], ends[end]] && issorted(x)
        exact = exact_rejection_rates(BETA, x)
        @test maximum(exact) - minimum(exact) < 0.3                       # equal up to the noise of the adaptation
        @test all(abs.(rejection_rates(ladder) .- exact) .< 0.06)           # measured against exact rates
        @test abs(communication_barrier(ladder) - sum(exact)) < 0.15
        @test abs(predicted_round_trip_rate(ladder) - deo_rate(exact)) < 0.015
        @test abs(round_trip_rate(ladder) / deo_rate(exact) - 1) < 0.25     # exploration decorrelates between swap rounds
        # r(x, x + δ) = λ δ + o(δ): at 6 rungs the exact sum is within 10 % of the barrier of the model
        @test abs(sum(exact) / Λ - 1) < 0.1
    end
    @test all(abs.(log.(ladder_points(t)) .- log.(ladder_points(tb))) .< 0.45)      # the two ladders agree
    # nothing adaptive leaks into the measurement: the frozen adapted ladder samples every rung exactly (a rung rebuilt with
    # stale caches, or points that moved during measure!, would bias it). Each rung against its exact finite-M energy at
    # 5 standard deviations of its error bar (false-failure probability about 3e-7 each).
    @test ladder_points(t) == frozen
    for i in eachindex(t)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i][1]), exact_energy(BETA, frozen[i]); nσ = 5)
    end
    for c in 1:PathIntegralMonteCarlo.nchains(tb)
        @test check_invariants(PathIntegralMonteCarlo.chain(tb, c))
    end
end

# What a ladder keeps and records when it adapts, checked on ladders whose behaviour is known in advance.
# A ladder of rungs with one Hamiltonian accepts every swap, so the walks of the configurations are
# deterministic (the test follows them itself) and a rebuilt rung that keeps what it should is invisible:
# the adapted ladder equals the same ladder thermalised in the same stages without rebuilding. The Gaussian
# model of test/helpers/gaussian_ladder.jl provides a real coordinate for the cached quantities.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, adapted_ladder, adapt_ladder!, swap_rounds, swap_attempts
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

@testset "a rebuilt rung keeps its configuration, generator and tuned steps" begin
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

@testset "a rebuilt rung keeps the sampling interval its thermalisation tuned" begin
    build(x, s) = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 4, M = 16, β = x, L = 16.0, dim = 2, seed = s, initial_extent = 2.0)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.5, 0.8, 1.2, 2.0]; seed = 4)
    thermalise!(t[2], canonical_moves(t[2]); steps = 20_000)   # tunes the interval; a ladder's own thermalisation does not
    interval = sampling_interval(t[2])
    @test interval != sampling_interval(build(0.8, Int128(1)))
    thermalise!(t; steps = 2_000, swap_every = 20, executor = SerialEx())
    adapt_ladder!(t)
    @test sampling_interval(t[2]) == interval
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
    other(s) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 1, M = 3, β = 3.0, L = 40.0, dim = 1, seed = s)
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

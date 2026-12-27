# Checkpoints of tempering ladders (#386): a `Tempering` (built from a rung constructor and adapted, or of given
# grand-canonical systems with worms) and an adapted `TemperingBatch` are written after a first measurement and read
# into a ladder built the same way, and the resumed run is bit-identical to the uninterrupted one: rungs, moves,
# observables, ladder points, swap statistics and swap streams. A restart of a measured ladder keeps it frozen, and
# `run_checkpointed!` of a ladder equals one `measure!` call. Mismatched ladders and single-system readers refuse.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, swap_rounds, swap_attempts, HostLoop, chain, nchains

rungs_of(o) = o isa TemperingBatch ? [chain(o, c) for c in 1:nchains(o)] : [o[i] for i in 1:length(o)]

points_of(o) = try
    ladder_points(o)
catch e
    e isa ArgumentError || rethrow()
    nothing
end

function ladder_record(o, obs)
    return (
        points = points_of(o),
        rates = swap_rates(o), rejection = rejection_rates(o), attempts = swap_attempts(o), rounds = swap_rounds(o),
        trips = replica_round_trips(o), positions = [positions(s) for s in rungs_of(o)],
        permutations = [permutation(s) for s in rungs_of(o)],
        estimates = [map(x -> (estimate(x), sample_count(x)), values(o_i)) for o_i in obs],
    )
end

# `make()` builds the ladder, `observe(o)` its observables, `run!(o, obs, steps)` one measurement. The second ladder
# reads the state twice: the ladder first, so that its rungs sit at the stored points before its observables are made
# from them, then with the observables.
function test_ladder_resume(make, observe, thermalise_ladder!, run!; first_steps, second_steps)
    ref = make()
    thermalise_ladder!(ref)
    obs_ref = observe(ref)
    run!(ref, obs_ref, first_steps)
    run!(ref, obs_ref, second_steps)

    a = make()
    thermalise_ladder!(a)
    obs_a = observe(a)
    run!(a, obs_a, first_steps)
    buf = IOBuffer()
    write_state(buf, a, obs_a)

    b = make()
    seekstart(buf)
    read_state!(buf, b)
    obs_b = observe(b)
    seekstart(buf)
    read_state!(buf, b, obs_b)
    @test isequal(ladder_record(b, obs_b), ladder_record(a, obs_a))
    @test all(check_invariants, rungs_of(b))
    run!(b, obs_b, second_steps)
    @test isequal(ladder_record(b, obs_b), ladder_record(ref, obs_ref))
    return b
end

const BUILD = (x, seed) -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 6, β = x, L = 16.0, dim = 2, seed, initial_extent = 2.0)
const MOVES = canonical_moves(BUILD(1.0, Int128(1)))

@testset "Adapted Tempering resumes bit-identically and stays frozen" begin
    make() = Tempering(BUILD, MOVES, [0.4, 0.7, 1.1, 1.6]; seed = 11)
    observe(t) = [(; E = ThermodynamicEnergy(t[i])) for i in 1:length(t)]
    therm!(t) = thermalise!(t; steps = 2_800, swap_every = 10, adapt = 2, executor = SerialEx())
    run!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 10, every = 5, executor = SerialEx())
    b = test_ladder_resume(make, observe, therm!, run!; first_steps = 600, second_steps = 600)
    @test ladder_points(b) != [0.4, 0.7, 1.1, 1.6]
    points = ladder_points(b)
    @test_throws ArgumentError thermalise!(b; steps = 2_800, swap_every = 10, adapt = 1, executor = SerialEx())
    @test ladder_points(b) == points
end

@testset "Grand-canonical worm ladder of given systems resumes bit-identically" begin
    function make()
        ss = [System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, L = 16.0, dim = 2, ensemble = GrandCanonical(μ; capacity = 10), seed = 100 + i) for (i, μ) in enumerate([0.4, 1.0, 1.6])]
        return Tempering(ss, [worm_moves(s) for s in ss])
    end
    observe(t) = [(; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i])) for i in 1:length(t)]
    therm!(t) = thermalise!(t; steps = 1_000, swap_every = 10, executor = SerialEx())
    run!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 10, every = 5, executor = SerialEx())
    test_ladder_resume(make, observe, therm!, run!; first_steps = 500, second_steps = 500)
end

@testset "Adapted TemperingBatch resumes bit-identically" begin
    s = BUILD(1.0, Int128(7))
    make() = TemperingBatch(s, MOVES, [0.4, 0.7, 1.1, 1.6]; ladders = 2)
    observe(tb) = [(; E = ThermodynamicEnergy(chain(tb, k))) for k in 1:length(ladder_points(tb))]
    ex = KernelEx(HostLoop())
    therm!(tb) = thermalise!(tb; steps = 1_400, swap_every = 10, adapt = 1, executor = ex)
    run!(tb, obs, n) = measure!(tb, obs; steps = n, swap_every = 10, every = 5, executor = ex)
    test_ladder_resume(make, observe, therm!, run!; first_steps = 400, second_steps = 400)
end

@testset "run_checkpointed! of a ladder equals one measure! call" begin
    make() = Tempering(BUILD, MOVES, [0.4, 0.8, 1.6]; seed = 5)
    observe(t) = [(; E = ThermodynamicEnergy(t[i])) for i in 1:length(t)]
    ref = make()
    thermalise!(ref; steps = 500, swap_every = 10, executor = SerialEx())
    obs_ref = observe(ref)
    measure!(ref, obs_ref; steps = 1_000, swap_every = 10, every = 5, executor = SerialEx())

    a = make()
    thermalise!(a; steps = 500, swap_every = 10, executor = SerialEx())
    obs_a = observe(a)
    mktempdir() do dir
        path = joinpath(dir, "ladder.bin")
        @test run_checkpointed!(path, a, obs_a; total_steps = 1_000, chunk_steps = 300, swap_every = 10, every = 5, executor = SerialEx()) == 1_000
        @test isequal(ladder_record(a, obs_a), ladder_record(ref, obs_ref))
        b = make()
        load_state!(path, b)
        obs_b = observe(b)
        load_state!(path, b, obs_b)
        @test isequal(ladder_record(b, obs_b), ladder_record(ref, obs_ref))
        @test_throws ArgumentError run_checkpointed!(path, a, obs_a; total_steps = 100, chunk_steps = 25, swap_every = 10, every = 5)
        # a ladder state is read by the ladder methods only
        s = BUILD(0.4, Int128(1))
        @test_throws ArgumentError load_state!(path, s)
        @test_throws ArgumentError pool_state!(observe(make())[1], path)
        @test_throws ArgumentError load_state!(path, Tempering(BUILD, MOVES, [0.4, 0.8, 1.6]; seed = 6))
        @test_throws ArgumentError load_state!(path, Tempering(BUILD, MOVES, [0.4, 0.8, 1.2, 1.6]; seed = 5))
        @test_throws ArgumentError load_state!(path, Tempering(BUILD, MOVES, [0.4, 0.8, 1.7]; seed = 5))
    end
end

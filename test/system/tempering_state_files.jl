# Checkpoints of tempering ladders (#386): a `Tempering` (built from a rung constructor and adapted, or of given
# grand-canonical systems with worms) and an adapted `TemperingBatch` are written after a first measurement and read
# into a ladder built the same way, and the resumed run is bit-identical to the uninterrupted one: rungs, moves,
# observables, ladder points, swap statistics and swap streams. A restart of a measured ladder keeps it frozen, and
# `run_checkpointed!` of a ladder equals one `measure!` call. Mismatched ladders and single-system readers refuse, and a
# refused read leaves the ladder as it was. Every checkpoint falls after an odd number of swap rounds, so that the
# parity of the next round is part of what is compared. The swap streams draw a distinct uniform for every pair and
# every attempt, across the moves of the points and a restart. An observable of the user's own that draws resumes with
# the observer streams of the rungs, and a swap leaves those streams with the rungs. A histogram resumes with its
# projections and its read phase.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, swap_rounds, swap_attempts, swap_uniform, HostLoop, chain, nchains, BinningAccumulator, uniform, generator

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
        estimates = [map(record, values(o_i)) for o_i in obs],
    )
end
record(x) = (estimate(x), sample_count(x))
record(x::Density) = (distribution(x), sample_count(x))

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

const BUILD = (x, seed) -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 6, β = x, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
const MOVES = canonical_moves(BUILD(1.0, Int128(1)))

# An observable of the user's own that draws one uniform more than the configuration has positive coordinates, so
# that the rungs of a ladder draw different numbers of blocks from their observer streams: it records the sum of its
# uniforms and their number.
struct Draws{A}
    sums::A
    counts::A
end
Draws() = Draws(BinningAccumulator(), BinningAccumulator())
function PathIntegralMonteCarlo.observe!(o::Draws, s::System)
    k = 1 + count(>(0), positions(s))
    push!(o.sums, sum(_ -> uniform(generator(s)), 1:k))
    push!(o.counts, Float64(k))
    return nothing
end
PathIntegralMonteCarlo.estimate(o::Draws) = (estimate(o.sums), estimate(o.counts))
PathIntegralMonteCarlo.sample_count(o::Draws) = length(o.sums)

# The sum of the first `n` uniforms of an observer stream, drawn in one sample.
struct Replay
    n::Int
    sum::Base.RefValue{Float64}
end
PathIntegralMonteCarlo.observe!(o::Replay, s::System) = (o.sum[] = sum(_ -> uniform(generator(s)), 1:o.n); nothing)

@testset "Adapted Tempering resumes bit-identically and stays frozen" begin
    make() = Tempering(BUILD, MOVES, [0.4, 0.7, 1.1, 1.6]; seed = 11)
    # a histogram whose read falls inside its stride at the checkpoint (122 samples of a rung against a stride of 64)
    observe(t) = [(; E = ThermodynamicEnergy(t[i]), D = Draws(), H = Density(t[i]; nbins = 8)) for i in 1:length(t)]
    therm!(t) = thermalise!(t; steps = 2_800, swap_every = 10, adapt = 2, executor = SerialEx())
    run!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 10, every = 5, executor = SerialEx())
    b = test_ladder_resume(make, observe, therm!, run!; first_steps = 610, second_steps = 600)
    @test ladder_points(b) != [0.4, 0.7, 1.1, 1.6]
    points = ladder_points(b)
    @test_throws ArgumentError thermalise!(b; steps = 2_800, swap_every = 10, adapt = 1, executor = SerialEx())
    @test ladder_points(b) == points
end

@testset "Grand-canonical worm ladder of given systems resumes bit-identically" begin
    function make()
        ss = [System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 10), seed = 100 + i) for (i, μ) in enumerate([0.4, 1.0, 1.6])]
        return Tempering(ss, [worm_moves(s) for s in ss])
    end
    observe(t) = [(; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i])) for i in 1:length(t)]
    therm!(t) = thermalise!(t; steps = 1_000, swap_every = 10, executor = SerialEx())
    run!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 10, every = 5, executor = SerialEx())
    test_ladder_resume(make, observe, therm!, run!; first_steps = 510, second_steps = 500)
end

@testset "A refused read leaves the ladder as it was" begin
    gc(μs) = (ss = [System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 10), seed = 100 + i) for (i, μ) in enumerate(μs)]; Tempering(ss, [worm_moves(s) for s in ss]))
    observe(t) = [(; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i])) for i in 1:length(t)]
    a = gc([0.4, 1.0, 1.6])
    thermalise!(a; steps = 310, swap_every = 10, executor = SerialEx())
    obs_a = observe(a)
    measure!(a, obs_a; steps = 200, swap_every = 10, every = 5, executor = SerialEx())
    buf = IOBuffer()
    write_state(buf, a, obs_a)
    # rungs of other chemical potentials (the last one only, found after the first two are read), and an observables
    # vector of another length (found after every rung is read)
    for (b, obs_b) in ((gc([0.4, 1.0, 1.7]), nothing), (gc([0.5, 1.1, 1.7]), nothing), (gc([0.4, 1.0, 1.6]), :short))
        thermalise!(b; steps = 110, swap_every = 10, executor = SerialEx())
        obs = observe(b)
        measure!(b, obs; steps = 500, swap_every = 10, every = 5, executor = SerialEx())
        before = ladder_record(b, obs)
        seekstart(buf)
        if obs_b === :short
            @test_throws ArgumentError read_state!(buf, b, obs[1:2])
        else
            @test_throws ArgumentError read_state!(buf, b)
        end
        @test isequal(ladder_record(b, obs), before)
        @test all(check_invariants, rungs_of(b))
    end
    # a single system of another chemical potential or interaction
    sys(μ, g) = System(HarmonicTrap(1.0), HarmonicInteraction(g); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 10), seed = 3)
    s = sys(2.0, 1.0)
    m = worm_moves(s)
    thermalise!(s, m; steps = 100)
    @test nparticles(s) >= 2
    io = IOBuffer()
    write_state(io, s, m)
    for other in (sys(2.1, 1.0), sys(2.0, 1.1))
        r = positions(other)
        @test_throws ArgumentError read_state!(seekstart(io), other, worm_moves(other))
        @test positions(other) == r
    end
    t = sys(2.0, 1.0)
    read_state!(seekstart(io), t, worm_moves(t))
    @test positions(t) == positions(s)
end

@testset "Every pair and every attempt draws its own swap uniform" begin
    make() = Tempering(BUILD, MOVES, [0.4, 0.7, 1.1, 1.6]; seed = 13)
    t = make()
    @test_throws ArgumentError swap_uniform(t, 0)
    @test_throws ArgumentError swap_uniform(t, 4)
    # the uniform of a pair changes exactly when the pair is attempted, and every new one is new to every pair
    seen, last = Float64[], fill(NaN, 3)
    function record!(t, attempted)
        ok = true
        for i in 1:3
            u = swap_uniform(t, i)
            ok &= attempted[i] ? u != last[i] : u == last[i]
            attempted[i] && push!(seen, u)
            last[i] = u
        end
        return ok && allunique(seen)
    end
    @test record!(t, trues(3))
    # one round a call: every count of every pair up to 20 is seen, more than the rounds after the last move of the
    # points below, so a count that restarted there would draw a uniform seen here
    for _ in 1:40
        before = swap_attempts(t)
        thermalise!(t; steps = 10, swap_every = 10, executor = SerialEx())
        attempted = swap_attempts(t) .> before
        @test count(attempted) in (1, 2)
        @test record!(t, attempted)
    end
    thermalise!(t; steps = 280, swap_every = 10, adapt = 1, executor = SerialEx())
    @test ladder_points(t) != [0.4, 0.7, 1.1, 1.6]
    @test record!(t, trues(3))
    buf = IOBuffer()
    write_state(buf, t)
    b = make()
    read_state!(seekstart(buf), b)
    @test [swap_uniform(b, i) for i in 1:3] == [swap_uniform(t, i) for i in 1:3]
    obs = [(ThermodynamicEnergy(b[i]),) for i in 1:length(b)]
    measure!(b, obs; steps = 30, swap_every = 10, every = 5, executor = SerialEx())
    @test record!(b, trues(3))
end

@testset "Adapted TemperingBatch resumes bit-identically" begin
    s = BUILD(1.0, Int128(7))
    make() = TemperingBatch(s, MOVES, [0.4, 0.7, 1.1, 1.6]; ladders = 2)
    observe(tb) = [(; E = ThermodynamicEnergy(chain(tb, k)), D = Draws()) for k in 1:length(ladder_points(tb))]
    ex = KernelEx(HostLoop())
    therm!(tb) = thermalise!(tb; steps = 1_400, swap_every = 10, adapt = 1, executor = ex)
    run!(tb, obs, n) = measure!(tb, obs; steps = n, swap_every = 10, every = 5, executor = ex)
    test_ladder_resume(make, observe, therm!, run!; first_steps = 400, second_steps = 400)
end

@testset "Adapted general-coordinate TemperingBatch resumes bit-identically" begin
    ex = KernelEx(HostLoop())
    angles = lattice_angles(1)
    build_lat(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    moves_lat = canonical_moves(build_lat(2.0, Int128(1)))
    make_lat() = TemperingBatch(build_lat, moves_lat, [0.0, 1.0, 3.0, 6.0]; ladders = 2, seed = 17)
    observe_lat(tb) = [(; E = ThermodynamicEnergy(chain(tb, k)), D = Draws()) for k in 1:length(ladder_points(tb))]
    therm_lat!(tb) = thermalise!(tb; steps = 1_400, swap_every = 10, adapt = 1, executor = ex)
    run_lat!(tb, obs, n) = measure!(tb, obs; steps = n, swap_every = 10, every = 5, executor = ex)
    b = test_ladder_resume(make_lat, observe_lat, therm_lat!, run_lat!; first_steps = 410, second_steps = 400)
    @test ladder_points(b) != [0.0, 1.0, 3.0, 6.0]
    @test_throws ArgumentError thermalise!(b; steps = 1_400, swap_every = 10, adapt = 1, executor = ex)

    # Grand-canonical μ TemperingBatch with worms resumes bit-identically
    build_mu(μ, seed) = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 10), seed)
    moves_mu = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    make_mu() = TemperingBatch(build_mu, moves_mu, [0.3, 1.0, 1.7]; ladders = 2, seed = 19)
    observe_mu(tb) = [(; E = ThermodynamicEnergy(chain(tb, k)), N = ParticleNumber(chain(tb, k))) for k in 1:length(ladder_points(tb))]
    therm_mu!(tb) = thermalise!(tb; steps = 600, swap_every = 10, executor = ex)
    run_mu!(tb, obs, n) = measure!(tb, obs; steps = n, swap_every = 10, every = 5, executor = ex)
    test_ladder_resume(make_mu, observe_mu, therm_mu!, run_mu!; first_steps = 310, second_steps = 300)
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
        @test run_checkpointed!(path, a, obs_a; total_steps = 1_000, chunk_steps = 250, swap_every = 10, every = 5, executor = SerialEx()) == 1_000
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

@testset "A swap leaves the observer streams with the rungs" begin
    # The observables of a rung draw the blocks of its own observer stream one after another, whichever configuration
    # the swaps bring it: the sum of all uniforms a rung drew in a measurement is that of the first blocks of its stream,
    # drawn in one sample by a copy of the rung made before the measurement. The rungs draw different numbers of blocks,
    # so a swap that moved the counter with the configuration would make a rung draw blocks again or skip them.
    still = (Displace(1.0e-300),)
    function check_rungs(rungs, obs)
        for (i, s) in enumerate(rungs)
            d = obs[i].D
            n = round(Int, estimate(d.counts).mean * sample_count(d))
            r = Replay(n, Ref(0.0))
            measure!(s, still, (ThermodynamicEnergy(s), r); steps = 1, every = 1)
            @test isapprox(estimate(d.sums).mean * sample_count(d), r.sum[]; rtol = 1.0e-12)
        end
        return nothing
    end
    t = Tempering(BUILD, MOVES, [0.4, 0.7, 1.1, 1.6]; seed = 3)
    thermalise!(t; steps = 500, swap_every = 10, executor = SerialEx())
    copies = [deepcopy(t[i]) for i in 1:length(t)]
    obs = [(; E = ThermodynamicEnergy(t[i]), D = Draws()) for i in 1:length(t)]
    measure!(t, obs; steps = 300, swap_every = 10, every = 5, executor = SerialEx())
    @test all(>(0), swap_rates(t))
    check_rungs(copies, obs)

    tb = TemperingBatch(BUILD(1.0, Int128(7)), MOVES, [0.4, 0.7, 1.1, 1.6])
    ex = KernelEx(HostLoop())
    thermalise!(tb; steps = 500, swap_every = 10, executor = ex)
    copies = [deepcopy(chain(tb, k)) for k in 1:nchains(tb)]
    obs = [(; E = ThermodynamicEnergy(chain(tb, k)), D = Draws()) for k in 1:nchains(tb)]
    measure!(tb, obs; steps = 300, swap_every = 10, every = 5, executor = ex)
    @test all(>(0), swap_rates(tb))
    check_rungs(copies, obs)
end

@testset "Adapted Tempering on KernelEx and CheckerboardEx resumes bit-identically" begin
    ex_k = KernelEx(HostLoop())
    make_k() = Tempering(BUILD, MOVES, [0.4, 0.7, 1.1, 1.6]; seed = 23)
    observe_k(t) = [(; E = ThermodynamicEnergy(t[i]), D = Draws()) for i in 1:length(t)]
    therm_k!(t) = thermalise!(t; steps = 400, swap_every = 10, adapt = 1, executor = ex_k)
    run_k!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 10, every = 5, executor = ex_k)
    bk = test_ladder_resume(make_k, observe_k, therm_k!, run_k!; first_steps = 110, second_steps = 100)
    @test ladder_points(bk) != [0.4, 0.7, 1.1, 1.6]
    @test swap_uniform(bk, 1) != swap_uniform(make_k(), 1)

    ex_cb = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2)
    build_cb(x, seed) = System(HarmonicTrap(1.0); N = 2, M = 6, β = x, cell = Box(Periodic(20.0); dim = 2), seed, initial_extent = 2.0)
    moves_cb = (Displace(1.0), Reshape(3), Permute(3))
    make_cb() = Tempering(build_cb, moves_cb, [0.4, 0.7, 1.1, 1.6]; seed = 29)
    observe_cb(t) = [(; E = ThermodynamicEnergy(t[i]), D = Draws()) for i in 1:length(t)]
    therm_cb!(t) = thermalise!(t; steps = 40, swap_every = 4, adapt = 1, executor = ex_cb)
    run_cb!(t, obs, n) = measure!(t, obs; steps = n, swap_every = 4, every = 2, executor = ex_cb)
    bcb = test_ladder_resume(make_cb, observe_cb, therm_cb!, run_cb!; first_steps = 12, second_steps = 12)
    @test ladder_points(bcb) != [0.4, 0.7, 1.1, 1.6]
    @test swap_uniform(bcb, 1) != swap_uniform(make_cb(), 1)
end

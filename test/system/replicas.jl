# Replicas of one setup on an executor: the streams, the merge of accumulators, the
# agreement of the executors to the bit at any thread count, and the energy of the pool and
# its two errors against the exact finite-M energy of two trapped bosons.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: BinningAccumulator, RatioAccumulator, HistogramAccumulator, add_numerator!, add_denominator!, end_sample!, pool!, replica_seed
using Random: Xoshiro, randn
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

const β, M, κ = 1.0, 10, 2.0
pair(seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, L = 16.0, seed, initial_extent = 2.0)
const PAIR_MOVES = (Displace(1.0), Reshape(5), Permute(5))

# Thermalised and measured replicas of the pair; returns the observables and the replicas.
function run_pair(executor; count, steps, seed = 3)
    s = pair(seed)
    r = Replicas(s, PAIR_MOVES; count)
    thermalise!(r; steps = 2_000, executor)
    observables = (ThermodynamicEnergy(s), PermutationCycles(s))
    measure!(r, observables; steps, executor)
    return observables
end

@testset "Replica seeds" begin
    seeds = [replica_seed(7, r) for r in 1:1000]
    @test allunique(seeds)
    @test all(>=(Int128(2)^126), seeds)
    @test replica_seed(7, 1) == replica_seed(7, 1)
    @test replica_seed(7, 1) != replica_seed(8, 1)
    @test replica_seed(-1, 1) != replica_seed(1, 1)
    # recorded values: the derivation is part of the contract, since a result is identified by (seed, replica)
    @test replica_seed(0, 1) == 157491409366093512123529531068755534349
    @test replica_seed(7, 2) == 88767912453973323937545116922923486395
    @test replica_seed(-1, 3) == 166794557578164161309566074021686183808
end

@testset "Replicas share nothing with the system" begin
    s = pair(11)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    r = Replicas(s, moves; count = 3)
    @test length(r) == 3
    before = copy(positions(s))
    thermalise!(r; steps = 500, executor = SerialEx())
    @test positions(s) == before
    @test all(attempts(m) == 0 for m in moves)
    @test_throws ArgumentError Replicas(s, moves; count = 0)
    @test_throws ArgumentError Replicas(s, (); count = 2)
end

@testset "Executors agree to the bit" begin
    serial = run_pair(SerialEx(); count = 4, steps = 20_000)
    threaded = run_pair(ThreadedEx(); count = 4, steps = 20_000)
    for (a, b) in zip(serial, threaded)
        @test isequal(estimate(a), estimate(b))
        @test sample_count(a) == sample_count(b) == 4 * 2_000
    end
    @test replica_error(serial[1]) === replica_error(threaded[1])
    # the same call in a fresh multi-threaded process (1-thread case is verified by SerialEx above)
    code = """
    using PathIntegralMonteCarlo
    s = System(HarmonicTrap(1.0), HarmonicInteraction($κ); N = 2, M = $M, β = $β, L = 16.0, seed = 3, initial_extent = 2.0)
    r = Replicas(s, (Displace(1.0), Reshape(5), Permute(5)); count = 4)
    thermalise!(r; steps = 2_000)
    observables = (ThermodynamicEnergy(s),)
    measure!(r, observables; steps = 20_000)
    e = estimate(observables[1])
    println(reinterpret(UInt64, e.mean), " ", reinterpret(UInt64, e.error), " ", reinterpret(UInt64, replica_error(observables[1])))
    """
    expected = let e = estimate(serial[1])
        "$(reinterpret(UInt64, e.mean)) $(reinterpret(UInt64, e.error)) $(reinterpret(UInt64, replica_error(serial[1])))"
    end
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t 4 -e $code`
    @test readchomp(cmd) == expected
end

# The read-out of `o`, or nothing when it refuses for want of samples in the sector it needs.
function read_out(f, o)
    hasmethod(f, Tuple{typeof(o)}) || return nothing
    try
        return f(o)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

# Workloads with the G-sector estimators, the histograms, the grand-canonical ratios and the lattice winding.
@testset "Every observable pools, and the executors agree: $name" for (name, build) in pairs(WORKLOADS[(:pair_N2_M10, :free_N4_M16, :worm_N4_M16, :worm_free_N4_M8, :grand_canonical_N2_M10, :takahashi_grand_canonical_pair_N2_M8)])
    results = map((SerialEx(), ThreadedEx())) do executor
        s, moves, observables = build(; seed = 5)
        r = Replicas(s, moves; count = 2)
        thermalise!(r; steps = 300, executor)
        measure!(r, observables; steps = 300, every = 5, executor)
        map(observables) do o
            (sample_count(o), read_out(estimate, o), read_out(distribution, o))
        end
    end
    @test isequal(results[1], results[2])
end

@testset "Pooled energy of two trapped bosons" begin
    exact = exact_energy_2(β, M, 2; κ, bosons = true)
    observables = run_pair(ThreadedEx(); count = 128, steps = 100_000)
    E, C = observables
    @test sample_count(E) == 128 * 10_000
    @test agrees(estimate(E), exact)
    @test agrees(estimate(C), exchange_probability(β, M, 2, κ))
    # The error of the spread of the replica means is that of the blocks. The blocked error is
    # the largest over several levels and runs about 12 % high (0.88 on average over seeds, 0.04 to
    # 0.07 apart), the error of the spread is good to 1/√(2·127) = 6 %.
    for o in (E, C)
        ratio = replica_error(o) / estimate(o).error
        @test 0.8 <= ratio <= 1.25
    end
    # the replica error is an error of the mean: the pull of the energy against the exact one
    @test agrees((estimate(E).mean, replica_error(E)), exact)
end

@testset "Pooling accumulators" begin
    series(seed, n; offset = 0.0) = (rng = Xoshiro(seed); [offset + sin(k / 7) + randn(rng) for k in 1:n])
    function binning(seed, n; offset = 0.0)
        acc = BinningAccumulator(; stream = seed)
        foreach(x -> push!(acc, x), series(seed, n; offset))
        return acc
    end
    close(a, b) = all(isapprox.(values(a), values(b); rtol = 1.0e-10))

    # one replica pools to itself, exactly
    a = binning(1, 5_000)
    @test isequal(estimate(pool!(BinningAccumulator(), a)), estimate(a))
    @test_throws ArgumentError replica_error(pool!(BinningAccumulator(), a))

    # a pool of pools is the pool of its parts, whatever the shifts of the parts
    parts = (binning(1, 5_000), binning(2, 5_000; offset = 1.0), binning(3, 5_000; offset = -2.0), binning(4, 5_000; offset = 3.0))
    left = foldl(pool!, parts; init = BinningAccumulator())
    right = pool!(BinningAccumulator(), pool!(binning(1, 5_000), pool!(binning(2, 5_000; offset = 1.0), binning(3, 5_000; offset = -2.0))))
    right = pool!(right, binning(4, 5_000; offset = 3.0))
    pairs_ = pool!(pool!(BinningAccumulator(), pool!(binning(1, 5_000), binning(2, 5_000; offset = 1.0))), pool!(binning(3, 5_000; offset = -2.0), binning(4, 5_000; offset = 3.0)))
    @test close(estimate(left), estimate(right))
    @test close(estimate(left), estimate(pairs_))
    @test replica_error(left) ≈ replica_error(pairs_) rtol = 1.0e-10
    @test length(left) == 20_000
    # the pooled mean is the mean of the means, and the replica error their spread
    means = [estimate(p).mean for p in parts]
    @test estimate(left).mean ≈ sum(means) / 4
    @test replica_error(left) ≈ sqrt(sum(abs2, means .- sum(means) / 4) / 3 / 4) rtol = 1.0e-10

    # ratios
    ratio(seed, n) = (acc = RatioAccumulator(; stream = seed); rng = Xoshiro(seed); foreach(_ -> push!(acc, 1 + randn(rng), 2 + 0.1 * randn(rng)), 1:n); acc)
    r1, r2, r3 = ratio(1, 4_000), ratio(2, 4_000), ratio(3, 4_000)
    @test isequal(estimate(pool!(RatioAccumulator(), r1)), estimate(r1))
    p = pool!(pool!(RatioAccumulator(), r1), pool!(ratio(2, 4_000), ratio(3, 4_000)))
    q = pool!(pool!(pool!(RatioAccumulator(), r1), r2), r3)
    @test close(estimate(p), estimate(q))
    @test replica_error(p) ≈ replica_error(q) rtol = 1.0e-10
    @test estimate(p).mean ≈ 1 / 2 rtol = 0.05
    @test 0.3 < replica_error(p) / estimate(p).error < 3

    # histograms add block by block and keep the count of the samples
    function histogram(seed, n)
        h = HistogramAccumulator(3; stream = seed)
        rng = Xoshiro(seed)
        for _ in 1:n
            foreach(i -> add_numerator!(h, i, i + randn(rng)), 1:3)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    h1, h2, h3 = histogram(1, 700), histogram(2, 700), histogram(3, 700)
    @test isequal(estimate(pool!(HistogramAccumulator(3), h1)), estimate(h1))
    p = pool!(pool!(HistogramAccumulator(3), h1), pool!(histogram(2, 700), histogram(3, 700)))
    q = pool!(pool!(pool!(HistogramAccumulator(3), h1), h2), h3)
    @test length(p) == length(q) == 2_100
    @test close(estimate(p), estimate(q))
    @test estimate(p).mean ≈ [1.0, 2.0, 3.0] atol = 0.15
    # runs of unequal length pool to clusters: the sums and the sample count are exact
    u = pool!(pool!(HistogramAccumulator(3), histogram(4, 700)), histogram(5, 450))
    @test length(u) == 1_150
    @test estimate(u).mean ≈ [1.0, 2.0, 3.0] atol = 0.2
    @test all(0.5 .< estimate(u).error ./ estimate(p).error .< 2)
    @test_throws ArgumentError pool!(HistogramAccumulator(3), HistogramAccumulator(4))
end

# A chain is a replica, and a second call of `measure!` goes on with it: its blocking hierarchy is that of
# the samples of all the calls as one series, so everything `estimate` reports is that of one call over the same samples
# (the replicas keep their generators, so the samples of k calls and of one call are the same).
@testset "The calls of measure! are one chain per replica" begin
    function calls_of(executor, calls; count = 4)
        s = pair(23)
        r = Replicas(s, PAIR_MOVES; count)
        thermalise!(r; steps = 2_000, executor)
        o = (ThermodynamicEnergy(s), WindingNumber(s), ParameterDerivative(s, ThermodynamicEnergy(s)), Density(s; nbins = 8))
        foreach(steps -> measure!(r, o; steps, executor), calls)
        return o
    end
    for executor in (SerialEx(), ThreadedEx())
        once = calls_of(executor, (6_000,))
        for calls in ((3_000, 3_000), (2_000, 2_000, 2_000), (1_000, 1_000, 1_000, 3_000), ntuple(_ -> 150, 40))
            many = calls_of(executor, calls)
            @test sample_count(many[1]) == sample_count(once[1]) == 4 * 600
            @test isequal(estimate(many[1]), estimate(once[1]))
            @test replica_error(many[1]) === replica_error(once[1])
            @test isequal(estimate(many[2]), estimate(once[2]))
            # a histogram goes on with the blocks of each chain and reads the same samples of it, however short the
            # calls: its points agree up to the order of the additions, and its diagnostics are those of one call
            for (h, h1) in ((distribution(many[4]), distribution(once[4])), (estimate(many[3]), estimate(once[3])))
                @test h.mean ≈ h1.mean rtol = 1.0e-12
                @test h.error ≈ h1.error rtol = 1.0e-10
                @test h.slow_excess ≈ h1.slow_excess rtol = 1.0e-10
                @test h.chains == h1.chains == 4 && h.plateau == h1.plateau
            end
        end
        e = estimate(once[1])
        # the pool holds four chains however the calls were made: a pool of the same four chains made apart
        @test replica_error(once[1]) > 0
    end
    # a chain is told by its replica: replicas that are not in the first positions still go on with their own
    one, three = calls_of(SerialEx(), (1_000, 2_000); count = 3), calls_of(SerialEx(), (3_000,); count = 3)
    @test isequal(estimate(one[1]), estimate(three[1]))
end

# Two systems that measure into the same observables in turn are two chains, each call going on with the chain of its
# system: the histogram and its projections take that chain first, and the read samples follow its sample count, so the
# points and the projections hold what the two chains measured apart and pooled hold. Calls of 64 samples, the stride of
# the reads of an 8-point histogram, switch chains where a read is due. The blocks of the points of one observable follow
# the calls in time, so its errors are not those of the pool.
@testset "Systems that measure in turn are a chain each" begin
    # each system with moves of its own, whose step sizes its thermalisation tunes
    function systems()
        runs = map(seed -> (pair(seed), (Displace(1.0), Reshape(5), Permute(5))), (31, 32))
        foreach(((s, m),) -> thermalise!(s, m; steps = 2_000), runs)
        return runs
    end
    measured!((s, m), x, steps) = measure!(s, m, (x,); steps, every = 10)
    (a, b), (a1, b1) = systems(), systems()
    o, oa, ob = Density(a[1]; nbins = 8), Density(a[1]; nbins = 8), Density(a[1]; nbins = 8)
    for _ in 1:200
        foreach(((r, x),) -> measured!(r, x, 640), ((a, o), (b, o), (a1, oa), (b1, ob)))
    end
    h, h1 = distribution(o), distribution(pool!(oa, ob))
    @test h.mean ≈ h1.mean rtol = 1.0e-12
    @test h.slow_excess ≈ h1.slow_excess rtol = 1.0e-10
    @test h.chains == h1.chains && h.plateau == h1.plateau
    # a pool into an empty observable takes the first chain of the source that has samples, here not the first, and the
    # samples added to it next are read as that chain reads them without the pool
    (a, b), (a1, _) = systems(), systems()
    o, once = Density(a[1]; nbins = 8), Density(a[1]; nbins = 8)
    measured!(a, o, 1_000)
    measured!(b, o, 0)
    p = pool!(Density(a[1]; nbins = 8), o)
    measured!(a, p, 63_000)
    foreach(steps -> measured!(a1, once, steps), (1_000, 63_000))
    h, h1 = distribution(p), distribution(once)
    @test h.mean ≈ h1.mean rtol = 1.0e-12
    @test h.error ≈ h1.error rtol = 1.0e-10
    @test h.slow_excess ≈ h1.slow_excess rtol = 1.0e-10
end

# An observable of a histogram and then an accumulator, as `pool!` walks it field by field.
struct HistogramThenSeries{H, B}
    histogram::H
    series::B
end

# A refused `pool!` or `pool_state!` leaves `dest` as it was: every field of every observable is checked before any is pooled.
@testset "A refused pool changes nothing" begin
    function series(stream, n)
        acc, rng = BinningAccumulator(; stream), Xoshiro(stream)
        foreach(_ -> push!(acc, randn(rng)), 1:n)
        return acc
    end
    function histogram(seed, n)
        h, rng = HistogramAccumulator(3; stream = seed), Xoshiro(seed)
        for _ in 1:n
            add_numerator!(h, rand(rng, 1:3), 1.0)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    observed(o::BinningAccumulator) = (estimate(o), length(o), replica_error(o))
    observed(o::HistogramThenSeries) = (estimate(o.histogram), length(o.histogram), estimate(o.series), length(o.series))
    snapshot(dest) = map(observed, dest)
    # a tuple of two observables, only the second of which holds a stream of `dest`
    dest = (pool!(series(1, 500), series(2, 400)), pool!(series(3, 500), series(4, 300)))
    src = (series(5, 200), series(4, 200))
    before = snapshot(dest)
    @test_throws ArgumentError pool!(dest, src)
    @test isequal(snapshot(dest), before)
    # and through a state file
    mktempdir() do dir
        path = joinpath(dir, "src.bin")
        save_state(path, src)
        @test_throws ArgumentError pool_state!(dest, path)
        @test isequal(snapshot(dest), before)
    end
    # a histogram before the accumulator that clashes
    held = (HistogramThenSeries(histogram(1, 300), pool!(series(6, 400), series(7, 400))),)
    clash = (HistogramThenSeries(histogram(2, 300), series(7, 100)),)
    before = snapshot(held)
    @test_throws ArgumentError pool!(held, clash)
    @test isequal(snapshot(held), before)
    # without the clash both fields are pooled
    pool!(held, (HistogramThenSeries(histogram(3, 300), series(8, 100)),))
    @test length(held[1].histogram) == 600 && length(held[1].series) == 900
end

# A chain is told by its stream, not by its place: the batches of a further `offset` are new chains in whatever order they
# come, the same replicas measured twice are one set of chains, and a system measured into a pool is a chain of its own.
@testset "A chain is told by its stream" begin
    s = pair(23)
    batch(offset) = (r = Replicas(s, PAIR_MOVES; count = 2, offset); thermalise!(r; steps = 2_000, executor = SerialEx()); r)
    forward, backward = (ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)
    foreach(offset -> measure!(batch(offset), forward; steps = 3_000, executor = SerialEx()), (0, 2))
    foreach(offset -> measure!(batch(offset), backward; steps = 3_000, executor = SerialEx()), (2, 0))
    @test sample_count(forward[1]) == sample_count(backward[1]) == 4 * 300
    @test estimate(forward[1]).mean ≈ estimate(backward[1]).mean rtol = 1.0e-12
    @test replica_error(forward[1]) ≈ replica_error(backward[1]) rtol = 1.0e-10
    # copies of the same replicas from the same start: the same chains, which `pool!` refuses to count twice
    twice = (ThermodynamicEnergy(s),)
    measure!(batch(0), twice; steps = 3_000, executor = SerialEx())
    @test_throws ArgumentError pool!(twice, forward)
    # a system measured in two calls into the pool is one more chain, as the same system pooled after one call
    function lone()
        one, moves = pair(77), (Displace(1.0), Reshape(5), Permute(5))
        thermalise!(one, moves; steps = 2_000)
        return one, moves
    end
    one, moves = lone()
    foreach(_ -> measure!(one, moves, forward; steps = 3_000, every = 10), 1:2)
    alone = (ThermodynamicEnergy(s),)
    measure!(lone()..., alone; steps = 6_000, every = 10)
    pool!(backward, alone)
    @test sample_count(forward[1]) == sample_count(backward[1]) == 4 * 300 + 600
    @test estimate(forward[1]).mean ≈ estimate(backward[1]).mean rtol = 1.0e-12
    @test replica_error(forward[1]) ≈ replica_error(backward[1]) rtol = 1.0e-10
end

# A replica given no steps leaves its chain without samples. Such a chain is not a chain: `estimate` and `replica_error` are
# those of the pool without it.
@testset "A chain without samples is skipped" begin
    s = pair(31)
    function chain_of(i)
        si = pair(40 + i)
        r = Replicas(si, PAIR_MOVES; count = 1)
        thermalise!(r; steps = 2_000, executor = SerialEx())
        pre = (ThermodynamicEnergy(si),)
        measure!(r, pre; steps = 60_000 + 1_000i, every = 10, executor = SerialEx())
        return pre
    end
    plain = (ThermodynamicEnergy(s),)
    gapped = (ThermodynamicEnergy(s),)
    # two replicas that did nothing leave no chain, and the chains pooled after them are all there is
    measure!(Replicas(s, PAIR_MOVES; count = 2), gapped; steps = 0, executor = SerialEx())
    for i in 1:4
        pool!(plain, chain_of(i))
        pool!(gapped, chain_of(i))
    end
    @test sample_count(gapped[1]) == sample_count(plain[1])
    @test estimate(plain[1]).chains == 4
    @test isequal(estimate(gapped[1]), estimate(plain[1]))
    @test replica_error(gapped[1]) === replica_error(plain[1])
end

@testset "Arguments are checked where they enter" begin
    s = pair(1)
    r = Replicas(s, PAIR_MOVES; count = 2)
    observables = (ThermodynamicEnergy(s),)
    @test_throws ArgumentError thermalise!(r; steps = -1)
    @test_throws ArgumentError measure!(r, observables; steps = -1)
    @test_throws ArgumentError measure!(r, observables; steps = 10, every = 0)
    @test_throws ArgumentError replica_seed(1, 0)
    @test_throws ArgumentError replica_error(observables[1])
    # a grand-canonical system is thermalised with OpenClose
    g = System(NoPotential(); N = 0, M = 8, β = 1.0, L = 4.0, dim = 1, ensemble = GrandCanonical(-1.0; capacity = 3), seed = 2)
    @test_throws ArgumentError thermalise!(Replicas(g, (Displace(1.0),); count = 2); steps = 10)
    # an observable of another shape than the system
    other = System(HarmonicTrap(1.0); N = 3, M = 8, β = 1.0, L = 8.0, seed = 4)
    @test_throws ArgumentError measure!(r, (PermutationCycles(other),); steps = 10)
end

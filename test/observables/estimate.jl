using PathIntegralMonteCarlo, Test
using Random: Xoshiro, rand, randn
using Statistics: var

@testset "Binning accumulator" begin
    rng = Xoshiro(1)
    acc = PathIntegralMonteCarlo.BinningAccumulator()
    for _ in 1:100_000
        push!(acc, 2.0 + randn(rng))
    end
    m, err, n_eff = estimate(acc)
    @test m ≈ 2.0 atol = 5 * err
    @test err ≈ 1 / sqrt(100_000) rtol = 0.3
    @test 0.5 * 100_000 < n_eff <= 100_000     # uncorrelated: nearly every sample counts

    # AR(1) series with correlation ϕ: the blocked error exceeds the naive one by √((1+ϕ)/(1-ϕ))
    ϕ = 0.9
    acc = PathIntegralMonteCarlo.BinningAccumulator()
    x = 0.0
    for _ in 1:400_000
        x = ϕ * x + randn(rng)
        push!(acc, x)
    end
    m, err, n_eff = estimate(acc)
    naive = sqrt(1 / (1 - ϕ^2) / 400_000)
    @test err / naive ≈ sqrt((1 + ϕ) / (1 - ϕ)) rtol = 0.25
    @test n_eff ≈ 400_000 * (1 - ϕ) / (1 + ϕ) rtol = 0.5   # n over the statistical inefficiency
end

@testset "Few samples report at least the naive error" begin
    acc = PathIntegralMonteCarlo.BinningAccumulator()
    for x in (1.0, 3.0, 2.0, 5.0, 4.0)
        push!(acc, x)
    end
    m, err, n_eff = estimate(acc)
    @test m == 3.0
    @test err ≈ sqrt(2.5 / 5)          # sample variance 2.5 over 5 samples
    @test n_eff ≈ 5
end

# A series that never changed carries no information about its error: error and effective
# sample size are both zero, also when rounding of a sum of squares would leave a remainder.
@testset "A constant series has no effective samples" for x in (0.0, 2 / 3, -1.7)
    acc = PathIntegralMonteCarlo.BinningAccumulator()
    foreach(_ -> push!(acc, x), 1:3000)
    e = estimate(acc)
    @test e.mean ≈ x atol = 1.0e-13
    @test e.error == 0
    @test e.effective_samples == 0
    @test e.slow_excess == 0 && !e.plateau
end

# The seed of every random series below; the assertions hold for any value of it (their failure
# probabilities are bounded in the comments), not for one stream.
const MASTER = 2024

# Every accumulator made below is a series of its own, of a stream of its own: `pool!` refuses two chains of one stream.
const STREAMS = Ref(0)
Binning() = PathIntegralMonteCarlo.BinningAccumulator(; stream = STREAMS[] += 1)
Ratio() = PathIntegralMonteCarlo.RatioAccumulator(; stream = STREAMS[] += 1)
using PathIntegralMonteCarlo: pool!

# One chain of an AR(1) series of unit innovations (ϕ = 0 is white noise), shifted by `shift`.
function chain_series(rng, n, ϕ, shift = 0.0)
    x = 0.0
    return [(x = ϕ * x + randn(rng); x + shift) for _ in 1:n]
end

function binned(xs)
    acc = Binning()
    foreach(x -> push!(acc, x), xs)
    return acc
end

# The independent chains of the lengths `ns`, pooled.
function pooled_chains(rng, ns, ϕ; series = chain_series)
    pool = Binning()
    foreach(n -> pool!(pool, binned(series(rng, n, ϕ))), ns)
    return pool
end

# How many of `reps` series made by `make(rng)` have the property `hit(estimate)`.
function null_count(make, hit, reps; seed = MASTER)
    rng = Xoshiro(seed)
    return count(_ -> hit(estimate(make(rng))), 1:reps)
end

# The smallest k such that a binomial(n, p) variable exceeds k with probability below `tail`.
function binomial_bound(p, n; tail = 1.0e-6)
    pmf, cdf = (1 - p)^n, (1 - p)^n
    for k in 1:n
        pmf *= (n - k + 1) / k * p / (1 - p)
        cdf += pmf
        1 - cdf < tail && return k
    end
    return n
end

# The smallest k such that a binomial(n, p) variable is below k with probability below `tail`.
function binomial_floor(p, n; tail = 1.0e-6)
    pmf = (1 - p)^n
    cdf = 0.0
    for k in 0:n
        cdf + pmf >= tail && return k
        cdf += pmf
        pmf *= (n - k) / (k + 1) * p / (1 - p)
    end
    return n
end

# Wilson-Hilferty normal score of a χ²(ν)/ν variable q, written out for the expected values below.
wilson_hilferty(q, ν) = (cbrt(q) - (1 - 2 / (9ν))) / sqrt(2 / (9ν))

# A mode slower than the longest block the error admits lowers the error and n_eff together, so
# only the levels of 2 to 31 blocks can show it (`estimate`). Each series below has 2^15
# samples: a step, a ramp, an exponential transient (each several standard deviations, so that every
# stream flags them, by `slow_excess` or by the effective samples the drift itself lowers) and a fluctuation as slow as a tenth of the run are not on a plateau.
@testset "Slow modes and drifts are not on a plateau" begin
    n = 2^15
    function estimated(f)
        rng = Xoshiro(MASTER)
        acc = Binning()
        x = 0.0
        for i in 1:n
            x = f(i, x, rng)
            push!(acc, x)
        end
        return estimate(acc)
    end
    transient = estimated((i, x, rng) -> randn(rng) + 6exp(-i / (n / 10)))
    ramp = estimated((i, x, rng) -> randn(rng) + 4i / n)
    step = estimated((i, x, rng) -> randn(rng) + (i > n ÷ 2 ? 3.0 : 0.0))
    for e in (transient, ramp, step)
        @test !e.plateau
    end
    slow = estimated((i, x, rng) -> exp(-10 / n) * x + randn(rng))
    @test slow.effective_samples < 200
    @test !slow.plateau
end

# Null and power rates, over `reps` series from the seed MASTER. A bound on a null count is the binomial quantile for a
# failure probability of 1e-6 at a rate above the one measured on 1000 series (at most 3.7 %); a bound on a power count is the binomial
# quantile from below for a failure probability of 1e-6 at a rate below the one measured, so that no stream fails it.
@testset "Null rates of the scores" begin
    reps = 200
    # on a stationary plateau: one chain at two lengths that are not powers of two, 4 and 16 pooled chains, chains of
    # unequal length, many short chains
    for (label, make) in (
            ("1 chain, n = 20000", rng -> binned(chain_series(rng, 20_000, 0.9))),
            ("1 chain, n = 32767", rng -> binned(chain_series(rng, 32_767, 0.0))),
            ("4 chains, n = 5003", rng -> pooled_chains(rng, fill(5_003, 4), 0.5)),
            ("16 chains, n = 2503", rng -> pooled_chains(rng, fill(2_503, 16), 0.5)),
            ("unequal chains, n and n/8", rng -> pooled_chains(rng, [8_192, 1_024, 1_024, 1_024], 0.5)),
            ("1024 chains, n = 64", rng -> pooled_chains(rng, fill(64, 1_024), 0.5)),
            # a sparse 0/1 observable, whose first blocks of a few samples are mostly all 0
            ("8 chains of a sparse 0/1 series", rng -> pooled_chains(rng, fill(4_000, 8), 0.02; series = (rng, n, p) -> [rand(rng) < p ? 1.0 : 0.0 for _ in 1:n])),
        )
        @test null_count(make, e -> !e.plateau, reps) <= binomial_bound(0.05, reps)
    end
    # ratio of two correlated series, pooled over 4 chains
    function ratio_pool(rng)
        pool = Ratio()
        for c in 1:4
            acc = Ratio()
            for _ in 1:3_000
                a = randn(rng)
                push!(acc, 1.0 + 0.5a + 0.5randn(rng), 2.0 + 0.3a + 0.3randn(rng))
            end
            pool!(pool, acc)
        end
        return pool
    end
    @test null_count(ratio_pool, e -> !e.plateau, reps) <= binomial_bound(0.05, reps)
end

# A bias shared by independent chains: AR(1) of τ = 50 and a transient of 1 σ decaying in a tenth of the run, which the
# blocks of one chain of 200 τ cannot see and 16 chains together do (τ = 100 and 20000 samples in ADR 0141).
@testset "The chains are tested for a drift they share" begin
    reps, ϕ = 60, exp(-1 / 50)
    function shared(rng)
        pool = Binning()
        foreach(_ -> pool!(pool, binned(chain_series(rng, 10_000, ϕ) .+ [exp(-i / 1_000) / sqrt(1 - ϕ^2) for i in 1:10_000])), 1:16)
        return pool
    end
    @test null_count(shared, e -> !e.plateau, reps) >= binomial_floor(0.97, reps)
end

@testset "Scores see what they test" begin
    # slow modes: AR(1) τ = 1000 has n_eff of a few tens, alone and pooled, for every stream
    for e in (estimate(binned(chain_series(Xoshiro(MASTER), 2^15, exp(-1 / 1000)))), estimate(pooled_chains(Xoshiro(MASTER), fill(2^13, 4), exp(-1 / 1000))))
        @test e.effective_samples < 200
        @test !e.plateau
    end
    # chains that disagree by far more than their errors: the error is the spread of the means, and the effective samples follow it
    rng = Xoshiro(MASTER)
    shifts = 0.3 * randn(rng, 8)
    data = [chain_series(rng, 4_000, 0.5, shifts[c]) for c in 1:8]
    apart = Binning()
    foreach(c -> pool!(apart, binned(data[c])), 1:8)
    e = estimate(apart)
    @test e.chains == 8
    @test e.error ≈ replica_error(apart) rtol = 1.0e-12
    @test e.effective_samples * e.error^2 ≈ var(vcat(data...)) rtol = 1.0e-9
    # a drift is flagged by the coarse levels
    @test !estimate(binned(chain_series(Xoshiro(MASTER), 2^15, 0.5, 0.0) .+ range(0, 3.0; length = 2^15))).plateau
end

# The scores of pooled chains `xs` (vectors of samples) by their definitions in `estimate`: the drift test as (score, chains
# read by the two long levels) and the score of the scatter of the chain means against the chains' own blocks. The short
# levels, b ≥ 2 below the long ones, floor the scatter of their contrasts at b/4 times the variance of the pooled block means,
# and the largest of their scores z over the L levels read counts as √(z² - 2 ln L).
function drift_by_definition(xs)
    ns, N = length.(xs), sum(length, xs)
    top = maximum(n -> ndigits(n; base = 2) - 1, ns)
    while top > 1 && 2 * sum(n for n in ns if n >= 2^top; init = 0) < N
        top -= 1
    end
    function level(l, floored)
        b = 2^(l - 1)
        held = [x for x in xs if length(x) >= 2b]
        length(held) >= 4 || return 0.0, 0
        d = [sum(x[1:b]) / b - sum(x[(b + 1):end]) / (length(x) - b) for x in held]
        all(iszero, d) && return 0.0, length(held)
        u = [1 / (1 / b + 1 / (length(x) - b)) for x in held]
        m = sum(u .* d) / sum(u)
        blocks = [sum(x[((j - 1) * b + 1):(j * b)]) / b for x in xs for j in 1:(length(x) ÷ b)]
        floor = floored ? b * var(blocks) / 4 : 0.0
        t = m / sqrt(max(sum(u .* (d .- m) .^ 2) / (length(held) - 1), floor) / sum(u))
        ν = length(held) - 1
        return sqrt((ν - 0.5) * log1p(t^2 / ν)), length(held)
    end
    score, read = 0.0, 0
    for l in top:-1:max(top - 1, 1)
        z, R = level(l, false)
        R >= 4 && ((score, read) = (max(score, z), max(read, R)))
    end
    short = [level(l, true) for l in (top - 2):-1:2]
    short = [z for (z, R) in short if R >= 4]
    isempty(short) || (score = max(score, sqrt(max(maximum(short)^2 - 2 * log(length(short)), 0.0))))
    return score, read
end
function mixing_by_definition(xs)
    ns, N, R = length.(xs), sum(length, xs), length(xs)
    between = sum(n * (sum(x) / n - sum(sum, xs) / N)^2 for (x, n) in zip(xs, ns)) / (R - 1)
    dof(b) = sum(max(n ÷ b - 1, 0) for n in ns)
    b = 2^(maximum(n -> ndigits(n; base = 2) - 1, ns) - 1)
    while b > 1 && dof(b) < 32
        b ÷= 2
    end
    blocks(x) = [sum(x[((j - 1) * b + 1):(j * b)]) / b for j in 1:(length(x) ÷ b)]
    squares = sum(sum(abs2, blocks(x) .- sum(blocks(x)) / length(blocks(x))) for x in xs if length(x) >= 2b)
    q = between / (squares / dof(b) * b)
    a, c = 2 / (9 * (R - 1)), 2 / (9 * min(dof(b), 31))
    return ((1 - c) * cbrt(q) - (1 - a)) / sqrt(a + c * cbrt(q)^2)
end
pool_of(xs) = foldl((p, x) -> pool!(p, binned(x)), xs; init = Binning())

@testset "Scores equal their definition on constructed series" begin
    # R chains of a period-2 series ±1 about piecewise constant means: a block of 2 or more samples holds nothing but its mean
    n = 2_048
    period2(offsets) = [(-1)^i + offsets[1 + (i - 1) * length(offsets) ÷ n] for i in 1:n]
    R = 6
    # offsets that are multiples of 1/64, so that every block mean is exact and an unscattered contrast is exactly 0
    δ = [-3, -1, 1, 3, -2, 2] ./ 64
    a = 0.125 .+ δ
    # the long levels are the first half against the second and the first quarter against the rest: a step in the second
    # half, a first quarter apart from the rest whose halves agree, and a first eighth apart that only the short levels read
    for (offsets, read) in (
            ([0.0, a[c]] for c in 1:R) => true, ([a[c], -a[c], 0, 0] for c in 1:R) => true,
            ([a[c], -a[c], 0, 0, 0, 0, 0, 0] for c in 1:R) => true,
        )
        xs = period2.(collect(offsets))
        e = estimate(pool_of(xs))
        drift, chains = drift_by_definition(xs)
        @test e.chains == chains == R
        @test (drift > 2.5) == read
        @test e.slow_excess ≈ max(drift, mixing_by_definition(xs)) rtol = 1.0e-8
    end
    # AR(1) chains of unequal length, which the contrasts weight by their variance: with a shared transient the drift
    # decides, with chains apart the scatter against their own blocks does, and a chain too short for the levels read is
    # left out of them
    rng = Xoshiro(MASTER)
    ns = [5_000, 3_000, 4_096, 2_500, 6_000]
    transient = [[chain_series(rng, n, 0.5) .+ [3exp(-i / 300) for i in 1:n] for n in ns]; [chain_series(rng, 40, 0.5)]]
    apart = [chain_series(rng, n, 0.5, 0.5c) for (c, n) in enumerate([ns; 40])]
    for (xs, drift_decides) in ((transient, true), (apart, false))
        e = estimate(pool_of(xs))
        drift, chains = drift_by_definition(xs)
        mixing = mixing_by_definition(xs)
        @test e.chains == chains == 5
        @test (drift > mixing) == drift_decides
        @test e.slow_excess ≈ max(drift, mixing) rtol = 1.0e-8
    end
    # chains that do not scatter have no t: identical steps are `Inf`, also beside a chain shorter than two blocks of the
    # longest level read, which that level leaves out; no step is 0
    @test estimate(pool_of(fill(period2([0.0, 0.5]), 4))).slow_excess == Inf
    @test estimate(pool_of([fill(period2([0.0, 0.5]), 4); [period2([0.0, 0.25])[1:1_500]]])).slow_excess == Inf
    @test estimate(pool_of(fill(period2([0.0, 0.0]), 4))).slow_excess == 0
    # the levels are those of the chains that carry the weight, not of the longest chain: beside one chain of 6000 samples,
    # four of 2048 whose halves agree and whose first quarters do not
    xs = [[[(-1.0)^i for i in 1:6_000]]; [period2([a[c], -a[c], 0, 0]) for c in 1:4]]
    e = estimate(pool_of(xs))
    @test e.chains == drift_by_definition(xs)[2] == 5
    @test e.slow_excess ≈ max(drift_by_definition(xs)[1], mixing_by_definition(xs)) rtol = 1.0e-8
    @test e.slow_excess > 0
    # the short levels count only the levels they read: 3 chains whose first 16th is apart and a chain of 300 samples, which
    # the long levels and the short level of 256 samples leave out, and the levels of 2 to 128 samples read
    xs = [[period2([a[c]; -a[c]; zeros(14)]) for c in 1:3]; [period2([a[4]; -a[4]; zeros(14)])[1:300]]]
    e = estimate(pool_of(xs))
    @test e.chains == 0
    @test e.slow_excess ≈ max(drift_by_definition(xs)[1], mixing_by_definition(xs)) rtol = 1.0e-8
    # the scatter of a short level is floored: 4 chains whose first 64 samples are the same period-2 series, so that their
    # first blocks up to 64 samples are equal and the contrasts scatter only by the rest of each chain
    xs = [[[(-1.0)^i for i in 1:64]; 0.3 .+ randn(rng, 1_984)] for _ in 1:4]
    e = estimate(pool_of(xs))
    @test e.chains == 4
    @test e.slow_excess ≈ max(drift_by_definition(xs)[1], mixing_by_definition(xs)) rtol = 1.0e-8
    # a drift test that cannot read 4 chains does not run, and the coarse levels of the pooled blocks are tested instead:
    # 3 chains with a step, alone and with a fourth chain of one sample
    three = [period2([0.0, a[c]]) for c in 1:3]
    for xs in (three, [three; [[0.0]]])
        e = estimate(pool_of(xs))
        @test e.chains == 0
        @test !e.plateau
    end
    # where the long levels read fewer than 4 chains, the scatter against the chains' own blocks is still read: 3 long chains
    # stuck at different values and a short one far from them, which the coarse levels of the pooled blocks barely see
    xs = [[chain_series(rng, 4_000, 0.0, o) for o in (0.0, 0.03, 0.06)]; [chain_series(rng, 300, 0.0, 0.5)]]
    e = estimate(pool_of(xs))
    @test e.chains == 0
    @test e.slow_excess >= mixing_by_definition(xs) * (1 - 1.0e-8)
    @test !e.plateau
    # the ratio of a with a drift and b with its own is read as the linearised series (a - r b)/b̄, chain by chain
    as = [chain_series(rng, 4_000, 0.5, 1.0) .+ [exp(-i / 400) for i in 1:4_000] for _ in 1:5]
    bs = [chain_series(rng, 4_000, 0.5, 4.0) .- [2exp(-i / 400) for i in 1:4_000] for _ in 1:5]
    ratio = Ratio()
    foreach(c -> pool!(ratio, foldl((acc, (x, y)) -> push!(acc, x, y), zip(as[c], bs[c]); init = Ratio())), 1:5)
    r, b̄ = sum(sum, as) / sum(sum, bs), sum(sum, bs) / sum(length, bs)
    linearised = estimate(pool_of([(x .- r .* y) ./ b̄ for (x, y) in zip(as, bs)]))
    e = estimate(ratio)
    @test e.mean ≈ r rtol = 1.0e-12
    @test e.slow_excess ≈ linearised.slow_excess rtol = 1.0e-8
    @test e.error ≈ linearised.error rtol = 1.0e-8
    # the spread of the chain means is the error when it is larger than the blocked error, and the blocked error when not
    # (here the chains are the same and the spread is 0)
    offsets = [0.04, -0.02, 0.0, -0.02]
    pool = pool_of([period2([o]) for o in offsets])
    T = n * sum(abs2, offsets .- sum(offsets) / 4)
    @test replica_error(pool) ≈ sqrt(T / (3 * 4n)) rtol = 1.0e-10
    @test estimate(pool).error ≈ max(replica_error(pool), estimate(binned(vcat(period2.([[o] for o in offsets])...))).error) rtol = 1.0e-9
    wide = pool_of([period2([1.7o]) for o in offsets])
    @test estimate(wide).error ≈ replica_error(wide) rtol = 1.0e-12
    same = pool_of(fill(chain_series(rng, 4_000, 0.5), 4))
    @test estimate(same).error > 1.0e6 * replica_error(same)

    # R = 1, 2, 3: the levels of 2R to 32R - 1 blocks against the level of 32R blocks, half the samples at 0 and half at A
    function expected_slow(R, n, A)
        variance(K) = K * A^2 / (4 * (K - 1))
        squared(K) = variance(K) * (R * n / K) / (R * n)
        return maximum(wilson_hilferty(squared(K) / squared(32R), min(K - 1, 31)) for K in R * 2 .^ (1:4))
    end
    for R in (1, 2, 3)
        n = 2^12
        chain = [(-1.0)^i + (i > n ÷ 2 ? 0.5 : 0.0) for i in 1:n]
        pool = Binning()
        foreach(_ -> pool!(pool, binned(chain)), 1:R)
        @test estimate(pool).slow_excess ≈ expected_slow(R, n, 0.5) rtol = 1.0e-8
    end
    # a square wave of period n/8 on the same series: only the level of 16R blocks of n/16 samples sees it among the levels read,
    # against the level of 32R blocks, and the degrees of freedom of a level of 16R blocks are capped at 31
    for R in (1, 2)
        n, A = 2^12, 0.5
        chain = [(-1.0)^i + (A * ((i - 1) ÷ (n ÷ 16) % 2)) for i in 1:n]
        pool = Binning()
        foreach(_ -> pool!(pool, binned(chain)), 1:R)
        variance(K) = K * A^2 / (4 * (K - 1))
        q = variance(16R) * (n / 16) / (variance(32R) * (n / 32))
        @test estimate(pool).slow_excess ≈ max(0, wilson_hilferty(q, min(16R - 1, 31))) rtol = 1.0e-8
    end
end

@testset "The effective samples floor and what was not tested" begin
    # between 100 and 200 effective samples is not a plateau (n_eff ≈ 150 for ϕ = 0.98 and 15000 samples)
    rng = Xoshiro(MASTER)
    es = [estimate(binned(chain_series(rng, 15_000, 0.98))) for _ in 1:60]
    between = filter(e -> 100 <= e.effective_samples < 200, es)
    @test length(between) >= 5
    @test !any(e -> e.plateau, between)
    # 4 chains of 100 samples of a period-2 series: 400 effective samples, the chains are the same, the drift is 0
    alternating = Binning()
    foreach(_ -> pool!(alternating, binned([(-1.0)^i for i in 1:100])), 1:4)
    e = estimate(alternating)
    @test e.chains == 4
    @test e.effective_samples >= 200
    @test e.slow_excess == 0
    @test e.plateau
    # the floor reads the blocks, not the scatter of 3 degrees of freedom that is the error of 4 chains (ADR 0147): 4 chains
    # of 20000 samples of an AR(1) of τ = 100 (seed 15, one of the 10 % of such pools whose scatter is the larger) whose
    # error the scatter sets at 180 effective samples, with about 400 in the blocks and no score above 2.5
    rng, ϕ = Xoshiro(15), exp(-1 / 100)
    parts = map(1:4) do c
        acc, x = PathIntegralMonteCarlo.BinningAccumulator(; stream = c), randn(rng)
        for _ in 1:20_000
            x = ϕ * x + sqrt(1 - ϕ^2) * randn(rng)
            push!(acc, x)
        end
        acc
    end
    e = estimate(foldl(pool!, parts[2:end]; init = pool!(PathIntegralMonteCarlo.BinningAccumulator(; stream = 0), parts[1])))
    @test e.chains == 4 && e.effective_samples < 200 && e.slow_excess <= 2.5
    @test e.plateau
end

@testset "Pooled chains report how many there are" begin
    rng = Xoshiro(MASTER)
    for R in (1, 2, 3)
        offsets = 5.0 * randn(rng, R)
        pool = Binning()
        foreach(c -> pool!(pool, binned(chain_series(rng, 4_000, 0.5, offsets[c]))), 1:R)
        @test estimate(pool).chains == 0
    end
    @test estimate(pooled_chains(rng, fill(4_000, 4), 0.5)).chains == 4
    @test estimate(pooled_chains(rng, fill(4_000, 5), 0.5)).chains == 5
    # frozen chains: no fluctuation, a spread of the means: the error is the spread and the effective samples are 0
    frozen = Binning()
    foreach(v -> pool!(frozen, binned(fill(v, 2_000))), (1.0, 2.0, 3.0, 4.0))
    e = estimate(frozen)
    @test e.chains == 4
    @test e.error ≈ replica_error(frozen) rtol = 1.0e-12
    @test !e.plateau
    # an unspread constant is not a failure
    e = estimate(pooled_chains(rng, fill(2_000, 4), 0.0; series = (rng, n, ϕ) -> fill(1.0, n)))
    @test e.slow_excess == 0
    # a chain of one sample counts in the spread of the means and is not read for a drift: 3 chains are too few for it
    short = Binning()
    foreach(n -> pool!(short, binned(chain_series(rng, n, 0.5))), (4_000, 1, 4_000, 4_000))
    @test estimate(short).chains == 0
    # chains that never moved from different starts: no variance inside them allows the spread of their means, also when
    # 256 of them make 256 effective samples and no drift
    frozen = pool_of([fill(x, 64) for x in randn(rng, 256)])
    e = estimate(frozen)
    @test e.effective_samples >= 200
    @test e.slow_excess == Inf && !e.plateau
    # a pool of pools is the pool of all chains
    halves = [pooled_chains(rng, fill(4_000, 2), 0.5) for _ in 1:2]
    pool = Binning()
    foreach(h -> pool!(pool, h), halves)
    @test estimate(pool).chains == 4
    # an accumulator is not pooled into itself, which would double its chains
    @test_throws ArgumentError pool!(pool, pool)
    # nor are two chains of one stream, copies or two pieces of one chain, and the refusal leaves `dest` as it was
    same = PathIntegralMonteCarlo.BinningAccumulator(; stream = 7)
    foreach(x -> push!(same, x), chain_series(rng, 1_000, 0.5))
    copy_of_same = PathIntegralMonteCarlo.BinningAccumulator(; stream = 7)
    foreach(x -> push!(copy_of_same, x), chain_series(rng, 1_000, 0.5))
    target = pool!(Binning(), binned(chain_series(rng, 1_000, 0.5)))
    pool!(target, same)
    before = estimate(target)
    @test_throws ArgumentError pool!(target, copy_of_same)
    @test isequal(estimate(target), before) && length(target) == 2_000
    @test_throws ArgumentError pool!(pool!(Binning(), same), pool!(Binning(), copy_of_same))
    ratio_same = PathIntegralMonteCarlo.RatioAccumulator(; stream = 7)
    push!(ratio_same, 1.0, 2.0)
    @test_throws ArgumentError pool!(pool!(Ratio(), ratio_same), ratio_same)
    # the chain that `push!` fills is the first one: a chain pooled into an accumulator without samples is that chain,
    # and a sample pushed afterwards goes on with it
    chain = chain_series(rng, 3_000, 0.5)
    pooled_one = pool!(Binning(), binned(chain))
    push!(pooled_one, 0.25)
    @test isequal(estimate(pooled_one), estimate(binned([chain; 0.25])))
    # a chain after the first is a new chain, and one without samples is not a chain
    @test estimate(pool!(pool!(Binning(), binned(chain)), Binning())).chains == 0
    two = pool!(pool!(Binning(), binned(chain)), binned(chain_series(rng, 3_000, 0.5)))
    @test length(two) == 6_000
    @test replica_error(two) > 0
    # the empty accumulator pools nothing and a pool is emptied
    @test PathIntegralMonteCarlo.empty!(pool) === pool
    @test length(pool) == 0
end

# The ratio estimate reads the linearised series (a - R b)/⟨b⟩: with a constant denominator
# that is a/b itself, so mean, error and effective sample size are those of a over b.
# Chains whose samples are constant, (aᵢ, bᵢ) in chain i: the ratio is r = ā/b̄ and the spread of the means of the linearised
# series (a - r b)/b̄ is known by hand, so the replica error is √(Σ uᵢ²/(R (R - 1))) with uᵢ = (aᵢ - r bᵢ)/b̄.
@testset "The replica error of a ratio is the spread of the linearised chain means" begin
    as, bs = [1.0, 2.0, 3.0, 4.5], [2.0, 2.5, 3.0, 2.0]
    pool = Ratio()
    for (a, b) in zip(as, bs)
        acc = Ratio()
        for _ in 1:50
            push!(acc, a, b)
        end
        pool!(pool, acc)
    end
    R = length(as)
    r = sum(as) / sum(bs)
    u = (as .- r .* bs) ./ (sum(bs) / R)
    @test replica_error(pool) ≈ sqrt(sum(abs2, u) / (R * (R - 1))) rtol = 1.0e-12
    @test estimate(pool).mean ≈ r rtol = 1.0e-12
end

@testset "Ratio accumulator with a constant denominator" begin
    rng = Xoshiro(3)
    ratio, numerator = PathIntegralMonteCarlo.RatioAccumulator(), PathIntegralMonteCarlo.BinningAccumulator()
    x = 0.0
    for _ in 1:100_000
        x = 0.8 * x + randn(rng)
        push!(ratio, 1.0 + x, 4.0)
        push!(numerator, 1.0 + x)
    end
    r, a = estimate(ratio), estimate(numerator)
    @test r.mean ≈ a.mean / 4 rtol = 1.0e-12
    @test r.error ≈ a.error / 4 rtol = 1.0e-8
    @test r.effective_samples ≈ a.effective_samples rtol = 1.0e-8
end

# Independent white-noise numerator and denominator: every sample of a - R b is
# independent, so nearly every sample counts, and the error is the delta-method one.
@testset "Ratio accumulator of uncorrelated series" begin
    rng = Xoshiro(4)
    acc = PathIntegralMonteCarlo.RatioAccumulator()
    n = 100_000
    for _ in 1:n
        push!(acc, 1.0 + 0.5 * randn(rng), 2.0 + 0.3 * randn(rng))
    end
    R, err, n_eff = estimate(acc)
    @test R ≈ 0.5 atol = 5 * err
    @test err ≈ sqrt((0.5^2 + R^2 * 0.3^2) / n) / 2 rtol = 0.3
    @test 0.5 * n < n_eff <= n
end

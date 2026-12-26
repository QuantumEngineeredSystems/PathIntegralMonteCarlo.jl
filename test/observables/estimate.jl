using PathIntegralMonteCarlo, Test
using Random: Xoshiro, randn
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

const Binning = PathIntegralMonteCarlo.BinningAccumulator
const Ratio = PathIntegralMonteCarlo.RatioAccumulator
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
# failure probability of 1e-6 at a rate above the one measured on 600 series; a bound on a power count is the binomial
# quantile from below for a failure probability of 1e-6 at a rate below the one measured, so that no stream fails it.
@testset "Null rates of the scores" begin
    reps = 300
    # on a stationary plateau: one chain at two lengths that are not powers of two, 4, 16 and 64 pooled chains, chains of
    # unequal length, many short chains
    for (label, make) in (
            ("1 chain, n = 20000", rng -> binned(chain_series(rng, 20_000, 0.9))),
            ("1 chain, n = 32767", rng -> binned(chain_series(rng, 32_767, 0.0))),
            ("4 chains, n = 5003", rng -> pooled_chains(rng, fill(5_003, 4), 0.5)),
            ("4 chains, n = 4096, ϕ = 0.9", rng -> pooled_chains(rng, fill(4_096, 4), 0.9)),
            ("16 chains, n = 2503", rng -> pooled_chains(rng, fill(2_503, 16), 0.5)),
            ("64 chains, n = 1024", rng -> pooled_chains(rng, fill(1_024, 64), 0.5)),
            ("unequal chains, n and n/8", rng -> pooled_chains(rng, [8_192, 1_024, 1_024, 1_024], 0.5)),
            ("4096 chains, n = 64", rng -> pooled_chains(rng, fill(64, 4_096), 0.5)),
        )
        @test null_count(make, e -> e.slow_excess > 2.5, reps) <= binomial_bound(0.05, reps)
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

# A bias shared by independent chains of any correlation time, at the power measured in ADR 0140.
@testset "The chains are tested for a drift they share" begin
    reps = 60
    sd(ϕ) = 1 / sqrt(1 - ϕ^2)
    transient(ϕ, c) = (i, n) -> c * sd(ϕ) * exp(-i / (n / 10))
    ramp(ϕ, c) = (i, n) -> c * sd(ϕ) * (1 - i / n)
    function shared(rng, R, n, ϕ, drift)
        pool = Binning()
        foreach(_ -> pool!(pool, binned(chain_series(rng, n, ϕ) .+ [drift(i, n) for i in 1:n])), 1:R)
        return pool
    end
    for (label, make) in (
            ("4 chains, transient of 6 σ", rng -> shared(rng, 4, 4_096, 0.9, transient(0.9, 6.0))),
            ("16 chains, transient of 3 σ", rng -> shared(rng, 16, 2_048, 0.9, transient(0.9, 3.0))),
            ("16 chains, ramp of 3 σ", rng -> shared(rng, 16, 2_048, 0.9, ramp(0.9, 3.0))),
            ("64 chains, transient of 1.5 σ", rng -> shared(rng, 64, 1_024, 0.5, transient(0.5, 1.5))),
            # AR(1) of τ = 100 and a transient of 1 σ: the blocks of one chain cannot see it, the chains together do
            ("16 chains of τ = 100, transient of 1 σ", rng -> shared(rng, 16, 20_000, exp(-1 / 100), transient(exp(-1 / 100), 1.0))),
        )
        @test null_count(make, e -> !e.plateau, reps) >= binomial_floor(0.97, reps)
        @test null_count(make, e -> e.chains == 0, reps) == 0
    end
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

@testset "Scores equal their definition on constructed series" begin
    # R chains of a period-2 series ±1 about piecewise constant means: a block of 2 or more samples holds nothing but its mean
    n, N = 2_048, 4 * 2_048
    period2(offsets) = [(-1)^i + offsets[1 + (i - 1) * length(offsets) ÷ n] for i in 1:n]
    function pooled_offsets(offsets)
        pool = Binning()
        foreach(o -> pool!(pool, binned(period2(o))), offsets)
        return pool
    end
    # the score of the differences d of two block means over the chains: Student's t with R - 1 degrees of freedom as a normal score
    function drift_score(d)
        m = length(d)
        t = sum(d) / m / sqrt(var(d) / m)
        return sqrt((m - 1 - 0.5) * log1p(t^2 / (m - 1)))
    end
    # offsets that are multiples of 1/64, so that every block mean is exact and an unscattered difference is exactly 0
    R = 6
    δ = [-3, -1, 1, 3, -2, 2] ./ 64
    a, b, z = 0.125 .+ δ, 0.75 .* δ, 0.125 .+ δ
    # a step to a_c in the second half: the two halves differ by -a_c, the quarters of the first half do not differ
    top = drift_score(-a)
    @test top > 2.5
    e = estimate(pooled_offsets([[0.0, a[c]] for c in 1:R]))
    @test e.chains == R
    @test e.slow_excess ≈ top rtol = 1.0e-8
    # the level of the quarters and the level of the halves are both read, the larger is the score: quarters (a, b, 0, 0)
    # give the halves (a + b)/2 and the quarters a - b
    pairs = [[a[c], b[c], 0.0, 0.0] for c in 1:R]
    e = estimate(pooled_offsets(pairs))
    halves, quarters = drift_score((a .+ b) ./ 2), drift_score(a .- b)
    @test halves != quarters
    @test e.slow_excess ≈ max(halves, quarters) rtol = 1.0e-8
    # the quarters score higher than the halves here, so a rule that read the halves alone would score lower
    @test quarters > halves
    # the third level (eighths) is not read: offsets (z, -z, 0, 0, 0, 0, 0, 0) leave the halves and the quarters level
    e = estimate(pooled_offsets([[z[c], -z[c], 0, 0, 0, 0, 0, 0] for c in 1:R]))
    @test drift_score(2 .* z) > 2.5
    @test e.slow_excess == 0
    # chains of unequal length: a chain with only one block at a level is not read at that level, and the levels are those of the longest chain
    shortened = pooled_offsets([[0.0, a[c]] for c in 1:4])
    pool!(shortened, binned(period2([0.0])[1:1024]))
    @test estimate(shortened).slow_excess ≈ drift_score(-a[1:4]) rtol = 1.0e-8
    # the ratio of a series over a constant is read as the series over it
    ratio = Ratio()
    for c in 1:R
        chain = Ratio()
        foreach(x -> push!(chain, x, 2.0), period2([0.0, a[c]]))
        pool!(ratio, chain)
    end
    @test estimate(ratio).slow_excess ≈ top rtol = 1.0e-8
    # chains that do not scatter have no t: identical steps are `Inf`, no step is 0
    @test estimate(pooled_offsets(fill([0.0, 0.5], 4))).slow_excess == Inf
    @test estimate(pooled_offsets(fill([0.0, 0.0], 4))).slow_excess == 0
    # fewer than 4 chains: the coarse levels of the blocks of the pool are tested, the drift of 3 chains is not
    @test estimate(pooled_offsets([[0.0, a[c]] for c in 1:3])).chains == 0
    # the spread of the chain means is the error when it is larger than the blocked error, and the blocked error is not lowered by it
    offsets = [0.04, -0.02, 0.0, -0.02]
    pool = pooled_offsets([[o] for o in offsets])
    T = n * sum(abs2, offsets .- sum(offsets) / 4)
    @test replica_error(pool) ≈ sqrt(T / (3 * N)) rtol = 1.0e-10
    @test estimate(pool).error ≈ max(replica_error(pool), estimate(binned(vcat(period2.([[o] for o in offsets])...))).error) rtol = 1.0e-9
    wide = pooled_offsets([[1.7o] for o in offsets])
    @test estimate(wide).error ≈ replica_error(wide) rtol = 1.0e-12
    @test estimate(wide).chains == 4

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
    # chains of one sample have no blocks to compare: they count as chains of the spread of their means and are not read for a drift
    short = Binning()
    foreach(n -> pool!(short, binned(chain_series(rng, n, 0.5))), (4_000, 1, 4_000, 4_000))
    e = estimate(short)
    @test e.chains == 4
    @test e.slow_excess == 0
    # a pool of pools is the pool of all chains
    halves = [pooled_chains(rng, fill(4_000, 2), 0.5) for _ in 1:2]
    pool = Binning()
    foreach(h -> pool!(pool, h), halves)
    @test estimate(pool).chains == 4
    # an accumulator is not pooled into itself, which would double its chains
    @test_throws ArgumentError pool!(pool, pool)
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

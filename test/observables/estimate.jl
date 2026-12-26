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

# A mode slower than the longest block the error admits lowers the error and n_eff together, so
# only the levels of 2 to 31 blocks can show it (`estimate`). Each series below has 2^15
# samples; the stationary one is accepted, and a step, a ramp, an exponential transient and
# a fluctuation as slow as a tenth of the run are not, from their `slow_excess` or n_eff.
@testset "Slow modes and drifts are not on a plateau" begin
    n = 2^15
    function estimated(f)
        rng = Xoshiro(1)
        acc = PathIntegralMonteCarlo.BinningAccumulator()
        x = 0.0
        for i in 1:n
            x = f(i, x, rng)
            push!(acc, x)
        end
        return estimate(acc)
    end
    stationary = estimated((i, x, rng) -> 0.9x + randn(rng))
    @test stationary.plateau && stationary.slow_excess <= 2.5
    transient = estimated((i, x, rng) -> randn(rng) + 2exp(-i / (n / 10)))
    ramp = estimated((i, x, rng) -> randn(rng) + i / n)
    step = estimated((i, x, rng) -> randn(rng) + (i > n ÷ 2 ? 0.5 : 0.0))
    for e in (transient, ramp, step)
        @test e.effective_samples >= 200    # the error alone reads as healthy
        @test e.slow_excess > 2.5
        @test !e.plateau
    end
    slow = estimated((i, x, rng) -> exp(-10 / n) * x + randn(rng))
    @test slow.effective_samples < 200
    @test !slow.plateau
end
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

# Pool chains of the lengths `ns` (chain numbers 1, 2, ...), each as `calls` successive parts.
function pooled_chains(rng, ns, ϕ; shifts = zeros(length(ns)), calls = 1, series = chain_series)
    pool = Binning()
    for (c, n) in enumerate(ns)
        xs = series(rng, n, ϕ, shifts[c])
        for part in Iterators.partition(xs, cld(n, calls))
            pool!(pool, binned(part), c)
        end
    end
    return pool
end

# Number of times `hit(estimate)` holds over `reps` series, with a 99.99% binomial upper bound on a null rate p.
function null_count(make, hit, reps)
    rng = Xoshiro(2024)
    return count(_ -> hit(estimate(make(rng))), 1:reps)
end
binomial_bound(p, reps) = ceil(Int, reps * p + 4 * sqrt(reps * p * (1 - p)) + 1)

@testset "Null rates of the scores" begin
    reps = 300
    # on a stationary plateau: single chain at two lengths that are not powers of two, 4 and 16 pooled chains
    for (label, make) in (
            ("1 chain, n = 20000", rng -> binned(chain_series(rng, 20_000, 0.9))),
            ("1 chain, n = 32767", rng -> binned(chain_series(rng, 32_767, 0.0))),
            ("4 chains, n = 5003", rng -> pooled_chains(rng, fill(5_003, 4), 0.9)),
            ("16 chains, n = 1301", rng -> pooled_chains(rng, fill(1_301, 16), 0.5)),
            ("unequal chains, n and n/8", rng -> pooled_chains(rng, [8_192, 1_024, 1_024, 1_024], 0.5)),
        )
        # expected rate below 1%
        @test null_count(make, e -> e.slow_excess > 2.5, reps) <= binomial_bound(0.01, reps)
        @test null_count(make, e -> e.replica_excess > 2.5, reps) <= binomial_bound(0.01, reps)
        @test null_count(make, e -> e.plateau, reps) >= reps - binomial_bound(0.02, reps)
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
            pool!(pool, acc, c)
        end
        return pool
    end
    @test null_count(ratio_pool, e -> e.replica_excess > 2.5, reps) <= binomial_bound(0.01, reps)
    @test null_count(ratio_pool, e -> e.chains == 4 && e.plateau, reps) >= reps - binomial_bound(0.02, reps)
end

@testset "Scores see what they test" begin
    reps = 100
    # slow modes: a single chain of AR(1) τ = 1000 over 2^15 samples is not on a plateau, nor are 4 pooled chains
    @test null_count(rng -> binned(chain_series(rng, 2^15, exp(-1 / 1000))), e -> !e.plateau, reps) == reps
    @test null_count(rng -> pooled_chains(rng, fill(2^13, 4), exp(-1 / 1000)), e -> !e.plateau, reps) == reps
    # chains that disagree: the between-chain score flags them and the error follows the spread of the means
    rng = Xoshiro(5)
    shifts = 0.3 * randn(rng, 8)
    data = [chain_series(rng, 4_000, 0.5, shifts[c]) for c in 1:8]
    apart = Binning()
    foreach(c -> pool!(apart, binned(data[c]), c), 1:8)
    e = estimate(apart)
    @test e.chains == 8
    @test e.replica_excess > 2.5
    @test !e.plateau
    @test e.error ≈ replica_error(apart) rtol = 1.0e-12
    # the effective samples follow the error that is reported: n_eff · error² is the variance of the samples
    @test e.effective_samples * e.error^2 ≈ var(vcat(data...)) rtol = 1.0e-9
    # with agreeing chains the score is quiet and the pooled error is the blocked error
    agree = estimate(pooled_chains(Xoshiro(6), fill(4_000, 8), 0.5))
    @test agree.replica_excess <= 2.5 && agree.plateau
    @test agree.error < 1.3 * replica_error(pooled_chains(Xoshiro(6), fill(4_000, 8), 0.5))
    # a drift is flagged by the coarse levels
    @test !estimate(binned(chain_series(Xoshiro(7), 2^15, 0.5, 0.0) .+ range(0, 0.5; length = 2^15))).plateau
end

# Wilson-Hilferty normal score of a χ²(ν)/ν variable q, written out for the expected values below.
wilson_hilferty(q, ν) = (cbrt(q) - (1 - 2 / (9ν))) / sqrt(2 / (9ν))

@testset "Scores equal their definition on constructed series" begin
    # R chains of a period-2 series ±1 about different means: blocks of 2 or more samples hold nothing but the means,
    # so the reference variance per sample is that of level 1, N/(N - R) with N = R n, and T = n Σ (oᵢ - ō)²
    n, offsets = 2_048, [0.04, -0.02, 0.0, -0.02]
    R, N = length(offsets), 4 * n
    pool = Binning()
    for c in 1:R
        pool!(pool, binned([o + (-1)^i for (o, i) in zip(fill(offsets[c], n), 1:n)]), c)
    end
    T = n * sum(abs2, offsets .- sum(offsets) / R)
    q = T / ((R - 1) * N / (N - R))
    e = estimate(pool)
    @test e.chains == R
    @test 0 < wilson_hilferty(q, R - 1) < 2.5
    @test e.replica_excess ≈ wilson_hilferty(q, R - 1) rtol = 1.0e-8
    @test e.replica_excess <= 2.5
    # the level of one block per chain (4 blocks) is not one of the levels read: it would score above 0
    @test e.slow_excess == 0
    # the spread is not the error while the score is quiet: the error stays the blocked error of the blocks
    @test e.error < replica_error(pool)
    @test replica_error(pool) ≈ sqrt(T / ((R - 1) * N)) rtol = 1.0e-10
    # chains in a seeded run: the pooled error is that of the blocks, as of the concatenated series
    chains = [chain_series(Xoshiro(30 + c), 4_096, 0.5) for c in 1:8]
    quiet = Binning()
    foreach(c -> pool!(quiet, binned(chains[c]), c), 1:8)
    eq = estimate(quiet)
    @test eq.replica_excess <= 2.5
    @test replica_error(quiet) > eq.error
    @test eq.error ≈ estimate(binned(vcat(chains...))).error rtol = 1.0e-9
    # a spread that the score flags but that leaves the effective samples above the floor
    flagged = Binning()
    data = [chain_series(Xoshiro(50 + c), 4_000, 0.0, 0.03 * randn(Xoshiro(60 + c))) for c in 1:8]
    foreach(c -> pool!(flagged, binned(data[c]), c), 1:8)
    ef = estimate(flagged)
    @test ef.replica_excess > 2.5
    @test ef.effective_samples >= 200 && ef.slow_excess <= 2.5
    @test !ef.plateau

    # slow levels of identical chains, each half at 0 and half at A: every level of 2R to 32R - 1 blocks has half its
    # blocks at A, and the reference is the level of 32R blocks
    function expected_slow(R, n, A)
        variance(K) = K * A^2 / (4 * (K - 1))
        squared(K) = variance(K) * (R * n / K) / (R * n)
        return maximum(wilson_hilferty(squared(K) / squared(32R), min(K - 1, 31)) for K in R * 2 .^ (1:4))
    end
    for R in (1, 4, 16)
        n = 2^12
        chain = [(-1.0)^i + (i > n ÷ 2 ? 0.5 : 0.0) for i in 1:n]
        pool = Binning()
        foreach(c -> pool!(pool, binned(chain), c), 1:R)
        @test estimate(pool).slow_excess ≈ expected_slow(R, n, 0.5) rtol = 1.0e-8
    end
    # a square wave of period n/8 on the same series: only the level of 16R blocks of n/16 samples sees it among the levels read,
    # against the level of 32R blocks, and the degrees of freedom of a level of 16R blocks are capped at 31
    for R in (1, 4)
        n, A = 2^12, 0.5
        chain = [(-1.0)^i + (A * ((i - 1) ÷ (n ÷ 16) % 2)) for i in 1:n]
        pool = Binning()
        foreach(c -> pool!(pool, binned(chain), c), 1:R)
        variance(K) = K * A^2 / (4 * (K - 1))
        q = variance(16R) * (n / 16) / (variance(32R) * (n / 32))
        @test estimate(pool).slow_excess ≈ max(0, wilson_hilferty(q, min(16R - 1, 31))) rtol = 1.0e-8
    end
end

@testset "The effective samples floor and the missing test" begin
    # between 100 and 200 effective samples is not a plateau
    rng = Xoshiro(12)
    es = [estimate(binned(chain_series(rng, 15_000, 0.98))) for _ in 1:60]
    between = filter(e -> 100 <= e.effective_samples < 200, es)
    @test length(between) >= 5
    @test !any(e -> e.plateau, between)
    # 64 chains of 31 samples: too short for a reference, however many samples all of them hold
    e = estimate(pooled_chains(rng, fill(31, 64), 0.0))
    @test e.effective_samples >= 200
    @test e.chains == 0
    @test !e.plateau
end

@testset "The between-chain test reports whether it ran" begin
    rng = Xoshiro(8)
    for R in (1, 2, 3)
        @test estimate(pooled_chains(rng, fill(4_000, R), 0.5; shifts = fill(5.0, R) .* randn(rng, R))).chains == 0
    end
    @test estimate(pooled_chains(rng, fill(4_000, 4), 0.5)).chains == 4
    @test estimate(pooled_chains(rng, fill(4_000, 5), 0.5)).chains == 5
    # frozen chains: no fluctuation, a spread of the means: the test fails them
    frozen = Binning()
    for (c, v) in enumerate((1.0, 2.0, 3.0, 4.0))
        pool!(frozen, binned(fill(v, 2_000)), c)
    end
    e = estimate(frozen)
    @test e.chains == 4
    @test e.replica_excess == Inf
    @test !e.plateau
    # an unspread constant is not a failure of the test
    e = estimate(pooled_chains(rng, fill(2_000, 4), 0.0; series = (rng, n, ϕ, s) -> fill(1.0, n)))
    @test e.replica_excess == 0
    # a chain of one sample has no error of its own: the test does not run, and the pool is not on a plateau
    short = Binning()
    for c in 1:4
        pool!(short, binned(chain_series(rng, c == 2 ? 1 : 4_000, 0.5)), c)
    end
    e = estimate(short)
    @test e.chains == 4
    short = pooled_chains(rng, [30, 30, 30, 30], 0.5)
    e = estimate(short)
    @test e.chains == 0
    @test !e.plateau
end

@testset "Repeated parts of the same chains are the same chains" begin
    # the chains are the parts of the between-chain test, however many times they are pooled
    for ϕ in (0.0, exp(-1 / 100))
        once = pooled_chains(Xoshiro(9), fill(8_000, 4), ϕ)
        many = pooled_chains(Xoshiro(9), fill(8_000, 4), ϕ; calls = 10)
        eo, em = estimate(once), estimate(many)
        @test em.chains == eo.chains == 4
        @test replica_error(many) ≈ replica_error(once) rtol = 1.0e-9
        @test em.mean ≈ eo.mean rtol = 1.0e-9
        @test em.replica_excess ≈ eo.replica_excess atol = 0.6
        @test em.plateau == eo.plateau
        @test em.error ≈ eo.error rtol = 0.15
    end
    # many calls over autocorrelated chains stay quiet at the null
    @test null_count(rng -> pooled_chains(rng, fill(20_000, 4), exp(-1 / 100); calls = 10), e -> e.replica_excess > 2.5, 200) <=
        binomial_bound(0.03, 200)
    # pooling without chain numbers adds new chains: a pool of pools is the pool of all chains
    rng = Xoshiro(10)
    halves = [pooled_chains(rng, fill(2_000, 2), 0.5) for _ in 1:2]
    pool = Binning()
    foreach(h -> pool!(pool, h), halves)
    @test estimate(pool).chains == 4
end


# The ratio estimate reads the linearised series (a - R b)/⟨b⟩: with a constant denominator
# that is a/b itself, so mean, error and effective sample size are those of a over b.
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
    @test keys(r) == (:mean, :error, :effective_samples, :slow_excess, :chains, :replica_excess, :plateau)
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

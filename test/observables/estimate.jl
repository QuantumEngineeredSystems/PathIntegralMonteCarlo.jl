using PathIntegralMonteCarlo, Test
using Random: Xoshiro, randn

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

# Independent chains pooled: with at least 4, the spread of the chain means is tested against the
# errors the chains report (`replica_excess`, 0 below 4 chains and for one chain), and when they
# disagree the error is not smaller than the spread of the means supports.
@testset "Pooled chains: between-chain score" begin
    n = 2^14
    function pooled(chains, offset; seed = 1)
        rng = Xoshiro(seed)
        pool = PathIntegralMonteCarlo.BinningAccumulator()
        for c in 1:chains
            acc = PathIntegralMonteCarlo.BinningAccumulator()
            x, shift = 0.0, offset * randn(rng)
            for _ in 1:n
                x = 0.9x + randn(rng)
                push!(acc, x + shift)
            end
            PathIntegralMonteCarlo.pool!(pool, acc)
        end
        return pool
    end
    single = estimate(pooled(1, 0.0))
    @test single.replica_excess == 0
    @test estimate(pooled(3, 5.0)).replica_excess == 0     # fewer than 4 chains
    same = pooled(8, 0.0)
    @test estimate(same).replica_excess <= 2.5
    # chains whose means differ by far more than their errors
    apart = pooled(8, 1.0)
    e = estimate(apart)
    @test e.replica_excess > 2.5
    @test !e.plateau
    @test e.error >= replica_error(apart)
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

# Are the error bars of `distribution` right? Every point of a histogram or profile is a
# ratio of two averages, and its error is that of the ratio from batch means over 32 to 63
# blocks (`HistogramAccumulator`). The points of one histogram are correlated, so each
# replica contributes the pull (value - exact)/error of one point only, chosen by the
# replica's index before anything is sampled: the pulls of different replicas are independent,
# and their mean and mean square are tested as in test/observables/calibration.jl. The
# accumulator is tested on correlated series with exact bin probabilities, the observables on
# chains with exact finite-M references. Errors that ignore the autocorrelation are too small,
# and the same test rejects them.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HistogramAccumulator, add_numerator!, add_denominator!, end_sample!, jackknife, observe!, pool!
using LinearAlgebra: diag
using Random: Xoshiro, randn, rand
using SpecialFunctions: erf
include(joinpath(@__DIR__, "..", "helpers", "distributions.jl"))
include(joinpath(@__DIR__, "..", "helpers", "worm_references.jl"))
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

@testset "HistogramAccumulator contract" begin
    @test_throws ArgumentError HistogramAccumulator(0)
    @test_throws ArgumentError HistogramAccumulator(4; denominators = 2)
    acc = HistogramAccumulator(3)
    @test_throws ArgumentError estimate(acc)
    add_numerator!(acc, 1, 2.0)
    add_denominator!(acc, 1, 1.0)
    end_sample!(acc)
    @test_throws ArgumentError estimate(acc)       # one sample
    @test_throws BoundsError add_numerator!(acc, 4, 1.0)
    # a shared denominator that sums to zero leaves no point defined
    empty = HistogramAccumulator(2)
    foreach(_ -> end_sample!(empty), 1:10)
    @test_throws ArgumentError estimate(empty)
    # every sample of the run counts in the mean, through every merge of the blocks, and a
    # series without fluctuations has error zero
    acc = HistogramAccumulator(2)
    for t in 1:1000
        add_numerator!(acc, 1, 3.0)
        add_numerator!(acc, 2, Float64(t))
        add_denominator!(acc, 1, 2.0)
        end_sample!(acc)
    end
    @test length(acc) == 1000
    e = estimate(acc)
    @test keys(e) == (:mean, :error, :slow_excess, :chains, :plateau)
    @test e.mean ≈ [1.5, 1001 / 4] rtol = 1.0e-14
    @test e.error[1] == 0
    @test e.error[2] > 0
    # with a denominator per point, a point no sample reached has value and error zero
    acc = HistogramAccumulator(2; denominators = 2)
    for t in 1:100
        add_numerator!(acc, 1, Float64(t))
        add_denominator!(acc, 1, 1.0)
        end_sample!(acc)
    end
    e = estimate(acc)
    @test e.mean ≈ [50.5, 0.0] && e.error[2] == 0
    # the mean and the error rest on the same samples: a point reached only in the block
    # being filled, here the last 10 of 10001 samples, is not resolved by the run
    acc = HistogramAccumulator(2)
    n = 10_001
    for t in 1:n
        add_numerator!(acc, 1, 1.0)
        t > n - 10 && add_numerator!(acc, 2, 1.0)
        add_denominator!(acc, 1, 1.0)
        end_sample!(acc)
    end
    e = estimate(acc)
    @test e.mean ≈ [1.0, 10 / n] rtol = 1.0e-14
    @test e.error[1] == 0
    @test e.error[2] > e.mean[2]
    # a histogram holds at most 10⁶ points, and a grid is refused before its size overflows
    @test_throws ArgumentError HistogramAccumulator(10^6 + 1)
    s = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(2.0); dim = 3), seed = 1)
    @test_throws ArgumentError Density(s; nbins = 101)
    @test_throws ArgumentError WindingSuperfluidFraction(s, Cells(101))
    @test_throws ArgumentError Density(s; nbins = typemax(Int) ÷ 2)
end

# The tests of `estimate` read from the blocks of a histogram (ADR 0147). With 4 or more pooled chains the error of a point
# is at least the scatter of its chain means, computed here from the chain sums by hand; chains stuck at different values
# are flagged; a step in the middle of one run is a slow mode of its blocks; a state file keeps the chains. The projections
# of the histogram add the drift test of the chains and the floor of effective samples of a scalar.
@testset "Tests of a histogram estimate" begin
    # chain c of n samples: point 1 a 0/1 event of probability p + offset, point 2 a normal variable shifted by offset,
    # over a denominator of 1/2 a sample, so that the means of the linearised series differ from those of the samples
    function run(stream, n; offset = 0.0, step = 0.0)
        h, rng = HistogramAccumulator(2; stream), Xoshiro(stream)
        for t in 1:n
            shift = offset + (t > n ÷ 2 ? step : 0.0)
            add_numerator!(h, 1, Float64(rand(rng) < 0.3 + shift))
            add_numerator!(h, 2, randn(rng) + 10 * shift)
            add_denominator!(h, 1, 0.5)
            end_sample!(h)
        end
        return h
    end
    single = estimate(run(1, 20_000))
    @test keys(single) == (:mean, :error, :slow_excess, :chains, :plateau)
    @test single.chains == 0 && single.plateau
    # the floor counts read samples, one in 64 for two points: 10⁴ samples give 156 of them, and 100 give one, which
    # tells nothing; a histogram that never changes is exact and passes
    @test !estimate(run(1, 10_000)).plateau && !estimate(run(1, 100)).plateau
    constant = HistogramAccumulator(2)
    foreach(_ -> (add_numerator!(constant, 1, 0.5); add_denominator!(constant, 1, 1.0); end_sample!(constant)), 1:200)
    @test estimate(constant).error == [0.0, 0.0] && estimate(constant).plateau
    # a step of 0.2 in the event probability and 2 standard deviations in the variable halfway; the level of two blocks
    # has one degree of freedom and the plateau holds the step, so the score of one run stays moderate (3.9 here, null
    # runs of this length 0 to 1.8 over 20 seeds; the fixed seeds make both checks deterministic)
    stepped = estimate(run(2, 5_000; step = 0.2))
    @test stepped.slow_excess > 2.5 && !stepped.plateau
    # three chains are not read against each other
    three = foldl(pool!, (run(4, 3_000), run(5, 3_000)); init = run(3, 3_000))
    @test estimate(three).chains == 0
    # four chains of unequal length stuck at offsets far apart
    offsets, lengths = (0.0, 0.1, -0.1, 0.2), (3_000, 2_000, 4_000, 1_000)
    parts = [run(10 + c, lengths[c]; offset = offsets[c]) for c in 1:4]
    stuck = foldl(pool!, parts[2:end]; init = run(10 + 1, lengths[1]; offset = offsets[1]))
    e = estimate(stuck)
    # the drift test of the projections, as of a scalar, reads the levels that 4 chains reach and that hold half the
    # samples, which these lengths do not have
    @test e.chains == 0 && !e.plateau && e.slow_excess > 2.5
    N = sum(lengths)
    for i in 1:2
        means = [estimate(part).mean[i] for part in parts]
        T = sum(lengths .* (means .- e.mean[i]) .^ 2)
        @test e.error[i] ≈ sqrt(T / (3 * N)) rtol = 1.0e-10
    end
    # the jackknife of the ratios reads the same chain means, from the values of f without each chain
    @test jackknife(R -> R, stuck).error ≈ e.error rtol = 1.0e-10
    # agreeing chains keep the blocked error where it is the larger, and pass
    agreeing = foldl(pool!, [run(20 + c, 4_000) for c in 2:8]; init = run(21, 4_000))
    a = estimate(agreeing)
    @test a.chains == 8 && a.plateau
    # a transient that 4 chains share, in a distribution with the slow mode of an AR(1) shift of correlation time τ: the
    # shared transient fails the drift test of the projections, and one chain at τ = 100 fails the floor
    function shifted(stream, n; τ = 1.0, transient = 0.0)
        h, rng = HistogramAccumulator(8; stream), Xoshiro(stream)
        a, x = 1 - 1 / τ, randn(rng)
        for t in 1:n
            x = a * x + sqrt(1 - a^2) * randn(rng)
            s = x + transient * exp(-t / (n / 10))
            foreach(i -> add_numerator!(h, i, exp(-(i - 4.5 - s)^2 / 4)), 1:8)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    shared = estimate(foldl(pool!, [shifted(30 + c, 20_000; transient = 3.0) for c in 2:4]; init = shifted(31, 20_000; transient = 3.0)))
    @test shared.chains == 4 && shared.slow_excess > 2.5 && !shared.plateau
    # the same transient of one standard deviation in 16 chains of τ = 100: their added blocks score 2.3 here, and the drift
    # test of the projection flags it
    slower = estimate(foldl(pool!, [shifted(300 + c, 20_000; τ = 100.0, transient = 1.0) for c in 2:16]; init = shifted(301, 20_000; τ = 100.0, transient = 1.0)))
    @test slower.chains == 16 && slower.slow_excess > 2.5 && !slower.plateau
    slow = estimate(shifted(40, 20_000; τ = 100.0))
    @test slow.slow_excess <= 2.5 && !slow.plateau
    @test estimate(shifted(41, 20_000)).plateau
    # a slow mode that only one projection sees (exactly orthogonal to the others on 8 points): the first moment, or the
    # alternating sum; one chain of τ = 300 fails the floor of that projection (none of 8 seeds passes, 7 and 8 of 8 do
    # without it)
    function moded(v, stream, n; τ = 300.0)
        h, rng = HistogramAccumulator(8; stream), Xoshiro(stream)
        a, x = 1 - 1 / τ, randn(rng)
        for t in 1:n
            x = a * x + sqrt(1 - a^2) * randn(rng)
            foreach(i -> add_numerator!(h, i, 1.0 + randn(rng) + 0.5 * x * v[i]), 1:8)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    for v in ([-48, -61, -19, -7, 18, 13, 49, 55] ./ 61, [-168, 323, -139, 77, -198, 205, -191, 91] ./ 323)
        @test !any(seed -> estimate(moded(v, seed, 20_000)).plateau, 1:4)
    end
    # a slow tilt on a 4 × 4 grid that only the mixed moment of the two axes sees (orthogonal to the total, the moments
    # along each axis and both signed sums): one chain of τ = 300 fails its floor
    tilted = [2, 1, -1, -2, 1, 0, 0, -1, -1, 0, 0, 1, -2, -1, 1, 2] ./ 2
    function tilting(stream; τ = 300.0)
        h, rng = HistogramAccumulator((4, 4); stream), Xoshiro(stream)
        a, x = 1 - 1 / τ, randn(rng)
        for t in 1:20_000
            x = a * x + sqrt(1 - a^2) * randn(rng)
            foreach(i -> add_numerator!(h, i, 1.0 + randn(rng) + 0.5 * x * tilted[i]), 1:16)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    @test !any(seed -> estimate(tilting(seed)).plateau, 1:4)
    # a chain pooled into an empty histogram, and continued, reads the samples one run of it reads: a constant histogram of
    # twice the stride of the reads passes with its two read samples, also when it is pooled after 100 samples
    function constant(pooled_at)
        h = HistogramAccumulator(1; stream = 63)
        for t in 1:128
            t == pooled_at && (h = pool!(HistogramAccumulator(1; stream = 63), h))
            add_numerator!(h, 1, 1.0)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return estimate(h)
    end
    @test constant(0).plateau && constant(101).plateau
    # one point fluctuating about a large mean, an AR(1) series of τ = 100 on 10¹²: its projections are kept by the
    # rounding of their sums, not dropped as a fraction of the mean, so the floor fails as it does without the offset,
    # and white noise on the same mean passes, tested by its projections
    function offset_series(offset, stream; τ = 100)
        h, rng = HistogramAccumulator(1; stream), Xoshiro(stream)
        a, x = 1 - 1 / τ, randn(rng)
        for t in 1:20_000
            x = a * x + sqrt(1 - a^2) * randn(rng)
            add_numerator!(h, 1, offset + x)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    far, near = estimate(offset_series(1.0e12, 60)), estimate(offset_series(0.0, 60))
    @test !far.plateau && !near.plateau && isapprox(far.slow_excess, near.slow_excess; rtol = 1.0e-2)
    @test estimate(offset_series(1.0e12, 61; τ = 1)).plateau
    # eight chains stuck at offsets of 12 standard errors along a direction that every projection is blind to: the F test of
    # the scatter of the point means fails, where the blocks, added across the chains, and the drift tests see nothing
    w = [0, -1, 2, 0, -2, 1, 0, 0]
    function along(stream, offset)
        h, rng = HistogramAccumulator(8; stream), Xoshiro(stream)
        for t in 1:4_000
            foreach(i -> add_numerator!(h, i, 1.0 + randn(rng) + offset * w[i]), 1:8)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    apart = estimate(foldl(pool!, [along(50 + c, 0.1 * (c % 3 - 1)) for c in 2:8]; init = along(51, 0.0)))
    @test apart.chains == 8 && apart.slow_excess > 2.5 && !apart.plateau
    # points that move along w alone, by whole numbers, so that every projection is exactly zero: they fluctuate, nothing
    # tests the chains, and the estimate fails however the points score
    blind, rng = HistogramAccumulator(8), Xoshiro(70)
    for t in 1:20_000
        x = Float64(rand(rng, -3:3))
        foreach(i -> add_numerator!(blind, i, x * w[i]), 1:8)
        add_denominator!(blind, 1, 1.0)
        end_sample!(blind)
    end
    @test maximum(estimate(blind).error) > 0 && !estimate(blind).plateau
    # probabilities normalised in every sample: their sum is 1 to rounding, a projection that does not fluctuate and is
    # left out; scored, its rounding gives these two pools an infinite score
    function normalised(stream)
        h, rng = HistogramAccumulator(8; stream), Xoshiro(stream)
        w = zeros(8)
        for t in 1:5_000
            w .= rand(rng, 8) .* 10.0^rand(rng, -3:3)
            foreach(i -> add_numerator!(h, i, w[i] / sum(w)), 1:8)
            add_denominator!(h, 1, 1.0)
            end_sample!(h)
        end
        return h
    end
    for s in (10, 17)
        @test estimate(foldl(pool!, [normalised(100s + c) for c in 2:4]; init = normalised(100s + 1))).plateau
    end
    # a pool is one chain per stream, and pooling a stream twice is refused
    @test_throws ArgumentError pool!(agreeing, run(21, 100))
    # a state file holds the chains: the estimate read back is the same
    mktempdir() do dir
        path = joinpath(dir, "h.bin")
        save_state(path, (stuck,))
        back = (HistogramAccumulator(2),)
        open(io -> read_observables!(io, back), path, "r")
        @test isequal(estimate(back[1]), e)
        # a file cut short in the projections, after the blocks, leaves the histogram as it was
        bytes = read(path)
        write(path, bytes[1:(end - 200)])
        empty = (HistogramAccumulator(2),)
        @test_throws ArgumentError open(io -> read_observables!(io, empty), path, "r")
        @test length(empty[1]) == 0
    end
end

@testset "Histogram covariance" begin
    acc = HistogramAccumulator(2)
    for (a, b) in ((1.0, 4.0), (2.0, 3.0), (3.0, 2.0), (4.0, 1.0))
        add_numerator!(acc, 1, a)
        add_numerator!(acc, 2, b)
        add_denominator!(acc, 1, 1.0)
        end_sample!(acc)
    end
    C = covariance(acc; points = [2, 1])
    @test C ≈ [5 / 12 -5 / 12; -5 / 12 5 / 12]
    @test C == transpose(C)
    @test diag(C) ≈ estimate(acc).error[[2, 1]] .^ 2
    @test_throws BoundsError covariance(acc; points = [3])

    acc = HistogramAccumulator(2; denominators = 2)
    for t in 1:11
        add_numerator!(acc, 1, Float64(t + isodd(t)))
        add_numerator!(acc, 2, Float64(2t - isodd(t)))
        add_denominator!(acc, 1, Float64(t))
        add_denominator!(acc, 2, Float64(2t))
        end_sample!(acc)
    end
    C = covariance(acc; points = [1, 2])
    @test diag(C) ≈ estimate(acc).error .^ 2
    @test C ≈ transpose(C)

    s = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(2.0); dim = 2), seed = 2)
    d = Density(s; nbins = 2)
    observe!(d, s)
    observe!(d, s)
    C = covariance(d; points = [1, 4])
    @test size(C) == (2, 2)
    @test diag(C) ≈ distribution(d).error[[1, 4]] .^ 2
end

# The points of `covariance` are the linear indices of `distribution(o).mean`, whatever the
# shape or storage of the distribution: the two worm workloads hold the matrices of
# GreensFunction and of RegionDensityMatrix, which is stored packed, in shells and in cells.
@testset "Covariance reads the points of the distribution: $(nameof(build))" for build in (WORKLOADS.worm_N4_M16, WORKLOADS.worm_free_N4_M8)
    s, moves, observables = build()
    measure!(s, moves, observables; steps = 3_000)
    for o in observables
        hasmethod(covariance, Tuple{typeof(o)}) && sample_count(o) > 1 || continue
        (; error) = distribution(o)
        points = unique([1, length(error), (length(error) + 1) ÷ 2, min(2, length(error))])
        C = covariance(o; points)
        @test C == transpose(C)
        @test diag(C) ≈ vec(error)[points] .^ 2
    end
end

# The default grid of Density holds at most 10⁴ points, whatever the dimension, so that its 64
# block histograms stay small; an explicit nbins is used as given.
@testset "Density bounds its default grid, $(dim)D" for (dim, nbins) in ((1, 100), (2, 100), (3, 21))
    s = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(2.0); dim), seed = 1)
    d, explicit = Density(s), Density(s; nbins = 4)
    foreach(_ -> (observe!(d, s); observe!(explicit, s)), 1:2)
    @test length(distribution(d).axis) == nbins
    @test length(distribution(d).mean) == nbins^dim <= 10^4
    @test length(distribution(explicit).mean) == 4^dim
end

# White noise: the block means are independent at every block length, so the error of the
# mean of n samples is σ/√n up to the scatter of 32 to 63 block variances.
@testset "HistogramAccumulator of white noise" begin
    rng = Xoshiro(5)
    acc = HistogramAccumulator(1)
    n = 100_000
    for _ in 1:n
        add_numerator!(acc, 1, 1.0 + randn(rng))
        add_denominator!(acc, 1, 2.0)
        end_sample!(acc)
    end
    e = estimate(acc)
    @test only(e.error) ≈ 1 / (2 * sqrt(n)) rtol = 0.3
    @test only(e.mean) ≈ 0.5 atol = 5 * only(e.error)
end

normal_cdf_unit(x) = (1 + erf(x / sqrt(2))) / 2
unit_density(x) = exp(-x^2 / 2) / sqrt(2π)

# Stationary AR(1) series x' = ϕx + ξ, σ² = 1/(1 - ϕ²), binned on `edges` in units of σ.
# `ratio = false`: point i is the probability of bin i, a shared denominator of one per
# sample, against the normal bin probability. `ratio = true`: point i is the mean of
# y = x + u over the samples with x in bin i, u an independent AR(1) series, a denominator per
# point, against the conditional mean of the normal distribution in the bin. Replica r
# reports the pull of bin `mod1(r, nbins)`; with `ratio = false` also the pull with the
# naive error √(p(1 - p)/n) of independent samples.
function ar1_histogram_pulls(ϕ, n, replicas; seed, ratio, edges = -2.0:0.5:2.0)
    rng = Xoshiro(seed)
    σ = 1 / sqrt(1 - ϕ^2)
    nbins = length(edges) - 1
    bin(x) = (k = searchsortedlast(edges, x / σ); 1 <= k <= nbins ? k : 0)
    probability(i) = normal_cdf_unit(edges[i + 1]) - normal_cdf_unit(edges[i])
    conditional_mean(i) = σ * (unit_density(edges[i]) - unit_density(edges[i + 1])) / probability(i)
    pull, naive = Float64[], Float64[]
    for r in 1:replicas
        acc = ratio ? HistogramAccumulator(nbins; denominators = nbins) : HistogramAccumulator(nbins)
        x, u = σ * randn(rng), σ * randn(rng)
        for _ in 1:n
            x, u = ϕ * x + randn(rng), ϕ * u + randn(rng)
            k = bin(x)
            if ratio
                k > 0 && (add_numerator!(acc, k, x + u); add_denominator!(acc, k, 1.0))
            else
                k > 0 && add_numerator!(acc, k, 1.0)
                add_denominator!(acc, 1, 1.0)
            end
            end_sample!(acc)
        end
        i = mod1(r, nbins)
        e = estimate(acc)
        exact = ratio ? conditional_mean(i) : probability(i)
        push!(pull, (e.mean[i] - exact) / e.error[i])
        ratio || push!(naive, (e.mean[i] - exact) / sqrt(e.mean[i] * (1 - e.mean[i]) / n))
    end
    return (; pull, naive)
end

@testset "Histogram errors of a correlated series are calibrated, $name" for (name, ratio, seed) in
    (("bin probabilities", false, 11), ("conditional means, a denominator per bin", true, 12))
    # ϕ = 0.95: x has a statistical inefficiency of 39, and a run of 32,768 samples holds
    # about 840 of its correlation times
    series = ar1_histogram_pulls(0.95, 32_768, 1000; seed, ratio)
    @info "AR(1) histogram pulls, $name" variance = pull_variance(series.pull) mean = pull_mean(series.pull)
    @test calibrated(series.pull)
    @test unbiased(series.pull)
    if !ratio
        # the error of independent samples ignores the autocorrelation and is far too small
        @info "AR(1) histogram pulls with the naive error" variance = pull_variance(series.naive)
        @test !calibrated(series.naive)
        @test pull_variance(series.naive) > 4
    end
end

"""
The density of one bin of the histogram of `Density`, per sample, with its naive error: the
standard error of the mean of the samples as if they were independent.
"""
mutable struct NaiveBin
    const bin::Int
    const nbins::Int
    const L::Float64
    n::Int
    sum::Float64
    squares::Float64
end
NaiveBin(bin, nbins, L) = NaiveBin(bin, nbins, L, 0, 0.0, 0.0)
function PathIntegralMonteCarlo.observe!(o::NaiveBin, s::System)
    Δ = o.L / o.nbins
    x = positions(s)
    beads = count(v -> clamp(floor(Int, (v + o.L / 2) / Δ), 0, o.nbins - 1) + 1 == o.bin, view(x, 1, :, :))
    value = beads / (nslices(s) * Δ)
    o.n += 1
    o.sum += value
    o.squares += value^2
    return nothing
end
naive_error(o::NaiveBin) = sqrt((o.squares / o.n - (o.sum / o.n)^2) / (o.n - 1))

# Three ideal bosons in a one-dimensional trap: the density is a mixture of Gaussians, one per
# permutation-cycle length, and the cycle-length fractions follow from the cycle recursion,
# both exact at finite M (test/helpers/distributions.jl). A sample is taken at every step, so
# consecutive samples are strongly correlated.
@testset "Density and permutation cycles of trapped bosons over 100 seeds" begin
    β, M, N, L, nbins = 2.0, 8, 3, 16.0, 32
    Δ = L / nbins
    edges = range(-L / 2, L / 2; length = nbins + 1)
    density = N .* trapped_boson_bin_probabilities(edges, β, M, 1, N) ./ Δ
    _, fractions = trapped_boson_cycles(β, M, 1, N)
    core = 13:20          # the bins within 2 of the centre, which hold most of the density
    pulls_density, pulls_naive, pulls_cycles = Float64[], Float64[], Float64[]
    for r in 1:100
        s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 5000 + r, initial_extent = 2.0)
        moves = canonical_moves(s)
        thermalise!(s, moves; steps = 5_000)
        i = core[mod1(r, length(core))]
        d, c, naive = Density(s; nbins), PermutationCycles(s), NaiveBin(i, nbins, L)
        measure!(s, moves, (d, c, naive); steps = 40_000, every = 1)
        n = distribution(d)
        push!(pulls_density, (n.mean[i] - density[i]) / n.error[i])
        push!(pulls_naive, (n.mean[i] - density[i]) / naive_error(naive))
        k = mod1(r, N)
        cycles = distribution(c)
        push!(pulls_cycles, (cycles.mean[k] - fractions[k]) / cycles.error[k])
    end
    @info "trapped bosons, density" variance = pull_variance(pulls_density) mean = pull_mean(pulls_density) naive_variance = pull_variance(pulls_naive)
    @info "trapped bosons, cycle fractions" variance = pull_variance(pulls_cycles) mean = pull_mean(pulls_cycles)
    @test calibrated(pulls_density)
    @test unbiased(pulls_density)
    @test calibrated(pulls_cycles)
    @test unbiased(pulls_cycles)
    @test !calibrated(pulls_naive)
end

# G-sector estimators: every point is the ratio of a sum over open worms to a count of closed
# configurations, or to their particle number. G(k, gτ) of two bosons in a trap on a torus at
# the shells |n| ≤ 2 and every gap, 12 points, and n(r) of three free bosons on a ring,
# against their exact finite-M values (test/helpers/worm_references.jl).
@testset "Green's function and one-body density matrix over 100 seeds" begin
    β, M, L, d, N, mbar = 3.0, 6, 3.0, 2, 2, 3
    G = ring_trap_greens_function(β, M, L, d, N; mbar, nmax = 2)
    pulls_G = map(1:100) do r
        s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(L); dim = d), λ = 0.5, seed = 6000 + r)
        moves = (OpenClose(mbar; sector_weight = 0.2), AdvanceRecede(2), Swap(3), Reshape(3), Displace(0.5))
        measure!(s, moves, (); steps = 20_000)
        o = GreensFunction(s, moves; nmax = 2)
        measure!(s, moves, (o,); steps = 50_000, every = 1)
        i = mod1(r, length(G))
        e = distribution(o)
        (e.mean[i] - G[i]) / e.error[i]
    end
    β, M, L, λ, N, nbins = 1.0, 4, 2.5, 0.5, 3, 10
    exact = free_ring_density_matrix(β, M, L, λ, N; nbins, rmax = L / 2)
    pulls_n = map(1:100) do r
        s = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 7000 + r)
        moves = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
        measure!(s, moves, (); steps = 20_000)
        o = OneBodyDensityMatrix(s, moves; nbins)
        measure!(s, moves, (o,); steps = 50_000, every = 1)
        i = mod1(r, nbins)
        e = distribution(o)
        (e.mean[i] - exact[i]) / e.error[i]
    end
    @info "Green's function" variance = pull_variance(pulls_G) mean = pull_mean(pulls_G)
    @info "one-body density matrix" variance = pull_variance(pulls_n) mean = pull_mean(pulls_n)
    @test calibrated(pulls_G)
    @test unbiased(pulls_G)
    @test calibrated(pulls_n)
    @test unbiased(pulls_n)
end

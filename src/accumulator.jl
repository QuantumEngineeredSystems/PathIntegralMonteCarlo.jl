const NLEVELS = 40
# Fewest blocks a level needs for its standard error to count in the estimate.
const MIN_BLOCKS = 32
# Fewest effective samples, and largest excess of the coarse levels and of the chain means, of
# an estimate on its plateau (`estimate`), and fewest pooled chains the means of which are tested.
const MIN_EFFECTIVE_SAMPLES = 200
const MAX_EXCESS = 2.5
const MIN_REPLICAS = 4

"""
    BinningAccumulator()

Online blocking analysis of a correlated time series in constant memory. Level `l` holds
the sum and the sum of squares of the deviations from the first sample of the block means
over blocks of `2^(l-1)` samples; while its count is odd it also holds the last block mean,
waiting for a partner. Deviations from the first sample keep the variances free of
cancellation, and make them exactly zero for a constant series. The error estimate is
the largest standard error over levels that still hold at least 32 blocks, which is the
plateau value once blocks are longer than the autocorrelation time. The levels are held in
arrays: one accumulator of a [`Chains`](@ref) batch holds them for every chain, with a chain
index, and the accumulator of one chain is a view into them.

An accumulator that has pooled others ([`pool!`](@ref PathIntegralMonteCarlo.pool!)) is read, not pushed to.
"""
struct BinningAccumulator{V <: AbstractArray{Float64}, W <: AbstractArray{Int}}
    deviations::V
    squares::V
    counts::W
    pending::V
    # TOTAL: the sum of all samples; SHIFT: the first sample
    sums::V
    # The chains pooled into this accumulator, one pair per chain slot: its sample count and the sum of its
    # samples from SHIFT. Empty for an accumulator pushed to directly, which is one chain (`chain_slots`).
    chains::V
end

const TOTAL, SHIFT = 1, 2

BinningAccumulator() = BinningAccumulator(zeros(NLEVELS), zeros(NLEVELS), zeros(Int, NLEVELS), zeros(NLEVELS), zeros(2), zeros(0))

"""The type of `BinningAccumulator()`, which holds its levels in arrays of its own."""
const OwnBinningAccumulator = BinningAccumulator{Vector{Float64}, Vector{Int}}

function Base.push!(acc::BinningAccumulator, x::Float64)
    acc.counts[1] == 0 && (acc.sums[SHIFT] = x)
    acc.sums[TOTAL] += x
    shift = acc.sums[SHIFT]
    level = 1
    # bounds: every vector holds the levels of `counts`: the constructor gives the four of
    # them NLEVELS entries, a batch of chains its own equal number, and level <= that number
    @inbounds while level <= length(acc.counts)
        y = x - shift
        acc.deviations[level] += y
        acc.squares[level] += y * y
        acc.counts[level] += 1
        if iseven(acc.counts[level])
            x = (acc.pending[level] + x) / 2   # completes a block of the next level
            level += 1
        else
            acc.pending[level] = x
            break
        end
    end
    return acc
end

Base.length(acc::BinningAccumulator) = acc.counts[1]

function Base.empty!(acc::BinningAccumulator)
    fill!(acc.deviations, 0.0)
    fill!(acc.squares, 0.0)
    fill!(acc.counts, 0)
    fill!(acc.pending, 0.0)
    fill!(acc.sums, 0.0)
    isempty(acc.chains) || empty!(acc.chains)
    return acc
end

# Unbiased variance of the block means of `level`, from the deviations from the first sample.
function block_variance(acc::BinningAccumulator, level::Int)
    k = acc.counts[level]
    μ = acc.deviations[level] / k
    return max(acc.squares[level] / k - μ^2, 0.0) * k / (k - 1)
end

# The sums Σ(x - a) and Σ(x - a)² of `k` values about the point `a`, taken about `c`.
function reshift(k::Int, deviations::Float64, squares::Float64, a::Float64, c::Float64)
    δ = a - c
    return deviations + k * δ, squares + 2δ * deviations + k * δ^2
end

# The chains of `acc` as pairs (samples, sum of the samples from `acc.sums[SHIFT]`) in `acc.chains`, or
# the one chain of an accumulator pushed to directly. A slot without samples is a chain not yet pooled.
function chain_slots(acc::BinningAccumulator)
    isempty(acc.chains) || return length(acc.chains) ÷ 2
    return acc.counts[1] > 0 ? 1 : 0
end
chain_samples(acc::BinningAccumulator, i::Int) = isempty(acc.chains) ? Float64(acc.counts[1]) : acc.chains[2i - 1]
chain_sum(acc::BinningAccumulator, i::Int) = isempty(acc.chains) ? acc.sums[TOTAL] - acc.counts[1] * acc.sums[SHIFT] : acc.chains[2i]

# The number R of chains with samples, and the spread T = Σ nᵢ (mᵢ - m̄)² of their means mᵢ about the mean m̄ of
# all samples, weighted by the samples nᵢ of each chain: T/σ² is a χ²(R - 1) variable for independent chains of
# equal distribution whose means have variance σ²/nᵢ.
function chain_spread(acc::BinningAccumulator)
    R, total, N = 0, 0.0, 0.0
    for i in 1:chain_slots(acc)
        n = chain_samples(acc, i)
        n > 0 || continue
        R += 1
        total += chain_sum(acc, i)
        N += n
    end
    mean = N > 0 ? total / N : 0.0
    T = 0.0
    for i in 1:chain_slots(acc)
        n = chain_samples(acc, i)
        n > 0 && (T += n * (chain_sum(acc, i) / n - mean)^2)
    end
    return R, T
end

"""
    pool!(dest, src, chain = 0)

Add the samples of `src` to `dest`, an accumulator of the same type or an observable, or a
tuple or named tuple of observables, built for systems of the same shape. The blocks of every
level are pooled: the counts, the sums and the sums of squares add, after the deviations
are moved to the first sample of `dest`, so that the blocked error of `dest` is that of
all the blocks of both. A [`HistogramAccumulator`](@ref) adds its blocks index by index, after
bringing both to the longer block length, so that each pooled block is a cluster of samples of
independent runs, and the error of its points is that of the spread of those clusters
(delta method, see `estimate`). Pooling into an empty accumulator copies `src`, so a pool of
one chain is that chain. A pool of pools is the pool of all the chains up to rounding for
a [`BinningAccumulator`](@ref) and for histograms of runs of one length; histograms of runs of
different lengths pool to clusters that depend on the order, equal in their sums and in the
statistics of their errors.

`chain` names the independent chain `src` is a part of, so that the chains stay distinct when a chain
is pooled in several parts, as repeated [`measure!`](@ref) calls on [`Replicas`](@ref) do: the samples of
`src` join the chain numbered `chain` (`chain` ≥ 1), to which the samples of every earlier call with the
same number belong, and `src`, if it is itself a pool, brings its chains as the numbers `chain`,
`chain + 1`, and so on. With `chain = 0` every call adds new chains (those of `src`, one if it is a single
series). `estimate` and [`replica_error`](@ref) read the number of the chains, their means and their samples, which
may differ in number. Pooled chains are independent and of one distribution: they estimate the same quantity.
An observable is pooled field by field; its buffers and the moves it refers to are not touched. Returns `dest`.
"""
function pool!(dest::BinningAccumulator, src::BinningAccumulator, chain::Int = 0)
    chain >= 0 || throw(ArgumentError("chain must be non-negative, got $chain"))
    n = src.counts[1]
    n == 0 && return dest
    was_empty = dest.counts[1] == 0
    # the chains of `dest` before the levels change: one slot for an accumulator pushed to directly
    if !was_empty && isempty(dest.chains)
        append!(dest.chains, (Float64(dest.counts[1]), dest.sums[TOTAL] - dest.counts[1] * dest.sums[SHIFT]))
    end
    if was_empty
        copyto!(dest.deviations, src.deviations)
        copyto!(dest.squares, src.squares)
        copyto!(dest.counts, src.counts)
        copyto!(dest.pending, src.pending)
        dest.sums[TOTAL] = src.sums[TOTAL]
        dest.sums[SHIFT] = src.sums[SHIFT]
        isempty(dest.chains) || empty!(dest.chains)
    else
        # bounds: the only constructor gives every vector NLEVELS entries
        @inbounds for level in 1:NLEVELS
            k = src.counts[level]
            d, q = reshift(k, src.deviations[level], src.squares[level], src.sums[SHIFT], dest.sums[SHIFT])
            dest.deviations[level] += d
            dest.squares[level] += q
            dest.counts[level] += k
        end
        dest.sums[TOTAL] += src.sums[TOTAL]
    end
    if was_empty && chain == 0 && isempty(src.chains)
        return dest   # one chain, kept implicit
    end
    for j in 1:chain_slots(src)
        m = chain_samples(src, j)
        m > 0 || continue
        sum = chain_sum(src, j) + m * (src.sums[SHIFT] - dest.sums[SHIFT])
        slot = chain == 0 ? length(dest.chains) ÷ 2 + 1 : chain + j - 1
        while length(dest.chains) ÷ 2 < slot
            append!(dest.chains, (0.0, 0.0))
        end
        dest.chains[2slot - 1] += m
        dest.chains[2slot] += sum
    end
    return dest
end

"""
    replica_error(acc::BinningAccumulator) -> Float64
    replica_error(observable) -> Float64

Standard error of the mean from the spread of the means of the pooled chains
([`pool!`](@ref PathIntegralMonteCarlo.pool!)): √(T/((R - 1) N)) with T = Σ nᵢ (mᵢ - m̄)² the sum over the R chains of
their samples nᵢ times the squared distance of their mean mᵢ to the mean m̄ of all N samples. With chains of equal
length n it is √(s²/R) with s² the unbiased variance of the R means. It rests on nothing but the independence of
the chains, not on a model of the autocorrelation within one. For an observable it is the error of the scalar
that [`estimate`](@ref) returns. It agrees with the blocked error of the pool when the
blocks are longer than the autocorrelation time, to a relative 1/√(2(R - 1)). Throws an
`ArgumentError` unless at least two chains were pooled.
"""
function replica_error(acc::BinningAccumulator)
    R, T = chain_spread(acc)
    R >= 2 || throw(ArgumentError("need at least two pooled chains, have $R"))
    return sqrt(T / ((R - 1) * acc.counts[1]))
end

"""
    estimate(acc::BinningAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)
    estimate(observable) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)

Mean of all samples, its standard error corrected for autocorrelation by blocking, the
effective sample size, the number of independent samples that error stands for, and four
fields that state what was tested about the error. For an observable it is the estimate of
its scalar: the energy, the mean square pair distance, the exchange fraction.
[`HistogramAccumulator`](@ref) and [`ParameterDerivative`](@ref) are the exceptions: they
return `(; mean, error)` without these fields (as vectors over the points for a histogram,
and as jackknife scalars for a parameter derivative).

The error is the largest standard error over the levels that hold at least 32 blocks, and
never less than the naive error σ/√n of the n samples, σ² their sample variance. The standard
error of a level of k blocks of b samples is read as the standard deviation of the block means times
√(b/n): the k blocks cover b k ≤ n samples, and √(1/k) would overstate it by √(n/(b k)), up to √2.
The effective sample size is n_eff = σ²/error², between 0 and n; n/n_eff is the statistical
inefficiency, 2τ_int for an integrated autocorrelation time τ_int in samples.

A mode slower than the longest block the error admits, about n/32 samples, lowers the error
and n_eff together and is invisible to both. `slow_excess` tests the levels with 2 to 31 blocks (per chain, `2R` to `32R - 1` blocks
for R pooled chains), against the plateau: the largest standard error over level 1 and the levels with at least 32 blocks (`32R` pooled).
For a stationary series on its plateau, the squared standard error of such a level is the squared
plateau times a variable that is approximately χ²(k - 1)/(k - 1), and each level yields the
Wilson-Hilferty normal score of that variable. The χ² law is an approximation: it holds for independent blocks
that are Gaussian, which blocks longer than the autocorrelation time are, and not for the 32 blocks the plateau itself is read from.
`slow_excess` is the largest score, at least 0. A drift, a transient, a first half whose mean differs
from the second (the level with two blocks), and a slow fluctuation all raise it. For pooled chains it takes the
levels over all chains together, so a slow mode of the chains is seen by the coarse levels only as far as the blocks of
a chain are long: the test covers whole powers of two samples from the start, so the last samples of a run, up to the
length of the longest block, are not part of it, and blocks never span two calls of [`pool!`](@ref PathIntegralMonteCarlo.pool!).

For an estimate pooled from `R ≥ 4` independent chains of the same system
([`pool!`](@ref PathIntegralMonteCarlo.pool!), as `measure!` of [`Replicas`](@ref) does, also over the independent
ladders of one temperature of a tempering run), the chains are tested against each other. A chain is what
`pool!` is told it is (the chain number of `measure!`), not a call: pooling a chain in several calls is the same chain.
The variance per sample of one chain on its plateau σ² is read from the blocks inside the chains, with the
part of the variance of the block means that is the spread T = Σ nᵢ (mᵢ - m̄)² of the chain means mᵢ of the nᵢ samples of
chain i about the mean m̄ of all of them taken out, and the largest value over level 1 and the levels with at least
`32R` blocks is the reference. For independent chains of one mean T/σ² is approximately χ²(R - 1), and `replica_excess` is
the Wilson-Hilferty score of T/((R - 1) σ²), at least 0, and `Inf` for a spread of the means of chains that do not fluctuate at all.
Chains of different lengths are weighted by their samples. `chains` is R when this test ran and 0 when it did not:
with fewer than 4 chains (R = 2 or 3 included, `replica_error` still gives the spread), or when the chains are shorter than 32 samples on average, which
leaves no reference. Above 2.5 the chains disagree with their errors, and the error is the larger of the blocked error and
√(T/((R - 1) n)), which [`replica_error`](@ref) gives, with `effective_samples` rescaled to it.
Chains of different temperatures or systems are never pooled by the package, and must not be
(a pool of them tests their different means). A bias shared by all chains, such as the transient of a common start, is
not seen by this test, only by `slow_excess`. A reference needs chains of 32 blocks well beyond the autocorrelation time: with chains of
about 80 autocorrelation times the test flags 14 % of null runs (R = 4), and 0.7 % at 200.

`plateau` is `true` when `effective_samples` is at least 200, `slow_excess` and `replica_excess` are at most 2.5,
and the between-chain test ran if 4 or more chains were pooled, and `false` otherwise, also for a series without
fluctuations. It states what was tested, not that the
error is right: it is necessary and not sufficient, and it cannot see a mode slower than the run.

Measured on synthetic series with a known mean, as the fraction of intervals mean ± error that
contain it (68.3 % nominal), 20000 samples per chain (stationary AR(1) of time τ in samples, n_eff ≈ n/2τ unless noted).
One chain, 6000 series: coverage 0.70 and 0.68 for τ = 1 and 10, with `slow_excess` above 2.5 in 0.5 % and 0.6 %;
0.62 at τ = 100 (n_eff ≈ 125, below the floor, flagged in 1.9 %) and 0.35 at τ = 1000 (flagged in 55 %); a
fast mode (τ = 3) plus a slow mode (τ = 1000) with 5 % of the variance covers 0.39 and is flagged in 38 %; a transient of one standard deviation decaying in
a tenth of the run covers 0.04 and is flagged in 73 %; a linear drift of half a standard deviation covers 0.00 and is flagged in 37 %.
At 32767 samples the null is 0.3 to 0.5 % and those flags are 86 %, 82 %, 99 % and 64 %.
4 pooled chains of 20000, 1500 series: the null of `slow_excess` and of `replica_excess` is 0.3 to 0.5 % and 0.4 to 0.8 % for
τ = 0 to 10, and 3.6 % and 1.7 % at τ = 100; τ = 1000 is flagged by `slow_excess` in 99.9 % and by `replica_excess` in 46 %, the mix in 96 % and 36 %,
and `plateau` is true in 0 % and 3 %. For 16 pooled chains the nulls are 0.3 to 0.5 % and 0 to 0.8 %.
One chain of n and three of n/8: the null of `replica_excess` is 0.4 to 1.0 %.
A series without fluctuations, such as an exchange fraction that never changed, reports error 0 and
n_eff = 0, never a perfect measurement.
"""
function estimate(acc::BinningAccumulator)
    n = acc.counts[1]
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    variance = level -> block_variance(acc, level)
    R, T = chain_spread(acc)
    return (; mean = acc.sums[TOTAL] / n, tested(variance, acc.counts, R, T)...)
end

"""
The estimate of a series of `N = counts[1]` samples pooled from `R` independent chains whose means have the spread
`T` (`chain_spread`), from the unbiased variance `variance(level)` of its block means at each level, as the named
tuple `(; error, effective_samples, slow_excess, chains, replica_excess, plateau)`.

`error` is the largest standard error over level 1 and the levels that hold at least 32 blocks, and
n_eff = variance(1)/error², or 0 when the error is 0. `slow_excess` is the largest normal score
(`chi_score`) of the variable q = variance(level) b/(N plateau²), which is χ²(k - 1)/(k - 1) for a level of k blocks of b
samples on a stationary plateau (b/N is the variance of the mean of the b k ≤ N samples the blocks cover over that of N), over the levels
with 2 to 31 blocks per chain (`2R` to `32R - 1` blocks), where the plateau is the largest standard error over level 1 and
the levels with at least 32 blocks per chain; at least 0, and 0 when there is none.

With `R` of at least 4 the chains are tested against each other. The variance of the block means within the chains
is the variance of the blocks about their mean, less the part the spread `T` of the chain means contributes,
W = ((k - 1) variance(level) - k T/N)/(k - R); b W is the variance per sample of a chain on the plateau, and its
largest value σ² over level 1 and the levels with at least 32 blocks per chain is the reference. Then T/σ² is a
χ²(R - 1) variable when the chains agree, and `replica_excess` is the normal score of T/((R - 1) σ²): `+Inf` for a spread without a
reference (chains that do not fluctuate), 0 for none. `chains` is R when this test ran and 0 when it did not, for fewer than 4
chains or chains too short to give a reference (fewer than 32 samples each on average). When the score exceeds 2.5 the error
becomes the larger of `error` and √(T/((R - 1) N)) (`replica_error`), with n_eff rescaled to it.
`plateau` is true when n_eff is at least 200, `slow_excess` and `replica_excess` are at most 2.5, and the
test ran if there were at least 4 chains.
"""
function tested(variance::F, counts::AbstractVector{Int}, R::Int, T::Float64) where {F}
    be = blocked_error(variance, counts, max(R, 1))
    err, effective_samples = be.error, be.effective_samples
    chains, replica_excess = 0, 0.0
    if R >= MIN_REPLICAS
        N = counts[1]
        reference, ran = 0.0, false
        for level in 1:length(counts)
            k = counts[level]
            k >= MIN_BLOCKS * R || break
            within = max((k - 1) * variance(level) - k * T / N, 0.0) / (k - R)
            reference = max(reference, 2.0^(level - 1) * within)
            ran = true
        end
        if ran
            chains = R
            replica_excess = reference > 0 ? max(0.0, chi_score(T / ((R - 1) * reference), R - 1)) : (T > 0 ? Inf : 0.0)
            spread = sqrt(T / ((R - 1) * N))
            if replica_excess > MAX_EXCESS && spread > err
                effective_samples *= (err / spread)^2
                err = spread
            end
        end
    end
    plateau = effective_samples >= MIN_EFFECTIVE_SAMPLES && be.slow_excess <= MAX_EXCESS && replica_excess <= MAX_EXCESS &&
        (R < MIN_REPLICAS || chains > 0)
    return (; error = err, effective_samples, be.slow_excess, chains, replica_excess, plateau)
end

# See `tested`. The degrees of freedom of a level are capped at 31, those of a level of a single chain: the plateau
# is itself read from the blocks with a bias of a few percent where the blocks are barely longer than the autocorrelation
# time, which the sharp score of a pooled level with hundreds of degrees of freedom would read as signal.
# The squared standard error of the mean of the N samples that a level of blocks of b samples reads
# is variance(level) b/N: the k blocks cover b k ≤ N samples, and k variance(level) alone would overstate it by N/(b k).
function blocked_error(variance::F, counts::AbstractVector{Int}, R::Int = 1) where {F}
    N = counts[1]
    squared = level -> variance(level) * 2.0^(level - 1) / N
    v₁ = variance(1)
    err = sqrt(squared(1))
    plateau = err
    for level in 2:length(counts)
        k = counts[level]
        k >= MIN_BLOCKS || break
        err = max(err, sqrt(squared(level)))
        k >= MIN_BLOCKS * R && (plateau = max(plateau, sqrt(squared(level))))
    end
    effective_samples = err > 0 ? v₁ / err^2 : 0.0
    slow_excess = 0.0
    if plateau > 0
        for level in 2:length(counts)
            k = counts[level]
            k >= 2R || break
            k < MIN_BLOCKS * R || continue
            slow_excess = max(slow_excess, chi_score(squared(level) / plateau^2, min(k - 1, MIN_BLOCKS - 1)))
        end
    end
    return (; error = err, effective_samples, slow_excess)
end

# Wilson-Hilferty normal score of a χ²(ν)/ν variable q.
chi_score(q::Float64, ν::Int) = (cbrt(q) - (1 - 2 / (9ν))) / sqrt(2 / (9ν))

"""
    RatioAccumulator()

Blocking analysis of the ratio ⟨a⟩/⟨b⟩ of the means of two series sampled together, for an
estimator that is a quotient of two averages. Its error is that of the linearised series
(a - R b)/⟨b⟩ with R the ratio (delta method), taken by the same blocking as
[`BinningAccumulator`](@ref): at each level the variance of a - R b follows from the block
variances of a, b and a + b.
"""
struct RatioAccumulator{B <: BinningAccumulator}
    numerator::B
    denominator::B
    sum::B
end

RatioAccumulator() = RatioAccumulator(BinningAccumulator(), BinningAccumulator(), BinningAccumulator())

const OwnRatioAccumulator = RatioAccumulator{OwnBinningAccumulator}

function Base.push!(acc::RatioAccumulator, a::Float64, b::Float64)
    push!(acc.numerator, a)
    push!(acc.denominator, b)
    push!(acc.sum, a + b)
    return acc
end

Base.length(acc::RatioAccumulator) = length(acc.numerator)

"""
    estimate(acc::RatioAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)

The ratio R = ⟨a⟩/⟨b⟩ of the means, its standard error, its effective sample size, its
`slow_excess`, `chains`, `replica_excess` and `plateau`, all those of the linearised series (a - R b)/⟨b⟩ under the blocking of
[`BinningAccumulator`](@ref). The error is the largest over the levels that hold at least
32 blocks, and never less than the naive error σ/√n of that series; the effective sample
size is σ²/error², with σ² the sample variance of the linearised series, so it means what
it means for a single series, and the tests are those of `estimate` of a
[`BinningAccumulator`](@ref) applied to it (the variance of its block means at each level and the spread of its chain means are the combinations of those of a, b and a + b).
"""
estimate(acc::RatioAccumulator) = delta_method(ratio_terms, acc)

"""The terms `(value, ca, cb, d)` of the ratio ā/b̄ for `delta_method`; throws when b̄ is zero."""
function ratio_terms(ā::Float64, b̄::Float64)
    b̄ != 0 || throw(ArgumentError("the mean of the denominator is zero"))
    return (ā / b̄, 1.0, -ā / b̄, b̄)
end

"""
    delta_method(g, acc::RatioAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)

Estimate of a function of the means ⟨a⟩ and ⟨b⟩ of the two series, to first order in their
errors. `g(ā, b̄)` returns `(value, ca, cb, d)`: the value of the function at the means and
the linearised series (ca·a + cb·b)/d, whose blocked error ([`BinningAccumulator`](@ref)) is
the error of the value. Throws an `ArgumentError` with fewer than two samples, and whatever `g`
throws at means where the function is undefined (`ratio_terms` at ⟨b⟩ = 0).
"""
function delta_method(g::G, acc::RatioAccumulator) where {G}
    n = length(acc)
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    ā, b̄ = acc.numerator.sums[TOTAL] / n, acc.denominator.sums[TOTAL] / n
    value, ca, cb, d = g(ā, b̄)
    variance = level -> combined_variance(acc, level, ca, cb) / d^2
    R, T = ratio_spread(acc, ca, cb, d)
    return (; mean = value, tested(variance, acc.numerator.counts, R, T)...)
end

"""
Variance of the block means of ca·a + cb·b at `level`, from the block variances of a, b and
a + b: ca² Var(a) + 2 ca cb Cov(a, b) + cb² Var(b), with
Cov(a, b) = [Var(a + b) - Var(a) - Var(b)]/2. Clamped at zero, which rounding can undershoot
when ca·a + cb·b barely fluctuates.
"""
function combined_variance(acc::RatioAccumulator, level::Int, ca::Float64, cb::Float64)
    return combine_variances(block_variance(acc.numerator, level), block_variance(acc.denominator, level), block_variance(acc.sum, level), ca, cb)
end

combine_variances(va::Float64, vb::Float64, vsum::Float64, ca::Float64, cb::Float64) =
    max(ca^2 * va + 2 * ca * cb * (vsum - va - vb) / 2 + cb^2 * vb, 0.0)

function pool!(dest::RatioAccumulator, src::RatioAccumulator, chain::Int = 0)
    pool!(dest.numerator, src.numerator, chain)
    pool!(dest.denominator, src.denominator, chain)
    pool!(dest.sum, src.sum, chain)
    return dest
end

"""
    replica_error(acc::RatioAccumulator) -> Float64

Standard error of the ratio ⟨a⟩/⟨b⟩ from the spread of the pooled chains, to first order: √(T/((R - 1) N)) with T the
spread of the chain means of the linearised series (a - R b)/⟨b⟩, combined from those of a, b and a + b as the variances are in
[`estimate`](@ref). Throws an
`ArgumentError` unless at least two chains were pooled.
"""
replica_error(acc::RatioAccumulator) = delta_replica_error(ratio_terms, acc)

# As `delta_method`, with the spread of the chain means of the series (ca·a + cb·b)/d.
function delta_replica_error(g::G, acc::RatioAccumulator) where {G}
    n = length(acc)
    ā, b̄ = acc.numerator.sums[TOTAL] / n, acc.denominator.sums[TOTAL] / n
    _, ca, cb, d = g(ā, b̄)
    R, T = ratio_spread(acc, ca, cb, d)
    R >= 2 || throw(ArgumentError("need at least two pooled chains, have $R"))
    return sqrt(T / ((R - 1) * n))
end

# The number of chains and the spread of the means of the series (ca·a + cb·b)/d over them, from the spreads of
# a, b and a + b: the means are linear in the series, so T combines as the variances do.
function ratio_spread(acc::RatioAccumulator, ca::Float64, cb::Float64, d::Float64)
    R, Ta = chain_spread(acc.numerator)
    Tb = chain_spread(acc.denominator)[2]
    Tsum = chain_spread(acc.sum)[2]
    return R, combine_variances(Ta, Tb, Tsum, ca, cb) / d^2
end

# Block histograms a `HistogramAccumulator` holds: twice the fewest blocks an error rests on,
# so that merging pairs of a full set leaves `MIN_BLOCKS`.
const NBLOCKS = 2 * MIN_BLOCKS

# Most points a `HistogramAccumulator` holds: its blocks then take 512 MB, or 1 GB with a
# denominator per point.
const MAX_POINTS = 10^6

"""
    HistogramAccumulator(npoints; denominators = 1)

Batch-means analysis of a histogram or profile whose `npoints` points are ratios of two
averages, ⟨aᵢ⟩/⟨bᵢ⟩, sampled together. Each sample adds to the numerators aᵢ of its points
([`add_numerator!`](@ref PathIntegralMonteCarlo.add_numerator!)) and to the denominators
([`add_denominator!`](@ref PathIntegralMonteCarlo.add_denominator!)), and ends with
[`end_sample!`](@ref PathIntegralMonteCarlo.end_sample!). With `denominators = 1` every point shares one
denominator, such as the number of samples or of closed configurations; with
`denominators = npoints` point i has its own, such as the density of the bin of a local
fraction. Throws an `ArgumentError` for any other count, and for more than 10⁶ points.

The samples are summed into consecutive blocks of equal length, 64 of them: when every block
is complete, neighbours are merged in pairs and the block length doubles, so a run of any
length ends with 32 to 63 complete blocks, each as long as the run divided by that number.
The memory is 64 histograms of numerators and 64 of denominators, whatever the run length:
512 bytes per point with a shared denominator, 1024 with one per point, at most 1 GB. A
sample costs only its additions, as for a histogram of means; the error of each point
follows from the spread of its block means ([`estimate`](@ref)).
"""
struct HistogramAccumulator{M <: AbstractArray{Float64}, Z <: AbstractArray{Int}}
    numerators::M    # npoints × NBLOCKS: numerator sums of each block
    denominators::M  # 1 or npoints × NBLOCKS: denominator sums of each block
    state::Z         # HIST_STATE_ENTRIES: block_length, complete, filling, samples
end

const HIST_BLOCK_LENGTH, HIST_COMPLETE, HIST_FILLING, HIST_SAMPLES = 1, 2, 3, 4
const HIST_STATE_ENTRIES = 4

const OwnHistogramAccumulator = HistogramAccumulator{Matrix{Float64}, Vector{Int}}

function HistogramAccumulator(npoints::Integer; denominators::Integer = 1)
    npoints >= 1 || throw(ArgumentError("a histogram needs at least one point, got $npoints"))
    npoints <= MAX_POINTS || throw(ArgumentError("a histogram holds at most $MAX_POINTS points, got $npoints"))
    denominators in (1, npoints) ||
        throw(ArgumentError("a histogram of $npoints points has 1 or $npoints denominators, got $denominators"))
    return HistogramAccumulator(zeros(npoints, NBLOCKS), zeros(denominators, NBLOCKS), [1, 0, 0, 0])
end

"""
    add_numerator!(acc::HistogramAccumulator, i, a)

Add `a` to the numerator of point `i` in the current sample. Throws a `BoundsError` for a
point outside the histogram.
"""
function add_numerator!(acc::HistogramAccumulator, i::Int, a::Float64)
    acc.numerators[i, acc.state[HIST_COMPLETE] + 1] += a
    return acc
end

"""
    add_denominator!(acc::HistogramAccumulator, j, b)

Add `b` to denominator `j` in the current sample: `j = 1` when the points share one
denominator, the point otherwise. Throws a `BoundsError` for a denominator the histogram
does not have.
"""
function add_denominator!(acc::HistogramAccumulator, j::Int, b::Float64)
    acc.denominators[j, acc.state[HIST_COMPLETE] + 1] += b
    return acc
end

"""
    end_sample!(acc::HistogramAccumulator)

Close the current sample: what [`add_numerator!`](@ref PathIntegralMonteCarlo.add_numerator!) and
[`add_denominator!`](@ref PathIntegralMonteCarlo.add_denominator!) added since the last call is one sample. A
sample may add nothing, and then counts with zero numerators and denominators.
"""
function end_sample!(acc::HistogramAccumulator)
    st = acc.state
    st[HIST_SAMPLES] += 1
    st[HIST_FILLING] += 1
    st[HIST_FILLING] == st[HIST_BLOCK_LENGTH] || return acc
    st[HIST_FILLING] = 0
    st[HIST_COMPLETE] += 1
    st[HIST_COMPLETE] == NBLOCKS && merge_blocks!(acc)
    return acc
end

function merge_histogram_array!(sums::AbstractMatrix{Float64})
    for k in 1:(NBLOCKS ÷ 2), i in axes(sums, 1)
        sums[i, k] = sums[i, 2k - 1] + sums[i, 2k]
    end
    for k in (NBLOCKS ÷ 2 + 1):NBLOCKS, i in axes(sums, 1)
        sums[i, k] = 0.0
    end
    return sums
end

"""
Merge the complete blocks in neighbouring pairs into `NBLOCKS ÷ 2` blocks of twice the
length, and clear the others.
"""
function merge_blocks!(acc::HistogramAccumulator)
    merge_histogram_array!(acc.numerators)
    merge_histogram_array!(acc.denominators)
    acc.state[HIST_COMPLETE] = NBLOCKS ÷ 2
    acc.state[HIST_BLOCK_LENGTH] *= 2
    return acc
end

Base.length(acc::HistogramAccumulator) = acc.state[HIST_SAMPLES]

# The first `ncols` columns of `sums`, added in groups of `g`: the blocks of a run seen
# through blocks `g` times as long. The last group may be short.
function coarsen(sums::AbstractMatrix{Float64}, ncols::Int, g::Int)
    out = zeros(size(sums, 1), cld(ncols, g))
    for l in 1:ncols, i in axes(sums, 1)
        out[i, cld(l, g)] += sums[i, l]
    end
    return out
end

# The blocks of `acc` at the block length `length`, the block being filled included as a
# block of its own, which is a shorter cluster of samples.
function blocks_at(acc::HistogramAccumulator, length::Int)
    st = acc.state
    ncols = st[HIST_COMPLETE] + (st[HIST_FILLING] > 0)
    g = length ÷ st[HIST_BLOCK_LENGTH]
    return coarsen(acc.numerators, ncols, g), coarsen(acc.denominators, ncols, g)
end

function pool!(dest::HistogramAccumulator, src::HistogramAccumulator, ::Int = 0)
    size(dest.numerators) == size(src.numerators) && size(dest.denominators) == size(src.denominators) ||
        throw(ArgumentError("cannot pool histograms of different shapes"))
    src.state[HIST_SAMPLES] == 0 && return dest
    if dest.state[HIST_SAMPLES] == 0
        copyto!(dest.numerators, src.numerators)
        copyto!(dest.denominators, src.denominators)
        copyto!(dest.state, src.state)
        return dest
    end
    # Both at the longer block length, and then block by block: the pooled block l is the sum
    # of the blocks l of the runs, a cluster of independent samples, whatever their number.
    # Neighbouring blocks of the run with the shorter blocks add up in groups, and the unmatched
    # blocks of the longer run stay as they are.
    len = max(dest.state[HIST_BLOCK_LENGTH], src.state[HIST_BLOCK_LENGTH])
    A, B = blocks_at(dest, len)
    A′, B′ = blocks_at(src, len)
    K = max(size(A, 2), size(A′, 2))
    fill!(dest.numerators, 0.0)
    fill!(dest.denominators, 0.0)
    dest.numerators[:, axes(A, 2)] .= A
    dest.denominators[:, axes(B, 2)] .= B
    dest.numerators[:, axes(A′, 2)] .+= A′
    dest.denominators[:, axes(B′, 2)] .+= B′
    dest.state[HIST_BLOCK_LENGTH] = len
    dest.state[HIST_COMPLETE] = K
    dest.state[HIST_FILLING] = 0
    dest.state[HIST_SAMPLES] += src.state[HIST_SAMPLES]
    return dest
end

"""
    estimate(acc::HistogramAccumulator) -> (; mean, error)

For every point i, the ratio Rᵢ = ⟨aᵢ⟩/⟨bᵢ⟩ of the means over all samples and its standard
error, as vectors. The error is that of the linearised series (aᵢ - Rᵢ bᵢ)/⟨bᵢ⟩ (delta method,
as for [`RatioAccumulator`](@ref)), from the spread of its block sums: the k complete blocks
and the block being filled, a fraction f of a block, which enters with weight 1/f. The
error and the mean rest on the same samples, so a point reached only in the block being
filled reports an error as large as that stretch warrants, not zero. Once a block is much
longer than the autocorrelation time the block sums are independent; k lies between 32 and
63 once the run has 32 samples, and the pulls (mean - exact)/error of a run long against its
autocorrelation time follow Student's t with about k - 1 degrees of freedom, of variance
1.03 to 1.07. A run not much longer than its autocorrelation time reports too small an
error, as for [`BinningAccumulator`](@ref); the block sums cannot tell. There is no
effective sample size per point, unlike the `estimate` of a scalar. A point whose
denominator sums to zero, such as a bin no sample reached, has mean and error zero. Throws
an `ArgumentError` with fewer than two samples, and when a shared denominator sums to zero,
so that no point is defined.
"""
function estimate(acc::HistogramAccumulator)
    n = length(acc)
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    A, B, k = acc.numerators, acc.denominators, acc.state[HIST_COMPLETE]
    npoints, shared = size(A, 1), size(B, 1) == 1
    shared && sum(view(B, 1, :)) == 0 && throw(ArgumentError("the shared denominator of the histogram sums to zero"))
    # the block being filled is column k + 1 (zero when it holds no sample, as k < NBLOCKS
    # between samples) and is a fraction f of a block; with it the run has k + 1 block sums
    f = acc.state[HIST_FILLING] / acc.state[HIST_BLOCK_LENGTH]
    observations = f > 0 ? k + 1 : k
    mean, error = zeros(npoints), zeros(npoints)
    for i in 1:npoints
        j = shared ? 1 : i
        b = sum(view(B, j, :))
        b == 0 && continue
        R = sum(view(A, i, :)) / b
        mean[i] = R
        v = block_products(A, B, k, f, (i, j, R), (i, j, R))
        error[i] = sqrt((k + f) * v / (observations - 1)) / abs(b)
    end
    return (; mean, error)
end

# Σₗ zₗ z′ₗ over the blocks, with zₗ = Aᵢₗ - R Bⱼₗ the residual of point i, its denominator
# row j and ratio R, and z′ that of the second point. The zₗ sum to zero over all blocks by the
# definition of R; the block being filled, a fraction f of a block, has f times the variance.
function block_products(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}, k::Int, f::Float64, (i, j, R), (i′, j′, R′))
    v = 0.0
    for l in 1:k
        v += (A[i, l] - R * B[j, l]) * (A[i′, l] - R′ * B[j′, l])
    end
    f > 0 && (v += (A[i, k + 1] - R * B[j, k + 1]) * (A[i′, k + 1] - R′ * B[j′, k + 1]) / f)
    return v
end

"""
    covariance(acc::HistogramAccumulator; points)

Batch-means covariance matrix of the selected histogram points, in the order of `points`.
Each entry is the covariance of the corresponding ratio estimates, including shared or
pointwise denominator fluctuations. Select only the points needed: the result is a dense
matrix and its storage grows quadratically with their number. Point indices are checked by
the accumulator's arrays.
"""
function covariance(acc::HistogramAccumulator; points)
    n = length(acc)
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    A, B, k = acc.numerators, acc.denominators, acc.state[HIST_COMPLETE]
    shared = size(B, 1) == 1
    shared && sum(view(B, 1, :)) == 0 && throw(ArgumentError("the shared denominator of the histogram sums to zero"))
    f = acc.state[HIST_FILLING] / acc.state[HIST_BLOCK_LENGTH]
    observations = f > 0 ? k + 1 : k
    # (point, denominator row, ratio) and the denominator sum of each selected point
    terms = map(points) do i
        checkbounds(A, i, 1)
        j = shared ? 1 : i
        b = sum(view(B, j, :))
        (i, j, b == 0 ? 0.0 : sum(view(A, i, :)) / b), b
    end
    C = zeros(length(terms), length(terms))
    for q in eachindex(terms), p in 1:q
        (x, b), (x′, b′) = terms[p], terms[q]
        (b == 0 || b′ == 0) && continue
        C[p, q] = C[q, p] = (k + f) * block_products(A, B, k, f, x, x′) / (observations - 1) / (b * b′)
    end
    return C
end

"""
Number of points `nbins^dim` of a regular grid of `nbins` per axis in `dim` dimensions.
Throws an `ArgumentError` when it exceeds the 10⁶ points a `HistogramAccumulator` holds,
before the power can overflow.
"""
function grid_points(nbins::Integer, dim::Int)
    nbins >= 1 || throw(ArgumentError("nbins must be positive"))
    points = 1
    for _ in 1:dim
        points *= Int(nbins)
        points <= MAX_POINTS ||
            throw(ArgumentError("a grid of $nbins bins per axis in $dim dimensions exceeds the $MAX_POINTS points a histogram holds"))
    end
    return points
end

"""Number of points of the histogram."""
npoints(acc::HistogramAccumulator) = size(acc.numerators, 1)

"""
Delete-one-block jackknife of a function `f(R)`, a number or a vector of numbers taken
element by element, of the vector R of point ratios
⟨aᵢ⟩/⟨bᵢ⟩ of `acc`, over its k complete blocks (samples of the block being filled are left
out). With θ = f(R) of all k blocks and θ₍ₗ₎ = f(R₍ₗ₎) of the k - 1 others, returns
`(; mean, error)` with the bias-corrected mean k θ - (k - 1) θ̄ and the error
√((k - 1)/k Σₗ (θ₍ₗ₎ - θ̄)²), θ̄ the mean of the θ₍ₗ₎. For a ratio f = Rᵢ it is the error of
`estimate` to first order; for a nonlinear f, such as the largest eigenvalue of a matrix of
points, it also removes the bias of order 1/n of f(R). A point whose denominator is zero
enters R as zero. Throws an `ArgumentError` before two complete blocks, when a shared
denominator sums to zero, and when it sums to zero once one block is left out.

With several histograms, `f(R₁, R₂, …)` takes the ratios of each, and block l of all of them
is deleted together, so that the correlation of the histograms enters the error. They must
have the same block length and number of complete blocks, which histograms filled by the same
number of samples have; otherwise an `ArgumentError` is thrown.
"""
function jackknife(f::F, accs::Vararg{HistogramAccumulator, N}) where {F, N}
    k = first(accs).state[HIST_COMPLETE]
    bl = first(accs).state[HIST_BLOCK_LENGTH]
    all(acc -> acc.state[HIST_COMPLETE] == k && acc.state[HIST_BLOCK_LENGTH] == bl, accs) ||
        throw(ArgumentError("the histograms differ in block length or number of complete blocks: they were not filled by the same samples"))
    k >= 2 || throw(ArgumentError("the jackknife needs two complete blocks, have $k"))
    As = map(acc -> view(acc.numerators, :, 1:k), accs)
    Bs = map(acc -> view(acc.denominators, :, 1:k), accs)
    a, b = map(A -> vec(sum(A; dims = 2)), As), map(B -> vec(sum(B; dims = 2)), Bs)
    for B in b
        length(B) == 1 && B[1] == 0 && throw(ArgumentError("the shared denominator of the histogram sums to zero"))
    end
    R = map(similar, a)
    θ = f(map(block_ratios!, R, a, b)...)
    leftout = map(1:k) do l
        rest = map((B, bl) -> bl .- view(B, :, l), Bs, b)
        for r in rest
            length(r) == 1 && r[1] == 0 &&
                throw(ArgumentError("the shared denominator of the histogram lies in block $l alone, so leaving it out leaves no point defined"))
        end
        f(map(block_ratios!, R, map((al, A) -> al .- view(A, :, l), a, As), rest)...)
    end
    # `init` gives the sums of vectors a zero without asking for one of the element type
    θ̄ = sum(leftout; init = zero(θ)) / k
    return (; mean = k .* θ .- (k - 1) .* θ̄, error = sqrt.((k - 1) / k .* sum(x -> abs2.(x .- θ̄), leftout; init = zero(θ))))
end

"""Fill `R` with the ratios aᵢ/b_j, j = 1 for a shared denominator and i otherwise, and 0 where b_j = 0."""
function block_ratios!(R::Vector{Float64}, a::Vector{Float64}, b::Vector{Float64})
    shared = length(b) == 1
    for i in eachindex(R, a)
        d = b[shared ? 1 : i]
        R[i] = d == 0 ? 0.0 : a[i] / d
    end
    return R
end

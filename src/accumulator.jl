const NLEVELS = 40
# Fewest blocks a level needs for its standard error to count in the estimate.
const MIN_BLOCKS = 32
# Fewest effective samples, and largest excess of the coarse levels and of the chain means, of
# an estimate on its plateau (`estimate`), and fewest pooled chains the means of which are tested.
const MIN_EFFECTIVE_SAMPLES = 200
const MAX_EXCESS = 2.5
const MIN_REPLICAS = 4
# The longest block of the reference of the between-chain test over the largest inefficiency of a chain, at least.
const REFERENCE_RESOLUTION = 8.0

"""
    BinningAccumulator(; stream = 0)

Online blocking analysis of a correlated time series in constant memory. Level `l` holds
the sum and the sum of squares of the deviations from the first sample of the block means
over blocks of `2^(l-1)` samples; while its count is odd it also holds the last block mean,
waiting for a partner. Deviations from the first sample keep the variances free of
cancellation, and make them exactly zero for a constant series. The error estimate is
the largest standard error over levels that still hold at least 32 blocks, which is the
plateau value once blocks are longer than the autocorrelation time. The levels are held in
arrays: one accumulator of a [`Chains`](@ref) batch holds them for every chain, with a chain
index, and the accumulator of one chain is a view into them.

The fields above hold one chain, the one that is pushed to. An accumulator that pools independent chains
([`pool!`](@ref PathIntegralMonteCarlo.pool!), [`measure!`](@ref) of [`Replicas`](@ref)) holds the
blocking hierarchy of each of them whole, the first in those fields and the others in `chains`, so that a chain
goes on where it stopped when it is measured again, and `estimate` derives what is pooled when it is read.

Every chain has a stream, the 128-bit key of the generator whose samples it is made of: the seed
[`rng_seed`](@ref) of the system measured, which for a replica is its [`replica_seed`](@ref). A measurement
continues the chain of the stream of its system and opens a new chain for a stream the accumulator has not
seen, so that a chain is never continued by the samples of another, whatever the order of the calls. The
samples pushed with `push!` belong to the stream `stream`, 0 unless given; [`measure!`](@ref) sets it. The default 0
is a stream like any other, not an absence: two accumulators built without `stream` and filled with `push!` hold
chains of the same stream, which [`pool!`](@ref PathIntegralMonteCarlo.pool!) refuses to pool.
"""
struct BinningAccumulator{V <: AbstractArray{Float64}, W <: AbstractArray{Int}}
    deviations::V
    squares::V
    counts::W
    pending::V
    # TOTAL: the sum of all samples; SHIFT: the first sample
    sums::V
    # The chains 2, 3, ... of a pool, CHAIN_STRIDE numbers each: the deviations, squares, counts and pending of every
    # level, then TOTAL and SHIFT, as for the first chain above.
    chains::V
    # The stream of every chain, the first one and then those of `chains`, STREAM_WORDS numbers each: the high and
    # the low 64 bits of its key. Words beyond the chains are room kept for them, so that emptying allocates nothing.
    streams::W
end

const TOTAL, SHIFT = 1, 2
const CHAIN_STRIDE = 4 * NLEVELS + 2
const STREAM_WORDS = 2

BinningAccumulator(; stream::Integer = 0) =
    BinningAccumulator(zeros(NLEVELS), zeros(NLEVELS), zeros(Int, NLEVELS), zeros(NLEVELS), zeros(2), zeros(0), stream_words(Int128(stream)))

# The words of the stream `key`, as `streams` holds them.
stream_words(key::Int128) = [(key >> 64) % Int, key % Int]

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

# The chains of `acc`: the one above, then those of `chains`. A chain without samples is one not yet measured.
nchains(acc::BinningAccumulator) = 1 + length(acc.chains) ÷ CHAIN_STRIDE

# Field `field` (0 deviations, 1 squares, 2 counts, 3 pending) of level `l` of chain `i`, and its sums.
const DEVIATIONS, SQUARES, COUNTS, PENDING = 0, 1, 2, 3
function chain_level(acc::BinningAccumulator, i::Int, field::Int, l::Int)
    if i == 1
        field == DEVIATIONS && return acc.deviations[l]
        field == SQUARES && return acc.squares[l]
        field == COUNTS && return Float64(acc.counts[l])
        return acc.pending[l]
    end
    return acc.chains[(i - 2) * CHAIN_STRIDE + field * NLEVELS + l]
end
chain_sum(acc::BinningAccumulator, i::Int, which::Int) =
    i == 1 ? acc.sums[which] : acc.chains[(i - 2) * CHAIN_STRIDE + 4 * NLEVELS + which]
chain_samples(acc::BinningAccumulator, i::Int) = Int(chain_level(acc, i, COUNTS, 1))

function set_chain_level!(acc::BinningAccumulator, i::Int, field::Int, l::Int, x::Float64)
    if i == 1
        field == DEVIATIONS && return acc.deviations[l] = x
        field == SQUARES && return acc.squares[l] = x
        field == COUNTS && return acc.counts[l] = Int(x)
        return acc.pending[l] = x
    end
    return acc.chains[(i - 2) * CHAIN_STRIDE + field * NLEVELS + l] = x
end
set_chain_sum!(acc::BinningAccumulator, i::Int, which::Int, x::Float64) =
    i == 1 ? (acc.sums[which] = x) : (acc.chains[(i - 2) * CHAIN_STRIDE + 4 * NLEVELS + which] = x)

# The stream of chain `i`, and setting it.
chain_stream(acc::BinningAccumulator, i::Int) =
    (Int128(acc.streams[STREAM_WORDS * i - 1]) << 64) | Int128(reinterpret(UInt64, acc.streams[STREAM_WORDS * i]))
function set_chain_stream!(acc::BinningAccumulator, i::Int, key::Int128)
    acc.streams[STREAM_WORDS * i - 1] = (key >> 64) % Int
    acc.streams[STREAM_WORDS * i] = key % Int
    return acc
end

# The chain of `acc` of the stream `key` that holds samples, 0 for none. A stream has at most one chain in an accumulator.
function find_chain(acc::BinningAccumulator, key::Int128)
    for i in 1:nchains(acc)
        chain_samples(acc, i) > 0 && chain_stream(acc, i) == key && return i
    end
    return 0
end

# Make room for the chains up to `i`, empty.
function reserve_chains!(acc::BinningAccumulator, i::Int)
    old = length(acc.chains)
    need = (i - 1) * CHAIN_STRIDE
    if old < need
        resize!(acc.chains, need)
        fill!(view(acc.chains, (old + 1):need), 0.0)
        length(acc.streams) < STREAM_WORDS * i && resize!(acc.streams, STREAM_WORDS * i)
        fill!(view(acc.streams, (STREAM_WORDS * (old ÷ CHAIN_STRIDE + 1) + 1):(STREAM_WORDS * i)), 0)
    end
    return acc
end

# The number of bits of `n ≥ 0`: the level above which a chain of n samples holds no block.
bit_length(n::Int) = 8 * sizeof(n) - leading_zeros(n)

# Chain `i` of `dest` becomes chain `j` of `src`, hierarchy, sums and stream, or an empty chain of the stream it had for `j = 0`.
function copy_chain!(dest::BinningAccumulator, i::Int, src::BinningAccumulator, j::Int)
    i == 1 || reserve_chains!(dest, i)
    held = j >= 1
    n = held ? chain_samples(src, j) : 0
    # the levels above the longest of the two chains are empty in both
    top = max(bit_length(n), bit_length(chain_samples(dest, i)))
    for field in 0:3, l in 1:top
        set_chain_level!(dest, i, field, l, held ? chain_level(src, j, field, l) : 0.0)
    end
    for which in (TOTAL, SHIFT)
        set_chain_sum!(dest, i, which, held ? chain_sum(src, j, which) : 0.0)
    end
    held && set_chain_stream!(dest, i, chain_stream(src, j))
    return dest
end

# The slot of `acc` a chain new to it takes: the first chain when that has no samples, the one `push!` fills, and a
# chain after the others otherwise.
new_chain(acc::BinningAccumulator) = chain_samples(acc, 1) == 0 ? 1 : nchains(acc) + 1

# Chain `k` of `dest` for every stream `streams[k]`: the chain of that stream in `src`, or an empty chain of it when
# `src` has none, so that the samples measured into `dest` continue the chain of their stream.
function load_chains!(dest::BinningAccumulator, src::BinningAccumulator, streams)
    for (k, key) in enumerate(streams)
        copy_chain!(dest, k, src, find_chain(src, key))
        set_chain_stream!(dest, k, key)
    end
    return nothing
end

# Every chain of `src` that holds samples into `dest`: over the chain of its stream, which it continues, or as a new chain.
function store_chains!(dest::BinningAccumulator, src::BinningAccumulator)
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 || continue
        i = find_chain(dest, chain_stream(src, j))
        copy_chain!(dest, i == 0 ? new_chain(dest) : i, src, j)
    end
    return nothing
end

# Make the first chain of `acc`, the one `push!` fills, the chain of the stream `key`: the chain of that stream changes
# place with the first, or, when `acc` has none, the first chain moves behind the others and an empty one of `key` takes
# its place. The chains keep their blocks; only their order changes.
function select_stream!(acc::BinningAccumulator, key::Int128)
    j = find_chain(acc, key)
    j == 1 && return nothing
    n = nchains(acc) + 1
    if j == 0
        chain_samples(acc, 1) > 0 && copy_chain!(acc, n, acc, 1)
        copy_chain!(acc, 1, acc, 0)
        set_chain_stream!(acc, 1, key)
    else
        copy_chain!(acc, n, acc, 1)
        copy_chain!(acc, 1, acc, j)
        copy_chain!(acc, j, acc, n)
        resize!(acc.chains, (n - 2) * CHAIN_STRIDE)
    end
    return nothing
end

function Base.length(acc::BinningAccumulator)
    n = 0
    for i in 1:nchains(acc)
        n += chain_samples(acc, i)
    end
    return n
end

function Base.empty!(acc::BinningAccumulator)
    fill!(acc.deviations, 0.0)
    fill!(acc.squares, 0.0)
    fill!(acc.counts, 0)
    fill!(acc.pending, 0.0)
    fill!(acc.sums, 0.0)
    isempty(acc.chains) || empty!(acc.chains)
    return acc
end

# The sums Σ(x - a) and Σ(x - a)² of `k` values about the point `a`, taken about `c`.
function reshift(k::Int, deviations::Float64, squares::Float64, a::Float64, c::Float64)
    δ = a - c
    return deviations + k * δ, squares + 2δ * deviations + k * δ^2
end

# The levels of the blocks of one chain, or of all chains together: the samples, shift and total, and the deviations,
# squares and counts of every level. Held by value, so that reading an estimate allocates nothing.
struct ChainLevels
    samples::Int
    shift::Float64
    total::Float64
    deviations::NTuple{NLEVELS, Float64}
    squares::NTuple{NLEVELS, Float64}
    counts::NTuple{NLEVELS, Int}
end

# The sum of all samples of `acc`.
function pooled_total(acc::BinningAccumulator)
    total = 0.0
    for i in 1:nchains(acc)
        chain_samples(acc, i) > 0 && (total += chain_sum(acc, i, TOTAL))
    end
    return total
end

# The first chain of `acc` that holds samples, 0 for none.
function first_chain(acc::BinningAccumulator)
    for i in 1:nchains(acc)
        chain_samples(acc, i) > 0 && return i
    end
    return 0
end

# The count, the sum of deviations and the sum of squares of level `l` of the chains of `acc` from `base` on, every chain taken
# about `shift`, in one pass over the chains. A chain of n samples holds blocks up to level `bit_length(n)`, and nothing above.
function pooled_level(acc::BinningAccumulator, base::Int, shift::Float64, l::Int)
    k, d, q = 0.0, 0.0, 0.0
    for i in base:nchains(acc)
        n = chain_samples(acc, i)
        (n > 0 && l <= bit_length(n)) || continue
        m = chain_level(acc, i, COUNTS, l)
        di, qi = reshift(Int(m), chain_level(acc, i, DEVIATIONS, l), chain_level(acc, i, SQUARES, l), chain_sum(acc, i, SHIFT), shift)
        k += m
        d += di
        q += qi
    end
    return (k, d, q)
end

# The levels of the blocks of all chains of `acc` that hold samples, together: every chain taken about the shift of the
# first, in chain order, and the sum of the samples. The levels above the longest chain are empty.
function pooled_levels(acc::BinningAccumulator)
    base = first_chain(acc)
    shift = chain_sum(acc, base, SHIFT)
    n, total, top = 0, 0.0, 0
    for i in base:nchains(acc)
        k = chain_samples(acc, i)
        k > 0 || continue
        n += k
        total += chain_sum(acc, i, TOTAL)
        top = max(top, bit_length(k))
    end
    lmax = top
    deviations = ntuple(l -> l <= lmax ? pooled_level(acc, base, shift, l)[2] : 0.0, Val(NLEVELS))
    squares = ntuple(l -> l <= lmax ? pooled_level(acc, base, shift, l)[3] : 0.0, Val(NLEVELS))
    counts = ntuple(l -> l <= lmax ? Int(pooled_level(acc, base, shift, l)[1]) : 0, Val(NLEVELS))
    return ChainLevels(n, shift, total, deviations, squares, counts)
end

# Unbiased variance of the block means of `level`, from the deviations from the first sample.
function block_variance(c::ChainLevels, level::Int)
    k = c.counts[level]
    μ = c.deviations[level] / k
    return max(c.squares[level] / k - μ^2, 0.0) * k / (k - 1)
end

# The number R of chains and the spread T = Σ nᵢ (mᵢ - m̄)² of their means mᵢ about the mean m̄ of all samples,
# weighted by the samples nᵢ of each chain: T/σ² is a χ²(R - 1) variable for independent chains of equal
# distribution whose means have variance σ²/nᵢ. The means are taken from the deviations about each chain's shift,
# so that identical constant chains have the spread 0 exactly.
function chain_spread(acc::BinningAccumulator)
    base = first_chain(acc)
    base == 0 && return 0, 0.0
    shift = chain_sum(acc, base, SHIFT)
    offset(i) = (chain_sum(acc, i, SHIFT) - shift) + chain_level(acc, i, DEVIATIONS, 1) / chain_samples(acc, i)
    N, weighted, R = 0, 0.0, 0
    for i in base:nchains(acc)
        n = chain_samples(acc, i)
        n > 0 || continue
        N += n
        weighted += n * offset(i)
        R += 1
    end
    mean = weighted / N
    T = 0.0
    for i in base:nchains(acc)
        n = chain_samples(acc, i)
        n > 0 && (T += n * (offset(i) - mean)^2)
    end
    return R, T
end

"""
    pool!(dest, src)

Add the chains of `src` to `dest` as new chains, an accumulator of the same type or an observable, or a
tuple or named tuple of observables, built for systems of the same shape: pooling the independent runs of
one system. A [`BinningAccumulator`](@ref) keeps the blocking hierarchy of each chain whole, so that `estimate`
reads the blocks of all chains together and the spread of their means, and [`replica_error`](@ref) the error
from that spread. A [`HistogramAccumulator`](@ref) adds its blocks index by index, after
bringing both to the longer block length, so that each pooled block is a cluster of samples of
independent runs, and the error of its points is that of the spread of those clusters
(delta method, see `estimate`). Pooling into an empty accumulator copies `src`, so a pool of
one chain is that chain, and the pool of pools is the pool of all the chains. Pooled chains
are independent and of one distribution: they estimate the same quantity. An observable is
pooled field by field; its buffers and the moves it refers to are not touched. A chain without samples is not a chain:
`estimate` and `replica_error` skip it and `pool!` does not copy it, so a replica that
a call of `measure!` gave no steps has no chain until a later call gives it samples. Returns `dest`.

Every chain has a stream (see [`BinningAccumulator`](@ref)), and the chains of one stream are not independent: two
accumulators that both hold a chain of the same stream were filled by copies of one generator, the same samples
counted twice, or by one generator at different times, a chain cut in two whose halves are not independent either.
`pool!` therefore throws an `ArgumentError` when `dest` and `src` hold a chain of the same stream, and for `pool!(a, a)`.
Accumulators filled with `push!` by hand are pooled when they were given different streams. Every refusal, these and a
mismatch of types or shapes, is found by one pass over every field of `src` and `dest` that only reads, before
anything is pooled: a call that throws leaves `dest` as it was.

[`measure!`](@ref) of [`Replicas`](@ref) does not pool: it measures each replica as the chain of its stream, and a
second call goes on with the same chains.
"""
function pool!(dest, src)
    check_pool(dest, src)
    add_pool!(dest, src)
    return dest
end

# The refusals of `pool!`, found without changing anything, and the pooling itself once none applies. Both walk an
# observable field by field (`src/replicas.jl`).
function check_pool(dest::BinningAccumulator, src::BinningAccumulator)
    dest === src && throw(ArgumentError("cannot pool an accumulator into itself"))
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 || continue
        key = chain_stream(src, j)
        find_chain(dest, key) == 0 ||
            throw(ArgumentError("both accumulators hold a chain of stream $key, which is not an independent chain: pool chains of different streams"))
    end
    return nothing
end
function add_pool!(dest::BinningAccumulator, src::BinningAccumulator)
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 && copy_chain!(dest, new_chain(dest), src, j)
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
    return sqrt(T / ((R - 1) * length(acc)))
end

"""
    estimate(acc::BinningAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)
    estimate(observable) -> (; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)

Mean of all samples, its standard error corrected for autocorrelation by blocking, the
effective sample size, the number of independent samples that error stands for, and five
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
and n_eff together and is invisible to both. `slow_excess` tests the levels with 2 to 31 blocks (`2R` to `32R - 1` blocks
for R pooled chains), against the plateau: the largest standard error over level 1 and the levels with at least 32 blocks (`32R` pooled).
For a stationary series on its plateau, the squared standard error of such a level is the squared
plateau times a variable that is approximately χ²(k - 1)/(k - 1), and each level yields the
Wilson-Hilferty normal score of that variable, with k - 1 capped at 31. The cap is a stated tolerance and not a law: the
plateau is itself the maximum over levels read from few blocks and sits about 19 % below the true error where the blocks are
about 5 autocorrelation times long, and a pooled level of many blocks would, uncapped, score that gap as a slow mode (AR(1) of τ = 100,
16 chains of 20000 samples: `slow_excess` above 2.5 in 19.6 % of null runs uncapped, 6.1 % capped; 38.5 % and 2.2 % at 32767). Capped, a pooled level has the sensitivity of the level of a single chain.
`slow_excess` is the largest score, at least 0, and 0 when no level has 2R to 32R - 1 blocks (chains of fewer than 4 samples). A drift, a transient, a first half whose mean differs
from the second (the level with two blocks), and a slow fluctuation all raise it.
The blocks of a chain are the blocks of all its samples, also over several calls of [`measure!`](@ref) of [`Replicas`](@ref), which
go on with the chains. The test covers whole powers of two samples from the start of a chain, so its last samples, up to the length of the
longest block, are not part of it.

For an estimate pooled from `R ≥ 4` independent chains of the same system
([`pool!`](@ref PathIntegralMonteCarlo.pool!), as `measure!` of [`Replicas`](@ref) does, also over the independent
ladders of one temperature of a tempering run), the chains are tested against each other.
The variance per sample of one chain on its plateau σ² is read from the blocks inside the chains, with the
part of the variance of the block means that is the spread T = Σ nᵢ (mᵢ - m̄)² of the chain means mᵢ of the nᵢ samples of
chain i about the mean m̄ of all of them taken out, and the largest value over level 1 and the levels with at least
`32R` blocks is the reference. For independent chains of one mean T/σ² is approximately χ²(R - 1), and `replica_excess` is
the Wilson-Hilferty score of T/((R - 1) σ²), at least 0, and `Inf` for a spread of the means of chains that do not fluctuate at all.
Chains of different lengths are weighted by their samples. `chains` is R when this test ran and 0 when it did not:
with fewer than 4 chains (R = 2 or 3 included, `replica_error` still gives the spread), when a chain has fewer than 2 samples,
or when the reference rests on blocks that are not long enough by the measure of the chains: the longest block of the reference must be at least
8 times the mean over the chains of their inefficiency n/n_eff (about 2τ), so chains of 512 τ or more (the first length of
τ = 100 at which the test runs in nearly all series is 65536 samples, whatever R up to 64). The mean and not the largest inefficiency is used so that the rule does not
grow stricter with R. Shorter chains flag the null often because the reference is read from blocks that are not yet independent (without
the rule, the null of the score at a longest block of 1.6, 3.2, 6.4 and 12.8 times 2τ is 5.5, 1.5, 0.5, 0.5 % at R = 4; 8.8, 3.8, 2.2, 0.8 % at 16; 37.5, 8.0, 1.0, 0.5 % at 64), so
the test then reports that it did not run. A test that did not run is reported by `chains = 0` and does not make `plateau` false, as for 2 or 3 chains; the
other conditions of `plateau` stay. Above 2.5 the chains disagree with their errors, and the error is the larger of the blocked error and
√(T/((R - 1) n)), which [`replica_error`](@ref) gives, with `effective_samples` rescaled to it.
Chains of different temperatures or systems are never pooled by the package, and must not be
(a pool of them tests their different means). A bias shared by all chains, such as the transient of a common start, is
not seen by this test, only by `slow_excess`.

`plateau` is `true` when `effective_samples` is at least 200 and `slow_excess` and `replica_excess` are at most 2.5
(`replica_excess` is 0 when `chains` is 0), and `false` otherwise, also for a series without
fluctuations. It states what was tested, not that the
error is right: it is necessary and not sufficient, it cannot see a mode slower than the run, and for chains of fewer than 4 samples, where no
level is read, it rests on `effective_samples` alone.

Measured on synthetic series with a known mean (`tables.jl`, seed 364, see ADR 0139 for the tables), as the fraction of intervals mean ± error that
contain it (68.3 % nominal), stationary AR(1) of time τ in samples, n_eff ≈ n/2τ unless noted.
One chain of 20000, 3000 series: coverage 0.71 and 0.70 for τ = 1 and 10, `slow_excess` above 2.5 in 0.3 % and 0.5 %;
0.62 at τ = 100 (n_eff ≈ 125, below the floor, `plateau` in 0.3 %) and 0.33 at τ = 1000 (`slow_excess` in 56 %); a
fast mode (τ = 3) plus a slow mode (τ = 1000) with 5 % of the variance covers 0.38 and is flagged in 37 %; a transient of one standard deviation decaying in
a tenth of the run covers 0.04 and is flagged in 74 %; a linear drift of half a standard deviation covers 0.00 and is flagged in 36 %.
At 32767 samples those flags are 85 %, 64 %, 99.8 % and 64.5 %.
Pooled chains of 20000 samples, `plateau` is true in the null in 96 to 100 % for τ = 1, 10 and 100 at R = 4, 16, 64 and 256 (`slow_excess` above 2.5 in 0 to 6.1 % up to R = 64, `replica_excess` in 0 to 1.7 %),
and the coverage when `plateau` is true is 0.63 to 0.76 (60 to 400 series per entry), 0.66 for τ = 100 at R = 4 and 16 (the chains are 200 τ long: `chains = 0`, the error is the blocked error of chains of that length, as for one chain of 20000: 0.62), against 0.65 to 0.76 for one chain of the
same total samples. A transient of one standard deviation and a drift of half a standard deviation common to the chains, with AR(1) noise of τ = 10 (there the slow levels see it): `plateau` is true in 0 % and 8 % at R = 4, 0 % and 0 % at 16.
**Known failure.** A bias that all chains share is seen only by `slow_excess`, and the chains of that test are only as long as the blocks of a chain allow. With chains too short for the between-chain test (`chains = 0`) it can pass: AR(1) of τ = 100, chains of 20000 samples, a transient of one standard deviation decaying in a tenth of the run: `plateau` is true in 67 % of the series at R = 4 (coverage 0.22) and 36 % at R = 16 (coverage 0.01). Chains stuck at means that differ by 0.1 standard deviations: `plateau` true in 88 % and 61 %, coverage 0.50 and 0.59. No score between chains can see a bias they share, and the missing test is not made a veto, since that blocks every pool of moderate chains; it is `plateau` being necessary and not sufficient.
For the mix with τ = 1000, `plateau` is true in 3.5 % (R = 4) and 0 % (R = 16).
A series without fluctuations, such as an exchange fraction that never changed, reports error 0 and
n_eff = 0, never a perfect measurement.
"""
function estimate(acc::BinningAccumulator)
    n = length(acc)
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    pooled = pooled_levels(acc)
    R, T = chain_spread(acc)
    variance = level -> block_variance(pooled, level)
    return (; mean = pooled.total / n, tested(variance, pooled.counts, R, T, () -> mean_inefficiency(acc))...)
end

# The unbiased variance of the block means of `level` of chain `i`.
function chain_block_variance(acc::BinningAccumulator, i::Int, level::Int)
    k = chain_level(acc, i, COUNTS, level)
    μ = chain_level(acc, i, DEVIATIONS, level) / k
    return max(chain_level(acc, i, SQUARES, level) / k - μ^2, 0.0) * k / (k - 1)
end

# The statistical inefficiency n/n_eff of one chain of `samples` from its own blocks, given `variance(level)` and the
# number of blocks `count(level)`: 1 for a chain without fluctuations, and `Inf` for a chain too short to have a variance.
function chain_inefficiency(variance::F, count::G, samples::Int) where {F, G}
    samples > 1 || return Inf
    v₁ = variance(1)
    squared = v₁ / samples
    for level in 2:NLEVELS
        count(level) >= MIN_BLOCKS || break
        squared = max(squared, variance(level) * 2.0^(level - 1) / samples)
    end
    return squared > 0 ? samples * squared / v₁ : 1.0
end

# The mean over the chains of `acc` that hold samples of their inefficiency: not the largest, which grows with the number of
# chains, since each is read from its own blocks with a noise.
function mean_inefficiency(acc::BinningAccumulator)
    total, R = 0.0, 0
    for i in 1:nchains(acc)
        n = chain_samples(acc, i)
        n > 0 || continue
        total += chain_inefficiency(level -> chain_block_variance(acc, i, level), level -> Int(chain_level(acc, i, COUNTS, level)), n)
        R += 1
    end
    return total / R
end

# The estimate of a series of `N = counts[1]` samples pooled from `R` independent chains whose means have the spread
# `T` (`chain_spread`) and the mean inefficiency of a chain `inefficiency()`, from the unbiased variance
# `variance(level)` of its block means at each level, as the named tuple
# `(; error, effective_samples, slow_excess, chains, replica_excess, plateau)` (see `estimate`).
function tested(variance::F, counts::NTuple{NLEVELS, Int}, R::Int, T::Float64, inefficiency::G) where {F, G}
    be = blocked_error(variance, counts, max(R, 1))
    err, effective_samples = be.error, be.effective_samples
    chains, replica_excess = 0, 0.0
    if R >= MIN_REPLICAS
        N = counts[1]
        reference, longest, ran = 0.0, 0, false
        for level in 1:length(counts)
            k = counts[level]
            k >= MIN_BLOCKS * R || break
            within = max((k - 1) * variance(level) - k * T / N, 0.0) / (k - R)
            reference = max(reference, 2.0^(level - 1) * within)
            longest = level
            ran = true
        end
        # the reference must rest on blocks much longer than the autocorrelation of any chain
        if ran && 2.0^(longest - 1) >= REFERENCE_RESOLUTION * inefficiency()
            chains = R
            replica_excess = reference > 0 ? max(0.0, chi_score(T / ((R - 1) * reference), R - 1)) : (T > 0 ? Inf : 0.0)
            spread = sqrt(T / ((R - 1) * N))
            if replica_excess > MAX_EXCESS && spread > err
                effective_samples *= (err / spread)^2
                err = spread
            end
        end
    end
    plateau = effective_samples >= MIN_EFFECTIVE_SAMPLES && be.slow_excess <= MAX_EXCESS && replica_excess <= MAX_EXCESS
    return (; error = err, effective_samples, be.slow_excess, chains, replica_excess, plateau)
end

# See `tested`. The degrees of freedom of a level are capped at 31, those of a level of a single chain (see `estimate`).
# The squared standard error of the mean of the N samples that a level of blocks of b samples reads
# is variance(level) b/N: the k blocks cover b k ≤ N samples, and k variance(level) alone would overstate it by N/(b k).
function blocked_error(variance::F, counts::NTuple{NLEVELS, Int}, R::Int = 1) where {F}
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
    RatioAccumulator(; stream = 0)

Blocking analysis of the ratio ⟨a⟩/⟨b⟩ of the means of two series sampled together, of the stream `stream`
(see [`BinningAccumulator`](@ref): the default 0 is an ordinary stream, which two default-built accumulators share
and [`pool!`](@ref PathIntegralMonteCarlo.pool!) refuses to pool), for an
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

RatioAccumulator(; stream::Integer = 0) =
    RatioAccumulator(BinningAccumulator(; stream), BinningAccumulator(; stream), BinningAccumulator(; stream))

const OwnRatioAccumulator = RatioAccumulator{OwnBinningAccumulator}

function Base.push!(acc::RatioAccumulator, a::Float64, b::Float64)
    push!(acc.numerator, a)
    push!(acc.denominator, b)
    push!(acc.sum, a + b)
    return acc
end

Base.length(acc::RatioAccumulator) = length(acc.numerator)

function check_pool(dest::RatioAccumulator, src::RatioAccumulator)
    check_pool(dest.numerator, src.numerator)
    check_pool(dest.denominator, src.denominator)
    check_pool(dest.sum, src.sum)
    return nothing
end
function add_pool!(dest::RatioAccumulator, src::RatioAccumulator)
    add_pool!(dest.numerator, src.numerator)
    add_pool!(dest.denominator, src.denominator)
    add_pool!(dest.sum, src.sum)
    return dest
end

function load_chains!(dest::RatioAccumulator, src::RatioAccumulator, streams)
    load_chains!(dest.numerator, src.numerator, streams)
    load_chains!(dest.denominator, src.denominator, streams)
    load_chains!(dest.sum, src.sum, streams)
    return nothing
end
function store_chains!(dest::RatioAccumulator, src::RatioAccumulator)
    store_chains!(dest.numerator, src.numerator)
    store_chains!(dest.denominator, src.denominator)
    store_chains!(dest.sum, src.sum)
    return nothing
end
function select_stream!(acc::RatioAccumulator, key::Int128)
    select_stream!(acc.numerator, key)
    select_stream!(acc.denominator, key)
    select_stream!(acc.sum, key)
    return nothing
end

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
    num, den, ps = pooled_levels(acc.numerator), pooled_levels(acc.denominator), pooled_levels(acc.sum)
    value, ca, cb, d = g(num.total / n, den.total / n)
    variance = level -> combine_variances(block_variance(num, level), block_variance(den, level), block_variance(ps, level), ca, cb) / d^2
    R, T = ratio_spread(acc, ca, cb, d)
    return (; mean = value, tested(variance, num.counts, R, T, () -> mean_inefficiency(acc, ca, cb, d))...)
end

# As for a `BinningAccumulator`, of the linearised series (ca·a + cb·b)/d.
function mean_inefficiency(acc::RatioAccumulator, ca::Float64, cb::Float64, d::Float64)
    total, R = 0.0, 0
    for i in 1:nchains(acc.numerator)
        n = chain_samples(acc.numerator, i)
        n > 0 || continue
        variance = level -> combine_variances(
            chain_block_variance(acc.numerator, i, level), chain_block_variance(acc.denominator, i, level), chain_block_variance(acc.sum, i, level), ca, cb,
        ) / d^2
        total += chain_inefficiency(variance, level -> Int(chain_level(acc.numerator, i, COUNTS, level)), n)
        R += 1
    end
    return total / R
end

combine_variances(va::Float64, vb::Float64, vsum::Float64, ca::Float64, cb::Float64) =
    max(ca^2 * va + 2 * ca * cb * (vsum - va - vb) / 2 + cb^2 * vb, 0.0)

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
    _, ca, cb, d = g(pooled_total(acc.numerator) / n, pooled_total(acc.denominator) / n)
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

function check_pool(dest::HistogramAccumulator, src::HistogramAccumulator)
    dest === src && throw(ArgumentError("cannot pool an accumulator into itself"))
    size(dest.numerators) == size(src.numerators) && size(dest.denominators) == size(src.denominators) ||
        throw(ArgumentError("cannot pool histograms of different shapes"))
    return nothing
end
function add_pool!(dest::HistogramAccumulator, src::HistogramAccumulator)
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

const NLEVELS = 40
# Fewest blocks a level needs for its standard error to count in the estimate.
const MIN_BLOCKS = 32
# Fewest effective samples and largest score of an estimate on its plateau, fewest pooled chains whose
# scatter enters the error and that a drift contrast reads, and the long levels that contrast reads (`estimate`).
const MIN_EFFECTIVE_SAMPLES = 200
const MAX_EXCESS = 2.5
const MIN_REPLICAS = 4
const DRIFT_LEVELS = 2
# Fewest merged blocks of a histogram that the scatter of its chain means is scored against (`block_tests`).
const REFERENCE_BLOCKS = 8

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

Every chain has a stream, the 128-bit key of the generator whose samples it is made of: for a system measured, a
hash of its seed [`rng_seed`](@ref) (for a replica its [`replica_seed`](@ref)), odd and so never the stream 0. [`measure!`](@ref)
of [`Replicas`](@ref) continues the chain of the stream of each replica and opens a new chain for a stream the
accumulator has not seen, so that a chain is never continued by the samples of another, whatever the order of the
calls. [`measure!`](@ref) of a system pushes to an accumulator that holds no samples or the samples of its stream
alone, and refuses one that holds another stream or a pool. The samples pushed with `push!` belong to the stream
`stream`, 0 unless given; [`measure!`](@ref) sets it, and takes over the samples of stream 0 of an accumulator that
holds no other chain. The default 0
is a stream like any other, not an absence: two accumulators built without `stream` and filled with `push!` hold
chains of the same stream, which [`pool!`](@ref PathIntegralMonteCarlo.pool!) refuses to pool.
"""
struct BinningAccumulator{V <: AbstractArray{Float64}, W <: AbstractArray{Int}} <: SampleStore
    deviations::V
    squares::V
    counts::W
    pending::V
    # TOTAL: the sum of all samples; SHIFT: the first sample
    sums::V
    # The mean (about SHIFT) of the first block of every level: a stationary chain has the same expectation for it as for
    # the rest of the chain, which the chains of a pool are tested for (`estimate`).
    first_blocks::V
    # The chains 2, 3, ... of a pool, CHAIN_STRIDE numbers each: the deviations, squares, counts, pending and first block
    # of every level, then TOTAL and SHIFT, as for the first chain above.
    chains::V
    # The label of every chain (`ChainLabel`), the first one and then those of `chains`, STREAM_WORDS numbers each: the
    # high and the low 64 bits of its stream, and the hash of its system. Words beyond the chains are room kept for them,
    # so that emptying allocates nothing.
    streams::W
end

const TOTAL, SHIFT = 1, 2
const CHAIN_STRIDE = 5 * NLEVELS + 2
const STREAM_WORDS = 3

BinningAccumulator(; stream::Integer = 0) = BinningAccumulator(
    zeros(NLEVELS), zeros(NLEVELS), zeros(Int, NLEVELS), zeros(NLEVELS), zeros(2), zeros(NLEVELS), zeros(0), stream_words(Int128(stream)),
)

# What a chain is a chain of: its stream, and the hash of the system that it samples (`hamiltonian_hash`), 0 for samples
# pushed by hand, whose system nobody stated.
struct ChainLabel
    stream::Int128
    system::UInt64
end

# The words of the label of samples pushed by hand, as `streams` holds them.
stream_words(key::Int128) = [(key >> 64) % Int, key % Int, 0]

"""The type of `BinningAccumulator()`, which holds its levels in arrays of its own."""
const OwnBinningAccumulator = BinningAccumulator{Vector{Float64}, Vector{Int}}

# Inlined into the observable that pushes: the loop runs about two levels per sample, and a call costs a third of the
# work (6.3 ns per sample inlined against 9.2 ns as a call on a cluster node, ADR 0147).
@inline function Base.push!(acc::BinningAccumulator, x::Float64)
    acc.counts[1] == 0 && (acc.sums[SHIFT] = x)
    acc.sums[TOTAL] += x
    shift = acc.sums[SHIFT]
    level = 1
    # bounds: every vector holds the levels of `counts`: the constructor gives the five of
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
            # the first block of a level stays
            acc.counts[level] == 1 && (acc.first_blocks[level] = y)
            break
        end
    end
    return acc
end

# The chains of `acc`: the one above, then those of `chains`. A chain without samples is one not yet measured.
nchains(acc::BinningAccumulator) = 1 + length(acc.chains) ÷ CHAIN_STRIDE

# Field `field` (0 deviations, 1 squares, 2 counts, 3 pending, 4 first block) of level `l` of chain `i`, and its sums.
const DEVIATIONS, SQUARES, COUNTS, PENDING, FIRST = 0, 1, 2, 3, 4
function chain_level(acc::BinningAccumulator, i::Int, field::Int, l::Int)
    if i == 1
        field == DEVIATIONS && return acc.deviations[l]
        field == SQUARES && return acc.squares[l]
        field == COUNTS && return Float64(acc.counts[l])
        field == PENDING && return acc.pending[l]
        return acc.first_blocks[l]
    end
    return acc.chains[(i - 2) * CHAIN_STRIDE + field * NLEVELS + l]
end
chain_sum(acc::BinningAccumulator, i::Int, which::Int) =
    i == 1 ? acc.sums[which] : acc.chains[(i - 2) * CHAIN_STRIDE + 5 * NLEVELS + which]
chain_samples(acc::BinningAccumulator, i::Int) = Int(chain_level(acc, i, COUNTS, 1))

function set_chain_level!(acc::BinningAccumulator, i::Int, field::Int, l::Int, x::Float64)
    if i == 1
        field == DEVIATIONS && return acc.deviations[l] = x
        field == SQUARES && return acc.squares[l] = x
        field == COUNTS && return acc.counts[l] = Int(x)
        field == PENDING && return acc.pending[l] = x
        return acc.first_blocks[l] = x
    end
    return acc.chains[(i - 2) * CHAIN_STRIDE + field * NLEVELS + l] = x
end
set_chain_sum!(acc::BinningAccumulator, i::Int, which::Int, x::Float64) =
    i == 1 ? (acc.sums[which] = x) : (acc.chains[(i - 2) * CHAIN_STRIDE + 5 * NLEVELS + which] = x)

# The label of chain `i`, and setting it.
# Both accumulators that hold chains, `BinningAccumulator` and `HistogramAccumulator`, keep the labels in `streams`.
function chain_label(acc, i::Int)
    w = STREAM_WORDS * (i - 1)
    stream = (Int128(acc.streams[w + 1]) << 64) | Int128(reinterpret(UInt64, acc.streams[w + 2]))
    return ChainLabel(stream, reinterpret(UInt64, acc.streams[w + 3]))
end
chain_stream(acc, i::Int) = chain_label(acc, i).stream
function set_chain_label!(acc, i::Int, label::ChainLabel)
    w = STREAM_WORDS * (i - 1)
    acc.streams[w + 1] = (label.stream >> 64) % Int
    acc.streams[w + 2] = label.stream % Int
    acc.streams[w + 3] = label.system % Int
    return acc
end

# Refuse to add samples of the system of hash `system` to `acc`, which holds those of another.
function check_system(acc, system::UInt64)
    for i in 1:nchains(acc)
        system == 0 || chain_samples(acc, i) == 0 || chain_label(acc, i).system in (0, system) || throw(
            ArgumentError("the accumulator holds samples of another system (its temperature, particle number, cell, interaction or potential differs): pool and continue samples of one system only")
        )
    end
    return nothing
end

# The chain of `acc` of the stream `key` that holds samples, 0 for none. A stream has at most one chain in an accumulator.
function find_chain(acc, key::Int128)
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
    for field in DEVIATIONS:FIRST, l in 1:top
        set_chain_level!(dest, i, field, l, held ? chain_level(src, j, field, l) : 0.0)
    end
    for which in (TOTAL, SHIFT)
        set_chain_sum!(dest, i, which, held ? chain_sum(src, j, which) : 0.0)
    end
    held && set_chain_label!(dest, i, chain_label(src, j))
    return dest
end

# The slot of `acc` a chain new to it takes: the first chain when that has no samples, the one `push!` fills, and a
# chain after the others otherwise.
new_chain(acc::BinningAccumulator) = chain_samples(acc, 1) == 0 ? 1 : nchains(acc) + 1

# Chain `k` of `dest` for every label `labels[k]`: the chain of that stream in `src`, or an empty chain of it when
# `src` has none, so that the samples measured into `dest` continue the chain of their stream.
function load_chains!(dest::BinningAccumulator, src::BinningAccumulator, labels)
    for (k, label) in enumerate(labels)
        check_system(src, label.system)
        copy_chain!(dest, k, src, find_chain(src, label.stream))
        set_chain_label!(dest, k, label)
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

# The stream of the samples `measure!` of a system pushes: the first chain of `acc` becomes that of `label` when it is the
# only chain and holds no samples or those of stream 0, the samples added without a stream (by hand, `observe!`,
# `measure_sweeps!`), and it already is when it is labelled with `label` and alone. An accumulator that holds the samples
# of another stream, or the chains of a pool, is refused: a chain of a pool is continued by `measure!` of `Replicas`,
# which measures it in a part of its own (`load_chains!`, `store_chains!`). The check is in line and reads the label.
@inline select_stream!(acc::BinningAccumulator, label::ChainLabel) =
    chain_label(acc, 1) == label && nchains(acc) == 1 ? nothing : take_stream!(acc, label)
@noinline function take_stream!(acc::BinningAccumulator, label::ChainLabel)
    check_system(acc, label.system)
    nchains(acc) == 1 && (chain_samples(acc, 1) == 0 || chain_stream(acc, 1) == 0) || throw(foreign_samples(label.stream))
    set_chain_label!(acc, 1, label)
    return nothing
end
foreign_samples(key::Int128) = ArgumentError(
    "the observables hold samples that are not of the stream $key of the system measured (another system's, or a pool): measure each system into observables of its own and pool! them, or measure Replicas"
)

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
    fill!(acc.first_blocks, 0.0)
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
    levels = ntuple(l -> l <= lmax ? pooled_level(acc, base, shift, l) : (0.0, 0.0, 0.0), Val(NLEVELS))
    deviations = ntuple(l -> levels[l][2], Val(NLEVELS))
    squares = ntuple(l -> levels[l][3], Val(NLEVELS))
    counts = ntuple(l -> Int(levels[l][1]), Val(NLEVELS))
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
mismatch of types, shapes, settings (the bins, cutoff or order an observable was built with) or systems (the samples of
[`measure!`](@ref) know the parameters of theirs, those pushed by hand do not), is found by one pass over every field of `src` and `dest`
that only reads, before anything is pooled: a call that throws leaves `dest` as it was.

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
empty_like(::BinningAccumulator) = BinningAccumulator()
function check_pool(dest::BinningAccumulator, src::BinningAccumulator)
    dest === src && throw(ArgumentError("cannot pool an accumulator into itself"))
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 || continue
        key = chain_stream(src, j)
        check_system(dest, chain_label(src, j).system)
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
    estimate(acc::BinningAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, plateau)
    estimate(observable) -> (; mean, error, effective_samples, slow_excess, chains, plateau)

Mean of all samples, its standard error corrected for autocorrelation by blocking, the
effective sample size, the number of independent samples that error stands for, and three
fields that state what was tested about the error. For an observable it is the estimate of
its scalar: the energy, the mean square pair distance, the exchange fraction.
[`HistogramAccumulator`](@ref) and [`ParameterDerivative`](@ref) return the same tests without
`effective_samples`, read from their blocks (see `estimate` of a `HistogramAccumulator`).

The error is the largest standard error over the levels that hold at least 32 blocks, and
never less than the naive error σ/√n of the n samples, σ² their sample variance. The standard
error of a level of k blocks of b samples is read as the standard deviation of the block means times
√(b/n): the k blocks cover b k ≤ n samples, and √(1/k) would overstate it by √(n/(b k)), up to √2.
The effective sample size is n_eff = σ²/error², between 0 and n; n/n_eff is the statistical
inefficiency, 2τ_int for an integrated autocorrelation time τ_int in samples.

A mode slower than the longest block the error admits, about n/32 samples, lowers the error
and n_eff together and is invisible to both. How it is tested depends on how many independent chains the estimate pools.

One chain, or 2 or 3 pooled ones: `slow_excess` tests the levels with `2R` to `32R - 1` blocks for R chains,
against the plateau, the largest standard error over level 1 and the levels with at least `32R` blocks.
For a stationary series on its plateau, the squared standard error of such a level is the squared
plateau times a variable that is approximately χ²(k - 1)/(k - 1), and each level yields the
Wilson-Hilferty normal score of that variable, with k - 1 capped at 31. The cap is a stated tolerance and not a law: the
plateau is itself the maximum over levels read from few blocks and sits about 19 % below the true error where the blocks are
about 5 autocorrelation times long, and a level of many blocks would, uncapped, score that gap as a slow mode (AR(1) of τ = 100,
16 chains of 20000 samples: `slow_excess` above 2.5 in 19.6 % of null runs uncapped, 6.1 % capped).
`slow_excess` is the largest score, at least 0, and 0 when no level has 2R to 32R - 1 blocks. A drift, a transient, a first half whose mean differs
from the second, and a slow fluctuation all raise it. The test covers whole powers of two samples from the start of the chain, so its last samples, up to the length of the
longest block, are not part of it. `chains` is 0.

Four or more pooled chains ([`pool!`](@ref PathIntegralMonteCarlo.pool!), as `measure!` of [`Replicas`](@ref) does, also over the
independent ladders of one temperature of a tempering run) are independent samples of one distribution, and the estimate reads them
against each other. Chains of different temperatures or systems are never pooled by the package, and must not be.

The error is the larger of the blocked error of the pooled blocks and √(T/((R - 1) n)) with T = Σ nᵢ (mᵢ - m̄)², nᵢ and mᵢ the
samples and the mean of chain i and m̄ the mean of all n samples, which [`replica_error`](@ref) gives, with `effective_samples`
rescaled to it. The scatter has R - 1 degrees of freedom and is read without a model of the correlation inside a chain; it is the
error of the pool when every chain starts from a draw of the target distribution, or has forgotten its start. When it is the error at
small R, ±1 error is a Student interval: it covers 61 % for chain means that are normal at R = 4 (3 degrees of freedom).
The larger of the two is biased high, by 11 to 16 % at R = 4, 8 to 10 % at R = 16, 4 to 5 % at R = 64 and 2 to 3 % at R = 256
(stationary AR(1) chains of 20000 samples, τ = 1 to 100), which keeps the coverage at 0.73 to 0.78 for R = 4.

`slow_excess` is then the largest of three scores: the drift test of the long levels (or the pooled-block test that replaces it),
the drift test of the short levels, and the scatter against the chains' own blocks. One field holds them, since each flags the
same thing, an error that the chains do not support; which one fired is not part of the result.
The **drift test**: per chain and level the accumulator keeps the mean of the first block of the level, from the start of the
chain. The contrast of the first block of b samples against the rest of the chain has mean 0 for a stationary chain, whatever
the correlation time and wherever [`measure!`](@ref) calls ended, since a chain goes on across calls; for independent chains the
contrasts are independent. At a level, a chain with fewer than two blocks is left out, the contrasts are weighted by the inverse
of their variance, 1/b + 1/(nᵢ - b) in units of the variance per sample, and their weighted mean over its standard error is
Student's t with R_l - 1 degrees of freedom for the R_l chains read, which becomes the normal score √((ν - 1/2) ln(1 + t²/ν)),
ν = R_l - 1, within 3 % of the normal quantile of the same two-sided tail from ν = 3. A level of fewer than 4 chains is not read
(R = 4 is the least with a usable t: 5.84 for 1 % two-sided at ν = 3, 9.92 at ν = 2). The **long levels** are the longest at
which the chains holding two blocks carry at least half of the samples, and the one below; their score is the larger of the
two, `Inf` for contrasts that are all equal and not 0, and 0 when all are 0. `chains` is the number of chains the long levels
read, and 0 when neither had 4: the levels of the pooled blocks are then tested as for the chains that carry the weight (the
levels of `2R` to `32R - 1` blocks above, R the number of chains holding two blocks of the longest level), so that a chain too
short to be read never makes the verdict better. The **short levels** are every level of b ≥ 2 samples below the long ones. A
transient of τ samples that all chains share moves the first block of a long level by τ/b of its size and is diluted there;
a short level of b near τ sees it whole. Their first blocks may hold too few samples to be normal (a rare event of a 0/1
observable is absent from most of them), so the scatter of their contrasts is read as at least a quarter of what the variance
of the pooled block means of the level implies. The largest of their scores z over the L levels read enters as √(z² - 2 ln L),
which is at most the normal score of L times the two-sided tail of z: a Bonferroni bound, conservative since the levels share
samples. A drift, transient or step that the chains share gives contrasts of one sign, so that the mean of the contrasts grows
against their scatter as √R; its power still falls with the correlation time, which sets the scatter of each contrast.
The **scatter against the chains' own blocks**: T/(R - 1), the variance per sample that the scatter of the chain means implies,
over b times the variance of the block means of a level about the mean of each chain, at the longest level with at least 32
blocks beyond one per chain. For independent chains started in the target this ratio is F(R - 1, ν) for blocks longer than the
correlation time, and it is scored as a normal variable (the Wilson-Hilferty transformation, Paulson's form for F), with ν capped
at 31: the chains' own variance is low by a relative τ/b, which uncapped degrees of freedom would score as a disagreement once R
is in the thousands (4096 chains of 64 samples, AR(1) of ϕ = 0.5: `plateau` false in 16 % uncapped, 3.5 % capped). Chains that
have not mixed, stuck or frozen at different values, scatter far more than their blocks allow; so do chains much shorter
than their correlation time even when their starts are drawn from the target, and the data cannot tell the two apart. The score
exceeds 2.5 when the ratio exceeds 5.0, 2.9, 2.3, 2.15 and 2.1 at R = 4, 16, 64, 256 and 1024: chains stuck at different values
are seen once the variance of their offsets is about 4, 1.9, 1.3, 1.15 and 1.1 times the variance of the mean of one chain. A
scatter with no variance inside the chains is `Inf`.

`plateau` is `true` when the effective samples of the blocked error are at least 200 and `slow_excess` is at most 2.5, and `false`
otherwise, also for a series without fluctuations. For one to three chains those are `effective_samples`; for a pool whose error is
the scatter of its chain means they are the samples the blocks stand for before `effective_samples` is rescaled, since the
floor is a statement about the blocks and the scatter of R - 1 degrees of freedom would carry its noise into it. It states what was tested, not that the error is right: it is necessary and not sufficient, and it cannot see a mode slower than the run.

**One chain.** Without other chains the only test of a slow mode is the levels of the chain's own blocks and the floor, which
see a mode only if the chain samples it many times: the energy of the hard discs of issue 364, one chain of 3·10⁵ samples,
reports 0.62 of the true error at a coverage of 0.49 with `plateau` true in 96 % of 192 runs, every one above the floor (ADR
0147). The scatter of R ≥ 4 independent chains sees that mode: 0.96 to 1.00 of the true error at R = 4 to 16. One chain
certifies that its own blocks agree, not that the run is long against every mode; for an error that `plateau` certifies,
measure at least four chains ([`Replicas`](@ref) of `count ≥ 4`).

Measured on synthetic series with a known mean (see ADR 0141 for the tables and the script), as the fraction of intervals
mean ± error that contain it (68.3 % nominal), AR(1) of time τ in samples started in its stationary distribution, chains of 20000
samples, 900 series per entry (400 at R = 256).
Null, τ = 1, 10, 100 and R = 4 to 256: `plateau` true in 96.0 to 98.1 % (97.4 % at τ = 100 and R = 4, ADR 0147), `slow_excess`
above 2.5 in 1.9 to 4.0 %, coverage 0.68 to 0.78. τ = 1000, whose chains are 20 τ long: `plateau` true in 0 % at R = 4 and 19 % at 16 (n_eff below the floor) and 97 % at 64
and 256, coverage 0.67 to 0.76; the scatter against the chains' own blocks does not flag them, since the level it reads has blocks
of 8 τ at R ≥ 64. 4096 chains of 64 samples of white noise: 98.0 %. A sparse 0/1 series (events with probability 0.002 to 0.02,
chains of 4000 samples, R = 4 to 64): 94.8 to 97.4 %.
Every chain started at x₀ = 0.5, 1 or 2 standard deviations, τ = 10, 100 and 1000, R = 16 to 1024 (400 series each): `plateau` is
true in more than 10 % of the series only for x₀ = 0.5 at R = 16 and τ = 10 or 100 (62 % and 50 %, coverage 0.76 and 0.79 among them),
and a start that the run has not discarded is flagged long before it biases the mean; discard the thermalisation. **Limit.** No level
sees a bias of the mean below about 3/√(2n/τ) errors, n the length of a chain: 0.5 errors at n = 20 τ, where x₀ = 0.5, τ = 1000,
R = 16 passes in 9.8 % of the series with a coverage of 0.39 among them.
A transient of one standard deviation decaying in a tenth of the run, shared by all chains, with τ = 100 noise: `plateau` true in
74 % at R = 4, 8.7 % at 8 and 0 % from 16; with τ = 10 noise in 1.3 % at R = 4 (a drift of half a standard deviation: 9.4 %) and
0 % at 16. **Limit.** At R = 4 the drift test has 3 degrees of freedom, and the τ = 100 transient is flagged in 27 % of the series.
Chains stuck at means 0.1 standard deviations apart (τ = 100): flagged in 10 to 35 % for R = 4 to 1024, and the coverage is 0.67
to 0.69 whether flagged or not, since the scatter is the error. Frozen chains, or chains of τ = 10⁶, started at different values:
`plateau` false for every R from 4 to 1024.
A series without fluctuations, such as an exchange fraction that never changed, reports error 0 and
n_eff = 0, never a perfect measurement.
"""
function estimate(acc::BinningAccumulator)
    n = length(acc)
    n > 1 || throw(ArgumentError("need at least two samples, have $n"))
    total, t = binning_tests(acc)
    return (; mean = total / n, public_tests(t)...)
end

# The pooled sum of `acc` and the named tuple of `tested` of its series.
function binning_tests(acc::BinningAccumulator)
    pooled = pooled_levels(acc)
    R, T = chain_spread(acc)
    variance = level -> block_variance(pooled, level)
    drift = () -> drift_test((i, l) -> first_minus_rest(acc, i, l), i -> chain_samples(acc, i), variance, nchains(acc))
    mixing = () -> begin
        l, dof = within_level(acc)
        mixing_score(T, R, within_squares(acc, l), dof, l)
    end
    return pooled.total, tested(variance, pooled.counts, R, T, drift, mixing)
end

# The mean of the first block of level `l` of chain `i` minus the mean of the rest of the chain, from the first block
# and the sum of the deviations of the chain (both about its shift): (n y - Σ(x - shift))/(n - b) for blocks of b samples.
function first_minus_rest(acc::BinningAccumulator, i::Int, l::Int)
    n = chain_samples(acc, i)
    return (n * chain_level(acc, i, FIRST, l) - chain_level(acc, i, DEVIATIONS, 1)) / (n - 2^(l - 1))
end

# The largest `z` of the normal scores of `count` tests as one score: √(z² - 2 ln count), at least 0, which never exceeds
# the normal score of `count` times the two-sided tail of z, a Bonferroni bound, conservative for tests that are positively
# dependent (the levels of one chain, the points of one histogram).
combined_score(z::Float64, count::Int) = sqrt(max(z^2 - 2 * log(count), 0.0))

# Normal score of Student's t with `ν` degrees of freedom: z with z² = (ν - 1/2) ln(1 + t²/ν), within 3 % of the normal
# quantile with the same two-sided tail from ν = 3.
student_score(t::Float64, ν::Int) = sqrt((ν - 0.5) * log1p(t^2 / ν))

# The drift test of a pool of independent chains (`estimate`), as `(score, chains, carrying)`. The long levels read are the
# longest level at which the chains holding two blocks carry at least half of all samples, and the one below; `carrying` is
# the number of those chains. At level l of blocks of b samples, chain i of n_i ≥ 2b samples has the contrast
# `difference(i, l)` of its first block against the rest of it, of mean 0 for a stationary chain and of variance proportional
# to w_i = 1/b + 1/(n_i - b) once b is longer than the correlation time; a chain with fewer samples is left out of the level.
# The weighted mean of the contrasts, weights 1/w_i, over its standard error from their weighted scatter is Student's t with
# R_l - 1 degrees of freedom for the R_l chains read, scored by `student_score`. A level of fewer than `MIN_REPLICAS` chains is
# not read. The short levels, every level of b ≥ 2 below the long ones, see a transient shorter than the run, whose contrast
# a long level dilutes by its length over b. Their first blocks may hold too few samples to be normal, so their scatter is
# floored at a quarter of what the variance `variance(l)` of the pooled block means implies, b variance(l)/4; and the
# largest of their scores z over the L levels read is reduced to √(z² - 2 ln L), which never exceeds the normal score of L times
# the two-sided tail of z, a Bonferroni bound over levels that are positively dependent. `score` is the largest over the
# long levels and the reduced short score; `chains` the most chains a long level read, 0 when none was.
function drift_test(difference::F, samples::S, variance::V, nchains::Int) where {F, S, V}
    N, top = 0, 0
    for i in 1:nchains
        N += samples(i)
        top = max(top, bit_length(samples(i)) - 1)
    end
    carrying = 0
    while top >= 1
        held, carrying = 0, 0
        for i in 1:nchains
            samples(i) >= 2^top && (held += samples(i); carrying += 1)
        end
        (top == 1 || 2 * held >= N) && break
        top -= 1
    end
    excess, chains = 0.0, 0
    for level in top:-1:max(top - DRIFT_LEVELS + 1, 1)
        score, R = level_drift(difference, samples, nchains, level, 0.0)
        R >= MIN_REPLICAS || continue
        chains = max(chains, R)
        excess = max(excess, score)
    end
    short, levels = 0.0, 0
    for level in (top - DRIFT_LEVELS):-1:2
        score, R = level_drift(difference, samples, nchains, level, 2.0^(level - 1) * variance(level) / 4)
        R >= MIN_REPLICAS || continue
        levels += 1
        short = max(short, score)
    end
    levels > 0 && (excess = max(excess, combined_score(short, levels)))
    return excess, chains, carrying
end

# The score of the contrasts of `level` and the number of chains it reads (`drift_test`), their scatter per sample read as at
# least `floor`: `Inf` for contrasts that are all equal and not 0, 0 when all are 0.
function level_drift(difference::F, samples::S, nchains::Int, level::Int, floor::Float64) where {F, S}
    b = 2^(level - 1)
    R, W, mean, M2 = 0, 0.0, 0.0, 0.0
    for i in 1:nchains
        n = samples(i)
        n >= 2b || continue
        u = 1 / (1 / b + 1 / (n - b))
        d = difference(i, level)
        R += 1
        W += u
        δ = d - mean
        mean += δ * u / W
        M2 += u * δ * (d - mean)
    end
    R >= MIN_REPLICAS || return 0.0, R
    s2 = max(M2 / (R - 1), floor)
    s2 > 0 || return (mean == 0 ? 0.0 : Inf), R
    t = mean * sqrt(W / s2)
    return student_score(t, R - 1), R
end

# The level the within-chain variance is read from (`mixing_score`) and its degrees of freedom Σ (kᵢ - 1) over the chains
# that hold kᵢ ≥ 2 blocks of it: the longest level with at least `MIN_BLOCKS` of them, else level 1.
function within_level(acc::BinningAccumulator)
    top = 1
    for i in 1:nchains(acc)
        top = max(top, bit_length(chain_samples(acc, i)) - 1)
    end
    dof = 0
    for l in top:-1:1
        dof = 0
        for i in 1:nchains(acc)
            n = chain_samples(acc, i)
            (n > 0 && l <= bit_length(n)) || continue
            dof += max(Int(chain_level(acc, i, COUNTS, l)) - 1, 0)
        end
        dof >= MIN_BLOCKS && return l, dof
    end
    return 1, dof
end

# The sum over the chains of the squared deviations of their block means of level `l` from the mean of their own blocks.
function within_squares(acc::BinningAccumulator, l::Int)
    s = 0.0
    for i in 1:nchains(acc)
        n = chain_samples(acc, i)
        (n > 0 && l <= bit_length(n)) || continue
        k = chain_level(acc, i, COUNTS, l)
        k >= 2 || continue
        d = chain_level(acc, i, DEVIATIONS, l)
        s += max(chain_level(acc, i, SQUARES, l) - d^2 / k, 0.0)
    end
    return s
end

# The scatter of the means of R chains against what their own blocks allow: T/(R - 1) (`chain_spread`) over the variance
# per sample read inside the chains, b times the within-chain variance `squares/dof` of the block means of level l, b =
# 2^(l-1). For independent chains started in the target and blocks longer than the correlation time the ratio is F(R - 1, dof),
# scored by `f_score` with the degrees of freedom of the chains' own variance capped at 31, as those of a level in
# `level_excess`: it is low by a relative O(τ/b), which uncapped degrees of freedom would score as a disagreement once R is in the
# thousands. A scatter with no variance inside the chains is `Inf`, no scatter at all 0.
function mixing_score(T::Float64, R::Int, squares::Float64, dof::Int, l::Int)
    within = dof > 0 ? squares / dof * 2.0^(l - 1) : 0.0
    within > 0 || return T > 0 ? Inf : 0.0
    return f_score(T / (R - 1) / within, R - 1, min(dof, MIN_BLOCKS - 1))
end

# Normal score of an F(ν₁, ν₂) variable q, the Wilson-Hilferty transformation of both χ² variables (Paulson); it is
# `chi_score(q, ν₁)` for ν₂ → ∞.
function f_score(q::Float64, ν₁::Int, ν₂::Int)
    isfinite(q) || return q == Inf ? Inf : NaN
    a, c = 2 / (9ν₁), 2 / (9ν₂)
    r = cbrt(q)
    return ((1 - c) * r - (1 - a)) / sqrt(a + c * r^2)
end

# The estimate of a series of `N = counts[1]` samples pooled from `R` independent chains whose means have the spread
# `T` (`chain_spread`), from the unbiased variance `variance(level)` of its block means at each level, as the named tuple
# `(; error, effective_samples, slow_excess, chains, plateau)` (see `estimate`). With R ≥ MIN_REPLICAS chains the error is at
# least the spread of the chain means, `drift()` is the drift test as `(score, chains, carrying)` and `mixing()` the score of
# the spread against the chains' own blocks. When the long levels of the drift test read no chains, the levels of the pooled
# blocks are tested as for the chains that carry the weight of the estimate, so that a chain too short to be read does not change
# the levels, and the larger of that score and the drift score of the short levels is kept.
function tested(variance::F, counts::NTuple{NLEVELS, Int}, R::Int, T::Float64, drift::G, mixing::H) where {F, G, H}
    err, effective_samples = blocked_error(variance, counts)
    # the floor of `plateau` is a statement about the blocks: it reads their effective samples, not those of the scatter of
    # R - 1 degrees of freedom that may replace the error below (ADR 0147)
    blocked_samples = effective_samples
    slow_excess, chains, carrying = R >= MIN_REPLICAS ? drift() : (0.0, 0, R)
    chains == 0 && (slow_excess = max(slow_excess, level_excess(variance, counts, max(carrying, 1))))
    if R >= MIN_REPLICAS
        spread = sqrt(T / ((R - 1) * counts[1]))
        if spread > err
            effective_samples *= (err / spread)^2
            err = spread
        end
        slow_excess = max(slow_excess, mixing())
    end
    plateau = blocked_samples >= MIN_EFFECTIVE_SAMPLES && slow_excess <= MAX_EXCESS
    return (; error = err, effective_samples, slow_excess, chains, plateau, blocked_samples)
end

# The fields of `tested` that `estimate` returns; `blocked_samples`, the effective samples of the blocked error that the floor
# of `plateau` reads, is read for the projections of a histogram (`scores`).
public_tests(t) = (; t.error, t.effective_samples, t.slow_excess, t.chains, t.plateau)

# The error and effective samples of `tested`. The squared standard error of the mean of the N samples that a level of
# blocks of b samples reads is variance(level) b/N: the k blocks cover b k ≤ N samples, and k variance(level) alone would
# overstate it by N/(b k).
function blocked_error(variance::F, counts::NTuple{NLEVELS, Int}) where {F}
    N = counts[1]
    err = sqrt(variance(1) / N)
    for level in 2:length(counts)
        counts[level] >= MIN_BLOCKS || break
        err = max(err, sqrt(variance(level) * 2.0^(level - 1) / N))
    end
    return err, err > 0 ? variance(1) / err^2 : 0.0
end

# The score of the levels of 2R to 32R - 1 blocks against the plateau, the largest standard error over level 1 and the levels
# of at least 32R blocks (see `estimate`). The degrees of freedom of a level are capped at 31, those of a level of a single chain.
function level_excess(variance::F, counts::NTuple{NLEVELS, Int}, R::Int) where {F}
    N = counts[1]
    squared = level -> variance(level) * 2.0^(level - 1) / N
    plateau = squared(1)
    for level in 2:length(counts)
        counts[level] >= MIN_BLOCKS * R || break
        plateau = max(plateau, squared(level))
    end
    slow_excess = 0.0
    plateau > 0 || return slow_excess
    for level in 2:length(counts)
        k = counts[level]
        k >= 2R || break
        k < MIN_BLOCKS * R || continue
        slow_excess = max(slow_excess, chi_score(squared(level) / plateau, min(k - 1, MIN_BLOCKS - 1)))
    end
    return slow_excess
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

"""
    estimate(acc::RatioAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, plateau)

The ratio R = ⟨a⟩/⟨b⟩ of the means, its standard error, its effective sample size, its
`slow_excess`, `chains` and `plateau`, all those of the linearised series (a - R b)/⟨b⟩ under the blocking of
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
    delta_method(g, acc::RatioAccumulator) -> (; mean, error, effective_samples, slow_excess, chains, plateau)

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
    difference(i, l) = (ca * first_minus_rest(acc.numerator, i, l) + cb * first_minus_rest(acc.denominator, i, l)) / d
    drift = () -> drift_test(difference, i -> chain_samples(acc.numerator, i), variance, nchains(acc.numerator))
    mixing = () -> begin
        l, dof = within_level(acc.numerator)
        squares = combine_variances(within_squares(acc.numerator, l), within_squares(acc.denominator, l), within_squares(acc.sum, l), ca, cb) / d^2
        mixing_score(T, R, squares, dof, l)
    end
    return (; mean = value, public_tests(tested(variance, num.counts, R, T, drift, mixing))...)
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

# The projections of a histogram (see `HistogramAccumulator`): NPROJECTIONS weighted sums of every point of a sample, read
# from every `projection_stride`-th sample of each chain. The weights of point k at the grid position (i₁, i₂, i₃) of the
# histogram's shape (n₁, n₂, n₃) are 1 for the numerators and, separately, for the denominators; the centred coordinate
# u_d = (i_d - (n_d + 1)/2)/n_d of every axis; v_d = u_d² - (n_d² - 1)/(12 n_d²), the centred second moment; the
# alternating sign (-1)^(i₁ + i₂ + i₃), opposite on neighbours along every axis; a pseudo-random sign s_k, the top bit
# of the SplitMix64 finalizer of k, which is not alternating on any run of consecutive points (the parity of the bits of
# a single product k·C is, on the first eight); and the mixed moments u₁u₂, u₁u₃, u₂u₃ of the pairs of axes, which see a
# tilt of the shape at fixed moments along each axis. An axis of length 1 has no moments, and its two projections and
# the mixed ones of the pairs it is in are not read. In the order of `project_sample!`: total, weight, signed, m₁, q₁, m₂,
# q₂, m₃, q₃, alternating, m₁₂, m₁₃, m₂₃.
const NPROJECTIONS = 13
# The stride grows with the points, so that reading a sample costs a bounded time per sample whatever the shape.
const PROJECTION_STRIDE = 64
const PROJECTION_POINTS = 64
projection_stride(P::Int) = PROJECTION_STRIDE * cld(P, PROJECTION_POINTS)
@inline function projection_sign(k::Int)
    z = UInt64(k) * 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return (z ⊻ (z >> 31)) >> 63 == 0 ? 1.0 : -1.0
end

"""
    HistogramAccumulator(npoints; denominators = 1, stream = 0)
    HistogramAccumulator(shape; denominators = 1, stream = 0)

Batch-means analysis of a histogram or profile whose `npoints` points are ratios of two
averages, ⟨aᵢ⟩/⟨bᵢ⟩, sampled together. Each sample adds to the numerators aᵢ of its points
([`add_numerator!`](@ref PathIntegralMonteCarlo.add_numerator!)) and to the denominators
([`add_denominator!`](@ref PathIntegralMonteCarlo.add_denominator!)), and ends with
[`end_sample!`](@ref PathIntegralMonteCarlo.end_sample!). With `denominators = 1` every point shares one
denominator, such as the number of samples or of closed configurations; with
`denominators = npoints` point i has its own, such as the density of the bin of a local
fraction. A `shape` of one to three axes, `(n₁, n₂, n₃)`, lays the `prod(shape)` points out
on a grid, point i₁ + n₁(i₂ - 1) + n₁n₂(i₃ - 1) at (i₁, i₂, i₃); `npoints` is the shape
`(npoints,)`. Throws an `ArgumentError` for any other denominator count, for more than 10⁶
points, and for a shape of more than three axes.

The samples are summed into consecutive blocks of equal length, 64 of them: when every block
is complete, neighbours are merged in pairs and the block length doubles, so a run of any
length ends with 32 to 63 complete blocks, each as long as the run divided by that number.
The memory is 65 histograms of numerators and 65 of denominators, whatever the run length:
520 bytes per point with a shared denominator, 1040 with one per point, at most 1.1 GB. A
sample costs only its additions, as for a histogram of means; the error of each point
follows from the spread of its block means ([`estimate`](@ref)).

The blocks of pooled chains ([`pool!`](@ref PathIntegralMonteCarlo.pool!), [`measure!`](@ref) of
[`Replicas`](@ref)) are added block by block, each chain from its own first sample, so that a block
holds the same stretch of every chain, and every chain beyond the first also keeps its own sums of the
numerators and denominators of every point and its sample count, 8 bytes per point and denominator, so
that `estimate` reads the scatter of the chain means. Every chain has a stream, as in
[`BinningAccumulator`](@ref): a measurement adds to the chain of the stream of its system and goes on
from where that chain stopped, [`measure!`](@ref) of a system refuses a histogram that holds another
stream or a pool, and [`pool!`](@ref PathIntegralMonteCarlo.pool!) refuses two accumulators that hold a
chain of the same stream. The samples added by hand belong to the stream `stream`, 0 unless
given.

Every `S`-th sample of each chain, `S = 64⌈npoints/64⌉`, is also read whole, and thirteen weighted
sums of it, its projections, are pushed to a [`BinningAccumulator`](@ref) each: the sum of the
numerators, the sum of the denominators, the centred first and second moments of the numerators along
each axis of the shape, the mixed second moment of each pair of axes, a sum with signs alternating
between neighbouring points, and a sum with a pseudo-random sign per point. They are scalar series,
with the blocking and chain analysis of a scalar, from which `estimate` reads the drift test of the
chains and the floor of effective samples (see `estimate`). A slow change of the total weight, of the
position, of the width or of the tilt of the shape moves one of them in full. A slow change beyond
second order at fixed lower moments, such as a Gaussian profile flattening towards a Thomas-Fermi one
of the same width, or the peaks of a pair correlation sharpening at fixed first and second moments,
moves only the two signed sums, which add the noise of every point to it, so one chain does not
certify it: measure at least four chains, whose scatter `estimate` tests point by
point. Reading a sample costs a pass over the points per `S` samples, and a scan of them when no
numerator was added to it.
"""
struct HistogramAccumulator{M <: AbstractArray{Float64}, Z <: AbstractArray{Int}, V <: AbstractArray{Float64}, P} <: SampleStore
    # npoints × (NBLOCKS + 1): numerator sums of each block, and in column SPARE_COLUMN the sample being read
    numerators::M
    denominators::M  # 1 or npoints × (NBLOCKS + 1), as `numerators`
    # HIST_STATE_ENTRIES: block length, complete blocks, samples of the block being filled, samples, the columns before the
    # one a sample adds to (the complete blocks, or NBLOCKS for a read sample), the sample count at which the next read
    # sample closes, the stride of the reads, and n₁, n₂ of the shape. The column is held less one, as the complete blocks
    # are, so that `add_numerator!` indexes as with them; held as the column, it cost Density 18 % (a register spilled in
    # its loop).
    state::Z
    # The chains 2, 3, ... of a pool, `chain_stride` numbers each: the numerator sum of every point, the sum of every
    # denominator and the sample count. The first chain is what the blocks hold beyond them, so that a sample adds to
    # the blocks alone.
    chains::V
    # The label of every chain, the first one and then those of `chains`, STREAM_WORDS numbers each.
    streams::Z
    # The accumulators of the projections, `projections[q]` that of projection q: a `ProjectionStore` for a histogram of
    # its own, a tuple of views for a chain of a batch.
    projections::P
end

# The projection accumulators of a histogram, held as the eight fields of a `BinningAccumulator` for each of them in eight
# vectors, and `store[q]` the accumulator of projection q, built on the vectors of q. A histogram that held the thirteen
# accumulators in line held 104 references, and every call that passes the observables, and every dynamic call such as
# `measure!` from global scope, copies them: the store keeps a histogram at the size of a scalar observable.
struct ProjectionStore
    deviations::Vector{Vector{Float64}}
    squares::Vector{Vector{Float64}}
    counts::Vector{Vector{Int}}
    pending::Vector{Vector{Float64}}
    sums::Vector{Vector{Float64}}
    first_blocks::Vector{Vector{Float64}}
    chains::Vector{Vector{Float64}}
    streams::Vector{Vector{Int}}
end
function ProjectionStore(accs::NTuple{NPROJECTIONS, OwnBinningAccumulator})
    return ProjectionStore(
        [a.deviations for a in accs], [a.squares for a in accs], [a.counts for a in accs], [a.pending for a in accs],
        [a.sums for a in accs], [a.first_blocks for a in accs], [a.chains for a in accs], [a.streams for a in accs],
    )
end
@inline Base.getindex(s::ProjectionStore, q::Int) = BinningAccumulator(
    s.deviations[q], s.squares[q], s.counts[q], s.pending[q], s.sums[q], s.first_blocks[q], s.chains[q], s.streams[q],
)
Base.length(::ProjectionStore) = NPROJECTIONS
Base.eachindex(::ProjectionStore) = Base.OneTo(NPROJECTIONS)
@inline Base.iterate(s::ProjectionStore, q::Int = 1) = q > NPROJECTIONS ? nothing : (s[q], q + 1)

const HIST_BLOCK_LENGTH, HIST_COMPLETE, HIST_FILLING, HIST_SAMPLES = 1, 2, 3, 4
const HIST_BEFORE, HIST_NEXT_READ, HIST_STRIDE, HIST_N1, HIST_N2 = 5, 6, 7, 8, 9
const HIST_STATE_ENTRIES = 9
const SPARE_COLUMN = NBLOCKS + 1

const OwnHistogramAccumulator = HistogramAccumulator{Matrix{Float64}, Vector{Int}, Vector{Float64}, ProjectionStore}

HistogramAccumulator(npoints::Integer; denominators::Integer = 1, stream::Integer = 0) =
    HistogramAccumulator((Int(npoints),); denominators, stream)
function HistogramAccumulator(shape::Dims; denominators::Integer = 1, stream::Integer = 0)
    length(shape) <= 3 || throw(ArgumentError("a histogram has at most three axes, got the shape $shape"))
    all(>=(1), shape) || throw(ArgumentError("every axis of a histogram has at least one point, got the shape $shape"))
    npoints = prod(shape)
    npoints <= MAX_POINTS || throw(ArgumentError("a histogram holds at most $MAX_POINTS points, got $npoints"))
    denominators in (1, npoints) ||
        throw(ArgumentError("a histogram of $npoints points has 1 or $npoints denominators, got $denominators"))
    n1, n2 = get(shape, 1, 1), get(shape, 2, 1)
    return HistogramAccumulator(
        zeros(npoints, SPARE_COLUMN), zeros(denominators, SPARE_COLUMN), histogram_state(npoints, n1, n2), zeros(0),
        stream_words(Int128(stream)), ProjectionStore(ntuple(_ -> BinningAccumulator(; stream), Val(NPROJECTIONS))),
    )
end

# The state of a histogram without samples, of `npoints` points with the first two axes `n1`, `n2` of its shape.
function histogram_state(npoints::Int, n1::Int, n2::Int)
    stride = projection_stride(npoints)
    return [1, 0, 0, 0, 0, stride, stride, n1, n2]
end

# The shape of `acc` as three axes, and an empty histogram of the same shape and denominators.
function histogram_shape(acc::HistogramAccumulator)
    n1, n2 = acc.state[HIST_N1], acc.state[HIST_N2]
    return (n1, n2, size(acc.numerators, 1) ÷ (n1 * n2))
end
empty_like(acc::HistogramAccumulator) = HistogramAccumulator(histogram_shape(acc); denominators = size(acc.denominators, 1))

# The numbers a chain beyond the first takes in `chains`: the sums of the points and of the denominators, and the samples.
chain_stride(acc::HistogramAccumulator) = size(acc.numerators, 1) + size(acc.denominators, 1) + 1
nchains(acc::HistogramAccumulator) = 1 + length(acc.chains) ÷ chain_stride(acc)

# Entry `e` of chain `i ≥ 2`: the numerator sum of point e for e ≤ npoints, then the denominator sums, then the samples.
stored_chain(acc::HistogramAccumulator, i::Int, e::Int) = acc.chains[(i - 2) * chain_stride(acc) + e]

# The sample count of chain `i`; the first chain holds the samples of the blocks that the others do not.
function chain_samples(acc::HistogramAccumulator, i::Int)
    stride = chain_stride(acc)
    i == 1 || return Int(stored_chain(acc, i, stride))
    n = acc.state[HIST_SAMPLES]
    for c in 2:nchains(acc)
        n -= Int(stored_chain(acc, c, stride))
    end
    return n
end

# The sums of chain `j` as a new vector laid out as a slot of `chains` (`stored_chain`); those of the first chain are the
# totals of the blocks less the other chains, summed column by column.
function chain_sums(acc::HistogramAccumulator, j::Int)
    stride, P = chain_stride(acc), size(acc.numerators, 1)
    j == 1 || return acc.chains[((j - 2) * stride + 1):((j - 1) * stride)]
    sums = zeros(stride)
    for l in 1:columns_in_use(acc), e in axes(acc.numerators, 1)
        sums[e] += acc.numerators[e, l]
    end
    for l in 1:columns_in_use(acc), e in axes(acc.denominators, 1)
        sums[P + e] += acc.denominators[e, l]
    end
    sums[stride] = acc.state[HIST_SAMPLES]
    for c in 2:nchains(acc), e in 1:stride
        sums[e] -= stored_chain(acc, c, e)
    end
    return sums
end

# Append chain `j` of `src` to the chains of `dest` beyond the first, or add it to chain `i ≥ 2` of `dest`. The sums
# are read before `dest` grows, so that `src` may be `dest`.
function append_chain!(dest::HistogramAccumulator, src::HistogramAccumulator, j::Int)
    sums = chain_sums(src, j)
    label = chain_label(src, j)
    append!(dest.chains, sums)
    i = nchains(dest)
    length(dest.streams) < STREAM_WORDS * i && resize!(dest.streams, STREAM_WORDS * i)
    set_chain_label!(dest, i, label)
    return dest
end
function add_to_chain!(dest::HistogramAccumulator, i::Int, src::HistogramAccumulator, j::Int)
    stride = chain_stride(dest)
    view(dest.chains, ((i - 2) * stride + 1):((i - 1) * stride)) .+= chain_sums(src, j)
    return dest
end

# The chains of `src` into `dest`, before its blocks are added (`add_blocks!`): a chain of a stream that `dest` holds
# goes on as that chain, a chain of a new stream takes the first chain of `dest` when that holds no samples, so that its
# sums are those of the blocks, and is appended otherwise.
function add_chains!(dest::HistogramAccumulator, src::HistogramAccumulator)
    free = chain_samples(dest, 1) == 0
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 || continue
        label = chain_label(src, j)
        i = find_chain(dest, label.stream)
        if i == 0 && free
            set_chain_label!(dest, 1, label)
            free = false
        elseif i == 0
            append_chain!(dest, src, j)
        elseif i >= 2
            add_to_chain!(dest, i, src, j)
        end
    end
    return dest
end

"""
    add_numerator!(acc::HistogramAccumulator, i, a)

Add `a` to the numerator of point `i` in the current sample. Throws a `BoundsError` for a
point outside the histogram.
"""
function add_numerator!(acc::HistogramAccumulator, i::Int, a::Float64)
    acc.numerators[i, acc.state[HIST_BEFORE] + 1] += a
    return acc
end

"""
    add_denominator!(acc::HistogramAccumulator, j, b)

Add `b` to denominator `j` in the current sample: `j = 1` when the points share one
denominator, the point otherwise. Throws a `BoundsError` for a denominator the histogram
does not have.
"""
function add_denominator!(acc::HistogramAccumulator, j::Int, b::Float64)
    acc.denominators[j, acc.state[HIST_BEFORE] + 1] += b
    return acc
end

"""
    end_sample!(acc::HistogramAccumulator)

Close the current sample: what [`add_numerator!`](@ref PathIntegralMonteCarlo.add_numerator!) and
[`add_denominator!`](@ref PathIntegralMonteCarlo.add_denominator!) added since the last call is one sample. A
sample may add nothing, and then counts with zero numerators and denominators.
"""
function end_sample!(acc::HistogramAccumulator)
    # The schedule of the reads compares the sample count, which a sample updates anyway, with the count at which the
    # next read sample closes: a sample that is not read stores nothing more than the count and the filling of its
    # block, and the column it adds to changes only when a block completes or a read sample is next.
    st = acc.state
    n = st[HIST_SAMPLES] + 1
    n == st[HIST_NEXT_READ] && return read_sample!(acc)
    st[HIST_SAMPLES] = n
    filling = st[HIST_FILLING] + 1
    st[HIST_FILLING] = filling
    filling == st[HIST_BLOCK_LENGTH] && complete_block!(acc)
    n + 1 == st[HIST_NEXT_READ] && (st[HIST_BEFORE] = NBLOCKS)
    return nothing
end

# A read sample closes: its projections, then the blocks, and the next read S samples on. S ≥ 64, so the sample after
# a read sample is not one.
@noinline function read_sample!(acc::HistogramAccumulator)
    st = acc.state
    project_sample!(acc)
    st[HIST_SAMPLES] += 1
    st[HIST_FILLING] += 1
    st[HIST_FILLING] == st[HIST_BLOCK_LENGTH] && complete_block!(acc)
    st[HIST_NEXT_READ] += st[HIST_STRIDE]
    st[HIST_BEFORE] = st[HIST_COMPLETE]
    return nothing
end

# The read sample, which the writers added to SPARE_COLUMN: its projections are pushed, and it is moved to the block
# being filled. The projections are exact sums of the sample alone, the same whatever the blocks hold. Kept out of line,
# so that `end_sample!` inlines into the observable.
@noinline function project_sample!(acc::HistogramAccumulator)
    A, B, st = acc.numerators, acc.denominators, acc.state
    l, n1, n2 = st[HIST_COMPLETE] + 1, st[HIST_N1], st[HIST_N2]
    n3 = size(A, 1) ÷ (n1 * n2)
    total, signed, alternating, m1, q1, m2, q2, m3, q3 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    m12, m13, m23 = 0.0, 0.0, 0.0
    (c1, r1, s1), (c2, r2, s2), (c3, r3, s3) = axis_weights(n1), axis_weights(n2), axis_weights(n3)
    # A sample whose column is zero, one to which no numerator was added, has zero numerator projections: the sums over
    # its points, which would add zeros to the block, are not taken. A scan for a nonzero point stops at the first, and
    # costs a fraction of the sums; a flag set by `add_numerator!` cost PermutationCycles 12 % in its stores.
    if !all(iszero, view(A, :, SPARE_COLUMN))
        k = 0
        for i3 in 1:n3
            plane, pm1, pm2 = 0.0, 0.0, 0.0
            for i2 in 1:n2
                row, rm, rq = 0.0, 0.0, 0.0
                for i1 in 1:n1
                    k += 1
                    a = A[k, SPARE_COLUMN]
                    A[k, l] += a
                    A[k, SPARE_COLUMN] = 0.0
                    u = (i1 - c1) * r1
                    row += a
                    rm += u * a
                    rq += (u * u - s1) * a
                    signed += projection_sign(k) * a
                    alternating += isodd(i1 + i2 + i3) ? -a : a
                end
                m1 += rm
                q1 += rq
                pm1 += rm
                u = (i2 - c2) * r2
                m2 += u * row
                q2 += (u * u - s2) * row
                m12 += u * rm
                pm2 += u * row
                plane += row
            end
            u = (i3 - c3) * r3
            m3 += u * plane
            q3 += (u * u - s3) * plane
            m13 += u * pm1
            m23 += u * pm2
            total += plane
        end
    end
    weight = 0.0
    for j in axes(B, 1)
        b = B[j, SPARE_COLUMN]
        B[j, l] += b
        B[j, SPARE_COLUMN] = 0.0
        weight += b
    end
    # an axis of one point has no moments: its projections, and the mixed ones of the pairs it is in, stay without samples
    p = acc.projections
    push!(p[1], total)
    push!(p[2], weight)
    push!(p[3], signed)
    size(A, 1) > 1 && push!(p[10], alternating)
    n1 > 1 && (push!(p[4], m1); push!(p[5], q1))
    n2 > 1 && (push!(p[6], m2); push!(p[7], q2))
    n3 > 1 && (push!(p[8], m3); push!(p[9], q3))
    n1 > 1 && n2 > 1 && push!(p[11], m12)
    n1 > 1 && n3 > 1 && push!(p[12], m13)
    n2 > 1 && n3 > 1 && push!(p[13], m23)
    return nothing
end

# For an axis of n points, the centre c, the scale r and the mean s of u² over the axis of the centred coordinate
# u = (i - c) r of position i, so that u and u² - s have zero mean over the axis.
axis_weights(n::Int) = ((n + 1) / 2, 1 / n, (n^2 - 1) / (12 * n^2))

# The block being filled is complete: the next one is filled, after a merge when all are complete.
# Returns nothing: the accumulator is a wide struct, which a call that is not inlined would return through memory.
@noinline function complete_block!(acc::HistogramAccumulator)
    st = acc.state
    st[HIST_FILLING] = 0
    st[HIST_COMPLETE] += 1
    st[HIST_COMPLETE] == NBLOCKS && merge_blocks!(acc)
    st[HIST_BEFORE] = st[HIST_COMPLETE]
    return nothing
end

# The blocks of a chain of `n` samples from its first: the shortest power of two as block length that leaves at most
# NBLOCKS - 1 complete blocks, as `end_sample!` reaches it. The extent of `acc`, the samples of its longest chain, which
# its block length, complete blocks and filling encode.
function block_length_of(n::Int)
    len = 1
    while n ÷ len >= NBLOCKS
        len *= 2
    end
    return len
end
extent(acc::HistogramAccumulator) = acc.state[HIST_BLOCK_LENGTH] * acc.state[HIST_COMPLETE] + acc.state[HIST_FILLING]

# The next read sample of the first chain of `acc` when that chain holds `n` samples: the one a single run of it reads.
function set_phase!(acc::HistogramAccumulator, n::Int)
    st = acc.state
    st[HIST_NEXT_READ] = st[HIST_SAMPLES] + st[HIST_STRIDE] - n % st[HIST_STRIDE]
    st[HIST_BEFORE] = st[HIST_NEXT_READ] == st[HIST_SAMPLES] + 1 ? NBLOCKS : st[HIST_COMPLETE]
    return acc
end

# The blocks of an `acc` without samples placed for a first chain that holds `n` samples elsewhere, so that the samples
# added next go into the blocks they take in one run of that chain, and the next read sample is the one that run reads.
function continue_chain!(acc::HistogramAccumulator, n::Int)
    st = acc.state
    len = block_length_of(n)
    st[HIST_BLOCK_LENGTH], st[HIST_COMPLETE], st[HIST_FILLING] = len, n ÷ len, n % len
    return set_phase!(acc, n)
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
    return nothing
end

Base.length(acc::HistogramAccumulator) = acc.state[HIST_SAMPLES]

# The first `ncols` columns of `sums` added in groups of `g` in place, the blocks of a run seen through blocks `g` times as
# long, and the columns beyond them cleared; the last group may be short. Column q is written from columns q g - g + 1
# and up, never below q, so no column is read after it is written. Returns the number of columns in use.
function coarsen!(sums::AbstractMatrix{Float64}, ncols::Int, g::Int)
    g == 1 && return ncols
    K = cld(ncols, g)
    for q in 1:K
        first = (q - 1) * g + 1
        for i in axes(sums, 1)
            sums[i, q] = sums[i, first]
        end
        for l in (first + 1):min(q * g, ncols), i in axes(sums, 1)
            sums[i, q] += sums[i, l]
        end
    end
    for l in (K + 1):ncols, i in axes(sums, 1)
        sums[i, l] = 0.0
    end
    return K
end

# The first `ncols` columns of `src` added in groups of `g`, each group summed before it is added to its column of `dest`.
function add_coarsened!(dest::AbstractMatrix{Float64}, src::AbstractMatrix{Float64}, ncols::Int, g::Int)
    for q in 1:cld(ncols, g), i in axes(src, 1)
        group = 0.0
        for l in ((q - 1) * g + 1):min(q * g, ncols)
            group += src[i, l]
        end
        dest[i, q] += group
    end
    return dest
end

# The columns of `acc` in use: the complete blocks and the block being filled.
columns_in_use(acc::HistogramAccumulator) = acc.state[HIST_COMPLETE] + (acc.state[HIST_FILLING] > 0)

function check_pool(dest::HistogramAccumulator, src::HistogramAccumulator)
    dest === src && throw(ArgumentError("cannot pool an accumulator into itself"))
    size(dest.numerators) == size(src.numerators) && size(dest.denominators) == size(src.denominators) &&
        histogram_shape(dest) == histogram_shape(src) || throw(ArgumentError("cannot pool histograms of different shapes"))
    for j in 1:nchains(src)
        chain_samples(src, j) > 0 || continue
        key = chain_stream(src, j)
        check_system(dest, chain_label(src, j).system)
        find_chain(dest, key) == 0 ||
            throw(ArgumentError("both accumulators hold a chain of stream $key, which is not an independent chain: pool chains of different streams"))
    end
    for q in eachindex(dest.projections)
        check_pool(dest.projections[q], src.projections[q])
    end
    return nothing
end
function add_pool!(dest::HistogramAccumulator, src::HistogramAccumulator)
    add_chains!(dest, src)
    for q in eachindex(dest.projections)
        add_pool!(dest.projections[q], src.projections[q])
    end
    add_blocks!(dest, src)
    label_projections!(dest)
    return dest
end

# The blocks of `src` added to those of `dest`. Every chain starts at the first block, so block l of each holds the same
# stretch of its chain; the pool extends as far as the longer, with its block length.
function add_blocks!(dest::HistogramAccumulator, src::HistogramAccumulator)
    src.state[HIST_SAMPLES] == 0 && return dest
    if dest.state[HIST_SAMPLES] == 0
        copyto!(dest.numerators, src.numerators)
        copyto!(dest.denominators, src.denominators)
        copyto!(dest.state, src.state)
        return set_phase!(dest, chain_samples(dest, 1))
    end
    # Both at the longer block length, and then block by block: the pooled block l is the sum
    # of the blocks l of the runs, a cluster of independent samples, whatever their number.
    # Neighbouring blocks of the run with the shorter blocks add up in groups, and the unmatched
    # blocks of the longer run stay as they are. The block being filled of the longer run stays
    # the block being filled of the pool, and that of a shorter run is a shorter cluster.
    len = max(dest.state[HIST_BLOCK_LENGTH], src.state[HIST_BLOCK_LENGTH])
    gd, gs = len ÷ dest.state[HIST_BLOCK_LENGTH], len ÷ src.state[HIST_BLOCK_LENGTH]
    kd, ks = columns_in_use(dest), columns_in_use(src)
    n = max(extent(dest), extent(src))
    coarsen!(dest.numerators, kd, gd)
    coarsen!(dest.denominators, kd, gd)
    add_coarsened!(dest.numerators, src.numerators, ks, gs)
    add_coarsened!(dest.denominators, src.denominators, ks, gs)
    dest.state[HIST_BLOCK_LENGTH] = len
    dest.state[HIST_COMPLETE], dest.state[HIST_FILLING] = n ÷ len, n % len
    dest.state[HIST_SAMPLES] += src.state[HIST_SAMPLES]
    return set_phase!(dest, chain_samples(dest, 1))
end

# The chains of a measurement (`src/replicas.jl`): a part measured for the label `labels[1]` starts without samples, its
# blocks placed to go on from the samples of the chain of that stream in `src` (`continue_chain!`), and adds its blocks and
# its chain to `dest`, over the chain of its stream; the system measured adds to the chain of its stream.
function load_chains!(dest::HistogramAccumulator, src::HistogramAccumulator, labels)
    label = first(labels)
    check_system(src, label.system)
    set_chain_label!(dest, 1, label)
    i = find_chain(src, label.stream)
    continue_chain!(dest, i == 0 ? 0 : chain_samples(src, i))
    for q in eachindex(dest.projections)
        load_chains!(dest.projections[q], src.projections[q], labels)
    end
    return nothing
end
function store_chains!(dest::HistogramAccumulator, src::HistogramAccumulator)
    add_chains!(dest, src)
    for q in eachindex(dest.projections)
        store_chains!(dest.projections[q], src.projections[q])
    end
    add_blocks!(dest, src)
    return label_projections!(dest)
end

# The stream of the samples `measure!` of a system adds, as for a `BinningAccumulator`, read from the label of the
# histogram alone: a histogram of one chain that takes a stream gives it to its projections, whose chains are then of
# that one chain, and a pool or a part stored labels the empty first chain of a projection with that of the histogram
# (`label_projections!`), so nothing about a later call depends on the number of projections.
@inline select_stream!(acc::HistogramAccumulator, label::ChainLabel) =
    chain_label(acc, 1) == label && nchains(acc) == 1 ? nothing : take_stream!(acc, label)
@noinline function take_stream!(acc::HistogramAccumulator, label::ChainLabel)
    check_system(acc, label.system)
    nchains(acc) == 1 && (acc.state[HIST_SAMPLES] == 0 || chain_stream(acc, 1) == 0) || throw(foreign_samples(label.stream))
    set_chain_label!(acc, 1, label)
    for p in acc.projections
        set_chain_label!(p, 1, label)
    end
    return nothing
end

# The label of the first chain of `acc` on every projection whose first chain is empty, so that the samples read next
# are pushed to a chain of the stream they belong to. A histogram calls it whenever its first chain may change.
function label_projections!(acc::HistogramAccumulator)
    label = chain_label(acc, 1)
    for p in acc.projections
        nchains(p) == 1 && chain_samples(p, 1) == 0 && set_chain_label!(p, 1, label)
    end
    return nothing
end

"""
    estimate(acc::HistogramAccumulator) -> (; mean, error, slow_excess, chains, plateau)

For every point i, the ratio Rᵢ = ⟨aᵢ⟩/⟨bᵢ⟩ of the means over all samples and its standard
error, as vectors. The error is that of the linearised series (aᵢ - Rᵢ bᵢ)/⟨bᵢ⟩ (delta method,
as for [`RatioAccumulator`](@ref)), from the spread of its block sums: the k complete blocks
and the block being filled, a fraction f of a block, which enters with weight 1/f. The
error and the mean rest on the same samples, so a point reached only in the block being
filled reports an error as large as that stretch warrants, not zero. Once a block is much
longer than the autocorrelation time the block sums are independent; k lies between 32 and
63 once the run has 32 samples, and the pulls (mean - exact)/error of a run long against its
autocorrelation time follow Student's t with about k - 1 degrees of freedom, of variance
1.03 to 1.07. A point whose denominator sums to zero, such as a bin no sample reached, has
mean and error zero. Throws an `ArgumentError` with fewer than two samples, and when a shared
denominator sums to zero, so that no point is defined.

The tests of `estimate` of a [`BinningAccumulator`](@ref) apply to every point, read from its
blocks, and `slow_excess`, `chains` and `plateau` are scalars for the whole histogram. For each
point, the levels of 2 to 31 blocks that pairs of complete blocks merged into are tested against
the blocked error of the complete blocks (the slow test of one chain). The blocks of pooled chains
are added block by block, so a block holds the same stretch of every chain and a drift or transient
that the chains share is a slow mode of the added blocks. With R ≥ 4 chains the error of a point is
at least the scatter of the chain means of its linearised series, √(T/((R - 1) n)), and that scatter
is scored against the error that the longest level of 8 to 15 merged blocks implies, an
F(R - 1, k_m - 1) ratio for chains that agree and k_m blocks (the scatter against the chains' own
blocks of a scalar; the added blocks are blind to the offsets of the chains, which shift every
block alike, and the level is the longest that leaves a few degrees of freedom, since added blocks
have as many as blocks whatever R). The largest score z of a point over the P points with
fluctuations is reduced to √(z² - 2 ln P) (at least 0), a Bonferroni bound over the points, which
share configurations and are positively dependent.

The thirteen projections of the histogram (see [`HistogramAccumulator`](@ref)) are scalar series of every
`S`-th sample of each chain, the chains whole however many calls measured them, and their `estimate`s add
what the blocks cannot give: the drift test of the first blocks of each chain at every level, the scatter
of the chain means against the chains' own blocks, and the slow levels of the samples, below the block
length. A projection whose error is below `npoints` ε times the root mean square of its samples (ε the
spacing of `Float64` at 1), the rounding of its sums, does not fluctuate and is left out; when a point fluctuates but no projection
does, nothing tests the chains and `plateau` is false.
`slow_excess` is the larger of the reduced score of the points and the score of the projections that
fluctuate, reduced over them as over the points; `chains` is the largest of their drift tests, R when
one read the chains, and 0 otherwise. `plateau` holds when no point fluctuates, so that the histogram
and its error are exact, or when `slow_excess` is at most 2.5 and every projection that fluctuates has
at least 200 effective samples in its blocked error: the floor of a scalar, read through the
projections, since a histogram keeps no sum of squares per point. It counts read samples, so a pool
needs at least 200 `S` samples, `S = 64⌈npoints/64⌉`, over all its chains, and more when they are
correlated. With fewer than two read samples, `plateau` is false.

One chain certifies no more than for a scalar (see the `estimate` of a [`BinningAccumulator`](@ref)): measure at
least four chains.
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
    R = held_chains(acc)
    observations >= 2 || R >= MIN_REPLICAS ||
        throw(ArgumentError("need at least two block observations or at least $MIN_REPLICAS chains, have $observations observation(s) and $R chain(s)"))
    mean, error = zeros(npoints), zeros(npoints)
    z, tested = 0.0, 0
    for i in 1:npoints
        j = shared ? 1 : i
        b = sum(view(B, j, :))
        b == 0 && continue
        a = sum(view(A, i, :))
        ratio = a / b
        mean[i] = ratio
        blocked = if observations >= 2
            v = block_products(A, B, k, f, (i, j, ratio), (i, j, ratio))
            sqrt((k + f) * v / (observations - 1)) / abs(b)
        else
            0.0
        end
        T = R >= MIN_REPLICAS ? histogram_spread(acc, i, j, a, b) : 0.0
        error[i], score = block_tests(l -> A[i, l] - ratio * B[j, l], k, blocked, R, T, n)
        (blocked > 0 || T > 0) || continue
        tested += 1
        z = max(z, score)
    end
    return (; mean, error, scores(z, tested, (acc,))...)
end

# `slow_excess`, `chains` and `plateau` of an estimate of several components (the points of a histogram, the elements of
# a jackknifed function) whose largest score is `z` over the `tested` components with fluctuations, read from the histograms
# `accs`. Their projections that fluctuate add the tests of a scalar: the drift test of the chains, the scatter against
# their blocks and the slow levels (`tested` of the projection), combined over the projections as the components are, and
# the floor of effective samples of the blocked error, which every one of them must meet. A projection whose error is
# within the rounding of its sums (`rounding`) does not fluctuate and is left out. When no component fluctuates, the
# estimate is exact, its error zero, and it passes; when some component fluctuates but no projection does, nothing tests
# the chains, and it fails. Fewer than two read samples in a histogram tell nothing, and the estimate fails. `chains` is
# the largest of the drift tests of the projections, as for a scalar.
function scores(z::Float64, tested::Int, accs::Tuple)
    pz, chains, floor, informative, data = 0.0, 0, true, 0, true
    for acc in accs
        data &= length(first(acc.projections)) > 1
    end
    for acc in accs, p in acc.projections
        length(p) > 1 || continue
        _, t = binning_tests(p)
        t.error > rounding(p, size(acc.numerators, 1)) || continue
        pz, chains = max(pz, t.slow_excess), max(chains, t.chains)
        floor &= t.blocked_samples >= MIN_EFFECTIVE_SAMPLES
        informative += 1
    end
    slow_excess = max(tested > 0 ? combined_score(z, tested) : 0.0, informative > 0 ? combined_score(pz, informative) : 0.0)
    return (; slow_excess, chains, plateau = data && (tested == 0 || (informative > 0 && floor && slow_excess <= MAX_EXCESS)))
end

# The rounding of the error of a projection `p` of `npoints` points: a sum of P terms rounds by at most (P - 1) ulps of the
# sum of their magnitudes, so a projection that is constant in exact arithmetic varies by less than P ε times the root mean
# square x_rms of its samples when its terms share a sign, and so does the mean of any number of them. The scale is that of
# the samples, not of their mean, so that a projection fluctuating about a large mean is kept: its error exceeds the bound
# as soon as it exceeds P ε x_rms. For a projection whose terms cancel the bound is lower than its rounding, which can then
# count as a fluctuation; that adds a test, it never removes one.
function rounding(p::BinningAccumulator, npoints::Int)
    c = pooled_levels(p)
    n = c.counts[1]
    μ = c.deviations[1] / n
    return npoints * eps(Float64) * sqrt((c.shift + μ)^2 + max(c.squares[1] / n - μ^2, 0.0))
end

# The number of chains of `acc` that hold samples.
function held_chains(acc::HistogramAccumulator)
    R = 0
    for c in 1:nchains(acc)
        chain_samples(acc, c) > 0 && (R += 1)
    end
    return R
end

# The spread T = Σ n_c m_c² of the chain means m_c of the linearised series (a - ratio b)/(b/n) of point i, of numerator
# sum `a` and the sum `b` of its denominator j: m_c = (a_c - ratio b_c)/n_c · n/b for chain c of n_c samples.
function histogram_spread(acc::HistogramAccumulator, i::Int, j::Int, a::Float64, b::Float64)
    n = length(acc)
    ratio, stride, P = a / b, chain_stride(acc), size(acc.numerators, 1)
    T, a1, b1, n1 = 0.0, a, b, Float64(n)
    for c in 2:nchains(acc)
        nc = stored_chain(acc, c, stride)
        ac, bc = stored_chain(acc, c, i), stored_chain(acc, c, P + j)
        a1, b1, n1 = a1 - ac, b1 - bc, n1 - nc
        nc > 0 && (T += (ac - ratio * bc)^2 / nc)
    end
    n1 > 0 && (T += (a1 - ratio * b1)^2 / n1)
    return T * (n / b)^2
end

# The error and the score of one component of an estimate read from blocks: `block(l)` is the value of complete block l of k
# of its linearised series (a sum or a mean over blocks of equal length), `blocked` its blocked error, and `T` the spread of
# its chain means over the `R` chains of the `n` samples (`histogram_spread`). The levels of 2 to 31 blocks that consecutive
# blocks merge into are tested as the levels of one chain (`level_excess`), the blocks taking the place of the samples; with
# R ≥ MIN_REPLICAS chains the error is at least the scatter √(T/((R - 1) n)), and that scatter is scored against the
# error that the longest level of at least `REFERENCE_BLOCKS` merged blocks implies, as an F(R - 1, k_m - 1) ratio for its
# k_m blocks (`mixing_score`). Blocks of pooled chains are added, so a level has as many degrees of freedom as blocks
# whatever R, where the chains of a scalar each add theirs; the longest level with a few of them keeps the bias of
# blocks not much longer than the correlation time, which a scatter of many chains would score as a disagreement, small.
function block_tests(block::F, k::Int, blocked::Float64, R::Int, T::Float64, n::Int) where {F}
    counts = ntuple(l -> k >> (l - 1), Val(NLEVELS))
    variance = level -> merged_variance(block, k, level)
    score = k >= 2 ? level_excess(variance, counts, 1) : 0.0
    R >= MIN_REPLICAS || return blocked, score
    spread = sqrt(T / ((R - 1) * n))
    m = k >= REFERENCE_BLOCKS ? bit_length(k ÷ REFERENCE_BLOCKS) : 1
    reference = m == 1 || variance(1) == 0 ? blocked : blocked * sqrt(variance(m) * 2.0^(m - 1) / variance(1))
    dof = max(counts[m] - 1, 1)
    mixing = reference > 0 ? f_score((spread / reference)^2, R - 1, min(dof, MIN_BLOCKS - 1)) : (T > 0 ? Inf : 0.0)
    return max(blocked, spread), max(score, mixing)
end

# The unbiased variance of the means of the groups of 2^(level - 1) consecutive blocks among the first k, `block(l)` the
# value of block l, with the last blocks that fill no group left out.
function merged_variance(block::F, k::Int, level::Int) where {F}
    g = 1 << (level - 1)
    m = k ÷ g
    mean, M2 = 0.0, 0.0
    for q in 1:m
        x = 0.0
        for l in ((q - 1) * g + 1):(q * g)
            x += block(l)
        end
        x /= g
        δ = x - mean
        mean += δ / q
        M2 += δ * (x - mean)
    end
    return m > 1 ? M2 / (m - 1) : 0.0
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
    observations >= 2 || throw(ArgumentError("need at least two block observations for covariance, have $observations"))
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

# The shape of a grid of `nbins` per axis in `dim` dimensions as the three axes of a histogram (axes beyond the third
# folded into it), in the column-major order of its points.
function grid_shape(nbins::Integer, dim::Int)
    points, n = grid_points(nbins, dim), Int(nbins)
    n1, n2 = n, dim >= 2 ? n : 1
    return (n1, n2, points ÷ (n1 * n2))
end

"""Number of points of the histogram."""
npoints(acc::HistogramAccumulator) = size(acc.numerators, 1)

"""
Delete-one-block jackknife of a function `f(R)`, a number or a vector of numbers taken
element by element, of the vector R of point ratios
⟨aᵢ⟩/⟨bᵢ⟩ of `acc`, over its k complete blocks (samples of the block being filled are left
out). With θ = f(R) of all k blocks and θ₍ₗ₎ = f(R₍ₗ₎) of the k - 1 others, returns
`(; mean, error, slow_excess, chains, plateau)` with the bias-corrected mean k θ - (k - 1) θ̄ and the error
√((k - 1)/k Σₗ (θ₍ₗ₎ - θ̄)²), θ̄ the mean of the θ₍ₗ₎. For a ratio f = Rᵢ it is the error of
`estimate` to first order; for a nonlinear f, such as the largest eigenvalue of a matrix of
points, it also removes the bias of order 1/n of f(R). A point whose denominator is zero
enters R as zero. Throws an `ArgumentError` before two complete blocks, when a shared
denominator sums to zero, and when it sums to zero once one block is left out.

The tests are those of `estimate` of a [`HistogramAccumulator`](@ref), on the linearised series
of f: its block values are the pseudo-values k θ - (k - 1) θ₍ₗ₎, and the mean of chain c of n_c of
the n samples is (θ - θ₍c₎)(n - n_c)/n_c, θ and θ₍c₎ the values of f of all samples and of all but
those of chain c. With R ≥ 4 chains the error of an element is at least the scatter of those means.
For a vector f, `slow_excess` combines the elements as the points of a histogram.

With several histograms, `f(R₁, R₂, …)` takes the ratios of each, and block l of all of them
is deleted together, so that the correlation of the histograms enters the error. They must
have the same block length and number of complete blocks, and the same chains, which histograms
filled by the same samples have; otherwise an `ArgumentError` is thrown.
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
    mean = k .* θ .- (k - 1) .* θ̄
    error = sqrt.((k - 1) / k .* sum(x -> abs2.(x .- θ̄), leftout; init = zero(θ)))
    pseudo = map(θl -> k .* θ .- (k - 1) .* θl, leftout)
    chains, T = jackknife_spread(f, accs)
    n = length(first(accs))
    tests = map(1:components(θ)) do q
        block_tests(l -> component(pseudo[l], q), k, component(error, q), chains, component(T, q), n)
    end
    z, tested = 0.0, 0
    for (q, (_, score)) in enumerate(tests)
        (component(error, q) > 0 || component(T, q) > 0) || continue
        tested += 1
        z = max(z, score)
    end
    return (; mean, error = shaped(θ, map(first, tests)), scores(z, tested, accs)...)
end

components(::Number) = 1
components(x::AbstractArray) = length(x)
component(x::Number, ::Int) = x
component(x::AbstractArray, q::Int) = x[q]
shaped(::Number, v::Vector{Float64}) = v[1]
shaped(x::AbstractArray, v::Vector{Float64}) = reshape(v, size(x))

# The number R of chains of the histograms `accs` that hold samples and, for R ≥ MIN_REPLICAS, the spread
# T = Σ n_c m_c² of the chain means m_c = (θ - θ₍c₎)(n - n_c)/n_c of the linearised series of f, θ = f of the sums of
# all samples and θ₍c₎ of all but chain c (`jackknife`); T is 0 for fewer chains. The histograms must hold the same chains.
function jackknife_spread(f::F, accs::NTuple{N, HistogramAccumulator}) where {F, N}
    acc = first(accs)
    C = nchains(acc)
    for x in accs, c in 1:C
        nchains(x) == C && chain_samples(x, c) == chain_samples(acc, c) && chain_stream(x, c) == chain_stream(acc, c) ||
            throw(ArgumentError("the histograms hold different chains: they were not filled by the same samples"))
    end
    R = held_chains(acc)
    sums = x -> (vec(sum(x.numerators; dims = 2)), vec(sum(x.denominators; dims = 2)))
    θ = f(map(x -> block_ratios!(similar(sums(x)[1]), sums(x)...), accs)...)
    T = zero(θ)
    R >= MIN_REPLICAS || return R, T
    n = length(acc)
    for c in 1:C
        nc = chain_samples(acc, c)
        nc > 0 || continue
        rest = map(accs) do x
            a, b = sums(x)
            own = chain_sums(x, c)
            a′ = a .- view(own, eachindex(a))
            b′ = b .- view(own, length(a) .+ eachindex(b))
            length(b′) == 1 && b′[1] == 0 &&
                throw(ArgumentError("the shared denominator of the histogram lies in chain $c alone, so leaving it out leaves no point defined"))
            block_ratios!(similar(a′), a′, b′)
        end
        m = (θ .- f(rest...)) .* ((n - nc) / nc)
        T = T .+ nc .* abs2.(m)
    end
    return R, T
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

complete_blocks(acc::HistogramAccumulator) = acc.state[HIST_COMPLETE]

# Whether point `i` of a count histogram `acc` (non-negative counts in `acc.numerators`) has
# strictly positive total in all `k` complete blocks, after leaving out any single complete
# block, and (for R ≥ MIN_REPLICAS) after leaving out any single active chain.
function jackknife_count_supported(acc::HistogramAccumulator, i::Int)
    k = acc.state[HIST_COMPLETE]
    k >= 2 || return false
    nonzero_blocks = 0
    total = 0.0
    for l in 1:k
        v = acc.numerators[i, l]
        total += v
        v > 0.0 && (nonzero_blocks += 1)
    end
    nonzero_blocks >= 2 || return false
    C = nchains(acc)
    C < MIN_REPLICAS && return true
    acc.state[HIST_FILLING] > 0 && (total += acc.numerators[i, k + 1])
    stride = chain_stride(acc)
    n1 = acc.state[HIST_SAMPLES]
    v1 = total
    R = 0
    nonzero_chains = 0
    for c in 2:C
        nc = Int(stored_chain(acc, c, stride))
        vc = stored_chain(acc, c, i)
        n1 -= nc
        v1 -= vc
        if nc > 0
            R += 1
            vc > 0.0 && (nonzero_chains += 1)
        end
    end
    if n1 > 0
        R += 1
        v1 > 0.0 && (nonzero_chains += 1)
    end
    R < MIN_REPLICAS && return true
    return nonzero_chains >= 2
end

# Whether point `i` of a per-point-denominator histogram `acc` has a nonzero denominator in all
# `k` complete blocks, after leaving out any single complete block, and (for R ≥ MIN_REPLICAS)
# after leaving out any single active chain. A scale-aware tolerance based on the sum of
# magnitudes prevents O(ULP) cancellation residuals between block sums and per-chain totals
# from masquerading as a second populated chain.
function jackknife_denom_supported(acc::HistogramAccumulator, i::Int)
    k = acc.state[HIST_COMPLETE]
    k >= 2 || return false
    B = acc.denominators
    sum_complete = 0.0
    abs_complete = 0.0
    for l in 1:k
        v = B[i, l]
        sum_complete += v
        abs_complete += abs(v)
    end
    abs_complete > 0.0 || return false
    scale_factor = max(64.0, sqrt(Float64(max(length(acc), 1)))) * eps(Float64)
    tol_complete = scale_factor * abs_complete
    abs(sum_complete) > tol_complete || return false
    nonzero_blocks = 0
    for l in 1:k
        v = B[i, l]
        abs(v) > tol_complete && (nonzero_blocks += 1)
        abs(sum_complete - v) > tol_complete || return false
    end
    nonzero_blocks >= 2 || return false
    C = nchains(acc)
    C < MIN_REPLICAS && return true
    total = sum_complete
    abs_total = abs_complete
    if acc.state[HIST_FILLING] > 0
        v = B[i, k + 1]
        total += v
        abs_total += abs(v)
    end
    stride = chain_stride(acc)
    entry = size(acc.numerators, 1) + i
    n1 = acc.state[HIST_SAMPLES]
    v1 = total
    R = 0
    chain_abs = 0.0
    for c in 2:C
        nc = Int(stored_chain(acc, c, stride))
        vc = stored_chain(acc, c, entry)
        n1 -= nc
        v1 -= vc
        if nc > 0
            R += 1
            chain_abs += abs(vc)
        end
    end
    n1 > 0 && (R += 1)
    R < MIN_REPLICAS && return true
    abs_total = max(abs_total, chain_abs)
    abs_total > 0.0 || return false
    tol = scale_factor * abs_total
    abs(total) > tol || return false
    nonzero_chains = 0
    if n1 > 0
        abs(v1) > tol && (nonzero_chains += 1)
        abs(total - v1) > tol || return false
    end
    for c in 2:C
        Int(stored_chain(acc, c, stride)) > 0 || continue
        v = stored_chain(acc, c, entry)
        abs(v) > tol && (nonzero_chains += 1)
        abs(total - v) > tol || return false
    end
    return nonzero_chains >= 2
end

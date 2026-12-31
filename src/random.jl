# The draws of the package. A GPU package replaces `rand(::AbstractRNG)` and
# `randn(::AbstractRNG)` inside a kernel by single-precision versions for every generator, so
# the moves draw their floating-point numbers through these two functions, which no package
# replaces. For a generator of the standard library they are `rand` and `randn`, so a
# `System` of its own draws exactly what it drew before.

# One step of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014) from the state `x`: a bijection
# of UInt64 with full avalanche, fixed by its constants and so stable across Julia versions.
function splitmix64(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# The stream labels of the observers (`sample!`): the observable at position p of its tuple draws from
# `OBSERVER_STREAMS | p` of the observer key of its system, which also mixes this constant into the seed.
#
# The Philox streams of the package, as (key, label): a block is drawn twice only when key, label and
# counter all agree, and the labels keep the families apart whatever the keys.
#   label < 2^62          the moves of chain c (label c, key of the batch), and the swaps of a ladder: pair i of
#                         a `Tempering` (key `ladder_key` of the ladder seed) and pair (l, k) of a `TemperingBatch`
#                         (key `swap_key`, from the replica seed after the last chain)
#   bit 62 set            the observers: `OBSERVER_STREAMS | p` under `observer_key` of the system's seed, which a
#                         chain of a batch receives from its replica
#   bit 63 set            the move choices of chain c that does not share them (`OWN_CHOICES | c`)
# The budgets of the event chain are not Philox blocks: each segment draws one 64-bit key from the generator of its
# chain (host loop or lane alike), and every budget is a SplitMix64 draw g(x, i) = mix64(x + γ i) from seeds
# derived from that key alone (docs/derivations.md §27, "Budgets keyed by candidate", ADR 0153, ADR 0157): domain
# index 0 for external-potential factors and positive indices for pair-interaction terms/particles, so they meet no
# stream above and no other segment unless two 64-bit seeds differ by γ times a difference of two indices in use.
const OBSERVER_STREAMS = UInt64(1) << 62

"""
    uniform(rng) -> Float64

A uniform deviate in [0, 1) drawn from `rng`. A move draws its floating-point numbers through
this and [`normal`](@ref), never through `rand` and `randn`, which a GPU package replaces
by single-precision versions in a kernel. For a generator of the standard library it is
`rand(rng)`.
"""
@inline uniform(rng::AbstractRNG) = rand(rng)

"""
    normal(rng) -> Float64

A standard normal deviate drawn from `rng`, as [`uniform`](@ref) does for a uniform one; for
a generator of the standard library it is `randn(rng)`.
"""
@inline normal(rng::AbstractRNG) = randn(rng)

# Counter-based random numbers for chains that run side by side, on a CPU or a GPU. The
# generator is a pure function of (key, stream, counter), so a chain needs no state beyond
# one counter, the same stream gives the same integers on every device, and a stored counter
# resumes a chain exactly.

const PHILOX_M0 = 0xD2511F53
const PHILOX_M1 = 0xCD9E8D57
const PHILOX_W0 = 0x9E3779B9
const PHILOX_W1 = 0xBB67AE85

@inline function mulhilo(a::UInt32, b::UInt32)
    p = UInt64(a) * UInt64(b)
    return (p >> 32) % UInt32, p % UInt32
end

@inline function philox_round(c::NTuple{4, UInt32}, k::NTuple{2, UInt32})
    hi0, lo0 = mulhilo(PHILOX_M0, c[1])
    hi1, lo1 = mulhilo(PHILOX_M1, c[3])
    return (hi1 ⊻ c[2] ⊻ k[1], lo1, hi0 ⊻ c[4] ⊻ k[2], lo0)
end

"""
    philox4x32(counter::NTuple{4, UInt32}, key::NTuple{2, UInt32}) -> NTuple{4, UInt32}

The Philox4x32-10 bijection of Salmon et al. (SC11, Random123): ten rounds of two 32-bit
multiplications. Its output for distinct counters under one key is a stream of independent
uniform 128-bit blocks; the known-answer vectors of Random123 are reproduced exactly.
"""
@inline function philox4x32(c::NTuple{4, UInt32}, k::NTuple{2, UInt32})
    c = philox_round(c, k)
    for _ in 2:10
        k = (k[1] + PHILOX_W0, k[2] + PHILOX_W1)
        c = philox_round(c, k)
    end
    return c
end

@inline split64(x::UInt64) = (x % UInt32, (x >> 32) % UInt32)
@inline join64(lo::UInt32, hi::UInt32) = UInt64(lo) | UInt64(hi) << 32

# Everything that turns Philox blocks into numbers is written once, on `draw_block`:
# `draw_uniform`, `draw_normal`, `draw_image` and `draw_metropolis`. Each returns the value and
# the stream after the draw. A `PhiloxStream` advances a counter cell in place and returns
# itself; a `CellStream` is an immutable value and returns its successor, so it runs in a GPU
# kernel, where no mutable cell is allowed. Both produce the same numbers from the same words.
#
# The functions that drop the stream (`uniform`, `normal`, `metropolis`, `rand`, `next_block!`)
# exist for the stream that advances in place only. A `CellStream` is not an `AbstractRNG`, so a
# call that would drop its successor, and with it repeat the same draw, is a `MethodError`.

"""
    PhiloxStream(key, stream, counter)

One stream of Philox4x32-10 blocks: block `n` is `philox4x32((n, stream), key)` with the
64-bit block number `n`, the 64-bit stream label and the 64-bit key each split into 32-bit
words. `counter` is a zero-dimensional cell (a `Ref` or a view into an array of counters)
holding the number of blocks drawn; nothing else changes, so the stream is resumed exactly
from its counter. Every draw takes one block:

- `rand(r, UInt64)` the first two words;
- `rand(r)` a uniform Float64 in [0, 1), the top 52 bits of those words placed in the
  mantissa of a number in [1, 2), minus one, which is exact;
- `randn(r)` a standard normal deviate by the 256-layer Marsaglia-Tsang ziggurat: the fast
  path (~98.9 % of draws) takes one block, one table lookup and one multiply with no
  transcendental function; the wedge and tail fallbacks evaluate `exp` or `log` and draw
  additional blocks on rejection.

[`draw_uniform2`](@ref) and [`draw_normal2`](@ref) take one block for two deviates, one from
each half.

The integers, uniforms and fast-path normal deviates are bit-identical on every device. A
wedge or tail normal deviate passes through `exp` or `log`, which a GPU evaluates with its
own library: those rare deviates can differ in the last bits across devices.
"""
struct PhiloxStream{C, S} <: AbstractRNG
    key::UInt64
    stream::S
    counter::C
    PhiloxStream{C, S}(key::UInt64, stream::S, counter::C) where {C, S} = new{C, S}(key, stream, counter)
end

PhiloxStream(key::Integer, stream::Integer, counter) = PhiloxStream{typeof(counter), UInt64}(UInt64(key), UInt64(stream), counter)

# The 64-bit label of a stream: the number itself, or the label a cell holds (the observer streams, `sample!`).
@inline stream_label(x::UInt64) = x

"""
    CellStream(key, c1, sweep, c3, counter)

An immutable stream of Philox4x32-10 blocks: block `n` is `philox4x32((n, c1, sweep, c3), key)`
with the 32-bit words `c1`, `sweep` and `c3` labelling the stream, the 32-bit `counter` giving
`n` and the `key` two 32-bit words. A draw returns the stream with the counter advanced, so a
cell of a checkerboard keeps its stream in registers, with no mutable cell and no memory
traffic, on a CPU or a GPU. It is deliberately not an `AbstractRNG`: `uniform`, `normal`,
`metropolis` and `rand` would drop the advanced stream and repeat the draw, so only the
`draw_*` functions, which return it, accept a `CellStream`.
"""
struct CellStream
    key::NTuple{2, UInt32}
    c1::UInt32
    sweep::UInt32
    c3::UInt32
    counter::UInt32
end

"""
    draw_block(stream) -> (block, stream′)

The next Philox4x32-10 block of `stream` and the stream after it. The one primitive from which
every draw of a [`PhiloxStream`](@ref) or a [`CellStream`](@ref) is made.
"""
@inline function draw_block(r::PhiloxStream)
    n = r.counter[]
    r.counter[] = n + 1
    lo, hi = split64(n)
    slo, shi = split64(stream_label(r.stream))
    return philox4x32((lo, hi, slo, shi), split64(r.key)), r
end

# The block of a stream that advances in place, for the code that has no use for the stream.
@inline next_block!(r::PhiloxStream) = first(draw_block(r))

@inline function draw_block(s::CellStream)
    block = philox4x32((s.counter, s.c1, s.sweep, s.c3), s.key)
    return block, CellStream(s.key, s.c1, s.sweep, s.c3, s.counter + UInt32(1))
end

# The top 52 bits as the mantissa of a number in [1, 2), minus one: exact, and free of the
# integer-to-float conversion that a GPU runs at its double-precision rate.
@inline unit_interval(x::UInt64) = reinterpret(Float64, 0x3ff0000000000000 | (x >> 12)) - 1.0

"""
    draw_uniform(stream) -> (u, stream′)

A uniform deviate in [0, 1) and the stream after it: the top 52 bits of the first two words of a
block of a [`PhiloxStream`](@ref) or a [`CellStream`](@ref), and `(uniform(rng), rng)` for any
other generator.
"""
@inline draw_uniform(rng::AbstractRNG) = (uniform(rng), rng)
@inline draw_uniform(r::PhiloxStream) = block_uniform(r)
@inline draw_uniform(s::CellStream) = block_uniform(s)

@inline function block_uniform(s)
    b, s = draw_block(s)
    return unit_interval(join64(b[1], b[2])), s
end

"""
    draw_uniform2(stream) -> (u1, u2, stream′)

Two independent uniform deviates in [0, 1) and the stream after them, consuming one full
128-bit Philox4x32-10 block for [`PhiloxStream`](@ref) and [`CellStream`](@ref) (words 1:2
for `u1` and words 3:4 for `u2`), and `(uniform(rng), uniform(rng), rng)` for any other
generator.
"""
@inline draw_uniform2(rng::AbstractRNG) = (uniform(rng), uniform(rng), rng)
@inline draw_uniform2(r::PhiloxStream) = block_uniform2(r)
@inline draw_uniform2(s::CellStream) = block_uniform2(s)

@inline function block_uniform2(s)
    b, s = draw_block(s)
    return unit_interval(join64(b[1], b[2])), unit_interval(join64(b[3], b[4])), s
end

@inline uniform(r::PhiloxStream) = first(draw_uniform(r))

@inline function uniform2(rng::AbstractRNG)
    u1, u2, _ = draw_uniform2(rng)
    return u1, u2
end

# SplitMix64 (Steele, Lea and Flood, OOPSLA 2014): draw n ≥ 1 of the stream of seed x is mix64(x + γ n), so any
# draw is reached directly from the seed and its index. A mix costs two 64-bit multiplications against the twenty
# 32-bit ones of a Philox block, for the loops whose draws cost as much as the work between them (the event chain).
const SPLITMIX_GAMMA = 0x9e3779b97f4a7c15

@inline function mix64(z::UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# An immutable SplitMix64 stream: the seed and the index of the last draw.
struct SplitMixStream
    seed::UInt64
    counter::UInt64
end

# The next 64-bit word of a SplitMix64 stream and the stream after it.
@inline function draw_word(s::SplitMixStream)
    n = s.counter + UInt64(1)
    return mix64(s.seed + SPLITMIX_GAMMA * n), SplitMixStream(s.seed, n)
end

@inline function draw_uniform(s::SplitMixStream)
    w, s = draw_word(s)
    return unit_interval(w), s
end

# 256-layer Marsaglia-Tsang ziggurat tables (J. Stat. Softw. 5, 8 (2000)) of a decreasing density f on [0, ∞)
# with f(0) = 1, base layer edge R and layer area V, for deviates drawn from a magnitude of `scale` levels. Layer
# i ≥ 2 spans [0, x[i - 1]) and is accepted at once below x[i], where it lies under f; layer 1 is the base strip
# [0, V/f(R)), accepted at once below R, the rest of it standing for the tail beyond R.
function ziggurat_tables(R::Float64, V::Float64, density, inverse, scale::Float64)
    x = Vector{Float64}(undef, 256)
    f = Vector{Float64}(undef, 256)
    x[1] = R
    f[1] = density(R)
    for i in 2:255
        y = f[i - 1] + V / x[i - 1]
        x[i] = inverse(y)
        f[i] = y
    end
    x[256] = 0.0
    f[256] = 1.0
    x0 = V / f[1]
    k = Vector{UInt64}(undef, 256)
    w = Vector{Float64}(undef, 256)
    k[1] = floor(UInt64, (R / x0) * scale)
    w[1] = x0 / scale
    for i in 2:256
        k[i] = floor(UInt64, (x[i] / x[i - 1]) * scale)
        w[i] = x[i - 1] / scale
    end
    return Tuple(k), Tuple(w), Tuple(f)
end

# Standard normal deviates in Float64: 98.9 % of draws take one Philox block, one table lookup and one multiply
# with no transcendental function, so they are bit-identical across CPU and GPU backends.
const ZIG_R = 3.6541528853610092
const ZIG_V = 0.004928673233974648
const ZIG_SCALE = ldexp(1.0, 55)
const ZIG_K, ZIG_W, ZIG_F = ziggurat_tables(ZIG_R, ZIG_V, x -> exp(-0.5 * x * x), y -> sqrt(-2 * log(y)), ZIG_SCALE)

# Exp(1) deviates from one 64-bit word: the low 8 bits choose the layer and the top 56 bits are the magnitude.
const ZIGE_R = 7.697117470131487
const ZIGE_V = 3.949659822581572e-3
const ZIGE_SCALE = ldexp(1.0, 56)
const ZIGE_K, ZIGE_W, ZIGE_F = ziggurat_tables(ZIGE_R, ZIGE_V, x -> exp(-x), y -> -log(y), ZIGE_SCALE)

"""
    keyed_exponential(w::UInt64) -> Float64

An Exp(1) deviate that is a pure function of the 64-bit word `w`, by the 256-layer Marsaglia-Tsang ziggurat. The
low 8 bits of `w` choose the layer and its top 56 bits the magnitude. Of all words, 98.9 % are accepted at once,
with one table lookup and one multiply and no transcendental function, so they give the same deviate on every
device. The rest go on with the words of the SplitMix64 stream of seed `w`: a wedge test with `exp`, and a tail
beyond R = 7.697 that adds R to a fresh deviate, exact since Exp(1) is memoryless. Those deviates pass through
`exp` and can differ in the last bits across devices. The event chain draws its budgets this way, so a budget is
a function of its key alone.
"""
@inline function keyed_exponential(w::UInt64)
    idx = Int(w & 0xff) + 1
    mag = w >> 8
    # bounds: idx ∈ 1:256 on 256-element tuples ZIGE_K, ZIGE_W
    @inbounds if mag < ZIGE_K[idx]
        return Float64(mag % Int64) * ZIGE_W[idx]
    end
    return exponential_slow(SplitMixStream(w, UInt64(0)), idx, mag)
end

# The wedge and tail of the exponential ziggurat, entered with the layer and magnitude that the fast path refused,
# drawing further words from `s` until one is accepted.
@inline function exponential_slow(s::SplitMixStream, idx::Int, mag::UInt64)
    offset = 0.0
    while true
        if idx == 1
            offset += ZIGE_R
        else
            # bounds: idx ∈ 2:256 on 256-element tuples ZIGE_W, ZIGE_F
            @inbounds begin
                x = Float64(mag % Int64) * ZIGE_W[idx]
                u, s = draw_uniform(s)
                flo, fhi = ZIGE_F[idx - 1], ZIGE_F[idx]
                flo + u * (fhi - flo) < exp(-x) && return offset + x
            end
        end
        w, s = draw_word(s)
        idx = Int(w & 0xff) + 1
        mag = w >> 8
        # bounds: idx ∈ 1:256 on 256-element tuples ZIGE_K, ZIGE_W
        @inbounds if mag < ZIGE_K[idx]
            return offset + Float64(mag % Int64) * ZIGE_W[idx]
        end
    end
    return 0.0
end

@inline function normal_tail(s, sign::Float64)
    while true
        b, s = draw_block(s)
        x = -log(1.0 - unit_interval(join64(b[1], b[2]))) / ZIG_R
        y = -log(1.0 - unit_interval(join64(b[3], b[4])))
        2 * y >= x * x && return sign * (ZIG_R + x), s
    end
    return 0.0, s
end

# One 64-bit word as the ziggurat reads it: layer, sign and 55-bit magnitude.
@inline function zig_decode_word(u::UInt64)
    return Int(u & 0xff) + 1, ifelse((u & 0x0100) == 0, 1.0, -1.0), u >> 9
end

# The words of a block as the ziggurat reads them: layer, sign and 55-bit magnitude.
@inline zig_decode(b::NTuple{4, UInt32}) = zig_decode_word(join64(b[1], b[2]))

# The wedge and tail of the ziggurat, entered with the block that the fast path refused and
# drawing further blocks until one is accepted. Kept apart from the fast path, which a loop
# around both slows by a fifth.
@inline function normal_slow(s, b::NTuple{4, UInt32}, idx::Int, sign::Float64, mag::UInt64)
    while true
        idx == 1 && return normal_tail(s, sign)
        # bounds: idx ∈ 2:256 on 256-element tuples ZIG_W, ZIG_F
        @inbounds begin
            x = Float64(mag % Int64) * ZIG_W[idx]
            u2 = unit_interval(join64(b[3], b[4]))
            flo, fhi = ZIG_F[idx - 1], ZIG_F[idx]
            flo + u2 * (fhi - flo) < exp(-0.5 * x * x) && return sign * x, s
        end
        b, s = draw_block(s)
        idx, sign, mag = zig_decode(b)
        # bounds: idx ∈ 1:256 on 256-element tuples ZIG_K, ZIG_W
        @inbounds if mag < ZIG_K[idx]
            return sign * (Float64(mag % Int64) * ZIG_W[idx]), s
        end
    end
    return 0.0, s
end

# The wedge and tail of a single 64-bit ziggurat candidate whose paired block half is already
# in use: draws a fresh block for the wedge uniform (using its second 64-bit half as the next
# candidate on rejection) or delegates to `normal_tail` for layer 1.
@inline function normal_slow_word(s, idx::Int, sign::Float64, mag::UInt64)
    while true
        idx == 1 && return normal_tail(s, sign)
        b, s = draw_block(s)
        # bounds: idx ∈ 2:256 on 256-element tuples ZIG_W, ZIG_F
        @inbounds begin
            x = Float64(mag % Int64) * ZIG_W[idx]
            u2 = unit_interval(join64(b[1], b[2]))
            flo, fhi = ZIG_F[idx - 1], ZIG_F[idx]
            flo + u2 * (fhi - flo) < exp(-0.5 * x * x) && return sign * x, s
        end
        idx, sign, mag = zig_decode_word(join64(b[3], b[4]))
        # bounds: idx ∈ 1:256 on 256-element tuples ZIG_K, ZIG_W
        @inbounds if mag < ZIG_K[idx]
            return sign * (Float64(mag % Int64) * ZIG_W[idx]), s
        end
    end
    return 0.0, s
end

# Slow fallback for `block_normal2` (~2.2% of pairs): kept `@noinline` with only two arguments
# `(s, b)` so callers keep the fast path compact with zero register spills.
@noinline function normal2_slow(s, b::NTuple{4, UInt32})
    idx1, sign1, mag1 = zig_decode_word(join64(b[1], b[2]))
    idx2, sign2, mag2 = zig_decode_word(join64(b[3], b[4]))
    # bounds: idx1, idx2 ∈ 1:256 on 256-element tuples ZIG_K, ZIG_W
    z1, s = @inbounds if mag1 < ZIG_K[idx1]
        sign1 * (Float64(mag1 % Int64) * ZIG_W[idx1]), s
    else
        normal_slow_word(s, idx1, sign1, mag1)
    end
    z2, s = @inbounds if mag2 < ZIG_K[idx2]
        sign2 * (Float64(mag2 % Int64) * ZIG_W[idx2]), s
    else
        normal_slow_word(s, idx2, sign2, mag2)
    end
    return z1, z2, s
end

"""
    draw_normal(stream) -> (z, stream′)

A standard normal deviate by the ziggurat described at [`PhiloxStream`](@ref) and the stream
after it.
"""
@inline draw_normal(r::PhiloxStream) = block_normal(r)
@inline draw_normal(s::CellStream) = block_normal(s)

@inline function block_normal(s)
    b, s = draw_block(s)
    idx, sign, mag = zig_decode(b)
    # bounds: idx ∈ 1:256 on 256-element tuples ZIG_K, ZIG_W
    @inbounds if mag < ZIG_K[idx]
        return sign * (Float64(mag % Int64) * ZIG_W[idx]), s
    end
    return normal_slow(s, b, idx, sign, mag)
end

"""
    draw_normal2(stream) -> (z1, z2, stream′)

Two independent standard normal deviates by the 256-layer Marsaglia-Tsang ziggurat and the
stream after them. For [`PhiloxStream`](@ref) and [`CellStream`](@ref), both 64-bit halves of
a single 128-bit Philox4x32-10 block are decoded (~97.8 % of pairs complete in one block with
no transcendental functions); any lane that falls into a wedge or tail draws additional blocks
independently. For any other `AbstractRNG`, returns `(normal(rng), normal(rng), rng)`.
"""
@inline draw_normal2(rng::AbstractRNG) = (normal(rng), normal(rng), rng)
@inline draw_normal2(r::PhiloxStream) = block_normal2(r)
@inline draw_normal2(s::CellStream) = block_normal2(s)

@inline function block_normal2(s)
    b, s = draw_block(s)
    idx1, sign1, mag1 = zig_decode_word(join64(b[1], b[2]))
    idx2, sign2, mag2 = zig_decode_word(join64(b[3], b[4]))
    # bounds: idx1, idx2 ∈ 1:256 on 256-element tuples ZIG_K, ZIG_W
    @inbounds if mag1 < ZIG_K[idx1] && mag2 < ZIG_K[idx2]
        return sign1 * (Float64(mag1 % Int64) * ZIG_W[idx1]), sign2 * (Float64(mag2 % Int64) * ZIG_W[idx2]), s
    end
    return normal2_slow(s, b)
end

@inline normal(r::PhiloxStream) = first(draw_normal(r))

@inline function normal2(rng::AbstractRNG)
    z1, z2, _ = draw_normal2(rng)
    return z1, z2
end

# Fill `x` with independent deviates in the order of its elements: one draw per element, and on a
# `PhiloxStream` one block per pair, with the last of an odd number on its own.
@inline fill_uniform!(rng::AbstractRNG, x::AbstractArray{Float64}) = fill_singly!(uniform, rng, x)
@inline fill_normal!(rng::AbstractRNG, x::AbstractArray{Float64}) = fill_singly!(normal, rng, x)
@inline fill_uniform!(rng::PhiloxStream, x::AbstractArray{Float64}) = fill_pairs!(uniform2, uniform, rng, x)
@inline fill_normal!(rng::PhiloxStream, x::AbstractArray{Float64}) = fill_pairs!(normal2, normal, rng, x)

@inline function fill_singly!(draw::D, rng::AbstractRNG, x::AbstractArray{Float64}) where {D}
    for k in eachindex(x)
        x[k] = draw(rng)
    end
    return x
end

@inline function fill_pairs!(draw_pair::P, draw_one::O, rng::PhiloxStream, x::AbstractArray{Float64}) where {P, O}
    Base.require_one_based_indexing(x)
    n = length(x)
    @inbounds for k in 1:2:(n - 1) # bounds: 1 <= k < k + 1 <= n on a one-based array
        x[k], x[k + 1] = draw_pair(rng)
    end
    isodd(n) && @inbounds x[n] = draw_one(rng) # bounds: n = length(x) >= 1
    return x
end

# The normal deviates of the columns `points` of a path: a `PhiloxStream` writes them into the
# columns ahead of the walk, in pairs, and `step_normal` reads them back; any other generator draws
# each one at its step.
@inline draw_ahead!(::AbstractRNG, path::AbstractMatrix{Float64}, points::UnitRange{Int}) = path
@inline function draw_ahead!(rng::PhiloxStream, path::AbstractMatrix{Float64}, points::UnitRange{Int})
    fill_normal!(rng, view(path, :, points))
    return path
end
Base.@propagate_inbounds @inline step_normal(rng::AbstractRNG, ::AbstractMatrix{Float64}, ::Int, ::Int) = normal(rng)
Base.@propagate_inbounds @inline step_normal(::PhiloxStream, path::AbstractMatrix{Float64}, d::Int, i::Int) = path[d, i]

Base.rand(r::PhiloxStream, ::Random.SamplerType{UInt64}) = (b = next_block!(r); join64(b[1], b[2]))
Base.rand(r::PhiloxStream, ::Random.SamplerType{Bool}) = (b = next_block!(r); isodd(b[1]))
Base.rand(r::PhiloxStream, ::Random.SamplerType{Float64}) = uniform(r)
Base.rand(r::PhiloxStream, ::Type{Float64}) = uniform(r)
Base.rand(r::PhiloxStream) = uniform(r)
Base.randn(r::PhiloxStream, ::Type{Float64}) = normal(r)
Base.randn(r::PhiloxStream) = normal(r)

# Throw-free uniform draw in a:b assuming a <= b (caller invariant).
# Bitmask rejection on 64-bit draws: exact, division-free, and free of 128-bit integer
# arithmetic (which SPIR-V backends forbid in kernels) and free of throw/GC allocations.
@inline function rand_range(r::PhiloxStream, a::Int, b::Int)
    span = reinterpret(UInt64, b) - reinterpret(UInt64, a)
    span == 0 && return a
    mask = (~UInt64(0)) >> leading_zeros(span)
    while true
        x = rand(r, UInt64) & mask
        x <= span && return a + (x % Int)
    end
    return a
end
@inline rand_range(r::AbstractRNG, a::Int, b::Int) = rand(r, a:b)

@inline function Base.rand(r::PhiloxStream, range::UnitRange{Int})
    isempty(range) && throw(ArgumentError("cannot sample from an empty range"))
    return rand_range(r, first(range), last(range))
end

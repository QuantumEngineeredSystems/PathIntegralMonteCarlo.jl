# Lane primitives (docs/architecture/decisions/0136-lane-primitives.md). A move is written once
# against these calls, and its context decides whether they run on one thread (`Solo`) or in a
# workgroup, whose leading lane does what only one lane may do (the KernelAbstractions
# extension).

"""
    Lanes

The execution context of a move or observable: how its single-lane sections and lane reductions
run. [`Solo`](@ref) is the host, the workgroup of the KernelAbstractions extension has a leading
lane. The primitives are [`once`](@ref), [`share`](@ref), [`lane_sum`](@ref),
[`lane_logsumexp`](@ref), [`lane_logsumexp!`](@ref), [`lane_argmin`](@ref), [`lane_for`](@ref)
and [`lane_hist!`](@ref), and [`in_workgroup`](@ref) runs a function in a workgroup.
"""
abstract type Lanes end

"""
    Solo(s::System)

The context of a move run by one thread on the whole of its system: the host. It borrows the
`lane_partials` of the scratch of `s` for [`lane_sum`](@ref). It is threaded through `step!`,
`select_and_step!`, `attempt!` and `propose!`.
"""
struct Solo{V <: AbstractVector{Float64}} <: Lanes
    partials::V
end
Solo(s::System) = Solo(s.work.lane_partials)

# Whether the terms of a sum may use the shared geometry buffers of the system: the host adds them one
# link after the other, the lanes of a workgroup at the same time. Returned as a `Val` so workgroup
# kernels dead-code-eliminate the batched-geometry loops at compile time.
@inline can_batch_geometry(::Solo) = Val(true)
@inline can_batch_geometry(::Lanes) = Val(false)

# Whether a per-lane gradient scratch vector is available for parallel bead potential-and-gradient
# evaluations in observables (`Solo` uses `s.work.gradient` for any dimension; a workgroup holds
# 3 floats per lane in `@localmem`).
@inline can_parallel_gradient(::Solo, ::Int) = true
@inline can_parallel_gradient(::Lanes, dim::Int) = dim <= 3
@inline lane_gradient(::Solo, s::System) = s.work.gradient

# Whether an observable uses `lane_hist!` and benefits from a full histogram shared-memory tile
# on workgroup kernels. Observables that leave this `false` still work if they call `lane_hist!`
# (tiling one bin at a time), while keeping workgroup shared memory tiny for non-histogram kernels.
uses_lane_hist(::Any) = false

# Workgroup memory/control barrier (`@synchronize()` on a workgroup, no-op on `Solo`). Used by
# `sample!` to fence lane-1 `v.state` observer-stream writes before all lanes read `v.state`
# (e.g. `nparticles(v)`), and at the exit of `observe_workgroup_kernel!`.
@inline lane_barrier(::Solo) = nothing

# The length of `Workspace.lane_partials`: the most partial sums of `lane_sum`. It caps the
# number of partial sums and has no relation to the number of lanes of a workgroup.
const MAX_PARTIALS = 64

# The number of partial sums of a reduction over `n` terms: the power of two that holds `n`
# terms at least, at most MAX_PARTIALS; 1 for `n ≤ 1`. Term `i` belongs to the partial sum
# `mod1(i, lane_count(n))`, so that up to MAX_PARTIALS terms are independent until the halving.
@inline lane_count(n::Int) = n <= 1 ? 1 : (n >= MAX_PARTIALS ? MAX_PARTIALS : 1 << (8 * sizeof(Int) - leading_zeros(n - 1)))

# Add the first `m` of the `lane_count(m)` partial sums of `q` by halving, `q[v] += q[v + k]` for
# `k = V/2, V/4, ..., 1`; the partial sums above `m` are exact zeros and left out, which keeps every bit.
@inline function halve_partials!(q::AbstractVector{Float64}, m::Int)
    m >= 1 || return 0.0
    checkbounds(q, 1:m)
    k = lane_count(m) >> 1
    # bounds: m ≥ 1 and the check above give v ≤ k and v + k ≤ m
    @inbounds while k >= 1
        for v in 1:min(k, m - k)
            q[v] += q[v + k]
        end
        k >>= 1
    end
    return @inbounds q[1] # bounds: m ≥ 1 and checkbounds above
end

"""
    lane_sum(f, ctx, n) -> Float64

The sum of `f(i)` over `i` in `1:n` in one fixed order, so that a sum has the same bits wherever
it is added and however many lanes add it: term `t` of `T` goes to the partial sum `mod1(t, V)`
with `V = lane_count(T)` (the power of two that holds `T` terms, at most 64), added in increasing
`t`, and the `V` partial sums are combined by halving: `q[v] += q[v + k]` for `k = V/2, V/4, ..., 1`.
A term of `-Inf` makes the sum `-Inf`; the other terms may or may not be evaluated, so `f` must
not write what the move needs after a `-Inf` sum.

Every lane of `ctx` calls `lane_sum` with the same `n`, and the terms are shared among them: the
partial sums `v` of a workgroup are owned by the lane `mod1(v, W)`. Hence `f(i)` runs on any lane,
at the same time as `f(i′)` on another: it may read everything and write only what belongs to
term `i` (its entry `[q, i, slot]` of `pair_trial`), never a buffer shared by the terms. What the
leading lane staged in a [`once`](@ref) is visible to the terms after a [`share`](@ref). The
sum is returned on the leading lane, the other lanes get `0.0`. A workgroup begins and ends it with
a barrier. The host inlines it on its `lane_partials`.
"""
@inline function lane_sum(f::F, ctx::Solo, n::Int) where {F}
    n < 1 && return 0.0
    q = ctx.partials
    m = min(n, MAX_PARTIALS)
    checkbounds(q, 1:m)
    # bounds: the check above, i ≤ m ≤ n for the first m terms and v ∈ 1:m after
    @inbounds begin
        for i in 1:m
            t = @inline f(i)
            t == -Inf && return -Inf
            q[i] = t
        end
        for i in (m + 1):n   # more terms than partial sums: term i joins the partial sum mod1(i, m)
            v = ((i - 1) & (m - 1)) + 1
            t = q[v] + @inline(f(i))
            t == -Inf && return -Inf
            q[v] = t
        end
    end
    return halve_partials!(q, m)
end

# Shared implementation of `lane_logsumexp!` and `lane_logsumexp` on the host (`Solo`): finds the
# maximum `maxw` of `lw[1:n]`, accumulates `exp(lw[i] - maxw)` into `ctx.partials` in the exact
# order of `lane_sum` (overwriting `lw[i]` when `write_exp` holds), and returns `(maxw, total)`.
@inline function lane_logsumexp_impl!(
        ctx::Solo, lw::AbstractVector{Float64}, n::Int, write_exp::Bool,
    )
    n < 1 && return -Inf, 0.0
    checkbounds(lw, 1:n)
    maxw = -Inf
    # bounds: checkbounds above
    @inbounds for i in 1:n
        v = lw[i]
        maxw = ifelse(v > maxw || isnan(v), v, maxw)
    end
    if maxw == -Inf
        if write_exp
            # bounds: checkbounds above
            @inbounds for i in 1:n
                lw[i] = 0.0
            end
        end
        return -Inf, 0.0
    end
    q = ctx.partials
    m = min(n, MAX_PARTIALS)
    checkbounds(q, 1:m)
    # bounds: checkbounds above on lw and q; v ∈ 1:m
    @inbounds begin
        for i in 1:m
            ew = exp(lw[i] - maxw)
            write_exp && (lw[i] = ew)
            q[i] = ew
        end
        for i in (m + 1):n
            v = ((i - 1) & (m - 1)) + 1
            ew = exp(lw[i] - maxw)
            write_exp && (lw[i] = ew)
            q[v] += ew
        end
    end
    return maxw, halve_partials!(q, m)
end

"""
    lane_logsumexp!(ctx::Lanes, lw::AbstractVector{Float64}, n::Int) -> Tuple{Float64, Float64}

Stable log-sum-exp normalisation of `lw[1:n]` across the lanes of `ctx`: finds `maxw = maximum(lw[1:n])`,
replaces each `lw[i]` (`i ∈ 1:n`) in place with `exp(lw[i] - maxw)` (or `0.0` when `maxw == -Inf`),
and sums those weights in the fixed reduction order of [`lane_sum`](@ref) so that every execution
context and lane count produces the same bits. Returns `(maxw, total)` on the leading lane (so that
`ln Σ exp(lw[i]) = maxw + log(total)`) and `(-Inf, 0.0)` on the other lanes; for `n < 1` or all
`-Inf` entries returns `(-Inf, 0.0)`. Every lane must call it with the same `n`.
"""
@inline lane_logsumexp!(ctx::Lanes, lw::AbstractVector{Float64}, n::Int) =
    lane_logsumexp_impl!(ctx, lw, n, true)

"""
    lane_logsumexp(ctx::Lanes, lw::AbstractVector{Float64}, n::Int) -> Float64

Stable `ln Σ_{i=1}^n exp(lw[i])` across the lanes of `ctx`, without modifying `lw`: computes
`maxw = maximum(lw[1:n])`, sums `exp(lw[i] - maxw)` in the fixed reduction order of
[`lane_sum`](@ref), and returns `maxw + log(total)` on the leading lane (`-Inf` on the other lanes,
for `n < 1`, or when all entries are `-Inf`). Every lane must call it with the same `n`.
"""
@inline function lane_logsumexp(ctx::Lanes, lw::AbstractVector{Float64}, n::Int)
    maxw, total = lane_logsumexp_impl!(ctx, lw, n, false)
    return maxw == -Inf ? -Inf : maxw + log(total)
end

# Strict total order on `(dist::Float64, key::Int)`: smaller `dist` wins (with `isless` ordering
# `-0.0` before `+0.0` and `NaN` last), and ties break by smaller `key`. Associative and
# commutative, so every lane count and reduction topology returns the exact same bits.
@inline argmin_less(d1::Float64, k1::Int, d2::Float64, k2::Int) =
    isless(d1, d2) || (isequal(d1, d2) && k1 < k2)

"""
    lane_argmin(f, ctx::Lanes, n::Int) -> Tuple{Float64, Int}
    lane_argmin(f, ctx::Lanes, n::Int, init::Tuple{Float64, Int}) -> Tuple{Float64, Int}

Global minimum `(best_dist, best_key)` over `i` in `1:n` across the lanes of `ctx`, with
deterministic tie-breaking under `isless(d1, d2) || (isequal(d1, d2) && k1 < k2)` (smaller
`dist` wins, `-0.0` precedes `+0.0`, `NaN` sorts last, and equal distances break by smaller
`key`). Because the ordering is associative and commutative, every execution context and lane
count returns the exact same bits on every lane.

The 3-argument form evaluates `(d, k) = f(i)` and returns `(Inf, 0)` for `n < 1`. The 4-argument
form starts each lane from `init = (best_d, best_k)`, evaluates `(d, k) = f(i, best_d)` so `f`
can prune work against the lane's shrinking horizon `best_d`, and returns `init` for `n < 1`.
Every lane must call `lane_argmin` with the same `n` (and `init`); on a workgroup it executes
uniform entry and exit barriers (including when `n < 1`) and returns the global minimum to all
lanes.
"""
@inline function lane_argmin(f::F, ::Solo, n::Int) where {F}
    n < 1 && return (Inf, 0)
    best_d, best_k = (@inline f(1))::Tuple{Float64, Int}
    for i in 2:n
        d, k = (@inline f(i))::Tuple{Float64, Int}
        if argmin_less(d, k, best_d, best_k)
            best_d = d
            best_k = k
        end
    end
    return best_d, best_k
end

@inline function lane_argmin(f::F, ::Solo, n::Int, init::Tuple{Float64, Int}) where {F}
    best_d, best_k = init
    n < 1 && return best_d, best_k
    for i in 1:n
        d, k = (@inline f(i, best_d))::Tuple{Float64, Int}
        if argmin_less(d, k, best_d, best_k)
            best_d = d
            best_k = k
        end
    end
    return best_d, best_k
end

"""
    lane_for(f, ctx::Lanes, n::Int)

Evaluate `f(i)` for every `i` in `1:n` across the lanes of `ctx` and return `nothing`. Distinct
indices `i` run concurrently on distinct lanes of a workgroup, so `f(i)` may only write to
storage owned by index `i` (never a shared scratch buffer). Every lane must call `lane_for`
with the same `n`; on a workgroup it executes uniform entry and exit barriers (including when
`n < 1`) so writes before `lane_for` are visible inside `f` and writes from `f` are visible
afterwards.
"""
@inline function lane_for(f::F, ::Solo, n::Int) where {F}
    n < 1 && return nothing
    for i in 1:n
        @inline f(i)
    end
    return nothing
end

# Host tile handle passed to the body of `lane_hist!(fill!, flush!, ::Solo, nbins)`: calling
# `record!(b)` immediately flushes bin `b` with count `1` when `1 <= b <= nbins` and ignores
# out-of-range bins (`b < 1` or `b > nbins`), avoiding any extra pass or buffer allocation.
struct SoloHist{F}
    flush!::F
    nbins::Int
end

@inline function (h::SoloHist)(b::Int)
    1 <= b <= h.nbins && @inline h.flush!(b, 1)
    return nothing
end

@inline first_tile(::SoloHist) = true

"""
    lane_hist!(fill!, flush!, ctx::Lanes, nbins::Int)
    lane_hist!(bin_of, flush!, ctx::Lanes, n::Int, nbins::Int)

Accumulate an exact integer histogram over `1:nbins` across the lanes of `ctx` and flush the
nonzero bin counts through `flush!(bin, count)`.

In the 4-argument tiled form, `fill!(record!)` runs once per histogram tile on a workgroup (or
once on [`Solo`](@ref)), where `record!(b::Int)` increments bin `b` on the calling lane when
`b` lies in the active tile and ignores out-of-range bins (`b < 1` or `b > nbins`, such as `0`).
After each tile finishes, the workgroup sums each bin's exact `Int32` count across all lanes
without atomics and invokes `flush!(b, count)` on disjoint bins with `count > 0`. On [`Solo`](@ref),
`record!(b)` calls `flush!(b, 1)` immediately in a single pass with zero allocation.

The 5-argument form is the flat-item shorthand that evaluates `b = bin_of(i)::Int` for every
`i` in `1:n` across lanes via [`lane_for`](@ref) and records each hit into the histogram.

Every lane must call `lane_hist!` with the same `nbins` (and `n` in the 5-argument form). On a
workgroup it executes uniform entry and exit barriers (including when `nbins < 1`), so writes
made by `flush!` on disjoint bins are visible to all lanes on return.
"""
@inline function lane_hist!(fill!::B, flush!::F, ::Solo, nbins::Int) where {B, F}
    nbins < 1 && return nothing
    @inline fill!(SoloHist(flush!, nbins))
    return nothing
end

@inline function lane_hist!(bin_of::B, flush!::F, ctx::Lanes, n::Int, nbins::Int) where {B, F}
    return lane_hist!(flush!, ctx, nbins) do record!
        lane_for(ctx, n) do i
            record!(@inline bin_of(i))
        end
    end
end

"""
    share(ctx, value)

The `value` of the leading lane on every lane, for what the other lanes need to evaluate the
terms of a [`lane_sum`](@ref): a tuple `(ints, floats)` of an `NTuple` of at most 7 `Int` and an
`NTuple` of at most 3 `Float64`. Every lane calls it, passing its own `value` (a placeholder on
the lanes that are not leading); it is a barrier on a workgroup, so what the leading lane wrote
before is visible to every lane after it, and the identity on the host.
"""
@inline function share(::Solo, value::Tuple{NTuple{NI, Int}, NTuple{NF, Float64}}) where {NI, NF}
    NI <= 7 && NF <= 3 || throw(ArgumentError("share holds at most 7 integers and 3 floats"))
    return value
end

"""
    once(f, ctx, init)
    once(f, ctx)

Run `f()` on the leading lane, for what only one lane may do: draw from a stream, write a
configuration. The other lanes skip it, and nothing waits: consecutive `once` sections are one
single-lane region without a barrier. The first form returns the value of `f()` on the leading
lane and `init` on the others, a value of the type that `f` returns (`Int`, `Float64`, `Bool`, an
`NTuple` of `Int` or of `Float64`, or a tuple of one of each); the other returns `nothing`. A
value is known to the leading lane only, and what `f` wrote is seen by the other lanes after the
next barrier of the kernel, which every step begins with.
"""
@inline once(f::F, ::Solo, ::T) where {F, T} = (@inline f())::T
@inline function once(f::F, ::Solo) where {F}
    @inline f()
    return nothing
end

"""
    in_workgroup(f, executor::KernelEx; lanes = executor.lanes_per_chain) -> Float64

Run `f(ctx)` on every lane of one workgroup of `lanes` lanes of the backend of `executor`, a power
of two in 2:64, and return the `Float64` that `f` returns on the leading lane. The `ctx` is the [`Lanes`](@ref) of the lanes of a workgroup, for [`once`](@ref),
[`share`](@ref), [`lane_sum`](@ref), [`lane_logsumexp`](@ref), [`lane_logsumexp!`](@ref),
[`lane_argmin`](@ref), [`lane_for`](@ref) and [`lane_hist!`](@ref), which every lane of the workgroup reaches
together. `f` and what it captures must be isbits on the backend, as the arguments of a kernel.
The host executor `HostLoop` has no workgroups and throws a `MethodError`.
"""
function in_workgroup end

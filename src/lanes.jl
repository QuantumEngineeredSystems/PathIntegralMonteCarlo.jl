# Lane primitives (docs/architecture/decisions/0136-lane-primitives.md). A move is written once
# against these calls, and its context decides whether they run on one thread (`Solo`) or across
# the lanes of a workgroup (the KernelAbstractions extension). The calls of a context must be
# reached by every lane of it with the same arguments, in the same order.

"""
    Lanes

The execution context of a move: how the loops, sums and single-lane sections of its body run.
[`Solo`](@ref) runs them on one thread, the workgroup of the KernelAbstractions extension splits
them over its lanes. The primitives are [`lane_for`](@ref), [`lane_sum`](@ref), [`once`](@ref)
and [`barrier`](@ref).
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

# The number of partial sums of `lane_sum` and the length of `Workspace.lane_partials`: the
# largest `lanes_per_chain` of a workgroup.
const MAX_LANES = 64

# The number of partial sums of a reduction over `n` terms: the power of two that holds `n / 4`
# terms at least, at most MAX_LANES, so that a partial sum adds up to four terms in a row before
# the halving; 1 for `n ≤ 4`. Term `i` belongs to the partial sum `mod1(i, lane_count(n))`.
@inline lane_count(n::Int) = n <= 4 ? 1 : min(MAX_LANES, 1 << (64 - leading_zeros(cld(n, 4) - 1)))

"""
    lane_for(f, ctx, n)

Run `f(i)` for `i` in `1:n` and return `nothing` once every call has finished. The calls must be
independent of each other: `Solo` runs them in order, a workgroup gives lane `l` the indices
`l:W:n`. What `f` writes is visible to every lane when `lane_for` returns.
"""
@inline function lane_for(f::F, ::Solo, n::Int) where {F}
    for i in 1:n
        @inline f(i)
    end
    return nothing
end

"""
    lane_sum(f, ctx, n) -> Float64
    lane_sum(f, ctx, m, n) -> Float64

The sum of `f(i)` over `i` in `1:n`, or of `f(i, k)` over `i` in `1:m`, `k` in `1:n` in the
order `(i - 1) * n + k`, the same on every context: term `t` of `T` goes to the partial sum
`mod1(t, V)` with `V = lane_count(T)` (the power of two that holds `T / 4` terms, at most 64),
added in increasing `t`, and the `V` partial sums are combined by halving: `q[v] += q[v + k]` for `k = V/2, V/4, …, 1`. The result is bit-identical
for `Solo` and a workgroup of any width up to 64. The leading lane always gets it; the other lanes
get it only from a sum that the workgroup splits, so pass it to [`share`](@ref) when they need it.
A workgroup splits a sum only from the number of terms at which that is faster than the leading
lane adding it alone, the order being the same. A term of `-Inf`
makes the sum `-Inf` and may end the evaluation of the other terms, so `f` must not write what
the move needs after a `-Inf` sum; `f` is evaluated by lanes in parallel and must not write
what another term reads.
"""
@inline lane_sum(f::F, ctx::Solo, n::Int) where {F} = ordered_sum(f, ctx.partials, n)
@inline lane_sum(f::F, ctx::Solo, m::Int, n::Int) where {F} = ordered_sum(f, ctx.partials, m, n)

# The sum in the fixed order, on one thread, with `q` (at least `lane_count(T)` floats) for the
# partial sums: `Solo` calls it, and so does the leading lane of a workgroup for a sum too short
# to split.
function ordered_sum(f::F, q::AbstractVector{Float64}, n::Int) where {F}
    n < 1 && return 0.0
    V = lane_count(n)
    checkbounds(q, 1:V)
    # bounds: the check above, v ∈ 1:V and v + k ≤ V
    @inbounds begin
        for v in 1:V
            q[v] = 0.0
        end
        for i in 1:n
            v = ((i - 1) & (V - 1)) + 1
            t = q[v] + @inline(f(i))
            t == -Inf && return -Inf
            q[v] = t
        end
        k = V >> 1
        while k >= 1
            for v in 1:k
                q[v] += q[v + k]
            end
            k >>= 1
        end
        return q[1]
    end
end

function ordered_sum(f::F, q::AbstractVector{Float64}, m::Int, n::Int) where {F}
    (m < 1 || n < 1) && return 0.0
    V = lane_count(m * n)
    checkbounds(q, 1:V)
    # bounds: the check above, v ∈ 1:V and v + h ≤ V
    @inbounds begin
        for v in 1:V
            q[v] = 0.0
        end
        t = 0
        for i in 1:m
            g = @inline f(i)
            for k in 1:n
                v = (t & (V - 1)) + 1
                t += 1
                x = q[v] + @inline(g(k))
                x == -Inf && return -Inf
                q[v] = x
            end
        end
        h = V >> 1
        while h >= 1
            for v in 1:h
                q[v] += q[v + h]
            end
            h >>= 1
        end
        return q[1]
    end
end

"""
    once(f, ctx, init)
    once(f, ctx)

Run `f()` on the leading lane, for what only one lane may do: draw from a stream, write a
configuration. The other lanes skip it, and nothing waits: consecutive `once` sections and the
short [`lane_sum`](@ref)s between them are one single-lane region without a barrier. The first
form returns the value of `f()` on the leading lane and `init` on the others, a value of the
type that `f` returns (`Int`, `Float64`, `Bool`, an `NTuple` of `Int` or of `Float64`, or a tuple
of one of each); the other returns `nothing`. What `f` wrote is seen by the other lanes after
[`share`](@ref) or [`barrier`](@ref).
"""
@inline once(f::F, ::Solo, ::T) where {F, T} = (@inline f())::T
@inline function once(f::F, ::Solo) where {F}
    @inline f()
    return nothing
end

"""
    share(ctx, value)

Return the `value` that the leading lane holds to every lane, and make what the leading lane
wrote visible to all: one barrier. The other lanes pass a placeholder of the same type, such as
the `init` of [`once`](@ref). A second `share` needs a barrier of any kind between it and the
first, which the end of a step provides.
"""
@inline share(::Solo, value) = value

"""
    barrier(ctx)

Return when every lane of `ctx` has reached it, and make what the lanes wrote visible to all.
"""
@inline barrier(::Solo) = nothing

# Lane primitives (docs/architecture/decisions/0136-lane-primitives.md). A move is written once
# against these calls, and its context decides whether they run on one thread (`Solo`) or in a
# workgroup, whose leading lane does what only one lane may do (the KernelAbstractions
# extension). The calls of a context must be reached by every lane of it in the same order.

"""
    Lanes

The execution context of a move: how its single-lane sections and barriers run. [`Solo`](@ref)
is the host, the workgroup of the KernelAbstractions extension has a leading lane. The
primitives are [`once`](@ref), [`share`](@ref), [`barrier`](@ref) and [`lane_sum`](@ref).
"""
abstract type Lanes end

"""
    Solo(s::System)

The context of a move run by one thread on the whole of its system: the host. It borrows the
`lane_partials` of the scratch of `s` for [`lane_sum`](@ref), so the leading lane of a workgroup
builds it from its own system to sum. It is threaded through `step!`, `select_and_step!`,
`attempt!` and `propose!`.
"""
struct Solo{V <: AbstractVector{Float64}} <: Lanes
    partials::V
end
Solo(s::System) = Solo(s.work.lane_partials)

# The length of `Workspace.lane_partials`: the most partial sums of `lane_sum`.
const MAX_LANES = 64

# The number of partial sums of a reduction over `n` terms: the power of two that holds `n / 4`
# terms at least, at most MAX_LANES, so that a partial sum adds up to four terms in a row before
# the halving; 1 for `n ≤ 4`. Term `i` belongs to the partial sum `mod1(i, lane_count(n))`.
@inline lane_count(n::Int) = n <= 4 ? 1 : min(MAX_LANES, 1 << (64 - leading_zeros(cld(n, 4) - 1)))

"""
    lane_sum(f, ctx::Solo, n, x) -> Float64

The sum of `f(i, x)` over `i` in `1:n` in one fixed order, so that a sum has the same bits wherever
it is added: term `t` of `T` goes to the partial sum `mod1(t, V)` with `V = lane_count(T)` (the
power of two that holds `T / 4` terms, at most 64), added in increasing `t`, and the `V` partial
sums are combined by halving: `q[v] += q[v + k]` for `k = V/2, V/4, …, 1`. A term of `-Inf`
makes the sum `-Inf` and ends the evaluation of the other terms, so `f` must not write what the
move needs after a `-Inf` sum. A move whose terms write the scratch of its system sums them on
the leading lane of its context, `once(ctx, 0.0) do lane_sum(Solo(s), n, s) do i, s … end end`.
A large `x` such as the system is passed to `f` and not captured by it: a closure that captures
it holds a copy of it, which the host builds and registers with the garbage collector at every
call that is not inlined.
"""
@inline function lane_sum(f::F, ctx::Solo, n::Int, x::X) where {F, X}
    n < 1 && return 0.0
    if n <= 4
        # one partial sum, the terms added in order
        total = 0.0
        for i in 1:n
            total += @inline f(i, x)
            total == -Inf && return -Inf
        end
        return total
    end
    V = lane_count(n)
    q = ctx.partials
    checkbounds(q, 1:V)
    # bounds: the check above, v ∈ 1:V and v + k ≤ V
    @inbounds begin
        for v in 1:V
            q[v] = 0.0
        end
        for i in 1:n
            v = ((i - 1) & (V - 1)) + 1
            t = q[v] + @inline(f(i, x))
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

"""
    once(f, ctx, init)
    once(f, ctx)

Run `f()` on the leading lane, for what only one lane may do: draw from a stream, write a
configuration. The other lanes skip it, and nothing waits: consecutive `once` sections are one
single-lane region without a barrier. The first form returns the value of `f()` on the leading
lane and `init` on the others, a value of the type that `f` returns (`Int`, `Float64`, `Bool`,
an `NTuple` of `Int` or of `Float64`, or a tuple of one of each); the other returns `nothing`.
What `f` wrote is seen by the other lanes after [`share`](@ref) or [`barrier`](@ref).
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

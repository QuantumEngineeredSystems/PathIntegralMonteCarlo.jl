# Lane primitives (docs/architecture/decisions/0136-lane-primitives.md). A move is written once
# against these calls, and its context decides whether they run on one thread (`Solo`) or in a
# workgroup, whose leading lane does what only one lane may do (the KernelAbstractions
# extension).

"""
    Lanes

The execution context of a move: how its single-lane sections run. [`Solo`](@ref) is the host,
the workgroup of the KernelAbstractions extension has a leading lane. The primitives are
[`once`](@ref) and [`lane_sum`](@ref).
"""
abstract type Lanes end

"""
    Solo(s::System)

The context of a move run by one thread on the whole of its system: the host. It borrows the
`lane_partials` of the scratch of `s` for [`lane_sum`](@ref). It is threaded through `step!`,
`select_and_step!`, `attempt!` and `propose!`, and it is its own leading lane: [`once`](@ref)
hands it to its function.
"""
struct Solo{V <: AbstractVector{Float64}} <: Lanes
    partials::V
end
Solo(s::System) = Solo(s.work.lane_partials)

# The length of `Workspace.lane_partials`: the most partial sums of `lane_sum`. It caps the
# number of partial sums and has no relation to the number of lanes of a workgroup.
const MAX_PARTIALS = 64

# The number of partial sums of a reduction over `n` terms: the power of two that holds `n / 4`
# terms at least, at most MAX_PARTIALS, so that a partial sum adds up to four terms in a row before
# the halving; 1 for `n ≤ 4`. Term `i` belongs to the partial sum `mod1(i, lane_count(n))`.
@inline lane_count(n::Int) = n <= 4 ? 1 : min(MAX_PARTIALS, 1 << (64 - leading_zeros(cld(n, 4) - 1)))

"""
    lane_sum(f, ctx, n) -> Float64

The sum of `f(i)` over `i` in `1:n` in one fixed order, so that a sum has the same bits wherever
it is added: term `t` of `T` goes to the partial sum `mod1(t, V)` with `V = lane_count(T)` (the
power of two that holds `T / 4` terms, at most 64), added in increasing `t`, and the `V` partial
sums are combined by halving: `q[v] += q[v + k]` for `k = V/2, V/4, …, 1`. A term of `-Inf`
makes the sum `-Inf` and ends the evaluation of the other terms, so `f` must not write what the
move needs after a `-Inf` sum. A move whose terms write the scratch of its system sums them on
the leading lane of its context, `once(ctx, 0.0) do lead lane_sum(lead, n) do i … end end`.

The workgroup has a method only for the context that [`once`](@ref) hands to its function, so a
call by every lane, which would race on the partial sums, is a `MethodError`. The host inlines
the sum; the workgroup keeps it out of line, since inlined into the kernel it slows four lanes.
"""
@inline function lane_sum(f::F, ctx::Solo, n::Int) where {F}
    n < 1 && return 0.0
    if n <= 4
        # one partial sum, the terms added in order
        total = 0.0
        for i in 1:n
            total += @inline f(i)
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

"""
    once(f, ctx, init)
    once(f, ctx)

Run `f(lead)` on the leading lane, for what only one lane may do: draw from a stream, write a
configuration. `lead` is the context of that lane, the one that [`lane_sum`](@ref) takes inside
the section. The other lanes skip it, and nothing waits: consecutive `once` sections are one
single-lane region without a barrier. The first form returns the value of `f(lead)` on the
leading lane and `init` on the others, a value of the type that `f` returns (`Int`, `Float64`,
`Bool`, an `NTuple` of `Int` or of `Float64`, or a tuple of one of each); the other returns
`nothing`. A value is known to the leading lane only, and what `f` wrote is seen by the other
lanes after the next barrier of the kernel, which every step begins with.
"""
@inline once(f::F, ctx::Solo, ::T) where {F, T} = (@inline f(ctx))::T
@inline function once(f::F, ctx::Solo) where {F}
    @inline f(ctx)
    return nothing
end

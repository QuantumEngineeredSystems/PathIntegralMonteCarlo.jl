# Lane primitives (docs/architecture/decisions/0136-lane-primitives.md). A move is written once
# against these calls, and its context decides whether they run on one thread (`Solo`) or in a
# workgroup, whose leading lane does what only one lane may do (the KernelAbstractions
# extension).

"""
    Lanes

The execution context of a move: how its single-lane sections run. [`Solo`](@ref) is the host,
the workgroup of the KernelAbstractions extension has a leading lane. The primitives are
[`once`](@ref), [`share`](@ref) and [`lane_sum`](@ref), and [`in_workgroup`](@ref) runs a function
in a workgroup.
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
# link after the other, the lanes of a workgroup at the same time.
@inline batched(::Solo) = true
@inline batched(::Lanes) = false

# The length of `Workspace.lane_partials`: the most partial sums of `lane_sum`. It caps the
# number of partial sums and has no relation to the number of lanes of a workgroup.
const MAX_PARTIALS = 64

# The number of partial sums of a reduction over `n` terms: the power of two that holds `n`
# terms at least, at most MAX_PARTIALS; 1 for `n ≤ 1`. Term `i` belongs to the partial sum
# `mod1(i, lane_count(n))`, so that up to MAX_PARTIALS terms are independent until the halving.
@inline lane_count(n::Int) = n <= 1 ? 1 : min(MAX_PARTIALS, 1 << (64 - leading_zeros(n - 1)))

# Add the first `m` of the `lane_count(m)` partial sums of `q` by halving, `q[v] += q[v + k]` for
# `k = V/2, V/4, …, 1`; the partial sums above `m` are exact zeros and left out, which keeps every bit.
@inline function halve_partials!(q::AbstractVector{Float64}, m::Int)
    checkbounds(q, 1:m)
    k = lane_count(m) >> 1
    # bounds: the check above, v ≤ k and v + k ≤ m
    @inbounds while k >= 1
        for v in 1:min(k, m - k)
            q[v] += q[v + k]
        end
        k >>= 1
    end
    return @inbounds q[1] # bounds: m ≥ 1
end

"""
    lane_sum(f, ctx, n) -> Float64

The sum of `f(i)` over `i` in `1:n` in one fixed order, so that a sum has the same bits wherever
it is added and however many lanes add it: term `t` of `T` goes to the partial sum `mod1(t, V)`
with `V = lane_count(T)` (the power of two that holds `T` terms, at most 64), added in increasing
`t`, and the `V` partial sums are combined by halving: `q[v] += q[v + k]` for `k = V/2, V/4, …, 1`.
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
    # bounds: the check above, i ≤ n ≤ m for the first m terms and v ∈ 1:m after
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

"""
    lane_sum(f, ctx, m, n) -> Float64

The sum of `f(i, k)` over `i` in `1:m` and `k` in `1:n`, as [`lane_sum`](@ref) over the `m n`
terms `t = (i - 1) n + k`: the same order, so the same bits, on every context. The host walks the
two indices without dividing; a workgroup splits `t`. The same contract holds for `f`: it writes
only what belongs to its term `(i, k)`.
"""
@inline function lane_sum(f::F, ctx::Solo, m::Int, n::Int) where {F}
    (m < 1 || n < 1) && return 0.0
    q = ctx.partials
    T = m * n
    nq = min(T, MAX_PARTIALS)
    checkbounds(q, 1:nq)
    t = 0
    # bounds: the check above; t ≤ nq for the first nq terms, and v ∈ 1:nq after (nq is 64 then)
    @inbounds for i in 1:m, k in 1:n
        t += 1
        term = @inline f(i, k)
        term == -Inf && return -Inf
        if t <= nq
            q[t] = term
        else
            v = ((t - 1) & (nq - 1)) + 1
            q[v] += term
        end
    end
    return halve_partials!(q, nq)
end
@inline function lane_sum(f::F, ctx::Lanes, m::Int, n::Int) where {F}
    return lane_sum(ctx, m * n) do t
        i, k = divrem(t - 1, n)
        return @inline f(i + 1, k + 1)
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
@inline share(::Solo, value::Tuple{NTuple{NI, Int}, NTuple{NF, Float64}}) where {NI, NF} = value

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
of two in 2:64, and return the `Float64` that `f` returns on the leading lane. The `ctx` is the
[`Lanes`](@ref) of the lanes of a workgroup, for [`once`](@ref), [`share`](@ref) and
[`lane_sum`](@ref), which every lane of the workgroup reaches together. `f` and what it captures
must be isbits on the backend, as the arguments of a kernel. The host executor `HostLoop` has no
workgroups and throws a `MethodError`.
"""
function in_workgroup end

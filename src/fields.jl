# What the fields of an observable or a move hold, declared once per type. Every other field is setup, and copying,
# pooling, checkpoints and the batches follow from it (docs/architecture/decisions/0186-observable-setup-and-state.md).

"""
    derived_fields(::Type{T}) -> Tuple{Vararg{Symbol}}

The names of the fields of an observable or move `T` that are not settings: buffers that a sample overwrites, values
that tuning changes, and values computed from the other fields. Empty by default.

Every field that is neither named here nor holds samples is a setting: [`pool!`](@ref PathIntegralMonteCarlo.pool!),
[`pool_state!`](@ref) and [`read_state!`](@ref) refuse an observable or move in which it differs, by its
[`parameter_hash`](@ref PathIntegralMonteCarlo.parameter_hash). An observable of your own with a buffer names it:

    PathIntegralMonteCarlo.derived_fields(::Type{<:MyObservable}) = (:buffer,)
"""
derived_fields(::Type) = ()

# The fields that are settings although they contain arrays or accumulators, which are not the state of `T`: the
# observable another one evaluates, the operators of a correlator, the screen of a move.
setup_fields(::Type) = ()

"""
What holds the samples of an observable. `each_part` finds the stores of an observable by this type. A store has
methods of `empty_like`, `check_pool`, `add_pool!`, `store_chains!`, `write_samples` and `read_samples!`, and of
`load_chains!` and `select_stream!` when it keeps the chains of its streams apart.
"""
abstract type SampleStore end

# The body of `each_part`. Defined before it: a generated function sees only what was defined before it.
function part_walk(L::Type, args::Tuple, types::Tuple)
    T = first(types)
    T <: L && return :(f($(args...)); nothing)
    T <: AbstractArray && return :nothing
    all(S -> S.name === T.name && fieldcount(S) == fieldcount(T), types) ||
        return :(throw(ArgumentError($("$(join(nameof.(types), " and ")) do not hold the same parts"))))
    calls = Expr[]
    for i in 1:fieldcount(T)
        all(S -> isbitstype(fieldtype(S, i)), types) && continue
        call = :(each_part(f, L, $((:(getfield($a, $i)) for a in args)...)))
        push!(calls, T <: Tuple ? call : :($(QuoteNode(fieldname(T, i))) in setup_fields(T) || $call))
    end
    return Expr(:block, calls..., :(return nothing))
end

# `f` of every part of type `L` in `x`, or in `x` and `y` side by side: the stores of an observable (`SampleStore`), or
# the arrays of a move (`AbstractArray`), which are its statistics and tuned values. Plain data is not entered: it holds
# no part, and recursion into a tuple of it is not always resolved at compile time.
@generated each_part(f::F, ::Type{L}, x::T) where {F, L, T} = part_walk(L, (:x,), (T,))
@generated each_part(f::F, ::Type{L}, x::T, y::S) where {F, L, T, S} = part_walk(L, (:x, :y), (T, S))

# `f` of every entry of a tuple.
each_entry(::F, ::Tuple{}) where {F} = nothing
each_entry(f::F, t::Tuple) where {F} = (f(first(t)); each_entry(f, Base.tail(t)))

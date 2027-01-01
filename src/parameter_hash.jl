# The identity of a Hamiltonian in a state file (docs/architecture/decisions/0091-state-files.md):
# a hash of the parameters that define the weight of a configuration, computed in O(1) of the
# configuration and the same on every machine that runs the same package version.

"""
    parameter_hash(x, h::UInt64) -> UInt64

Mix the parameters that define `x`, a potential, interaction, pair potential, action or
ensemble (or a number, array, tuple or struct inside one), into the hash `h`. A state file
stores the hash of the Hamiltonian of each system that wrote it, and reading refuses a system
whose hash differs, so that a configuration is never continued under another chemical
potential, interaction or potential.

The contract: two values that define the same weight give the same hash on every machine, and
two that define different weights give different hashes. The generic method covers an
immutable struct by its type (module, name and the parameters that its fields do not show) and its fields in
order, numbers by their bits, arrays by their shape and elements, and tuples by their entries, all resolved at compile time. A type whose
fields hold values computed from its arguments (a prepared table, Ewald sums, a spline fit, wave
vectors from beam angles) stores the `parameter_hash` of those arguments as a `UInt64` at
construction and returns it, so that no floating-point result enters a hash and the hash never
depends on how a machine rounds.
"""
function parameter_hash end

mix_hash(h::UInt64, x::UInt64) = splitmix64(h ⊻ x)

parameter_hash(x::Float64, h::UInt64) = mix_hash(h, reinterpret(UInt64, x + 0.0)) # -0.0 + 0.0 is 0.0
parameter_hash(x::AbstractFloat, h::UInt64) = parameter_hash(Float64(x), h)
parameter_hash(x::Integer, h::UInt64) = mix_hash(h, Int64(x) % UInt64)
parameter_hash(x::Bool, h::UInt64) = mix_hash(h, UInt64(x))
parameter_hash(x::Enum, h::UInt64) = mix_hash(h, Int64(Integer(x)) % UInt64)
parameter_hash(x::Symbol, h::UInt64) = name_hash(String(x), h)
parameter_hash(x::AbstractString, h::UInt64) = name_hash(x, h)

function parameter_hash(A::AbstractArray, h::UInt64)
    h = mix_hash(h, UInt64(ndims(A)))
    for n in size(A)
        h = mix_hash(h, UInt64(n))
    end
    for x in A
        h = parameter_hash(x, h)
    end
    return h
end

# FNV-1a over the bytes of a name, so that the hash of a type does not depend on Base.hash.
function name_hash(name::AbstractString, h::UInt64)
    f = 0xcbf29ce484222325
    for b in codeunits(name)
        f = (f ⊻ UInt64(b)) * 0x00000100000001b3
    end
    return mix_hash(h, f)
end

# The name of a type: its module, its own name and its parameters. In the hash of a value the parameters that are the
# type of a field are left out, since the field enters itself: the arrays of a batch and those of its host copy are alike.
type_name(P) = repr(P)
type_name(T::DataType, shown::Tuple = ()) =
    string(join((fullname(parentmodule(T))..., nameof(T)), "."), "{", join((type_name(P) for P in T.parameters if !(P in shown)), ","), "}")

# The hash of every field of `x` in order, 0 for the `derived_fields`, unrolled at compile time.
@generated function setting_hashes(x::T) where {T}
    isprimitivetype(T) &&
        return :(throw(ArgumentError(string("implement PathIntegralMonteCarlo.parameter_hash for ", $(string(T))))))
    hash = i -> :(parameter_hash(getfield(x, $i), UInt64(0)))
    T <: Tuple && return Expr(:tuple, (hash(i) for i in 1:fieldcount(T))...)
    return Expr(:tuple, (:($(QuoteNode(fieldname(T, i))) in derived_fields(T) ? UInt64(0) : $(hash(i))) for i in 1:fieldcount(T))...)
end
@generated setting_names(::T) where {T} = QuoteNode(fieldnames(T))
@generated type_hash(::T) where {T} = name_hash(T <: Tuple ? "Tuple" : type_name(T, fieldtypes(T)), UInt64(0))

# Structs and tuples: the type and the fields.
parameter_hash(x, h::UInt64) = foldl(mix_hash, setting_hashes(x); init = mix_hash(h, type_hash(x)))

# Whether `T` holds a function without a name of its own, whose generated name differs between sessions.
has_generated_name(P) = false
has_generated_name(T::DataType) = count('#', String(nameof(T))) > 1 || any(has_generated_name, T.parameters)
@generated function check_named(x::T) where {T}
    has_generated_name(T) || return :nothing
    return :(throw(ArgumentError($("the $(nameof(T)) holds an anonymous function, whose name differs between sessions, so a state file cannot identify it: define a named function or a callable struct"))))
end

# A value computed from its arguments (a prepared table, Ewald sums, spline coefficients, wave
# vectors from beam angles) stores the hash of those arguments at construction and returns it:
# no floating-point result enters a hash, so a hash never depends on how a machine rounds.
parameter_hash(x::OpticalLattice, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::StandingWaves, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::TabulatedPairPotential, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::ContactPropagator, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::PairPotentialPropagator, h::UInt64) = parameter_hash(x.grid.τ, mix_hash(h, x.source))
parameter_hash(x::AnisotropicPairPropagator, h::UInt64) = parameter_hash(x.τ, mix_hash(h, x.source))
parameter_hash(x::BreakupShortRangePotential, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::EwaldCoulomb, h::UInt64) = mix_hash(h, x.source)
parameter_hash(x::EwaldDipolar, h::UInt64) = mix_hash(h, x.source)

# The derived V(rmax), V′(rmax) and tail integrals of a cutoff are left out (tail_volume and tail_dim
# identify the prepared cell when CutoffMode.TailCorrected is active).
parameter_hash(U::PrimitivePairInteraction, h::UInt64) =
    parameter_hash((U.potential, U.rmax, U.cutoff, U.tail_volume, U.tail_dim), name_hash("PrimitivePairInteraction", h))
parameter_hash(U::PairPotentialInteraction, h::UInt64) =
    parameter_hash((U.potential, U.rmax, U.ngrid, U.nangle, U.nsquare, U.cutoff, U.tau_factors), name_hash("PairPotentialInteraction", h))
parameter_hash(U::AnisotropicPairInteraction, h::UInt64) =
    parameter_hash((U.potential, U.rmax, U.axis, U.ngrid, U.nangle, U.cutoff, U.tau_factors), name_hash("AnisotropicPairInteraction", h))

# The derived `fold` and `inverse` fields of a `Box` are left out.
parameter_hash(b::Box, h::UInt64) = parameter_hash((b.dim, b.length), name_hash("Box", h))

# The derived cutoff shift and slope of `JastrowTrial` are left out.
parameter_hash(ψ::JastrowTrial, h::UInt64) = parameter_hash((ψ.b, ψ.power, ψ.rcut), name_hash("JastrowTrial", h))

# Samples are not settings; the shape of a histogram is one.
parameter_hash(::SampleStore, h::UInt64) = h
parameter_hash(acc::HistogramAccumulator, h::UInt64) = parameter_hash((histogram_shape(acc), size(acc.denominators, 1)), h)

# An observable evaluated for its scalar sample enters by what that sample depends on (`stateless_sample_token`).
parameter_hash(::StatelessSample{K}, h::UInt64) where {K} = parameter_hash(K, h)
parameter_hash(w::WindingSample{K}, h::UInt64) where {K} = parameter_hash((K, w.axis), h)
parameter_hash(d::ParameterDerivative, h::UInt64) =
    parameter_hash((d.parameter, stateless_sample_token(d.observable)), name_hash("ParameterDerivative", h))
parameter_hash(o::CanonicalProjection, h::UInt64) =
    parameter_hash((o.profile, stateless_sample_token(o.observable)), name_hash("CanonicalProjection", h))

"""The hash of the type and the settings of an observable, all that two of them must share to be pooled or read."""
settings_hash(x) = parameter_hash(x, UInt64(0))

"""The hash of the Hamiltonian of `s` and its particle number or capacity: every parameter that enters the weight of a configuration."""
hamiltonian_hash(s::System) =
    parameter_hash((capacity(s), s.dim, s.M, s.β, s.τ, s.cell, s.λ, s.action, s.potential, s.interaction, s.ensemble, s.time), UInt64(0))

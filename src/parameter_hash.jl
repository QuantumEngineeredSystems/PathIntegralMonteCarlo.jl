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
immutable struct by its type name and its fields in order, numbers by their bits, arrays by their
shape and elements, and tuples by their entries, all resolved at compile time. A type whose
fields hold something other than its defining parameters (a table computed from them, a buffer
that changes during a run) implements `parameter_hash` over its defining parameters instead.
"""
function parameter_hash end

mix_hash(h::UInt64, x::UInt64) = splitmix64(h ⊻ x)

parameter_hash(x::Float64, h::UInt64) = mix_hash(h, reinterpret(UInt64, x))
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

# Structs and tuples: the type name and every field in order, unrolled at compile time.
@generated function parameter_hash(x::T, h::UInt64) where {T}
    isprimitivetype(T) &&
        return :(throw(ArgumentError(string("implement PathIntegralMonteCarlo.parameter_hash for ", $(string(T))))))
    body = Expr[:(h = name_hash($(string(nameof(T))), h))]
    for i in 1:fieldcount(T)
        push!(body, :(h = parameter_hash(getfield(x, $i), h)))
    end
    return Expr(:block, body..., :(return h))
end

# Prepared tables: the parameters they were computed from, not the computed arrays, whose last bits
# may differ between machines.
parameter_hash(g::PairTableGrid, h::UInt64) =
    parameter_hash((g.τ, g.λ, g.a, g.Δr, g.rmax2), name_hash("PairTableGrid", h))
parameter_hash(U::ContactPropagator, h::UInt64) = parameter_hash(U.grid, name_hash("ContactPropagator", h))
# A pair-potential table does not keep the potential it was computed from: its grid and the sum of
# its action, rounded to eight significant digits, stand for it.
parameter_hash(U::PairPotentialPropagator, h::UInt64) =
    parameter_hash((U.dim, U.grid, U.rmax, round(sum(U.action); sigdigits = 8)), name_hash("PairPotentialPropagator", h))
parameter_hash(U::EwaldCoulomb, h::UInt64) =
    parameter_hash((U.g, U.L, U.α, U.rcut2, U.nmax), name_hash("EwaldCoulomb", h))
parameter_hash(U::EwaldDipolar, h::UInt64) =
    parameter_hash((U.D, U.nx, U.ny, U.nz, U.rcore, U.L, U.α, U.rcut2, U.nmax), name_hash("EwaldDipolar", h))

"""The hash of the Hamiltonian of `s`: every parameter that enters the weight of a configuration."""
hamiltonian_hash(s::System) =
    parameter_hash((s.dim, s.M, s.β, s.τ, s.L, s.λ, s.action, s.potential, s.interaction, s.ensemble), UInt64(0))

"""
    PotentialSum(V₁, V₂, …)

The external potential that is the sum of the potentials `V₁, V₂, …`: a trap plus a lattice, a slab
trap plus a charged sheet, any combination of the potentials of the package and of the user. The terms
are a tuple of concrete types, and a term that is a sum adds its terms.

Every estimator, move and action of the package takes the sum as it takes a single potential. The
value, gradient and Hessian are the sums of those of the terms, so an action or estimator that needs
the gradient or the Hessian needs it from every term, and [`EventChainDisplace`](@ref) needs the event
rates of every term. The box must fit the period common to the terms, except along an axis with a trap: a trap with a
quasiperiodic lattice takes any box that holds the cloud.

The sum confines along an axis where the strengths of its [`HarmonicTrap`](@ref) terms add up to a
positive number, or add up to zero and another term confines. The other terms are taken not to undo the
trap: a user potential that falls without bound faster than the trap rises must not be combined with it.
A sum whose strengths add up to a negative number is not confining, whatever its other terms are.

The derivative of `Parameter.Potential` is that with respect to the common scale α of `α Σₖ Vₖ` at α = 1.
"""
struct PotentialSum{T <: Tuple} <: AbstractPotential
    terms::T
    PotentialSum(::Unchecked, terms::T) where {T <: Tuple} = new{T}(terms)
    function PotentialSum(terms::AbstractPotential...)
        flat = flatten_potentials(terms)
        length(flat) >= 2 || throw(ArgumentError("a sum of potentials needs at least two terms, got $(length(flat))"))
        any(t -> t isa NoPotential, flat) && throw(ArgumentError("NoPotential is not a term of a sum: omit it"))
        return new{typeof(flat)}(flat)
    end
end

potential_terms(V::AbstractPotential) = (V,)
potential_terms(S::PotentialSum) = S.terms
flatten_potentials(::Tuple{}) = ()
flatten_potentials(t::Tuple) = (potential_terms(first(t))..., flatten_potentials(Base.tail(t))...)

Base.:(==)(a::PotentialSum, b::PotentialSum) = a.terms == b.terms

has_gradient(S::PotentialSum) = term_all(has_gradient, S.terms)
has_hessian(S::PotentialSum) = term_all(has_hessian, S.terms)
function check_dimension(S::PotentialSum, dim::Int)
    check_term_dimensions(S.terms, dim)
    return nothing
end
@inline check_term_dimensions(::Tuple{}, ::Int) = nothing
@inline function check_term_dimensions(terms::Tuple, dim::Int)
    check_dimension(first(terms), dim)
    return check_term_dimensions(Base.tail(terms), dim)
end

# ---- the value and its derivatives ---------------------------------------------------------------

potential(S::PotentialSum, x::AbstractVector{Float64}) = term_sum(t -> potential(t, x), S.terms)
virial(S::PotentialSum, x::AbstractVector{Float64}) = term_sum(t -> virial(t, x), S.terms)

# Each term overwrites the array it is given, so the sum of the later terms waits in registers while the first term
# writes: no scratch array, for any type of term. `n` bounds the length of `A` in three dimensions.
@inline held_entries(A::AbstractArray{Float64}, n::Val) = ntuple(i -> i <= length(A) ? A[i] : 0.0, n)
@inline function add_entries!(A::AbstractArray{Float64}, held::Tuple)
    for i in 1:length(A)
        A[i] += held[i]
    end
    return A
end

# The value is added in the order of `term_sum`, so it is that of `potential` bit for bit.
potential_and_gradient!(g::AbstractVector{Float64}, S::PotentialSum, x::AbstractVector{Float64}) = sum_gradients!(g, S.terms, x)
@inline sum_gradients!(g, terms::Tuple{AbstractPotential}, x) = potential_and_gradient!(g, first(terms), x) + 0.0
@inline function sum_gradients!(g, terms::Tuple, x)
    rest = sum_gradients!(g, Base.tail(terms), x)
    held = held_entries(g, Val(3))
    v = potential_and_gradient!(g, first(terms), x)
    add_entries!(g, held)
    return v + rest
end

hessian!(H::AbstractMatrix{Float64}, S::PotentialSum, x::AbstractVector{Float64}) = sum_hessians!(H, S.terms, x)
@inline sum_hessians!(H, terms::Tuple{AbstractPotential}, x) = hessian!(H, first(terms), x)
@inline function sum_hessians!(H, terms::Tuple, x)
    sum_hessians!(H, Base.tail(terms), x)
    held = held_entries(H, Val(9))
    hessian!(H, first(terms), x)
    return add_entries!(H, held)
end

# The parameter is the common scale α of the terms, so the derivatives are the sum itself. The virial of the derivative
# is taken from its gradient, which every term must therefore have.
has_parameter_derivative(S::PotentialSum) = has_gradient(S)
potential_parameter_derivative(S::PotentialSum, x::AbstractVector{Float64}) = potential(S, x)
potential_and_gradient_parameter_derivative!(dg::AbstractVector{Float64}, S::PotentialSum, x::AbstractVector{Float64}) =
    potential_and_gradient!(dg, S, x)
hessian_parameter_derivative!(dH::AbstractMatrix{Float64}, S::PotentialSum, x::AbstractVector{Float64}) = hessian!(dH, S, x)

# ---- confinement, symmetry and periods -------------------------------------------------------------

trap_strength(S::PotentialSum, d::Int) = term_sum(t -> trap_strength(t, d), S.terms)

function is_confining(S::PotentialSum, d::Integer)
    k = trap_strength(S, Int(d))
    return k > 0 || (k == 0 && term_any(t -> !(t isa HarmonicTrap) && is_confining(t, d), S.terms))
end

# The trap terms form one trap, and every other term that confines can only narrow its cloud.
function axis_cloud_size(S::PotentialSum, λ::Float64, β::Float64, d::Int)
    is_confining(S, d) || return Inf
    return narrowest_cloud_size(harmonic_cloud_size(trap_strength(S, d), λ, β), S.terms, λ, β, d)
end
@inline narrowest_cloud_size(σ::Float64, ::Tuple{}, ::Float64, ::Float64, ::Int) = σ
@inline function narrowest_cloud_size(σ::Float64, terms::Tuple, λ::Float64, β::Float64, d::Int)
    t = first(terms)
    σ_t = t isa HarmonicTrap ? Inf : axis_cloud_size(t, λ, β, d)
    return narrowest_cloud_size(min(σ, σ_t), Base.tail(terms), λ, β, d)
end
cloud_size(S::PotentialSum, λ::Float64, β::Float64) = widest_cloud_size(S, λ, β)

is_rotation_invariant(S::PotentialSum) =
    trap_strength(S, 1) == trap_strength(S, 2) && term_all(t -> t isa HarmonicTrap || is_rotation_invariant(t), S.terms)

# The smallest common multiple of the periods of the terms along each axis, and 0 along an axis with a trap: the sum
# has no period there and, like a trap alone, puts no condition on the box.
function periods(S::PotentialSum)
    common = Float64[]
    for p in map(periods, S.terms)
        isempty(p) && continue
        common = isempty(common) ? p : map(common_period, common, p)
    end
    conditions = zeros(length(common))
    for d in eachindex(common)
        trap_strength(S, d) != 0 || is_confining(S, d) || (conditions[d] = common[d])
    end
    return conditions
end

# 2π over the greatest common divisor of the two wave numbers, by the tolerances of `axis_period`; 0 is no variation
# along the axis and `Inf` no period.
function common_period(p::Float64, q::Float64)
    p == 0 && return q
    (q == 0 || p == q) && return p
    isfinite(p) && isfinite(q) || return Inf
    k = [0.0, 2π / p, 2π / q]
    return axis_period(k, maximum(k))
end

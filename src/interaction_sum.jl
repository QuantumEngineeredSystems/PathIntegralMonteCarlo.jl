"""
    InteractionSum(U₁, U₂, …)

The pair interaction that is the sum of the interactions `U₁, U₂, …`: contact plus dipolar, a short-range
pair table plus a long-range tail, any pair of the interactions of the package. The terms are a tuple of
concrete types. Their weights multiply in the pair product: the link weight of a pair is

    ρ₀(r, r′; τ) exp(Σₖ uₖ(r, r′; τ)),

with `uₖ` the [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of term `k`, which is `ln(ρₖ/ρ₀)` of the
exact propagator for a prepared pair propagator and `-τ/2 (Uₖ(r) + Uₖ(r′))` for a pair potential. A term that
is an exact propagator therefore enters as a factor of the link weight, and a pair potential adds to the action,
so a sum of pair potentials is the pair potential `ΣₖUₖ` itself (`docs/derivations.md` §36). Under the
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions the force term holds the total force of the pair
potentials, `F_p = ∇V(x_p) + Σ_{q≠p} Σₖ ∇Uₖ(x_p - x_q)`, so the squared force has the cross terms between the
potentials; an exact propagator is not part of it, as for a single one. Nested sums and
[`ScaledInteraction`](@ref)s of sums are flattened, a scale being distributed over the terms.

Every estimator and move of the package acts on the sum as on any other interaction, the pair action
summed over the terms. [`interaction_range`](@ref PathIntegralMonteCarlo.interaction_range) is the largest range of the
terms. The derivative of `Parameter.Interaction` is that with respect to the common strength α of the sum, `α Σₖ uₖ`
at α = 1. A sum of pair potentials of which some are anisotropic needs `dim = 3`; an anisotropic term
cannot be summed with an exact propagator or a pair potential without bead terms (`ArgumentError` when the
[`System`](@ref) is built).
"""
struct InteractionSum{T <: Tuple} <: AbstractInteraction
    terms::T
    function InteractionSum(terms::AbstractInteraction...)
        flat = flatten_terms(terms)
        length(flat) >= 2 || throw(ArgumentError("a sum of interactions needs at least two terms, got $(length(flat))"))
        any(t -> t isa NoInteraction, flat) && throw(ArgumentError("NoInteraction is not a term of a sum: omit it"))
        return new{typeof(flat)}(flat)
    end
    # the terms as they are, for the adaptation of a prepared sum to a device
    InteractionSum(terms::Tuple) = new{typeof(terms)}(terms)
end

"""
    interaction_terms(U::AbstractInteraction) -> Tuple

The terms of the interaction `U`: those of an [`InteractionSum`](@ref) and `(U,)` for every other interaction, so
that code that acts term by term needs no case for the sum.
"""
interaction_terms(U::AbstractInteraction) = (U,)
interaction_terms(S::InteractionSum) = S.terms

flatten_terms(::Tuple{}) = ()
flatten_terms(t::Tuple) = (interaction_terms(first(t))..., flatten_terms(Base.tail(t))...)

# A scale of a sum multiplies every term: the weight is the power α Σₖ uₖ of the pair action either way.
function ScaledInteraction(S::InteractionSum, scale::Real)
    return InteractionSum(map(t -> ScaledInteraction(t, scale), S.terms)...)
end

Base.:(==)(a::InteractionSum, b::InteractionSum) = a.terms == b.terms

# Reductions over the terms, unrolled by the compiler over the types of the tuple.
@inline term_all(f::F, ::Tuple{}) where {F} = true
@inline term_all(f::F, t::Tuple) where {F} = f(first(t)) && term_all(f, Base.tail(t))
@inline term_any(f::F, ::Tuple{}) where {F} = false
@inline term_any(f::F, t::Tuple) where {F} = f(first(t)) || term_any(f, Base.tail(t))
@inline term_sum(f::F, ::Tuple{}) where {F} = 0.0
@inline term_sum(f::F, t::Tuple) where {F} = f(first(t)) + term_sum(f, Base.tail(t))
@inline term_max(f::F, ::Tuple{}) where {F} = 0.0
@inline term_max(f::F, t::Tuple) where {F} = max(f(first(t)), term_max(f, Base.tail(t)))

# The same over the terms that are pair potentials, those that are not an exact propagator: the terms of the total
# force of a fourth-order action.
@inline potential_all(f::F, ::Tuple{}) where {F} = true
@inline potential_all(f::F, t::Tuple) where {F} = (is_exact_propagator(first(t)) || f(first(t))) && potential_all(f, Base.tail(t))
@inline potential_sum(f::F, ::Tuple{}) where {F} = 0.0
@inline function potential_sum(f::F, t::Tuple) where {F}
    rest = potential_sum(f, Base.tail(t))
    return is_exact_propagator(first(t)) ? rest : f(first(t)) + rest
end

# The sum of `f` over the terms of any interaction: `f(U)` for a single one, which compiles to the call itself.
@inline sum_terms(f::F, U::AbstractInteraction) where {F} = f(U)
@inline sum_terms(f::F, S::InteractionSum) where {F} = term_sum(f, S.terms)

# The fold of `f(acc, term)` over the terms of any interaction, for the estimators that add a contribution per term.
@inline fold_terms(f::F, acc, U::AbstractInteraction) where {F} = f(acc, U)
@inline fold_terms(f::F, acc, S::InteractionSum) where {F} = fold_tuple(f, acc, S.terms)
@inline fold_tuple(f::F, acc, ::Tuple{}) where {F} = acc
@inline fold_tuple(f::F, acc, t::Tuple) where {F} = fold_tuple(f, f(acc, first(t)), Base.tail(t))

"""
Whether the weight of `U` is a sum of terms, which the code that branches on the kind of interaction takes one
term at a time.
"""
summed(::AbstractInteraction) = false
summed(::InteractionSum) = true

"""
Whether `U` has a term that is a pair potential, one that is not an exact propagator: the terms the total force of the
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions is made of. [`NoInteraction`](@ref) and an exact propagator have none.
"""
has_potential_terms(U::AbstractInteraction) = !is_exact_propagator(U)
has_potential_terms(S::InteractionSum) = term_any(has_potential_terms, S.terms)

# ---- structure ---------------------------------------------------------------------------------

interacting(S::InteractionSum) = term_any(interacting, S.terms)
has_bead_terms(S::InteractionSum) = term_all(has_bead_terms, S.terms)
is_anisotropic(S::InteractionSum) = term_any(is_anisotropic, S.terms)
is_exact_propagator(S::InteractionSum) = term_any(is_exact_propagator, S.terms)
has_unbounded_attraction(S::InteractionSum) = term_any(has_unbounded_attraction, S.terms)
interaction_self_energy(S::InteractionSum) = term_sum(interaction_self_energy, S.terms)
interaction_range(S::InteractionSum) = term_max(interaction_range, S.terms)
potential_range(S::InteractionSum) = term_max(potential_range, S.terms)
pair_cutoff(S::InteractionSum) = term_max(pair_cutoff, S.terms)
core_radius(S::InteractionSum) = term_max(core_radius, S.terms)
check_virial_boundary(S::InteractionSum) = (map(check_virial_boundary, S.terms); nothing)

# ---- the pair action ---------------------------------------------------------------------------

@inline pair_action(S::InteractionSum, rr, rr′, dd, τ, λ) = term_sum(t -> pair_action(t, rr, rr′, dd, τ, λ), S.terms)
@inline pair_action_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = term_sum(t -> pair_action_derivative(t, rr, rr′, dd, τ, λ), S.terms)

# The terms of a sum of pair potentials with bead terms share the form -τ/2 (g + g′) of the link action in the
# bead terms g and g′ of its ends, which `prepare_interaction` checks.
@inline bead_term(S::InteractionSum, rr) = term_sum(t -> bead_term(t, rr), S.terms)
@inline bead_pair_action(::InteractionSum, g, g′, τ) = -τ / 2 * (g + g′)
@inline bead_pair_action_derivative(::InteractionSum, g, g′, τ) = -(g + g′) / 2

@inline function bead_term_vec(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64)
    rr = (dx * dx + dy * dy) + dz * dz
    return term_sum(t -> is_anisotropic(t) ? bead_term_vec(t, dx, dy, dz) : bead_term(t, rr), S.terms)
end

# ---- forces: the gradient of the sum is the sum of the gradients of the pair potentials ------------------

has_gradient(S::InteractionSum) = !is_anisotropic(S) && potential_all(has_gradient, S.terms)
has_hessian(S::InteractionSum) = !is_anisotropic(S) && potential_all(has_hessian, S.terms)
has_vector_gradient(S::InteractionSum) = is_anisotropic(S) && potential_all(has_force_gradient, S.terms)
has_force_gradient(S::InteractionSum) = potential_all(has_force_gradient, S.terms)
pair_gradient(S::InteractionSum, rr) = potential_sum(t -> pair_gradient(t, rr), S.terms)
pair_hessian(S::InteractionSum, rr) = potential_sum(t -> pair_hessian(t, rr), S.terms)

@inline vector_value_and_gradient(t::AbstractInteraction, dx, dy, dz, rr) =
    is_anisotropic(t) ? pair_value_and_gradient_vec(t, dx, dy, dz) :
    (bead_term(t, rr), pair_gradient(t, rr) * dx, pair_gradient(t, rr) * dy, pair_gradient(t, rr) * dz)

@inline add4(a::NTuple{4, Float64}, b::NTuple{4, Float64}) = (a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])
@inline vector_value_and_gradient(::Tuple{}, dx, dy, dz, rr) = (0.0, 0.0, 0.0, 0.0)
@inline function vector_value_and_gradient(t::Tuple, dx, dy, dz, rr)
    rest = vector_value_and_gradient(Base.tail(t), dx, dy, dz, rr)
    return add4(vector_value_and_gradient(first(t), dx, dy, dz, rr), rest)
end

@inline function pair_value_and_gradient_vec(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64)
    return vector_value_and_gradient(S.terms, dx, dy, dz, (dx * dx + dy * dy) + dz * dz)
end

# ---- virials --------------------------------------------------------------------------------------

has_virial(S::InteractionSum) = term_all(has_virial, S.terms)
has_centroid_virial_gradient(S::InteractionSum) = term_all(has_centroid_virial_gradient, S.terms)
pair_virial(S::InteractionSum, rr) = potential_sum(t -> pair_virial(t, rr), S.terms)

# The pair action of a sum of isotropic terms has a link virial and link gradients when each term has them or is a
# pair potential that gives them: a pair potential -τ/2 (U(r) + U(r′)) takes half of its bead virial and gradient at
# each end of the link. The estimators take the terms one at a time and read the slice weights of the action for the
# pair potentials, which a link does not know; the link form is the contract of the sum as an interaction of its own.
has_pair_action_virial(S::InteractionSum) =
    !is_anisotropic(S) && term_all(t -> is_exact_propagator(t) ? has_pair_action_virial(t) : has_virial(t), S.terms)
has_pair_action_gradients(S::InteractionSum) =
    !is_anisotropic(S) && term_all(t -> is_exact_propagator(t) ? has_pair_action_gradients(t) : has_gradient(t), S.terms)
@inline function pair_action_virial(S::InteractionSum, rr, rr′, dd, τ, λ)
    return term_sum(S.terms) do t
        is_exact_propagator(t) ? pair_action_virial(t, rr, rr′, dd, τ, λ) : (pair_virial(t, rr) + pair_virial(t, rr′)) / 2
    end
end
@inline function pair_action_gradients(S::InteractionSum, rr, rr′, dd, τ, λ)
    return term_sum3(t -> link_gradients(t, rr, rr′, dd, τ, λ), S.terms)
end
@inline link_gradients(t::AbstractInteraction, rr, rr′, dd, τ, λ) =
    is_exact_propagator(t) ? pair_action_gradients(t, rr, rr′, dd, τ, λ) : (-τ / 2 * pair_gradient(t, rr), -τ / 2 * pair_gradient(t, rr′), 0.0)
@inline term_sum3(f::F, ::Tuple{}) where {F} = (0.0, 0.0, 0.0)
@inline function term_sum3(f::F, t::Tuple) where {F}
    a, b, c = f(first(t))
    x, y, z = term_sum3(f, Base.tail(t))
    return (a + x, b + y, c + z)
end

# ---- the derivative with respect to the common strength α of α Σₖ uₖ -------------------------------------

has_parameter_derivative(::InteractionSum) = true
has_linear_parameter_derivative(::InteractionSum) = true
has_pair_action_mixed_derivative(::InteractionSum) = true
has_vector_gradient_parameter_derivative(S::InteractionSum) = has_vector_gradient(S)
has_pair_virial_parameter_derivative(S::InteractionSum) = has_virial(S)
has_centroid_virial_parameter_derivative(S::InteractionSum) = has_centroid_virial_gradient(S)
@inline derivative_interaction(S::InteractionSum) = (S, 1.0)
# (an anisotropic sum has no link action: its weight is the bead table, as for a single anisotropic term)
pair_action_parameter_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = is_anisotropic(S) ? 0.0 : pair_action(S, rr, rr′, dd, τ, λ)
pair_action_mixed_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = is_anisotropic(S) ? 0.0 : pair_action_derivative(S, rr, rr′, dd, τ, λ)
pair_gradient_parameter_derivative(S::InteractionSum, rr) = is_anisotropic(S) ? 0.0 : pair_gradient(S, rr)
pair_hessian_parameter_derivative(S::InteractionSum, rr) = is_anisotropic(S) ? 0.0 : pair_hessian(S, rr)
interaction_self_energy_parameter_derivative(S::InteractionSum) = interaction_self_energy(S)
pair_virial_parameter_derivative(S::InteractionSum, rr) = is_anisotropic(S) ? 0.0 : pair_virial(S, rr)
pair_action_virial_parameter_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = pair_action_virial(S, rr, rr′, dd, τ, λ)
pair_value_and_gradient_parameter_derivative(S::InteractionSum, rr, τ, λ) = pair_value_and_gradient(S, rr, τ, λ)
pair_value_and_gradient_vec_parameter_derivative(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64) = pair_value_and_gradient_vec(S, dx, dy, dz)

# ---- preparation ---------------------------------------------------------------------------------------

prepare_interaction(S::InteractionSum, dim::Int, τ::Float64, λ::Float64) = prepared_sum(S, map(t -> prepare_interaction(t, dim, τ, λ), S.terms))
function prepare_interaction(S::InteractionSum, dim::Int, τ::Float64, λ::Float64, L::Float64)
    terms = map(t -> prepare_interaction(t, dim, τ, λ, L), S.terms)
    check_joint_reading(terms, τ, λ, L)
    return prepared_sum(S, terms)
end

# A sum with an exact propagator reads every term through the joint link geometry of the propagator: the far
# end of the pair link is at r + D with D the unwrapped difference, where a pair potential alone is read at the
# minimum image of each bead. The two readings differ on a link that crosses the antipode, and the potential
# then takes the wrong value on it unless it vanishes there: its range R and a link of the weight e⁻⁸
# (|D| = 8√(2λτ)) must leave L - 2R beyond reach of each other (docs/derivations.md §36, issue 371).
function check_joint_reading(terms::Tuple, τ::Float64, λ::Float64, L::Float64)
    term_any(is_exact_propagator, terms) || return nothing
    for t in terms
        is_exact_propagator(t) && continue
        R = pair_cutoff(t)
        L - 2R >= 8 * sqrt(2λ * τ) || throw(
            ArgumentError(
                "$(typeof(t).name.name) of range $R cannot be summed with an exact propagator in a box of side $L: the sum reads the pair link through the joint geometry of the propagator, which differs from the minimum image of the potential on links that cross the antipode, so it needs L - 2R >= 8√(2λτ) = $(8 * sqrt(2λ * τ)) (issue 371)",
            ),
        )
    end
    return nothing
end

function prepared_sum(S::InteractionSum, terms::Tuple)
    check_sum(terms)
    return all(map(===, terms, S.terms)) ? S : InteractionSum(terms...)
end

# What the sum of prepared terms needs for the code that evaluates it: the link action of a term with bead terms
# is -τ/2 (g + g′), the form the sum uses for all of them, and an anisotropic term has bead terms, so it is
# summed with pair potentials that have them: the moves read an anisotropic interaction through its bead terms alone.
function check_sum(terms::Tuple)
    if term_any(is_anisotropic, terms) && !term_all(has_bead_terms, terms)
        bad = first(filter(t -> !has_bead_terms(t), collect(terms)))
        throw(ArgumentError("an anisotropic term cannot be summed with $(typeof(bad).name.name), which has no bead terms (an exact propagator or a pair potential without them): the anisotropic link action reads the displacement vector and does not separate into the squared separations of the pair action (PathIntegralMonteCarlo.InteractionSum)"))
    end
    for t in terms
        has_bead_terms(t) || continue
        bead_pair_action(t, 0.3, 0.7, 0.2) == -0.2 / 2 * (0.3 + 0.7) && bead_pair_action_derivative(t, 0.3, 0.7, 0.2) == -(0.3 + 0.7) / 2 ||
            throw(ArgumentError("the bead terms of $(typeof(t).name.name) do not combine as -τ/2 (g + g′), which the bead table of a sum assumes"))
    end
    return nothing
end

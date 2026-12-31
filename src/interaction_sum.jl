"""
    InteractionSum(U₁, U₂, …)

The pair interaction that is the sum of the interactions `U₁, U₂, …`: contact plus dipolar, a short-range
pair table plus a long-range tail, any pair of the interactions of the package. The terms are a tuple of
concrete types. Their weights multiply in the pair product: the link weight of a pair is

    ρ₀(r, r′; τ) exp(Σₖ uₖ(r, r′; τ)),

with `uₖ` the [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of term `k`, which is `ln(ρₖ/ρ₀)` of the
exact propagator for a prepared pair propagator and `-τ/2 (Uₖ(r) + Uₖ(r′))` for a pair potential. A term that
is an exact propagator therefore enters as a factor of the link weight, and a pair potential adds to the action,
so a sum of pair potentials is the pair potential `ΣₖUₖ` itself (`docs/derivations.md` §36). In a periodic cell each
term reads a link with the image convention it has on its own: an exact propagator the joint reading of
[`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry), a pair potential the minimum image of each bead. A
pair potential reads only the two ends, as -τ/2 (Uₖ(r) + Uₖ(r′)) does. Under the
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions the force term holds the total force of the pair
potentials, `F_p = ∇V(x_p) + Σ_{q≠p} Σₖ ∇Uₖ(x_p - x_q)`, so the squared force has the cross terms between the
potentials; an exact propagator is not part of it, as for a single one. A sum that is a term of a sum is
flattened into its terms. [`ScaledInteraction`](@ref)`(S, α)` of a sum `S` has the weight `α Σₖ uₖ`, evaluated
term by term with the scale on every term, and its parameter is α, as for any other scaled interaction.

Every estimator and move of the package acts on the sum as on any other interaction, the pair action
summed over the terms. [`interaction_range`](@ref PathIntegralMonteCarlo.interaction_range) is the largest range of the
terms. The derivative of `Parameter.Interaction` is that with respect to the common strength α of the sum, `α Σₖ uₖ`
at α = 1, and that of `Parameter.InteractionTerm(k)` with respect to the parameter of the term `k` alone. A sum with an
anisotropic term needs `dim = 3`; when combined with an exact propagator or a pair potential without bead terms, the sum
has no bead table and evaluates the anisotropic terms on each link from the separation vectors of its ends.
"""
struct InteractionSum{T <: Tuple} <: AbstractInteraction
    terms::T
    InteractionSum(::Unchecked, terms::T) where {T <: Tuple} = new{T}(terms)
    function InteractionSum(terms::AbstractInteraction...)
        flat = flatten_terms(terms)
        length(flat) >= 2 || throw(ArgumentError("a sum of interactions needs at least two terms, got $(length(flat))"))
        any(t -> t isa NoInteraction, flat) && throw(ArgumentError("NoInteraction is not a term of a sum: omit it"))
        return new{typeof(flat)}(flat)
    end
end

"""
    interaction_terms(U::AbstractInteraction) -> Tuple

The terms of the interaction `U`: those of an [`InteractionSum`](@ref), the terms of the sum each scaled by α for a
[`ScaledInteraction`](@ref)`(S, α)` of a sum, and `(U,)` for every other interaction, so that code that acts term by
term needs no case for the sum.
"""
interaction_terms(U::AbstractInteraction) = (U,)
interaction_terms(S::InteractionSum) = S.terms
# The scale of a sum multiplies every term, α Σₖ uₖ: the scaled sum is evaluated term by term like the sum, while it
# stays a `ScaledInteraction`, whose parameter is α (`derivative_interaction`) and whose rungs of a tempering ladder
# share the sum.
interaction_terms(S::ScaledInteraction) =
    summed(S.interaction) ? map(t -> ScaledInteraction(Unchecked(), t, S.scale), interaction_terms(S.interaction)) : (S,)

# a term that is a sum, scaled or not, adds its terms, so that every term of a sum is a single interaction
flatten_terms(::Tuple{}) = ()
flatten_terms(t::Tuple) = (interaction_terms(first(t))..., flatten_terms(Base.tail(t))...)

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

# The sum of `f` over the terms of any interaction: `f(U)` for a single one, which compiles to the call itself
# (`summed` is resolved from the type).
@inline sum_terms(f::F, U::AbstractInteraction) where {F} = summed(U) ? term_sum(f, interaction_terms(U)) : f(U)

# The fold of `f(acc, term)` over the terms of any interaction, for the estimators that add a contribution per term.
@inline fold_terms(f::F, acc, U::AbstractInteraction) where {F} = summed(U) ? fold_tuple(f, acc, interaction_terms(U)) : f(acc, U)
@inline fold_tuple(f::F, acc, ::Tuple{}) where {F} = acc
@inline fold_tuple(f::F, acc, t::Tuple) where {F} = fold_tuple(f, f(acc, first(t)), Base.tail(t))

"""
Whether the weight of `U` is a sum of terms, which the code that branches on the kind of interaction takes one
term at a time.
"""
summed(::AbstractInteraction) = false
summed(::InteractionSum) = true
summed(S::ScaledInteraction) = summed(S.interaction)

"""
Whether `U` has a term that is a pair potential, one that is not an exact propagator: the terms the total force of the
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions is made of. [`NoInteraction`](@ref) and an exact propagator have none.
"""
has_potential_terms(U::AbstractInteraction) = !is_exact_propagator(U)
has_potential_terms(S::InteractionSum) = term_any(has_potential_terms, S.terms)
has_potential_terms(S::ScaledInteraction) = has_potential_terms(S.interaction)

# Whether `U` has an interacting exact-propagator term (link-local action on link j -> j + 1).
has_exact_propagator_terms(U::AbstractInteraction) = interacting(U) && is_exact_propagator(U)
has_exact_propagator_terms(S::InteractionSum) = term_any(has_exact_propagator_terms, S.terms)
has_exact_propagator_terms(S::ScaledInteraction) = has_exact_propagator_terms(S.interaction)

# ---- structure ---------------------------------------------------------------------------------

"""
Whether the link reading of `U` carries the minimum-image separation vectors of the two ends of a link: a sum with an
anisotropic term, which reads its bead terms from the vectors, and a term without bead terms, which reads the link
(an exact propagator, or a pair potential such as [`HarmonicInteraction`](@ref)); such a sum has no bead table, and its
anisotropic terms are evaluated on every link from the vectors (docs/derivations.md §36).
"""
vector_link(U::AbstractInteraction) = is_anisotropic(U) && !has_bead_terms(U)

interacting(S::InteractionSum) = term_any(interacting, S.terms)
has_bead_terms(S::InteractionSum) = term_all(has_bead_terms, S.terms)
is_anisotropic(S::InteractionSum) = term_any(is_anisotropic, S.terms)
is_exact_propagator(S::InteractionSum) = term_any(is_exact_propagator, S.terms)
@inline link_zero_beyond_range(S::InteractionSum) = term_all(link_zero_beyond_range, S.terms)
# Short-distance behaviour of a sum (issue #422): a hard core excludes r → 0 completely; otherwise
# an attractive singularity of order p_attr is bounded when another term has an isotropic repulsive
# divergence of strictly higher order p_rep > p_attr. A user type that overrides
# `has_unbounded_attraction` without declaring `attraction_order` is treated conservatively as order Inf.
@inline function effective_attraction_order(t::AbstractInteraction)
    p = attraction_order(t)
    return p > 0.0 ? p : (has_unbounded_attraction(t) ? Inf : 0.0)
end
function repulsion_order(S::InteractionSum)
    core_radius(S) > 0.0 && return Inf
    p_rep = term_max(repulsion_order, S.terms)
    return p_rep > term_max(effective_attraction_order, S.terms) ? p_rep : 0.0
end
function has_unbounded_attraction(S::InteractionSum)
    core_radius(S) > 0.0 && return false
    p_attr = term_max(effective_attraction_order, S.terms)
    p_attr > 0.0 || return false
    return term_max(repulsion_order, S.terms) <= p_attr
end
attraction_order(S::InteractionSum) = has_unbounded_attraction(S) ? term_max(effective_attraction_order, S.terms) : 0.0
interaction_self_energy(S::InteractionSum) = term_sum(interaction_self_energy, S.terms)
interaction_tail_energy(S::InteractionSum) = term_sum(interaction_tail_energy, S.terms)
interaction_tail_virial(S::InteractionSum) = term_sum(interaction_tail_virial, S.terms)
needs_fixed_particle_number(S::InteractionSum) = term_any(needs_fixed_particle_number, S.terms)
cutoff_action_scale(S::InteractionSum, τ::Float64) = term_sum(t -> cutoff_action_scale(t, τ), S.terms)
has_tail_correction(S::InteractionSum) = term_any(has_tail_correction, S.terms)
@generated function has_tau_table(::Type{InteractionSum{T}}) where {T <: Tuple}
    return any(has_tau_table, T.parameters)
end
has_tail_gradient(S::InteractionSum) = term_any(has_tail_gradient, S.terms)
interaction_range(S::InteractionSum) = term_max(interaction_range, S.terms)
potential_range(S::InteractionSum) = term_max(potential_range, S.terms)
pair_cutoff(S::InteractionSum) = term_max(pair_cutoff, S.terms)
core_radius(S::InteractionSum) = term_max(core_radius, S.terms)
has_impenetrable_core(S::InteractionSum) = term_any(has_impenetrable_core, S.terms)
virial_boundary_jump(S::InteractionSum) = term_max(virial_boundary_jump, S.terms)
box_moving_core_ratio(S::InteractionSum) = term_max(box_moving_core_ratio, S.terms)
has_pair_action_second_derivative(S::InteractionSum) =
    term_all(t -> !is_exact_propagator(t) || !interacting(t) || has_pair_action_second_derivative(t), S.terms)

# ---- the pair action ---------------------------------------------------------------------------

# The reading of a link for a sum: the joint reading of its exact propagators followed by the minimum-image ends of its
# pair potentials (`link_geometry`, `term_link`), so that every term takes the weight it has on its own (§36). A sum with
# an anisotropic term and a term without bead terms (`vector_link`) also carries the minimum-image separation vectors
# `v`, `v′` of the two ends, from which its anisotropic terms read their bead terms (`term_link_action`).
@inline link_reading(::InteractionSum, link::NTuple{3, Float64}, ss::Float64, ss′::Float64) = (link..., ss, ss′)
@inline link_reading(S::ScaledInteraction, link::NTuple{3, Float64}, ss::Float64, ss′::Float64) = link_reading(S.interaction, link, ss, ss′)
@inline link_reading(U::AbstractInteraction, link::NTuple{3, Float64}, ss::Float64, ss′::Float64, v::NTuple{3, Float64}, v′::NTuple{3, Float64}) =
    vector_link(U) ? (link..., ss, ss′, v..., v′...) : link_reading(U, link, ss, ss′)

@inline pair_action(S::InteractionSum, rr, rr′, dd, τ, λ) = term_sum(t -> pair_action(t, rr, rr′, dd, τ, λ), S.terms)
@inline pair_action_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = term_sum(t -> pair_action_derivative(t, rr, rr′, dd, τ, λ), S.terms)
@inline pair_action_second_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) =
    term_sum(t -> is_exact_propagator(t) ? pair_action_second_derivative(t, rr, rr′, dd, τ, λ) : 0.0, S.terms)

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

has_gradient(S::InteractionSum) = !has_primitive_anisotropic(S) && has_potential_terms(S) && potential_all(has_gradient, S.terms)
has_hessian(S::InteractionSum) = !has_primitive_anisotropic(S) && has_potential_terms(S) && potential_all(has_hessian, S.terms)
has_vector_gradient(S::InteractionSum) = is_anisotropic(S) && potential_all(has_force_gradient, S.terms)
has_force_gradient(S::InteractionSum) = potential_all(has_force_gradient, S.terms)
pair_gradient(S::InteractionSum, rr) = potential_sum(t -> pair_gradient(t, rr), S.terms)
pair_hessian(S::InteractionSum, rr) = potential_sum(t -> pair_hessian(t, rr), S.terms)

# The value and gradient of every pair potential of the sum: an exact propagator is not part of the force (§36).
@inline function vector_value_and_gradient(t::AbstractInteraction, dx, dy, dz, rr)
    is_exact_propagator(t) && return (0.0, 0.0, 0.0, 0.0)
    is_anisotropic(t) && return pair_value_and_gradient_vec(t, dx, dy, dz)
    v, g = pair_value_and_gradient(t, rr, 1.0, 0.5)
    return (v, g * dx, g * dy, g * dz)
end

@inline add4(a::NTuple{4, Float64}, b::NTuple{4, Float64}) = (a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])
@inline vector_value_and_gradient(::Tuple{}, dx, dy, dz, rr) = (0.0, 0.0, 0.0, 0.0)
@inline function vector_value_and_gradient(t::Tuple, dx, dy, dz, rr)
    rest = vector_value_and_gradient(Base.tail(t), dx, dy, dz, rr)
    return add4(vector_value_and_gradient(first(t), dx, dy, dz, rr), rest)
end

@inline function pair_value_and_gradient_vec(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64)
    return vector_value_and_gradient(S.terms, dx, dy, dz, (dx * dx + dy * dy) + dz * dz)
end

# The Hessian tensor of a sum with an anisotropic term is the sum of the tensors of its pair potentials (§36): an
# anisotropic term gives its own, an isotropic one ∂_a ∂_b U = g δ_ab + (h - g) r_a r_b / r² with g = U′/r
# (`pair_gradient`) and h = U″ (`pair_hessian`). Exact propagators are not part of the force term and are skipped.
has_vector_hessian(S::InteractionSum) =
    is_anisotropic(S) && potential_all(t -> is_anisotropic(t) ? has_vector_hessian(t) : has_hessian(t), S.terms)

@inline function vector_hessian(t::AbstractInteraction, dx, dy, dz, rr)
    is_anisotropic(t) && return pair_hessian_vec(t, dx, dy, dz)
    g = pair_gradient(t, rr)
    k = rr > 0.0 ? (pair_hessian(t, rr) - g) / rr : 0.0
    return (g + k * dx * dx, g + k * dy * dy, g + k * dz * dz, k * dx * dy, k * dx * dz, k * dy * dz)
end
@inline vector_hessian(::Tuple{}, dx, dy, dz, rr) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
@inline function vector_hessian(t::Tuple, dx, dy, dz, rr)
    rest = vector_hessian(Base.tail(t), dx, dy, dz, rr)
    is_exact_propagator(first(t)) && return rest
    return map(+, vector_hessian(first(t), dx, dy, dz, rr), rest)
end

@inline pair_hessian_vec(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64) =
    vector_hessian(S.terms, dx, dy, dz, (dx * dx + dy * dy) + dz * dz)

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
pair_gradient_parameter_derivative(S::InteractionSum, rr) = has_primitive_anisotropic(S) ? 0.0 : pair_gradient(S, rr)
pair_hessian_parameter_derivative(S::InteractionSum, rr) = has_primitive_anisotropic(S) ? 0.0 : pair_hessian(S, rr)
interaction_self_energy_parameter_derivative(S::InteractionSum) = interaction_self_energy(S)
interaction_tail_energy_parameter_derivative(S::InteractionSum) = interaction_tail_energy(S)
pair_virial_parameter_derivative(S::InteractionSum, rr) = has_primitive_anisotropic(S) ? 0.0 : pair_virial(S, rr)
pair_action_virial_parameter_derivative(S::InteractionSum, rr, rr′, dd, τ, λ) = pair_action_virial(S, rr, rr′, dd, τ, λ)
pair_value_and_gradient_parameter_derivative(S::InteractionSum, rr, τ, λ) = pair_value_and_gradient(S, rr, τ, λ)
pair_value_and_gradient_vec_parameter_derivative(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64) = pair_value_and_gradient_vec(S, dx, dy, dz)

# ---- preparation ---------------------------------------------------------------------------------------

prepare_interaction(S::InteractionSum, dim::Int, τ::Float64, λ::Float64) = prepared_sum(S, map(t -> prepare_interaction(t, dim, τ, λ), S.terms))
prepare_interaction(S::InteractionSum, dim::Int, τ::Float64, λ::Float64, cell::Box) =
    prepared_sum(S, map(t -> prepare_interaction(t, dim, τ, λ, cell), S.terms))

# The sum of the prepared terms, of the one type the types of the terms give: a sum whose terms prepare into
# themselves is egal to the sum it was prepared from.
function prepared_sum(::InteractionSum, terms::Tuple)
    check_sum(terms)
    return InteractionSum(terms...)
end

# What the sum of prepared terms needs for the code that evaluates it: the link action of a term with bead terms
# is -τ/2 (g + g′), the form the sum uses for all of them. A sum of anisotropic terms and terms without bead terms reads
# its links with the separation vectors of the ends (`vector_link`).
function check_sum(terms::Tuple)
    for t in terms
        has_bead_terms(t) || continue
        bead_pair_action(t, 0.3, 0.7, 0.2) == -0.2 / 2 * (0.3 + 0.7) && bead_pair_action_derivative(t, 0.3, 0.7, 0.2) == -(0.3 + 0.7) / 2 ||
            throw(ArgumentError("the bead terms of $(typeof(t).name.name) do not combine as -τ/2 (g + g′), which the bead table of a sum assumes"))
    end
    return nothing
end

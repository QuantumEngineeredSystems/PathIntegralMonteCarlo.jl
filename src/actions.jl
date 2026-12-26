"""
    AbstractAction

Factorisation of exp(-τH) into the kinetic links and the potential term of one time step.
A [`System`](@ref) is parameterised on its action, so the potential term is statically
dispatched. The set is closed: the actions are [`Primitive`](@ref),
[`TakahashiImada`](@ref) and [`Chin`](@ref), and `AbstractAction` is public so that a user can name it in a
signature, not as an extension point.
"""
abstract type AbstractAction end

"""
    Primitive()

The primitive action: every bead carries the weight exp(-τV(x)). Energies and all other
observables have an error of order τ². The default of a [`System`](@ref).
"""
struct Primitive <: AbstractAction end

"""
    TakahashiImada()

The Takahashi-Imada action: every bead carries exp(-τW(x)) with the effective potential
W = V + (τ²λ/12)|∇V|², which makes the partition function correct to order τ⁴. The
potential implements [`potential_and_gradient!`](@ref PathIntegralMonteCarlo.potential_and_gradient!) and
declares [`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient).

Fourth order holds for estimators derived from the partition function:
[`ThermodynamicEnergy`](@ref), [`PermutationCycles`](@ref), and [`Density`](@ref) and
[`PairDistance`](@ref), which read every bead at x + (τ²λ/6)∇V(x), and
[`VirialEnergy`](@ref), which needs [`hessian!`](@ref PathIntegralMonteCarlo.hessian!) and
[`has_hessian`](@ref PathIntegralMonteCarlo.has_hessian).

With an interaction given as a pair propagator ([`ContactInteraction`](@ref), declared by
[`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)) only the external potential is
corrected, and that is the whole correction: the pair term commutes with V, so the
commutator behind W involves the kinetic term alone, and for two particles the result is
fourth order. For three or more particles the pair-product approximation keeps an error of
its own, which does not depend on the action.

With a pair potential in the primitive approximation ([`HarmonicInteraction`](@ref)) the
gradient is that of the total potential energy: every time slice carries
exp(-τ (τ²λ/12) Σ_p |F_p|²) with the total force F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q), the
energy estimator takes (τ²λ/4) Σ_p |F_p|², and the position observables read the beads at
x_p + (τ²λ/6) F_p. The interaction implements [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient)
and declares [`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient); an anisotropic interaction
([`is_anisotropic`](@ref PathIntegralMonteCarlo.is_anisotropic)) implements
[`pair_value_and_gradient_vec`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec) and declares
[`has_vector_gradient`](@ref PathIntegralMonteCarlo.has_vector_gradient), and its force need not point along the
separation: both enter through [`pair_gradient_vec`](@ref PathIntegralMonteCarlo.pair_gradient_vec). The force on one particle depends on
every other particle of its slice, so a move evaluates the term for each slice it changes at
a cost of N² pair gradients, against N pair actions for a link. [`VirialEnergy`](@ref) is
not defined for this combination.
"""
struct TakahashiImada <: AbstractAction end

"""
    Chin(; α = 0.0)

The fourth-order action of Chin (the GSF action of Sakkos, Casulleras and Boronat): the
potential term alternates between the slices of odd and even bead index, so that the bead
count M must be even. Bead j carries exp(-τ U_j) with

    U_j = (2/3) V + (2α/9) τ²λ|∇V|²    (j odd),
    U_j = (4/3) V + (2(1 - α)/9) τ²λ|∇V|²    (j even),

and the parameter α in [0, 1] distributes one fixed gradient correction between the two
kinds of slice; every α is fourth order. An interaction with an attractive channel that nothing else bounds
([`has_unbounded_attraction`](@ref PathIntegralMonteCarlo.has_unbounded_attraction), such as aligned dipoles without a
core) needs the force term on both kinds of slice, so it is refused for α = 0 and α = 1. Unlike [`TakahashiImada`](@ref), the factorisation
equals exp(-2τH) per pair of slices to order τ⁵ as an operator, so it is fourth order for the
density matrix and not for the trace alone (docs/derivations.md §23).

The potential implements [`potential_and_gradient!`](@ref PathIntegralMonteCarlo.potential_and_gradient!) and
declares [`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient). With an exact pair propagator
([`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)), only the external potential is
corrected, as for [`TakahashiImada`](@ref). With a pair potential in the primitive
approximation ([`HarmonicInteraction`](@ref)), slice `j` carries
c_j (Σ_p V(x_p) + Σ_{p<q} U(x_p - x_q)) + d_j τ²λ Σ_p |F_p|² with the total force
F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q); the interaction implements
[`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient) and declares [`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient);
an anisotropic interaction provides the vector gradient instead, as for [`TakahashiImada`](@ref).

All moves (canonical, worm and grand-canonical) and all observables are defined under `Chin`.
[`VirialEnergy`](@ref) needs [`hessian!`](@ref PathIntegralMonteCarlo.hessian!) (and
[`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian) for a primitive pair potential). Position
observables ([`Density`](@ref), [`PairDistance`](@ref), [`RotationalSuperfluidFraction`](@ref),
[`StructureFactor`](@ref) and the local profile of [`WindingSuperfluidFraction`](@ref)) weight
slice `j` by c_j and read every bead at x_p + (2 d_j / c_j) τ²λ F_p.
"""
struct Chin <: AbstractAction
    α::Float64
    function Chin(; α::Real = 0.0)
        0 <= α <= 1 || throw(ArgumentError("α must lie in [0, 1], so that both slice weights are non-negative, got $α"))
        return new(Float64(α))
    end
end

"""
The potential term of bead `j` of the [`Chin`](@ref) action, U_j = c V + d τ²λ|∇V|², as the
pair (c, d). The slices alternate with the parity of the bead index, which is the parity of
the chain position as M is even.
"""
slice_weights(a::Chin, j::Int) = isodd(j) ? (2 / 3, 2a.α / 9) : (4 / 3, 2 * (1 - a.α) / 9)

"""
The weights (c_j, d_j) of slice `j` of any action, so that its potential term is
c_j V + d_j τ²λ|∇V|² (and d_j τ²λ Σ_p |F_p|² with coupled forces): (1, 0) for [`Primitive`](@ref),
(1, 1/12) for [`TakahashiImada`](@ref) and [`slice_weights`](@ref) for [`Chin`](@ref). The
estimators that differentiate the weight (the thermodynamic, virial and centroid virial
energies and the parameter derivatives) read these and nothing else of the action.
"""
@inline action_slice_weights(::Primitive, ::Int) = (1.0, 0.0)
@inline action_slice_weights(::TakahashiImada, ::Int) = (1.0, 1 / 12)
@inline action_slice_weights(a::Chin, j::Int) = slice_weights(a, j)

"""
Throw an `ArgumentError` when `action` is not defined for the potential `V`, the
interaction `U`, the bead count `M` and the ensemble. Called by the [`System`](@ref) constructor.
"""
check_action(::Primitive, ::AbstractPotential, ::AbstractInteraction, ::Int, _) = nothing
function check_action(a::Chin, V::AbstractPotential, U::AbstractInteraction, M::Int, _)
    iseven(M) || throw(ArgumentError("Chin alternates its slices and needs an even bead count M, got $M"))
    has_gradient(V) || throw(ArgumentError("Chin needs the gradient of the potential: implement PathIntegralMonteCarlo.potential_and_gradient! and declare PathIntegralMonteCarlo.has_gradient(V) = true"))
    check_force_term("Chin", U)
    # a slice without a force term (d_j = 0) does not bound an attractive channel of the pair potential
    coupled_forces(a, U) && has_unbounded_attraction(U) && (slice_weights(a, 1)[2] == 0.0 || slice_weights(a, 2)[2] == 0.0) &&
        throw(ArgumentError("Chin with α = $(a.α) has slices without the force term, which does not bound the attractive channel of $(typeof(U).name.name) (PathIntegralMonteCarlo.has_unbounded_attraction): the weight of a pair that collapses is not normalisable; choose 0 < α < 1"))
    return nothing
end
function check_action(::TakahashiImada, V::AbstractPotential, U::AbstractInteraction, ::Int, _)
    has_gradient(V) || throw(ArgumentError("TakahashiImada needs the gradient of the potential: implement PathIntegralMonteCarlo.potential_and_gradient! and declare PathIntegralMonteCarlo.has_gradient(V) = true"))
    check_force_term("TakahashiImada", U)
    return nothing
end

# What the total force of a fourth-order action needs of the interaction: the pair gradient, and for
# an anisotropic interaction an even potential, U(-Δ) = U(Δ), which the forces assume.
check_force_term(name::String, S::InteractionSum) = (map(t -> check_force_term(name, t), S.terms); nothing)
function check_force_term(name::String, U::AbstractInteraction)
    is_exact_propagator(U) && return nothing
    if is_anisotropic(U) && core_radius(U) > 0.0
        throw(ArgumentError("$name needs the force of the pair potential, which jumps at the hard core of radius $(core_radius(U)) of $(typeof(U).name.name): use a core radius of zero"))
    end
    has_force_gradient(U) || throw(ArgumentError("$name needs an interaction whose pair action is the exact two-body propagator (PathIntegralMonteCarlo.is_exact_propagator) or a pair potential with its gradient (PathIntegralMonteCarlo.pair_gradient and PathIntegralMonteCarlo.has_gradient(U) = true, or PathIntegralMonteCarlo.pair_value_and_gradient_vec and PathIntegralMonteCarlo.has_vector_gradient(U) = true for an anisotropic one)"))
    is_anisotropic(U) && check_even_pair(name, U)
    return nothing
end

# The forces of a slice take the gradient at x_p - x_q for the first particle and its negative for the
# second, and a moved bead takes it at x_q - x_p: both assume ∇U(-Δ) = -∇U(Δ) and U(-Δ) = U(Δ). Checked
# at one separation; a non-finite value (a core, a table edge) is skipped.
function check_even_pair(name::String, U::AbstractInteraction)
    v, gx, gy, gz = pair_value_and_gradient_vec(U, 0.3, -0.2, 0.1)
    w, hx, hy, hz = pair_value_and_gradient_vec(U, -0.3, 0.2, -0.1)
    all(isfinite, (v, gx, gy, gz, w, hx, hy, hz)) || return nothing
    scale = max(abs(v), abs(gx), abs(gy), abs(gz), 1.0)
    abs(v - w) <= 1.0e-8 * scale && abs(gx + hx) <= 1.0e-8 * scale && abs(gy + hy) <= 1.0e-8 * scale && abs(gz + hz) <= 1.0e-8 * scale ||
        throw(ArgumentError("$name needs an even pair potential, U(-Δ) = U(Δ), for its total force; $(typeof(U).name.name) is not"))
    return nothing
end

"""
Whether the action couples the particles of one time slice through the total force: the
[`TakahashiImada`](@ref) or [`Chin`](@ref) action with a pair potential. The potential term is
then c_j V at every bead plus d_j τ²λ Σ_p |F_p|² at every slice (`force_sum`), in place of a
term per bead. Resolved from the types, so that every other combination compiles to the code it
had without the force term.
"""
coupled_forces(::Primitive, ::AbstractInteraction) = false
coupled_forces(::Chin, U::AbstractInteraction) = has_potential_terms(U)
coupled_forces(::TakahashiImada, U::AbstractInteraction) = has_potential_terms(U)

"""
Throw an `ArgumentError` when the virial estimator of `action` cannot be evaluated for the
potential `V` and the interaction `U`. Called by the [`VirialEnergy`](@ref) constructor.
"""
check_virial(::Primitive, ::AbstractPotential, ::AbstractInteraction) = nothing
# The virial of the force term needs r ⋅ ∇∇U(r) (F_p - F_q) (docs/derivations.md §17): for an isotropic
# potential the scalar `pair_hessian`, for an anisotropic one the Hessian tensor, which no interaction provides.
function check_virial_pair_hessian(name::String, action::AbstractAction, U::AbstractInteraction)
    coupled_forces(action, U) || return nothing
    is_anisotropic(U) && throw(ArgumentError("the virial estimators under $name with the anisotropic pair potential $(typeof(U).name.name) need the Hessian tensor of the pair potential, which is not implemented (pair_hessian is the radial Hessian of an isotropic potential)"))
    has_hessian(U) || throw(ArgumentError("the virial estimator under $name with a pair potential needs its Hessian: implement PathIntegralMonteCarlo.pair_hessian and declare PathIntegralMonteCarlo.has_hessian(U) = true"))
    return nothing
end

function check_virial(action::Chin, V::AbstractPotential, U::AbstractInteraction)
    has_hessian(V) || throw(ArgumentError("the virial estimator under Chin needs the Hessian of the potential: implement PathIntegralMonteCarlo.hessian! and declare PathIntegralMonteCarlo.has_hessian(V) = true"))
    check_virial_pair_hessian("Chin", action, U)
    return nothing
end
function check_virial(action::TakahashiImada, V::AbstractPotential, U::AbstractInteraction)
    has_hessian(V) || throw(ArgumentError("the virial estimator under TakahashiImada needs the Hessian of the potential: implement PathIntegralMonteCarlo.hessian! and declare PathIntegralMonteCarlo.has_hessian(V) = true"))
    check_virial_pair_hessian("TakahashiImada", action, U)
    return nothing
end

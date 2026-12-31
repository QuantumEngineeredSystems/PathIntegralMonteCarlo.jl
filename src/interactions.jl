"""
    AbstractInteraction

Pair interaction entering the pair-product action. A subtype is one of two kinds.

A specification holds the physical parameters of an interaction independently of the time
step and implements only [`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction), which
returns the prepared interaction for a system's dimension, τ and λ (such as
[`ContactInteraction`](@ref), [`InverseSquareInteraction`](@ref) and
[`PairPotentialInteraction`](@ref)). Every other method below is read on the prepared value
only, so a specification takes their defaults.

A prepared interaction is the one a [`System`](@ref) stores and evaluates; an interaction
that needs no preparation is its own prepared form. For two particles whose relative link
goes from `r` on slice j to `r′` on slice j+1 ([`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry)),
it implements

- `pair_action(U, rr, rr′, dd, τ, λ) -> Float64`: ln[ρ(r, r′; τ)/ρ₀(r, r′; τ)], the logarithm
  of the relative pair propagator over its free counterpart, with `rr = |r|²`, `rr′ = |r′|²`
  and `dd = |r - r′|²`; `-Inf` where the propagator vanishes, which it does somewhere only
  if it vanishes on the link that rests at contact, `rr = rr′ = dd = 0` (a hard core
  contains contact);
- `pair_action_derivative(U, rr, rr′, dd, τ, λ) -> Float64`: its derivative with respect to τ,
  used by the thermodynamic [`ThermodynamicEnergy`](@ref) estimator;
- optionally `interaction_range(U) -> Float64`: a separation R such that the pair action and
  its derivative are exactly zero whenever |r| > R or |r′| > R, unless the action is `-Inf`
  at the other end (default `Inf`). A finite range lets the
  moves skip particle pairs whose worldlines are provably farther apart;
- optionally `has_bead_terms(U) = true` together with `bead_term(U, rr)`,
  `bead_pair_action(U, g, g′, τ)` and `bead_pair_action_derivative(U, g, g′, τ)` when the link
  action separates into one term per bead, as the primitive approximation does: the moves then
  evaluate the term of each bead pair once for the two links that share it;
- optionally `pair_virial(U, rr)` for a primitive pair potential, or `pair_action_virial(U,
  rr, rr′, dd, τ, λ)` together with `has_pair_action_virial(U) = true` for an exact pair
  propagator. Either enables [`VirialEnergy`](@ref) when `has_virial(U) = true`;
- optionally `is_exact_propagator(U) = true` when `pair_action` is that of the exact
  two-body propagator over one time step, which [`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry)
  reads as one path of the relative coordinate, or `pair_gradient(U, rr)` together with
  `has_gradient(U) = true` for a pair potential in the primitive approximation; either
  enables the [`TakahashiImada`](@ref) action;
- optionally `pair_hessian(U, rr)` together with `has_hessian(U) = true`, for a pair potential
  with `pair_gradient`, which enables [`VirialEnergy`](@ref) under the
  [`TakahashiImada`](@ref) action, or `pair_hessian_vec(U, dx, dy, dz)` together with
  `has_vector_hessian(U) = true` for an anisotropic one;
- optionally `prepare_interaction(U, dim, τ, λ)`, which validates `U` for a system and
  returns `U` itself (the default); a prepared interaction tied to one time step (such as a
  tabulated propagator) throws here when the system's τ or λ differ from its own.
- [`PathIntegralMonteCarlo.parameter_hash`](@ref)`(x, h)` identifies the interaction in a state file; the generic method
  hashes the fields of the type, so a type whose fields hold values computed from its arguments (a table, a fit)
  stores the `parameter_hash` of those arguments at construction and returns it: no floating-point result enters
  a hash.

The interface takes squared lengths, so isotropic interactions are dimension-generic and
evaluation never allocates.
"""
abstract type AbstractInteraction end

"""
    pair_action(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

ln[ρ(r, r′; τ)/ρ₀(r, r′; τ)] for one pair link with |r|² = `rr`, |r′|² = `rr′` and
|r - r′|² = `dd`. Required for every prepared [`AbstractInteraction`](@ref), the value
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) returns.
"""
function pair_action end

"""
    pair_action_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

∂τ of [`pair_action`](@ref), used by the thermodynamic [`ThermodynamicEnergy`](@ref) estimator.
Required for every prepared [`AbstractInteraction`](@ref), the value
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) returns.
"""
function pair_action_derivative end

"""
    has_pair_action_second_derivative(U::AbstractInteraction) -> Bool

Whether the exact pair propagator `U` implements
[`pair_action_second_derivative`](@ref PathIntegralMonteCarlo.pair_action_second_derivative),
enabling [`SpecificHeat`](@ref). Primitive pair potentials have a link action linear in τ, so
their second τ derivative vanishes identically and they do not need to declare this trait.
Default `false`.
"""
has_pair_action_second_derivative(::AbstractInteraction) = false

"""
    pair_action_second_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

Second derivative ∂²_τ [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of the pair action
with respect to time step τ at fixed link geometry (`rr`, `rr′`, `dd`) and `λ`, used by
[`SpecificHeat`](@ref) (`docs/derivations.md` §35). Returns `0.0` where the link has zero weight
or for a primitive pair potential whose link action is linear in τ. Implemented together with
[`has_pair_action_second_derivative`](@ref PathIntegralMonteCarlo.has_pair_action_second_derivative)`(U) = true`.
"""
pair_action_second_derivative(::AbstractInteraction, rr, rr′, dd, τ, λ) = 0.0

# Scaling derivative r·∇_r u + r′·∇_{r′} u = ∂_α u(αr, αr′, αd; τ, λ)|_{α=1} of an exact pair
# propagator, used by `Pressure` (docs/derivations.md §35). Uses `pair_action_gradients` when
# available, or the exact identity -2τ(∂_τ u + pair_action_virial) otherwise.
@inline function pair_action_scaling(U::AbstractInteraction, rr, rr′, dd, τ, λ)
    if has_pair_action_gradients(U)
        A, B, C = pair_action_gradients(U, rr, rr′, dd, τ, λ)
        return A * rr + B * rr′ + C * (rr + rr′ - dd)
    end
    return -2 * τ * (pair_action_derivative(U, rr, rr′, dd, τ, λ) + pair_action_virial(U, rr, rr′, dd, τ, λ))
end

# Whether an anisotropic interaction has a known homogeneous scaling V(sr; sL) = s^k V(r; L)
# (and v_self(sL) = s^k v_self(L)) under simultaneous coordinate and box scaling, enabling
# `Pressure`, and its homogeneity degree k (e.g. -1 for EwaldCoulomb, -3 for coreless EwaldDipolar).
has_cell_scaling(::AbstractInteraction) = false
cell_scaling_degree(::AbstractInteraction) = 0.0
self_energy_scaling(U::AbstractInteraction) = cell_scaling_degree(U) * interaction_self_energy(U)

"""
    has_bead_terms(U::AbstractInteraction) -> Bool

Whether the link action of `U` separates into one term per bead, so that the moves evaluate
the term of a bead pair once for the two links of the pair that share it. Declare it for a
primitive pair potential, whose link action -τ/2 (V(r) + V(r′)) is a function of the terms
V(r) and V(r′) of the two ends, as [`PrimitivePairInteraction`](@ref) does. The contract for `has_bead_terms(U) = true`:

- [`bead_term`](@ref PathIntegralMonteCarlo.bead_term)`(U, rr)` is the term of one bead pair at squared
  separation `rr`, and
  [`bead_pair_action`](@ref PathIntegralMonteCarlo.bead_pair_action)`(U, g, g′, τ)` and
  [`bead_pair_action_derivative`](@ref PathIntegralMonteCarlo.bead_pair_action_derivative)`(U, g, g′, τ)`
  combine the terms of the two ends into [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) and its
  derivative: `pair_action(U, rr, rr′, dd, τ, λ)` equals `bead_pair_action(U, bead_term(U,
  rr), bead_term(U, rr′), τ)` for every argument, bit for bit if the chain is to stay
  reproducible, and likewise the derivative. Define `pair_action` through them to keep one
  definition;
- the interaction is not an exact propagator ([`is_exact_propagator`](@ref
  PathIntegralMonteCarlo.is_exact_propagator)) and has the default infinite
  [`interaction_range`](@ref PathIntegralMonteCarlo.interaction_range), so that the pair separation is the
  minimum image of the two beads and no particle is pruned; [`System`](@ref) throws an
  `ArgumentError` otherwise.
"""
has_bead_terms(::AbstractInteraction) = false

"""
    is_anisotropic(U::AbstractInteraction) -> Bool

Whether `U` depends on the 3D minimum-image displacement vector `(dx, dy, dz)` rather than
the squared distance `rr` alone (such as periodic Ewald interactions [`EwaldCoulomb`](@ref
PathIntegralMonteCarlo.EwaldCoulomb) and [`EwaldDipolar`](@ref PathIntegralMonteCarlo.EwaldDipolar)). An interaction declaring
`is_anisotropic(U) = true` also declares `has_bead_terms(U) = true` and implements
[`bead_term_vec`](@ref PathIntegralMonteCarlo.bead_term_vec)`(U, dx, dy, dz)`. Default `false`.
"""
is_anisotropic(::AbstractInteraction) = false

# Whether `U` contains a primitive (non-exact-propagator) anisotropic term; `check_bead_terms`
# requires `dim == 3` whenever this is true, whereas exact anisotropic pair propagators also
# support 2D (and may be summed with 2D isotropic primitive potentials).
@inline has_primitive_anisotropic(U::AbstractInteraction) =
    term_any(t -> is_anisotropic(t) && !is_exact_propagator(t), interaction_terms(U))

@inline has_exact_anisotropic(U::AbstractInteraction) =
    term_any(t -> is_anisotropic(t) && is_exact_propagator(t), interaction_terms(U))

# Whether `U` holds a τ-tabulated pair propagator whose active level depends on τ (used by
# `TemperingBatch` to avoid sharing one table level across rungs at different β).
@inline has_tau_table(::Type) = false
@inline has_tau_table(U::AbstractInteraction) = has_tau_table(typeof(U))

"""
    bead_term_vec(U::AbstractInteraction, dx::Float64, dy::Float64, dz::Float64) -> Float64

The bead-pair potential at 3D minimum-image separation `(dx, dy, dz)` for an anisotropic
interaction (`is_anisotropic(U) = true`).
"""
function bead_term_vec end

"""
    has_vector_gradient(U::AbstractInteraction) -> Bool

Whether an anisotropic interaction implements
[`pair_value_and_gradient_vec`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec)`(U, dx, dy, dz)`,
enabling [`CentroidVirialEnergy`](@ref). Default `false`.
"""
has_vector_gradient(::AbstractInteraction) = false

# The pair gradient the centroid virial estimator reads: `pair_value_and_gradient_vec` for a
# primitive anisotropic interaction, `pair_action_gradients` for an exact pair propagator
# (isotropic or anisotropic), and `pair_gradient` for an isotropic primitive pair potential.
has_centroid_virial_gradient(U::AbstractInteraction) =
    is_anisotropic(U) ? (has_vector_gradient(U) || has_pair_action_gradients(U)) : (has_gradient(U) || has_pair_action_gradients(U))

"""
    pair_value_and_gradient_vec(U::AbstractInteraction, dx::Float64, dy::Float64, dz::Float64) -> NTuple{4, Float64}

Fused pair potential and 3D spatial gradient `(V, ∂V/∂x, ∂V/∂y, ∂V/∂z)` at minimum-image
separation `(dx, dy, dz)` for an anisotropic interaction with `has_vector_gradient(U) = true`.
"""
function pair_value_and_gradient_vec end

"""
    has_vector_hessian(U::AbstractInteraction) -> Bool

Whether an anisotropic interaction with `has_vector_gradient(U) = true` implements
[`pair_hessian_vec`](@ref PathIntegralMonteCarlo.pair_hessian_vec)`(U, dx, dy, dz)`, which
[`VirialEnergy`](@ref) and [`CentroidVirialEnergy`](@ref) under [`TakahashiImada`](@ref) and [`Chin`](@ref)
need. Default `false`.
"""
has_vector_hessian(::AbstractInteraction) = false

"""
    pair_hessian_vec(U::AbstractInteraction, dx::Float64, dy::Float64, dz::Float64) -> NTuple{6, Float64}

The Hessian tensor ∂_a ∂_b U of an anisotropic pair potential at the minimum-image separation `(dx, dy, dz)`,
as its six independent components `(xx, yy, zz, xy, xz, yz)`: the derivative of the gradient of
[`pair_value_and_gradient_vec`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec). The virial estimators
under the fourth-order actions contract it with the separation and the difference of the total forces of a pair,
r·∇∇U(r)·(F_p - F_q) (`docs/derivations.md` §17). Implemented together with `has_vector_hessian(U) = true`.
"""
function pair_hessian_vec end

# u·H·w for the symmetric tensor H = (xx, yy, zz, xy, xz, yz) of `pair_hessian_vec`.
@inline function hessian_form(H::NTuple{6, Float64}, ux::Float64, uy::Float64, uz::Float64, wx::Float64, wy::Float64, wz::Float64)
    xx, yy, zz, xy, xz, yz = H
    return ux * (xx * wx + xy * wy + xz * wz) + uy * (xy * wx + yy * wy + yz * wz) + uz * (xz * wx + yz * wy + zz * wz)
end

"""
    interaction_self_energy(U::AbstractInteraction) -> Float64

Constant per-particle self-energy of `U` (such as the periodic-image Madelung self-energy
`(g/2) ξ_SC / L` of [`EwaldCoulomb`](@ref PathIntegralMonteCarlo.EwaldCoulomb)). Enters every bead potential so
that total energy and grand-canonical insertion/removal weights include `N * interaction_self_energy(U)`.
Default `0.0`.
"""
interaction_self_energy(::AbstractInteraction) = 0.0

"""
    interaction_tail_energy(U::AbstractInteraction) -> Float64

Per-pair long-range tail energy `(1 / V) ∫_{r > r_cut} V(r) d^d r` of a truncated pair
interaction prepared with `CutoffMode.TailCorrected` in a periodic box of volume `V`.
Enters the action as `-τ u_tail` per present pair of links, giving total energy correction
`(N (N - 1) / (2 V)) ∫_{r > r_cut} V(r) d^d r` in the closed sector. Default `0.0`.
"""
interaction_tail_energy(::AbstractInteraction) = 0.0

"""
    interaction_tail_virial(U::AbstractInteraction) -> Float64

Per-pair long-range tail virial `(1 / V) ∫_{r > r_cut} (r · ∇V(r)) d^d r` of a truncated pair
interaction prepared with `CutoffMode.TailCorrected` in a periodic box of volume `V`.
Enters [`Pressure`](@ref) as `ΔP_tail = -(N (N - 1) / (2 d V²)) ∫_{r > r_cut} (r · ∇V(r)) d^d r`.
Default `0.0`.
"""
interaction_tail_virial(::AbstractInteraction) = 0.0

"""
    interaction_tail_energy_parameter_derivative(U::AbstractInteraction) -> Float64

Derivative ∂_θ of [`interaction_tail_energy`](@ref PathIntegralMonteCarlo.interaction_tail_energy)`(U)`.
Default `0.0` (or `interaction_tail_energy(U)` when `has_strength_parameter(U)` is true).
"""
interaction_tail_energy_parameter_derivative(U::AbstractInteraction) =
    has_strength_parameter(U) ? interaction_tail_energy_parameter_derivative(strength_family(U)) : 0.0

"""
    pair_action_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> Float64

Vector pair action `ln[ρ(r, r′; τ) / ρ₀(r, r′; τ)]` for an anisotropic exact pair propagator
on a relative link from `r = (rx, ry, rz)` to `r′ = (rx′, ry′, rz′)` (with `rz = rz′ = 0` in 2D).
"""
function pair_action_vec end

"""
    pair_action_derivative_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> Float64

Time-step derivative `∂_τ u(r, r′; τ)` for an anisotropic exact pair propagator.
"""
function pair_action_derivative_vec end

"""
    pair_action_second_derivative_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> Float64

Second time-step derivative `∂²_τ u(r, r′; τ)` for an anisotropic exact pair propagator.
"""
pair_action_second_derivative_vec(::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) = 0.0

"""
    pair_action_virial_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> Float64

Link virial contribution `-∂_τ u - (r · ∇_r u + r′ · ∇_{r′} u) / (2τ)` for an anisotropic
exact pair propagator.
"""
function pair_action_virial_vec end

"""
    pair_action_gradients_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> NTuple{6, Float64}

Spatial gradients `(∂u/∂rx, ∂u/∂ry, ∂u/∂rz, ∂u/∂rx′, ∂u/∂ry′, ∂u/∂rz′)` of `u(r, r′; τ)`
for an anisotropic exact pair propagator.
"""
function pair_action_gradients_vec end

"""
    pair_action_derivative_and_gradients_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> NTuple{7, Float64}

Fused `∂_τ u` and spatial gradients `(∂_τ u, ∂_{rx} u, ∂_{ry} u, ∂_{rz} u, ∂_{rx′} u, ∂_{ry′} u, ∂_{rz′} u)`
of an anisotropic exact pair propagator at relative endpoints `r = (rx, ry, rz)` and `r′ = (rx′, ry′, rz′)`.
"""
@inline function pair_action_derivative_and_gradients_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    du = pair_action_derivative_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    g1, g2, g3, g1′, g2′, g3′ = pair_action_gradients_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    return du, g1, g2, g3, g1′, g2′, g3′
end

"""
    pair_action_scaling_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ) -> Float64

Euler scaling derivative `∂_{ln s} u(s r, s r′; τ)|_{s=1} = r·∇_r u + r′·∇_{r′} u` of an
anisotropic exact pair propagator, used by [`Pressure`](@ref) and [`VirialEnergy`](@ref).
"""
@inline function pair_action_scaling_vec(U::AbstractInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    gx, gy, gz, gx′, gy′, gz′ = pair_action_gradients_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    return (rx * gx + ry * gy + rz * gz) + (rx′ * gx′ + ry′ * gy′ + rz′ * gz′)
end

"""
    propagator_taus(U::AbstractInteraction) -> AbstractVector{Float64}

The sorted time steps `τ` tabulated in a prepared pair propagator `U`.
"""
function propagator_taus end

"""
    tau_level(U::AbstractInteraction, τ::Real) -> Int

Index of time step `τ` in `propagator_taus(U)` (within relative tolerance `1e-12`).
Throws `ArgumentError` if `τ` is not one of the tabulated levels.
"""
function tau_level end

# Index of `τ` in `taus` (within relative tolerance `1e-12`), or `0` when absent (no `Union`).
@inline function find_tau_level(taus::AbstractVector{Float64}, τ::Float64)
    # bounds: `eachindex(taus)` stays in bounds of `taus`
    @inbounds for l in eachindex(taus)
        isapprox(taus[l], τ; rtol = 1.0e-12) && return l
    end
    return 0
end

"""
    pair_action_at_tau(U::AbstractInteraction, ...) -> Float64

Evaluate the pair action of a multi-`τ` prepared propagator `U` at any tabulated time step `τ`
without re-squaring.
"""
function pair_action_at_tau end

"""
    pair_action_derivative_at_tau(U::AbstractInteraction, ...) -> Float64

Evaluate the `τ`-derivative of a multi-`τ` prepared propagator `U` at any tabulated time step `τ`.
"""
function pair_action_derivative_at_tau end

"""
    has_strength_parameter(U::AbstractInteraction) -> Bool

Whether the parameter of `Parameter.Interaction` of `U` is its strength α, the scale of
[`ScaledInteraction`](@ref)`(U, α)` at α = 1: the weight is `ρ₀ (ρ/ρ₀)^α` of the pair propagator `ρ` of
`U`, which for a primitive pair potential is the potential αV. Every derivative with respect to the
parameter is then that of `ScaledInteraction(U, 1)`, one implementation for every such `U`
(`docs/derivations.md` §33). Declare it for an interaction without a coupling of its own
(a pair potential, or a pair propagator tabulated from one); an interaction with a natural
parameter (a rod length, a coupling) implements the derivatives itself. Default `false`.
"""
has_strength_parameter(::AbstractInteraction) = false
strength_family(U::AbstractInteraction) = ScaledInteraction(U, 1.0)

has_parameter_derivative(U::AbstractInteraction) = has_strength_parameter(U)

"""
    pair_action_parameter_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

Derivative ∂_θ ln[ρ(r, r′; τ)/ρ₀(r, r′; τ)] of [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) with
respect to the primary coupling parameter θ of `U` (e.g. `κ` for [`HarmonicInteraction`](@ref),
`g` for [`LiebLinigerInteraction`](@ref), `ln a = -2π/g0` for [`ContactPropagator`](@ref
PathIntegralMonteCarlo.ContactPropagator), `scale` for [`ScaledInteraction`](@ref)). Implemented together with
`has_parameter_derivative(U) = true`.
"""
pair_action_parameter_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) =
    has_strength_parameter(U) ? pair_action_parameter_derivative(strength_family(U), rr, rr′, dd, τ, λ) : 0.0

"""
    has_pair_action_mixed_derivative(U::AbstractInteraction) -> Bool

Whether `U` implements [`pair_action_mixed_derivative`](@ref PathIntegralMonteCarlo.pair_action_mixed_derivative),
enabling [`ParameterDerivative`](@ref) of [`ThermodynamicEnergy`](@ref). Default `false`.
"""
has_pair_action_mixed_derivative(U::AbstractInteraction) = has_strength_parameter(U) && has_pair_action_mixed_derivative(strength_family(U))

"""
    pair_action_mixed_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

Mixed derivative ∂_τ ∂_θ [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of the pair action with
respect to time step τ and coupling parameter θ, used by [`ParameterDerivative`](@ref) of
[`ThermodynamicEnergy`](@ref). Implemented together with
`has_pair_action_mixed_derivative(U) = true`.
"""
pair_action_mixed_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) =
    has_strength_parameter(U) ? pair_action_mixed_derivative(strength_family(U), rr, rr′, dd, τ, λ) : 0.0

"""
    pair_gradient_parameter_derivative(U::AbstractInteraction, rr) -> Float64

Derivative ∂_θ of [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient)`(U, rr)` for a primitive pair
potential under [`TakahashiImada`](@ref) or [`Chin`](@ref). Default `0.0`, for a gradient that does
not depend on the parameter. For a [`ScaledInteraction`](@ref) the parameter is the scale and the
derivative is the gradient of the inner interaction, so an inner interaction without a gradient
(`has_gradient` false) throws an `ArgumentError`.
"""
pair_gradient_parameter_derivative(U::AbstractInteraction, rr) =
    has_strength_parameter(U) && has_gradient(U) ? pair_gradient_parameter_derivative(strength_family(U), rr) : 0.0

# The derivative ∂_θ of `pair_gradient_vec`, from `pair_gradient_parameter_derivative` of an
# isotropic interaction and from `pair_value_and_gradient_vec_parameter_derivative` of an
# anisotropic one.
@inline pair_gradient_vec_parameter_derivative(U::AbstractInteraction, Δ::AbstractVector{Float64}, rr::Float64) =
    pair_gradient_vec_parameter_derivative(U, Δ, rr, Val(is_anisotropic(U)))
@inline pair_gradient_vec_parameter_derivative(U::AbstractInteraction, ::AbstractVector{Float64}, rr::Float64, ::Val{false}) =
    ScalarGradient(pair_gradient_parameter_derivative(U, rr))
@inline function pair_gradient_vec_parameter_derivative(U::AbstractInteraction, Δ::AbstractVector{Float64}, ::Float64, ::Val{true})
    if length(Δ) >= 3
        checkbounds(Δ, 1:3)
        # bounds: the check above
        _, gx, gy, gz = @inbounds pair_value_and_gradient_vec_parameter_derivative(U, Δ[1], Δ[2], Δ[3])
        return VectorGradient(gx, gy, gz)
    end
    checkbounds(Δ, 1:2)
    # bounds: the check above
    _, gx, gy, gz = @inbounds pair_value_and_gradient_vec_parameter_derivative(U, Δ[1], Δ[2], 0.0)
    return VectorGradient(gx, gy, gz)
end

"""
    interaction_self_energy_parameter_derivative(U::AbstractInteraction) -> Float64

Derivative ∂_θ of [`interaction_self_energy`](@ref PathIntegralMonteCarlo.interaction_self_energy)`(U)`.
Default `0.0`.
"""
interaction_self_energy_parameter_derivative(U::AbstractInteraction) =
    has_strength_parameter(U) ? interaction_self_energy_parameter_derivative(strength_family(U)) : 0.0

pair_hessian_parameter_derivative(U::AbstractInteraction, rr) =
    has_strength_parameter(U) && has_hessian(U) ? pair_hessian_parameter_derivative(strength_family(U), rr) : 0.0
"""
    has_pair_virial_parameter_derivative(U::AbstractInteraction) -> Bool

Whether `U` implements the parameter derivative of its virial contribution for
[`ParameterDerivative`](@ref)`(s, VirialEnergy(s); parameter = Parameter.Interaction)`:
[`pair_action_virial_parameter_derivative`](@ref PathIntegralMonteCarlo.pair_action_virial_parameter_derivative)
for an exact pair propagator with [`has_pair_action_virial`](@ref PathIntegralMonteCarlo.has_pair_action_virial),
or the pair-potential virial derivative otherwise. Declare `true` together with
[`has_pair_action_virial`](@ref PathIntegralMonteCarlo.has_pair_action_virial) and
[`has_parameter_derivative`](@ref PathIntegralMonteCarlo.has_parameter_derivative) on a user exact
propagator. Default `false` (or forwarded from `ScaledInteraction(U, 1)` when
[`has_strength_parameter`](@ref PathIntegralMonteCarlo.has_strength_parameter)`(U) = true`).
"""
has_pair_virial_parameter_derivative(U::AbstractInteraction) = has_strength_parameter(U) && has_pair_virial_parameter_derivative(strength_family(U))
pair_virial_parameter_derivative(U::AbstractInteraction, rr) =
    has_strength_parameter(U) && !has_pair_action_virial(U) ? pair_virial_parameter_derivative(strength_family(U), rr) : 0.0
"""
    pair_action_virial_parameter_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

Derivative ∂_θ [`pair_action_virial`](@ref PathIntegralMonteCarlo.pair_action_virial)`(U, rr, rr′, dd, τ, λ)`
with respect to the primary coupling parameter θ of `U` at fixed squared link geometry `(rr, rr′, dd)`,
time step `τ` and kinetic scale `λ`. Used by
[`ParameterDerivative`](@ref)`(s, VirialEnergy(s); parameter = Parameter.Interaction)` for an exact pair
propagator (`docs/derivations.md` §33). Returns `0.0` where the link has zero weight. Implemented together
with [`has_pair_virial_parameter_derivative`](@ref PathIntegralMonteCarlo.has_pair_virial_parameter_derivative)`(U) = true`.
"""
pair_action_virial_parameter_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) =
    has_strength_parameter(U) && has_pair_action_virial(U) ? pair_action_virial_parameter_derivative(strength_family(U), rr, rr′, dd, τ, λ) : 0.0
has_centroid_virial_parameter_derivative(U::AbstractInteraction) =
    has_pair_action_gradients_parameter_derivative(U) || has_strength_parameter(U) && has_centroid_virial_parameter_derivative(strength_family(U))
pair_value_and_gradient_parameter_derivative(U::AbstractInteraction, rr, τ, λ) =
    has_strength_parameter(U) && has_gradient(U) ? pair_value_and_gradient_parameter_derivative(strength_family(U), rr, τ, λ) : (0.0, 0.0)
"""
    pair_value_and_gradient_vec_parameter_derivative(U::AbstractInteraction, dx::Float64, dy::Float64, dz::Float64) -> NTuple{4, Float64}

Derivative ∂_θ of [`pair_value_and_gradient_vec`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec) with respect to
the interaction parameter θ, `(∂_θ V, ∂_θ ∂_x V, ∂_θ ∂_y V, ∂_θ ∂_z V)`. An anisotropic interaction with
`has_parameter_derivative(U) = true` implements it and declares
[`has_vector_gradient_parameter_derivative`](@ref PathIntegralMonteCarlo.has_vector_gradient_parameter_derivative)`(U) = true`;
[`ParameterDerivative`](@ref) and [`FreeEnergyDerivative`](@ref) with `Parameter.Interaction` under
[`TakahashiImada`](@ref) or [`Chin`](@ref) need it for the derivative of the total force and refuse an interaction
that does not.
"""
pair_value_and_gradient_vec_parameter_derivative(U::AbstractInteraction, dx::Float64, dy::Float64, dz::Float64) =
    has_strength_parameter(U) && has_vector_gradient(U) ? pair_value_and_gradient_vec_parameter_derivative(strength_family(U), dx, dy, dz) : (0.0, 0.0, 0.0, 0.0)
"""
    has_vector_gradient_parameter_derivative(U::AbstractInteraction) -> Bool

Whether an anisotropic interaction implements
[`pair_value_and_gradient_vec_parameter_derivative`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec_parameter_derivative).
Default `false`.
"""
has_vector_gradient_parameter_derivative(U::AbstractInteraction) =
    has_strength_parameter(U) && has_vector_gradient(U)
# The largest pair action over a time step τ that the shift of a cutoff subtracts, V(rmax) + (r - rmax) V′(rmax):
# near rmax the action is a small remainder of these terms and carries their rounding.
cutoff_action_scale(::AbstractInteraction, ::Float64) = 0.0

"""
    repulsion_order(U) -> Float64

Leading short-distance power `p ≥ 0` of an isotropic repulsive divergence `+c / r^p` (`c > 0`) as
`r → 0` for an [`AbstractInteraction`](@ref) or [`AbstractPairPotential`](@ref), used by
[`InteractionSum`](@ref) to determine whether a repulsive term bounds an attractive singularity
in [`has_unbounded_attraction`](@ref PathIntegralMonteCarlo.has_unbounded_attraction):

- `Inf` for any interaction with a hard core ([`core_radius`](@ref PathIntegralMonteCarlo.core_radius)`(U) > 0`),
  which excludes `r < a` completely and bounds every singularity at `r = 0`;
- `p > 0` for a pair potential diverging isotropically as `+c / r^p` at contact (for instance
  `1.0` for [`EwaldCoulomb`](@ref PathIntegralMonteCarlo.EwaldCoulomb), `12.0` for a Lennard-Jones
  `r⁻¹²` core);
- `0.0` (the default without a hard core) for potentials finite at contact, interactions with an
  attractive channel at coincidence, or exact propagators whose weight vanishes only algebraically.
"""
repulsion_order(U::AbstractInteraction) = core_radius(U) > 0.0 ? Inf : 0.0

"""
    attraction_order(U) -> Float64

Leading short-distance power `p ≥ 0` of an attractive singularity `-c / r^p` (`c > 0`) along any
direction as `r → 0` for an [`AbstractInteraction`](@ref) or [`AbstractPairPotential`](@ref), used
by [`has_unbounded_attraction`](@ref PathIntegralMonteCarlo.has_unbounded_attraction) and
[`InteractionSum`](@ref) (for instance `3.0` for coreless [`EwaldDipolar`](@ref PathIntegralMonteCarlo.EwaldDipolar),
whose head-to-tail channel behaves as `-2D / r³`). Default `0.0` (bounded below at contact).
"""
attraction_order(::AbstractInteraction) = 0.0

"""
    has_unbounded_attraction(U::AbstractInteraction) -> Bool

Whether the pair potential has an attractive channel without a lower bound at coincidence, so that
the primitive weight exp(-τU) of a collapsing pair is not normalisable (an aligned dipole pair,
-2D/r³). Only the force term of a fourth-order action bounds it: |F|² ~ 1/r⁸ makes the weight vanish
at coincidence. [`Primitive`](@ref) therefore refuses such an interaction, and [`Chin`](@ref) refuses it for an α at
which a slice has no force term (docs/derivations.md §17). For an [`InteractionSum`](@ref), a hard core
([`core_radius`](@ref PathIntegralMonteCarlo.core_radius)` > 0`) or a term whose
[`repulsion_order`](@ref PathIntegralMonteCarlo.repulsion_order) strictly exceeds the largest
[`attraction_order`](@ref PathIntegralMonteCarlo.attraction_order) of the terms bounds the attraction at
coincidence so the sum is accepted without a force term. Default `attraction_order(U) > 0.0`.
"""
has_unbounded_attraction(U::AbstractInteraction) = attraction_order(U) > 0.0
# Whether the energy of `U` falls faster than linearly in the particle number, so that no chemical potential bounds the
# grand-canonical sum over N.
needs_fixed_particle_number(::AbstractInteraction) = false
has_linear_parameter_derivative(U::AbstractInteraction) = has_strength_parameter(U) && has_linear_parameter_derivative(strength_family(U))
# the base interaction and the factor with ∂_θ of the pair action of `U` equal to the factor times the pair action of the base
derivative_interaction(U::AbstractInteraction) = (U, 1.0)

"""
    bead_term(U::AbstractInteraction, rr) -> Float64

The term of one bead pair at squared minimum-image separation `rr`, for an interaction with
`has_bead_terms(U) = true`, such as V(r) of a primitive pair potential. See
[`has_bead_terms`](@ref PathIntegralMonteCarlo.has_bead_terms).
"""
function bead_term end

"""
    bead_pair_action(U::AbstractInteraction, g, g′, τ) -> Float64

[`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of a link from the [`bead_term`](@ref PathIntegralMonteCarlo.bead_term)s
`g` and `g′` of its two ends, for an interaction with `has_bead_terms(U) = true`.
"""
function bead_pair_action end

"""
    bead_pair_action_derivative(U::AbstractInteraction, g, g′, τ) -> Float64

[`pair_action_derivative`](@ref PathIntegralMonteCarlo.pair_action_derivative) of a link from the
[`bead_term`](@ref PathIntegralMonteCarlo.bead_term)s `g` and `g′` of its two ends, for an interaction with
`has_bead_terms(U) = true`.
"""
function bead_pair_action_derivative end

"""
    pair_virial(U::AbstractInteraction, rr) -> Float64

U(r) + r·∇U(r)/2 at |r|² = `rr` for a pair potential U. Implemented together with
`has_virial(U) = true`.
"""
function pair_virial end

"""
    pair_action_virial(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> Float64

The pair-link contribution to [`VirialEnergy`](@ref), for a link of the relative coordinate
with squared lengths `rr`, `rr′` and `dd`. Implement this for an exact pair propagator when
its virial contribution depends on the whole link rather than a single-slice pair separation.
Declare `has_pair_action_virial(U) = true` and `has_virial(U) = true`.
"""
function pair_action_virial end

"""
    pair_action_gradients(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> NTuple{3, Float64}

Spatial gradient coefficients `(A, B, C)` of `u = pair_action(U, rr, rr′, dd, τ, λ)` for a
rotation-invariant exact pair propagator on a relative link from `r` to `r′` with
`|r|² = rr`, `|r′|² = rr′` and `|r - r′|² = dd`, such that

    ∇ᵣ u = A r + C r′,    ∇ᵣ′ u = B r′ + C r.

Used by [`CentroidVirialEnergy`](@ref) (and [`VirialEnergy`](@ref) via
`r·∇ᵣ u + r′·∇ᵣ′ u = A rr + B rr′ + C (rr + rr′ - dd)`). Implement together with
`has_pair_action_gradients(U) = true`.
"""
function pair_action_gradients end

"""
    pair_gradient(U::AbstractInteraction, rr) -> Float64

U′(r)/r at |r|² = `rr` for a pair potential U, so that its gradient is
∇U(r) = `pair_gradient(U, rr)`·r. The [`TakahashiImada`](@ref) action builds the total
force on every particle from it. Implemented together with `has_gradient(U) = true` by an
interaction whose `pair_action` is the primitive approximation -τ/2 (U(r) + U(r′)).
"""
function pair_gradient end

"""
    PairGradient

The gradient ∇U of a pair potential at one separation, as [`pair_gradient_vec`](@ref
PathIntegralMonteCarlo.pair_gradient_vec) returns it: `ScalarGradient(u)` for an isotropic
interaction, whose gradient `u Δ` lies along the separation `Δ`, and
`VectorGradient(x, y, z)` for an anisotropic one. `gradient_component(g, Δ, d)` is its
component `d` along the axes. The two types keep the force loops of the actions free of a
vector buffer, and of a branch on the kind of interaction.
"""
abstract type PairGradient end
struct ScalarGradient <: PairGradient
    u::Float64
end
struct VectorGradient <: PairGradient
    x::Float64
    y::Float64
    z::Float64
end

Base.@propagate_inbounds gradient_component(g::ScalarGradient, Δ::AbstractVector{Float64}, d::Int) = g.u * Δ[d]
@inline gradient_component(g::VectorGradient, ::AbstractVector{Float64}, d::Int) = d == 1 ? g.x : d == 2 ? g.y : g.z

# The product g ⋅ (F_p - F_q) of a pair gradient with the difference of the forces of its two
# beads. The scalar gradient is the factor of Δ, which it multiplies once after the sum.
Base.@propagate_inbounds function gradient_force_difference(g::ScalarGradient, Δ::AbstractVector{Float64}, F::AbstractMatrix{Float64}, p::Int, q::Int, dim::Int)
    rF = 0.0
    for d in 1:dim
        rF += Δ[d] * (F[d, p] - F[d, q])
    end
    return g.u * rF
end
Base.@propagate_inbounds function gradient_force_difference(g::VectorGradient, Δ::AbstractVector{Float64}, F::AbstractMatrix{Float64}, p::Int, q::Int, dim::Int)
    total = 0.0
    for d in 1:dim
        total += gradient_component(g, Δ, d) * (F[d, p] - F[d, q])
    end
    return total
end

# The gradient of a pair that is absent, of the type `pair_gradient_vec` returns for `U`.
@inline zero_gradient(U::AbstractInteraction) = zero_gradient(Val(is_anisotropic(U)))
@inline zero_gradient(::Val{false}) = ScalarGradient(0.0)
@inline zero_gradient(::Val{true}) = VectorGradient(0.0, 0.0, 0.0)

"""
    pair_gradient_vec(U::AbstractInteraction, Δ, rr) -> PairGradient

The gradient ∇U(Δ) of the pair potential at the minimum-image separation `Δ`, with
`rr = Δ·Δ`. This is the one gradient that the total force of the [`TakahashiImada`](@ref) and
[`Chin`](@ref) actions is built from, so that an interaction needs no other function for
them. An isotropic interaction provides it from [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient), as
`pair_gradient(U, rr) Δ`, in any dimension. An anisotropic interaction
([`is_anisotropic`](@ref PathIntegralMonteCarlo.is_anisotropic), `dim = 3`) provides it from
[`pair_value_and_gradient_vec`](@ref PathIntegralMonteCarlo.pair_value_and_gradient_vec), whose gradient need not
point along `Δ`. The force on the first particle of a pair is the gradient and that on the
second is its negative, and a bead that moves changes the force on the others by the gradient at the
separation of the other from it: the potential is therefore assumed even, U(-Δ) = U(Δ) and
∇U(-Δ) = -∇U(Δ), which an isotropic potential is by construction and which the construction of a
[`System`](@ref) checks at one separation for an anisotropic one. Not to be extended: implement
`pair_gradient` or `pair_value_and_gradient_vec`.
"""
@inline pair_gradient_vec(U::AbstractInteraction, Δ::AbstractVector{Float64}, rr::Float64) =
    pair_gradient_vec(U, Δ, rr, Val(is_anisotropic(U)))
@inline pair_gradient_vec(U::AbstractInteraction, ::AbstractVector{Float64}, rr::Float64, ::Val{false}) =
    ScalarGradient(pair_gradient(U, rr))
@inline function pair_gradient_vec(U::AbstractInteraction, Δ::AbstractVector{Float64}, ::Float64, ::Val{true})
    if length(Δ) >= 3
        checkbounds(Δ, 1:3)
        # bounds: the check above
        _, gx, gy, gz = @inbounds pair_value_and_gradient_vec(U, Δ[1], Δ[2], Δ[3])
        return VectorGradient(gx, gy, gz)
    end
    checkbounds(Δ, 1:2)
    # bounds: the check above
    _, gx, gy, gz = @inbounds pair_value_and_gradient_vec(U, Δ[1], Δ[2], 0.0)
    return VectorGradient(gx, gy, gz)
end

"""
    pair_hessian(U::AbstractInteraction, rr) -> Float64

U″(r) at |r|² = `rr` for a pair potential U: the Hessian of U(r) acts on the separation as
∇∇U(r)·r = `pair_hessian(U, rr)`·r, so that r·∇∇U(r)·w = `pair_hessian(U, rr)` (r·w) for any
vector w. [`VirialEnergy`](@ref) under the [`TakahashiImada`](@ref) action with a pair
potential builds from it the derivative of the squared total force along the scaling of the
coordinates. Implemented together with `has_hessian(U) = true` by an interaction that
implements [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient).
"""
function pair_hessian end

"""Whether particles interact at all; only [`NoInteraction`](@ref) returns `false`."""
interacting(::AbstractInteraction) = true

"""
    interaction_range(U::AbstractInteraction) -> Float64

A separation R such that the pair action and its derivative are exactly zero for a link
with |r| > R or |r′| > R, so the moves may skip particle pairs whose worldlines are farther
apart. Either end suffices because the bounds cover the beads of a worldline but not the bead
its last link reaches on the next particle of the permutation. The one exception is a link
whose other end lies at a separation s ≤ R at which every link starting there has action
`-Inf` (a hard core): such a link may stay `-Inf`. A move must see every such overlap, and
the link that starts at the overlapping pair of beads is within range, so pruning does not
skip it.
A primitive pair potential of finite range does not satisfy the contract (its link action
is nonzero while one end is in range) and keeps the default `Inf`, which disables pruning.
A finite range must lie below L/2, so that the minimum image of a pair inside the range is
unique; [`System`](@ref) throws an `ArgumentError` otherwise.
"""
interaction_range(::AbstractInteraction) = Inf

# The separation beyond which the pair potential vanishes, which `System` requires below L/2
# so that the minimum image of a pair inside it is unique. It is the interaction range,
# unless that range is infinite only because a one-dimensional core forbids crossing at any
# separation.
potential_range(U::AbstractInteraction) = interaction_range(U)

# Finite interaction cutoff on a single time slice: exact zero beyond this distance. Differs
# from `interaction_range` for finite-range primitive pair potentials (`U.rmax`), whose link
# action stays nonzero when only one end is within `rmax`.
pair_cutoff(U::AbstractInteraction) = interaction_range(U)

"""
    has_pair_action_virial(U::AbstractInteraction) -> Bool

Whether `U` implements [`pair_action_virial`](@ref), the link contribution used by
[`VirialEnergy`](@ref) for an exact pair propagator. Default `false`.
"""
has_pair_action_virial(::AbstractInteraction) = false

"""
    has_pair_action_gradients(U::AbstractInteraction) -> Bool

Whether `U` implements [`pair_action_gradients`](@ref PathIntegralMonteCarlo.pair_action_gradients), the
spatial gradient coefficients of the link action used by [`CentroidVirialEnergy`](@ref) for
an exact pair propagator. Default `false`.
"""
has_pair_action_gradients(::AbstractInteraction) = false

@inline function pair_action_derivative_and_gradients(U::AbstractInteraction, rr, rr′, dd, τ, λ)
    du = pair_action_derivative(U, rr, rr′, dd, τ, λ)
    A, B, C = pair_action_gradients(U, rr, rr′, dd, τ, λ)
    return du, A, B, C
end

"""
    has_pair_action_gradients_parameter_derivative(U::AbstractInteraction) -> Bool

Whether the exact pair propagator `U` implements
[`pair_action_derivative_and_gradients_parameter_derivative`](@ref PathIntegralMonteCarlo.pair_action_derivative_and_gradients_parameter_derivative),
which [`ParameterDerivative`](@ref) of [`CentroidVirialEnergy`](@ref) with `Parameter.Interaction` then uses. Declare it
together with [`has_pair_action_gradients`](@ref PathIntegralMonteCarlo.has_pair_action_gradients) and
[`has_parameter_derivative`](@ref PathIntegralMonteCarlo.has_parameter_derivative). Default `false`.
"""
has_pair_action_gradients_parameter_derivative(::AbstractInteraction) = false

"""
    pair_action_derivative_and_gradients_parameter_derivative(U::AbstractInteraction, rr, rr′, dd, τ, λ) -> NTuple{4, Float64}

The derivatives ∂_θ(∂_τu, A, B, C) with respect to the parameter θ of `Parameter.Interaction` of the four link
coefficients of the centroid virial of an exact pair propagator, at fixed squared radii `rr`, `rr′`, squared link
length `dd`, `τ` and `λ`: ∂_τu = [`pair_action_derivative`](@ref PathIntegralMonteCarlo.pair_action_derivative) and
(A, B, C) = [`pair_action_gradients`](@ref PathIntegralMonteCarlo.pair_action_gradients), with
∇_r u = A r + C r′ and ∇_r′ u = B r′ + C r. The first entry is
[`pair_action_mixed_derivative`](@ref PathIntegralMonteCarlo.pair_action_mixed_derivative). Every entry is the derivative
of the value the corresponding function returns, including where it is held constant, and all are zero where the link
has zero weight. The link term of the centroid virial, -∂_τu - (A r·δr + B r′·δr′ + C(r′·δr + r·δr′))/(2τ), is linear
in them at fixed geometry (`docs/derivations.md` §33). Implemented together with
[`has_pair_action_gradients_parameter_derivative`](@ref PathIntegralMonteCarlo.has_pair_action_gradients_parameter_derivative)`(U) = true`.
"""
function pair_action_derivative_and_gradients_parameter_derivative end

# Maximum allowed weighted discontinuity of a tabulated pair action at its outer cutoff rmax
# for virial estimators (which integrate by parts and would otherwise omit a boundary delta).
const VIRIAL_BOUNDARY_TOL = 1.0e-3

# The largest weighted jump of a tabulated pair action at its outer cutoff rmax, which
# VirialEnergy and CentroidVirialEnergy require below VIRIAL_BOUNDARY_TOL: a table that does not
# vanish continuously there leaves a boundary term out of the integration by parts.
virial_boundary_jump(::AbstractInteraction) = 0.0

# a/√(2λτ) of a hard core of radius a that moves with its parameter and on which the weight
# jumps (F(a⁺) > 0), zero for every other interaction. The derivative of ln Z then has the surface term of the moving
# core, which no configuration carries; its size relative to the estimator grows as (a/√(2λτ))^3.5 (docs/derivations.md §33).
moving_core_ratio(::AbstractInteraction) = 0.0

# The largest `moving_core_ratio` for which the parameter derivatives are offered: there the surface term is below
# 10⁻⁶ of the estimator, for two particles at any τ, grid and rmax measured (docs/derivations.md §33).
const MOVING_CORE_LIMIT = 0.02

# Largest a/√(2λτ) of any term whose hard core carries a jump in the weight (F(a⁺) > 0), under
# box scaling L → sL (where a/L moves even when the interaction is scaled or part of a sum).
box_moving_core_ratio(U::AbstractInteraction) = moving_core_ratio(U)

# Whether `U` has a positive-measure configuration region of exact zero pair weight
# (`pair_action == -Inf`), such as a finite hard core (`core_radius(U) > 0`) or a 1D
# impenetrable contact barrier (`HardRodInteraction` with any a >= 0, 1D `InverseSquarePropagator`).
has_impenetrable_core(U::AbstractInteraction) = core_radius(U) > 0.0

# Whether the interaction is a ScaledInteraction at scale 0 of an interaction with an impenetrable
# region, where the derivative with respect to the scale is undefined.
scaled_away_core(::AbstractInteraction) = false

# Whether second-order correlators of the parameter derivative (`FidelitySusceptibility`,
# `OperatorITCF(ParameterOperator)`) have finite variance: false when adjacent link derivatives
# diverge at contact so that E[(d_link[j-1] * d_link[j])^2] = +Inf, as for `HardRodInteraction`'s
# rod-length derivative (docs/derivations.md §46).
has_finite_correlator_variance(::AbstractInteraction) = true

"""
    has_virial(U::AbstractInteraction) -> Bool

Whether `U` implements either [`pair_virial`](@ref) for a primitive pair potential or
[`pair_action_virial`](@ref) for an exact pair propagator, as required by
[`VirialEnergy`](@ref).
Default `false`.
"""
has_virial(::AbstractInteraction) = false

"""
    is_exact_propagator(U::AbstractInteraction) -> Bool

Whether [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) of `U` is the logarithm of the exact relative
propagator of two particles over one time step, so that the pair-product weight is exact for
the kinetic and the pair term of two particles. Such a pair action is a function of one path
of the relative coordinate from r on slice j to r′ on slice j+1, which
[`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry) then reads from the links of the two particles,
and it is symmetric under exchanging `rr` and `rr′` (a propagator is symmetric under
reversing its path). A [`System`](@ref) with an exact propagator needs a box of side
L ≥ 8√σ, σ = 2λτ, where the images that reading leaves out weigh below e⁻⁸ per link, and the
pair term needs no correction under the [`TakahashiImada`](@ref) action. A pair potential in
the primitive approximation, with the link action -τ/2 (U(r) + U(r′)), is not one: it is a
function of the separations on each slice, and its correction is the squared total force on
every particle, which the action forms from [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient). Read on the
prepared interaction ([`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction)) only, so a
specification that prepares into an exact propagator does not declare it. Default `false`.
"""
is_exact_propagator(::AbstractInteraction) = false

# Opt-in fast path: whether a link whose endpoints satisfy `rr > R^2 || rr′ > R^2` (with
# `R = interaction_range(U)`) is guaranteed to have exact zero pair action and derivatives
# (no hard core to check on the nearer end and no primitive bead term that remains non-zero).
# Defaults to `false` so custom `AbstractInteraction` subtypes with cores encoded via
# `pair_action == -Inf` are never skipped.
@inline link_zero_beyond_range(::AbstractInteraction) = false

"""
    has_gradient(U::AbstractInteraction) -> Bool

Whether `U` is a pair potential that implements [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient),
as the [`TakahashiImada`](@ref) action requires of an interaction that is not an
[`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator). Default `false`.
"""
has_gradient(::AbstractInteraction) = false

"""
    has_force_gradient(U::AbstractInteraction) -> Bool

Whether `U` provides [`pair_gradient_vec`](@ref PathIntegralMonteCarlo.pair_gradient_vec), as the
[`TakahashiImada`](@ref) and [`Chin`](@ref) actions require of an interaction that is not an
[`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator): `has_gradient(U)` for an isotropic
interaction and `has_vector_gradient(U)` for an anisotropic one.
"""
has_force_gradient(U::AbstractInteraction) = is_anisotropic(U) ? has_vector_gradient(U) : has_gradient(U)

"""
    has_hessian(U::AbstractInteraction) -> Bool

Whether `U` is a pair potential that implements [`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian), as
[`VirialEnergy`](@ref) requires of an interaction that is not an
[`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator) under the [`TakahashiImada`](@ref)
action. Default `false`.
"""
has_hessian(::AbstractInteraction) = false

"""
    prepare_interaction(U::AbstractInteraction, dim, τ, λ) -> AbstractInteraction
    prepare_interaction(U::AbstractInteraction, dim, τ, λ, cell::Box) -> AbstractInteraction

The prepared interaction a [`System`](@ref) of dimension `dim`, time step `τ`, kinetic scale
`λ` and simulation cell `cell` evaluates for `U`, or an `ArgumentError`
if `U` cannot describe that system. Called once by the `System` constructor, which stores the
result and reads every other method of the interaction interface on it. The default returns `U`,
and the form with a cell falls back to the one without for cell-independent interactions.
A specification returns a value of another type, which implements the interface; a prepared value
returns itself for the system it was prepared for, so preparing is idempotent. Preparing once and
passing the result to several systems shares one immutable setup product between chains.
"""
prepare_interaction(U::AbstractInteraction, ::Int, ::Float64, ::Float64) = U
prepare_interaction(U::AbstractInteraction, dim::Int, τ::Float64, λ::Float64, ::Box) =
    prepare_interaction(U, dim, τ, λ)

# The closest approach of the relative coordinate of a pair, inside which every link has zero
# weight: the radius of a hard core, as for a pair potential (`core_radius`), and 0 for point
# particles.
core_radius(::AbstractInteraction) = 0.0

"""
    link_geometry(U::AbstractInteraction, a, a′, b, b′, δ, L) -> Tuple

The arguments of [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) for one pair link in the periodic box
of side `L`: particle A goes a → a′ and particle B goes b → b′ over one time step, with A
displaced by `δ` (a vector, or zeros). Let r and r′ be the minimum images of a + δ - b and
a′ + δ - b′.

For an exact propagator ([`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)) the three numbers
describe one relative link, the dominant term of the two-particle weight: its displacement
is D = Δa - Δb, with Δa and Δb the minimum-image links of the two particles, which the free
weights of the links select. The end nearer to contact keeps its minimum image and the other
end is reached from it by D, so the link is read against the contact image nearest to it.
It returns those squared ends and dd = |D|². Where D equals r′ - r, the common case, these
are |r|², |r′|² and |r′ - r|² with no rounding beyond the minimum images; for a propagator of
finite range they are also returned for a link with an end beyond the range, whose action is
zero (or `-Inf` from a core at the other end) in either reading. Where they differ by
a box length the relative coordinate passes the antipode in a way the per-slice images do
not show: two particles that move apart past the antipode are read on one side of contact,
not through it. The reading is unchanged by exchanging the particles and, for a pair action
symmetric in `rr` and `rr′`, by reversing the link. In one dimension it is continuous; in
d ≥ 2 it jumps where |r| = |r′| and D differs from r′ - r, by at most the weight of the
contact image left out, and not at all for a propagator of range below L/2.

The terms the reading leaves out, the other images of the two links and of contact, carry a
weight below exp(-L²/(8σ)) per link, with σ = 2λτ, relative to the free weight of a link of
zero length (`docs/derivations.md` §1): below e⁻⁸ = 3.4·10⁻⁴ for L ≥ 8√σ, which
[`System`](@ref) requires of an exact propagator, and below 2·10⁻⁸ for L ≥ 12√σ.

For a primitive pair potential r and r′ are the minimum images, the separations at which the
periodic potential is evaluated, and dd = |Δ|² with Δ the minimum image of r′ - r.

For an [`InteractionSum`](@ref) the reading is `(rr, rr′, dd, ss, ss′)`: the three numbers of the
sum read as above, and the squared minimum images ss = |r|², ss′ = |r′|² of the two ends, so
that each term is read with the convention it has on its own (`link_reading`).
"""
@inline function link_geometry(
        U::AbstractInteraction, a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        b::AbstractVector{Float64}, b′::AbstractVector{Float64}, δ, cell::Box,
    )
    path = is_exact_propagator(U)
    if vector_link(U)
        shared_axis(a, a′, b, b′)
        v, v′ = end_vectors(U, a, a′, b, b′, δ, cell)
        rx, ry, rz = v
        rx′, ry′, rz′ = v′
        rr = (rx * rx + ry * ry) + rz * rz
        rr′ = (rx′ * rx′ + ry′ * ry′) + rz′ * rz′
        Δx, Δy, Δz = rx′ - rx, ry′ - ry, rz′ - rz
        if !path
            abs(Δx) > cell.length[1] / 2 && (Δx -= copysign(cell.fold[1], Δx))
            abs(Δy) > cell.length[2] / 2 && (Δy -= copysign(cell.fold[2], Δy))
            abs(Δz) > cell.length[3] / 2 && (Δz -= copysign(cell.fold[3], Δz))
        end
        dd = (Δx * Δx + Δy * Δy) + Δz * Δz
    else
        rr, rr′, dd = 0.0, 0.0, 0.0
        δ isa NoShift || checkbounds(δ, eachindex(a))
        # bounds: shared_axis checks that the four points share their axes, and δ covers them
        @inbounds for d in shared_axis(a, a′, b, b′)
            fold, invL = cell.fold[d], cell.inverse[d]
            r = min_image_axis(a[d] + δ[d] - b[d], fold, invL)
            r′ = min_image_axis(a′[d] + δ[d] - b′[d], fold, invL)
            Δ = r′ - r
            # |r|, |r′| ≤ L_d/2 on periodic axes, so |Δ| ≤ L_d and one period brings it back within L_d/2
            !path && abs(Δ) > cell.length[d] / 2 && (Δ -= copysign(fold, Δ))
            rr += r^2
            rr′ += r′^2
            dd += Δ^2
        end
        v, v′ = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    end
    path || return link_reading(U, (rr, rr′, dd), rr, rr′, v, v′)
    # With an end beyond a finite range R the action is zero, or -Inf from a core at the other
    # end, in this reading and in the joint one alike: the joint reading keeps the nearer end
    # and moves the other only farther.
    R = interaction_range(U)
    (rr > R^2 || rr′ > R^2) && return link_reading(U, (rr, rr′, dd), rr, rr′, v, v′)
    jl = joint_link(a, a′, b, b′, δ, cell, R, rr, rr′, dd)
    if has_exact_anisotropic(U) && (jl[1] != rr || jl[2] != rr′)
        v, v′ = joint_end_vectors(a, a′, b, b′, cell, rr, rr′, v, v′)
    end
    return link_reading(U, jl, rr, rr′, v, v′)
end

@inline link_geometry(
    U::AbstractInteraction, a::AbstractVector{Float64}, a′::AbstractVector{Float64},
    b::AbstractVector{Float64}, b′::AbstractVector{Float64}, δ, L::Float64,
) = link_geometry(U, a, a′, b, b′, δ, Box(Periodic(L); dim = length(a)))

# The minimum-image separation vectors of the two ends of a link, which the reading of a `vector_link` interaction
# carries (zeros, unread, for any other). Supports both dim == 2 (z = 0) and dim == 3.
@inline function end_vectors(U::AbstractInteraction, a, a′, b, b′, δ, cell::Box)
    vector_link(U) || return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    d = max(length(a), 2)
    checkbounds(a, 1:d)
    checkbounds(a′, 1:d)
    checkbounds(b, 1:d)
    checkbounds(b′, 1:d)
    δ isa NoShift || checkbounds(δ, 1:d)
    # bounds: d >= 2 and a, a′, b, b′, and δ (when present) cover 1:d (checked above)
    @inbounds begin
        sx = δ isa NoShift ? 0.0 : δ[1]
        sy = δ isa NoShift ? 0.0 : δ[2]
        vx = min_image(a[1] + sx - b[1], cell, 1)
        vy = min_image(a[2] + sy - b[2], cell, 2)
        vx′ = min_image(a′[1] + sx - b′[1], cell, 1)
        vy′ = min_image(a′[2] + sy - b′[2], cell, 2)
        if d >= 3
            sz = δ isa NoShift ? 0.0 : δ[3]
            vz = min_image(a[3] + sz - b[3], cell, 3)
            vz′ = min_image(a′[3] + sz - b′[3], cell, 3)
        else
            vz, vz′ = 0.0, 0.0
        end
    end
    return (vx, vy, vz), (vx′, vy′, vz′)
end

# Joint relative end vectors when an exact anisotropic propagator's link crosses the antipode,
# given the already-computed minimum-image end vectors `(v, v′)`.
@inline function joint_end_vectors(
        a, a′, b, b′, cell::Box, rr::Float64, rr′::Float64,
        v::NTuple{3, Float64}, v′::NTuple{3, Float64},
    )
    d = max(length(a), 2)
    checkbounds(a, 1:d)
    checkbounds(a′, 1:d)
    checkbounds(b, 1:d)
    checkbounds(b′, 1:d)
    rx, ry, rz = v
    rx′, ry′, rz′ = v′
    use_r = rr <= rr′
    # bounds: d >= 2 and a, a′, b, b′ cover 1:d (checked above)
    @inbounds begin
        Dx = relative_displacement(a′[1] - a[1], b′[1] - b[1], cell, 1)
        Dy = relative_displacement(a′[2] - a[2], b′[2] - b[2], cell, 2)
        if use_r
            rx′, ry′ = rx + Dx, ry + Dy
        else
            rx, ry = rx′ - Dx, ry′ - Dy
        end
        if d >= 3
            Dz = relative_displacement(a′[3] - a[3], b′[3] - b[3], cell, 3)
            if use_r
                rz′ = rz + Dz
            else
                rz = rz′ - Dz
            end
        end
    end
    return (rx, ry, rz), (rx′, ry′, rz′)
end

# The reading of a link that the evaluation of `U` takes, from the reading `link` of `link_geometry` and the squared
# minimum images ss, ss′ of its two ends: `link` itself, except for an `InteractionSum`, whose terms read it each
# with their own convention (`term_link`).
@inline link_reading(::AbstractInteraction, link::NTuple{3, Float64}, ::Float64, ::Float64) = link

# The reading `(rr, rr′, dd)` of a link for the term `t` of an interaction from the reading of the interaction: the
# joint reading for an exact propagator and the minimum images of the ends for a pair potential. A pair potential
# reads only its two ends, -τ/2 (U(r) + U(r′)), as the slice weights of `Chin` assume of it, so the dd it is handed,
# that of the joint reading, does not enter its action.
@inline term_link(::AbstractInteraction, link::NTuple{3, Float64}) = link
@inline term_link(t::AbstractInteraction, link::NTuple{5, Float64}) =
    is_exact_propagator(t) ? (link[1], link[2], link[3]) : (link[4], link[5], link[3])
# (an anisotropic term reads the vectors of the reading instead, `term_link_action`)
@inline term_link(t::AbstractInteraction, link::NTuple{11, Float64}) =
    is_exact_propagator(t) ? (link[1], link[2], link[3]) : (link[4], link[5], link[3])

# Link geometry for link j (1 ≤ j < M) of two worldlines whose per-slice minimum-image
# separations `(sx, sy, sz)` and squared norms `rr_buf` were computed by
# `worldline_separations!`. Matches `link_geometry` bit for bit.
Base.@propagate_inbounds @inline function worldline_link_geometry(
        U::AbstractInteraction, sx::AbstractVector{Float64}, sy::AbstractVector{Float64}, sz::AbstractVector{Float64},
        rr_buf::AbstractVector{Float64}, a::AbstractArray{Float64, 3}, ca::Int, b::AbstractArray{Float64, 3}, cb::Int,
        j::Int, cell::Box, ::Val{D},
    ) where {D}
    path = is_exact_propagator(U)
    j′ = j + 1
    rr = rr_buf[j]
    rr′ = rr_buf[j′]
    if path
        R = interaction_range(U)
        # Beyond a finite range, pair_action and pair_action_derivative depend only on rr and rr′
        # (core check + beyond_table -> 0.0), so dd is unused and joint_link is skipped.
        (rr > R^2 || rr′ > R^2) && return link_reading(U, (rr, rr′, 0.0), rr, rr′, worldline_end_vectors(U, sx, sy, sz, j, Val(D))...)
    end
    fx, fy, fz = cell.fold
    hx, hy, hz = cell.length[1] / 2, cell.length[2] / 2, cell.length[3] / 2
    if D == 3
        Δx = sx[j′] - sx[j]
        Δy = sy[j′] - sy[j]
        Δz = sz[j′] - sz[j]
        if !path
            abs(Δx) > hx && (Δx -= copysign(fx, Δx))
            abs(Δy) > hy && (Δy -= copysign(fy, Δy))
            abs(Δz) > hz && (Δz -= copysign(fz, Δz))
        end
        dd = (Δx * Δx + Δy * Δy) + Δz * Δz
    elseif D == 2
        Δx = sx[j′] - sx[j]
        Δy = sy[j′] - sy[j]
        if !path
            abs(Δx) > hx && (Δx -= copysign(fx, Δx))
            abs(Δy) > hy && (Δy -= copysign(fy, Δy))
        end
        dd = Δx * Δx + Δy * Δy
    else
        Δx = sx[j′] - sx[j]
        if !path
            abs(Δx) > hx && (Δx -= copysign(fx, Δx))
        end
        dd = Δx * Δx
    end
    path || return link_reading(U, (rr, rr′, dd), rr, rr′, worldline_end_vectors(U, sx, sy, sz, j, Val(D))...)
    va, va′ = view(a, :, j, ca), view(a, :, j′, ca)
    vb, vb′ = view(b, :, j, cb), view(b, :, j′, cb)
    link = joint_link(va, va′, vb, vb′, NoShift(), cell, interaction_range(U), rr, rr′, dd)
    v, v′ = worldline_end_vectors(U, sx, sy, sz, j, Val(D))
    if has_exact_anisotropic(U) && (link[1] != rr || link[2] != rr′)
        v, v′ = joint_end_vectors(va, va′, vb, vb′, cell, rr, rr′, v, v′)
    end
    return link_reading(U, link, rr, rr′, v, v′)
end

# the separation vectors of slices j and j + 1 from those of `worldline_separations!`, as `end_vectors`
Base.@propagate_inbounds @inline function worldline_end_vectors(U::AbstractInteraction, sx, sy, sz, j::Int, ::Val{D}) where {D}
    vector_link(U) || return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    if D >= 3
        return (sx[j], sy[j], sz[j]), (sx[j + 1], sy[j + 1], sz[j + 1])
    end
    return (sx[j], sy[j], 0.0), (sx[j + 1], sy[j + 1], 0.0)
end

# The relative link of displacement D = Δa - Δb, from the end nearer to contact at its
# minimum image, given the reading (rr, rr′, dd) from the minimum images r, r′ of the
# separation on the two slices, which it is wherever D = r′ - r. Inlined, so that the views
# of the caller are not passed through a call.
@inline function joint_link(a, a′, b, b′, δ, cell::Box, R::Float64, rr::Float64, rr′::Float64, dd::Float64)
    δ isa NoShift || checkbounds(δ, eachindex(a))
    # D differs from r′ - r by L_d, so |D| ≥ L_d - |r′ - r| ≥ L_d - 2R along that axis within the
    # range, and |D| is at most the sum of the two displacements: below, D = r′ - r.
    if isfinite(R)
        possible = false
        # bounds: shared_axis checks that the four points share their axes
        @inbounds for d in shared_axis(a, a′, b, b′)
            possible |= abs(a′[d] - a[d]) + abs(b′[d] - b[d]) >= cell.length[d] - 2R
        end
        possible || return rr, rr′, dd
    end
    # |r|² + |r + D|², |r′ - D|² + |r′|² and |D|²: the joint reading from either end
    far′, far, DD = 0.0, 0.0, 0.0
    joint = false
    # bounds: shared_axis checks that the four points share their axes, and δ covers them
    @inbounds for d in shared_axis(a, a′, b, b′)
        len, fold, invL = cell.length[d], cell.fold[d], cell.inverse[d]
        r = min_image_axis(a[d] + δ[d] - b[d], fold, invL)
        r′ = min_image_axis(a′[d] + δ[d] - b′[d], fold, invL)
        D = relative_displacement(a′[d] - a[d], b′[d] - b[d], len, fold, invL)
        # D ≡ r′ - r modulo L_d, so they are equal or a period apart
        joint |= abs(D - (r′ - r)) > len / 2
        far′ += (r + D)^2
        far += (r′ - D)^2
        DD += D^2
    end
    joint || return rr, rr′, dd
    return rr <= rr′ ? (rr, far′, DD) : (far, rr′, DD)
end

# D = Δa - Δb along one axis for the displacements Δa and Δb of the two particles, taken at
# their minimum images. A displacement beyond L/2 is rare, so only it is rounded.
@inline function relative_displacement(Δa::Float64, Δb::Float64, L::Float64, fold::Float64 = L, invL::Float64 = inv(L))
    abs(Δa) > L / 2 && (Δa = min_image_axis(Δa, fold, invL))
    abs(Δb) > L / 2 && (Δb = min_image_axis(Δb, fold, invL))
    return Δa - Δb
end
Base.@propagate_inbounds @inline relative_displacement(Δa::Float64, Δb::Float64, cell::Box, d::Int) =
    relative_displacement(Δa, Δb, cell.length[d], cell.fold[d], cell.inverse[d])

"""Non-interacting particles."""
struct NoInteraction <: AbstractInteraction end

interacting(::NoInteraction) = false
pair_cutoff(::NoInteraction) = 0.0
pair_action(::NoInteraction, rr, rr′, dd, τ, λ) = 0.0
pair_action_derivative(::NoInteraction, rr, rr′, dd, τ, λ) = 0.0
has_virial(::NoInteraction) = true
is_exact_propagator(::NoInteraction) = true
has_pair_action_second_derivative(::NoInteraction) = true
pair_virial(::NoInteraction, rr) = 0.0

"""
    HarmonicInteraction(κ)

Pair potential U(r) = κ r²/2 in the primitive approximation, -τ/2 (U(r) + U(r′)) per link.
The action is Gaussian, so the trapped two-body problem has exact finite-M results.
"""
struct HarmonicInteraction <: AbstractInteraction
    κ::Float64
    HarmonicInteraction(κ::Real) = isfinite(κ) ? new(Float64(κ)) : throw(ArgumentError("κ must be finite"))
end

# The coefficient κ of the unbounded harmonic part κ r²/2 of a pair interaction.
harmonic_coupling(::AbstractInteraction) = 0.0
harmonic_coupling(U::HarmonicInteraction) = U.κ

pair_action(U::HarmonicInteraction, rr, rr′, dd, τ, λ) = -τ / 2 * (U.κ / 2) * (rr + rr′)
pair_action_derivative(U::HarmonicInteraction, rr, rr′, dd, τ, λ) = -(U.κ / 2) * (rr + rr′) / 2
has_virial(::HarmonicInteraction) = true
has_gradient(::HarmonicInteraction) = true
pair_gradient(U::HarmonicInteraction, rr) = U.κ
has_hessian(::HarmonicInteraction) = true
pair_hessian(U::HarmonicInteraction, rr) = U.κ
pair_virial(U::HarmonicInteraction, rr) = U.κ * rr   # κr²/2 + r·(κr)/2
has_parameter_derivative(::HarmonicInteraction) = true
has_pair_action_mixed_derivative(::HarmonicInteraction) = true
has_pair_virial_parameter_derivative(::HarmonicInteraction) = true
has_centroid_virial_parameter_derivative(::HarmonicInteraction) = true
pair_action_parameter_derivative(::HarmonicInteraction, rr, rr′, dd, τ, λ) = -τ / 4 * (rr + rr′)
pair_action_mixed_derivative(::HarmonicInteraction, rr, rr′, dd, τ, λ) = -(rr + rr′) / 4
pair_gradient_parameter_derivative(::HarmonicInteraction, rr) = 1.0
pair_hessian_parameter_derivative(::HarmonicInteraction, rr) = 1.0
pair_virial_parameter_derivative(::HarmonicInteraction, rr) = rr
pair_value_and_gradient_parameter_derivative(::HarmonicInteraction, rr, τ, λ) = (0.5 * rr, 1.0)

"""
    ContactInteraction(g0; rmax, ngrid = 200, rtol = 1e-8)

Two-dimensional s-wave contact interaction with dimensionless coupling `g0` and scattering
length a = exp(-2π/g0), in the pair-product approximation (arXiv:2406.03959, Sec. 5.1.2,
after Gautier et al.). A [`System`](@ref) tabulates its pair propagator for its own time step
and kinetic scale ([`ContactPropagator`](@ref PathIntegralMonteCarlo.ContactPropagator)). With σ = 2λτ and
the scattering correction T(r, r′; σ), the table holds R = T/ρ₀ at the longest relative link
the two radii allow, |r - r′| = r + r′, and ∂R/∂σ, on an `ngrid × ngrid` grid over
[a, rmax], interpolated bilinearly. A link of any length then has
T/ρ₀ = R exp(-((r + r′)² - |r - r′|²)/(4σ)), never larger in magnitude than R, so a stretched
link does not amplify the error of the table. Beyond `rmax` the pair propagator is taken to be
free, and below `a` it vanishes (hard core); `rtol` is the relative tolerance of the
quadrature. Grid pairs with (r + r′)² > 2σ ln(10⁴/rtol), where the quadrature cannot resolve
T against ρ₀, are taken to be free. The error this and the quadrature introduce in the pair
propagator is of order √(10⁻⁴ rtol) times the peak 1/(4πσ) of the free one, for a link of any
length (`docs/derivations.md`, §10).

The correction integrates over scattering states only, so the deep two-body bound state is
excluded (the upper branch). Its validity range, measured against the exact trapped pair at
σ = 0.05 with ℓ = √2 the relative oscillator length:

- a/ℓ ≤ 0.03 (g0 ≤ 2): the exact two-body energy and exchange are reproduced;
- a/ℓ = 0.15 (g0 = 4): exchange is overestimated;
- a/ℓ = 0.32 (g0 = 8): the exact Tr(P e^{-βH}) of the upper branch is negative, so no
  path-integral weight can represent it;
- the thesis runs at g0 = 20 (a ≈ 0.73) lie outside zero-range validity.

The upper-branch propagator ρ₀ + T is negative for links that pass close to the hard core,
and the sampler gives those links zero weight. That leaves a bias: the sampled distribution
is not the upper-branch one, only close to it. `prepare_interaction` throws an
`ArgumentError` when the dropped weight κ exceeds 5 % of the scattering correction. κ is
computed on a radial grid of its own in units of √σ, so it depends on a/√σ alone, not on
`rmax` or `ngrid`, and it grows as τ shrinks: 0.003 at a/√σ = 0.19 (g0 = 2, σ = 0.05), 0.05
at a/√σ = 0.37, 0.30 at a/√σ = 0.93 (g0 = 4, σ = 0.05). κ is a heuristic, not a bound on
the bias. Against the exact trapped pair at σ = 0.05 the two lowest s-wave levels are off by
+0.05 % at g0 = 2 and by -0.2 % at a/√σ = 0.36 (κ = 0.047), but at that limit the pair
propagator near contact is off by a factor of order one: observables of the pair at
separations below √σ are not reliable near the limit.

The table interpolates bilinearly, and its first cell, from a to a + Δr, holds the
logarithmic variation of T near the core. With one radius in that cell the propagator is off
by up to 0.07 of the free peak at `ngrid = 200` and 0.2 at `ngrid = 32` (g0 = 1, σ = 0.1,
rmax = 3); with both outside it, by up to 0.004 and 0.011, and by less than 10⁻⁴ once both
radii exceed √σ/2.

It prepares into an exact propagator ([`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)),
so a [`System`](@ref) requires a box of side L ≥ 8√σ. The images of the two particles' links
that the reading of a pair link leaves out ([`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry))
put the energy of two bosons at g0 = 3, a/√σ = 0.25 and four beads above its value with
every image by 4·10⁻⁶ of itself at L = 8√σ, 1.7·10⁻³ at 6√σ and 2.5 % at 5√σ (rmax = 1.9√σ;
1.2·10⁻⁵ at 8√σ with a range up to the antipode, `docs/derivations.md` §18).
"""
struct ContactInteraction <: AbstractInteraction
    g0::Float64
    rmax::Float64
    ngrid::Int
    rtol::Float64
end

function ContactInteraction(g0::Real; rmax::Real, ngrid::Integer = 200, rtol::Real = 1.0e-8)
    0 < g0 < Inf || throw(ArgumentError("g0 must be positive and finite"))
    rtol > 0 || throw(ArgumentError("rtol must be positive"))
    rmax < Inf || throw(ArgumentError("rmax must be finite"))
    ngrid >= 2 || throw(ArgumentError("ngrid must be at least 2"))
    a = exp(-2π / g0)
    a > 0.0 && a * a > 0.0 || throw(ArgumentError("g0 = $g0 is too small: the scattering length a = exp(-2π/g0) underflows"))
    rmax > a || throw(ArgumentError("rmax must exceed the scattering length $a"))
    return ContactInteraction(Float64(g0), Float64(rmax), Int(ngrid), Float64(rtol))
end

# The grid shared by the tabulated pair propagators: the time step τ and kinetic scale λ the
# table was built for, σ = 2λτ, and the radial grid from the core radius a in steps Δr up to
# the last radius rlast. A link with an end inside the core has zero weight, and one with an
# end beyond rlast is free; both tests run on squared distances. The pair actions read the
# table at its own σ, which `prepare_interaction` checks against that of the system.
struct PairTableGrid
    τ::Float64
    λ::Float64
    σ::Float64
    a::Float64       # core radius; the radial grid starts here
    Δr::Float64      # radial step
    inv_Δr::Float64  # reciprocal radial step
    a2::Float64      # a²
    rmax2::Float64   # rlast²
    function PairTableGrid(τ::Float64, λ::Float64, a::Float64, Δr::Float64, rlast::Float64)
        return new(τ, λ, 2λ * τ, a, Δr, inv(Δr), a^2, rlast^2)
    end
end

# A table serves the τ and λ it was built for alone, so preparing it again checks them.
function check_table_step(name::String, g::PairTableGrid, τ::Float64, λ::Float64)
    isapprox(τ, g.τ; rtol = 1.0e-12) && isapprox(λ, g.λ; rtol = 1.0e-12) || throw(
        ArgumentError("$name was tabulated for τ = $(g.τ), λ = $(g.λ); it is asked for τ = $τ, λ = $λ"),
    )
    return nothing
end

# The hard core comes first in every pair action of a table: a bead inside the core of
# another makes every link it ends or starts impossible, whatever the other end.
@inline inside_core(g::PairTableGrid, rr, rr′) = rr < g.a2 || rr′ < g.a2
@inline beyond_table(g::PairTableGrid, rr, rr′) = rr > g.rmax2 || rr′ > g.rmax2

"""
    ContactPropagator

The pair propagator of a [`ContactInteraction`](@ref) tabulated for one time step τ and
kinetic scale λ, built by [`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction). Prepare it
once to share the table between systems with the same τ and λ; preparing it again checks
that they match.
"""
struct ContactPropagator{M <: AbstractMatrix{Float64}} <: AbstractInteraction
    grid::PairTableGrid
    R::M         # T/ρ₀ at |r - r′| = r + r′
    dRdσ::M      # ∂R/∂σ at fixed r, r′
    d2Rdσ2::M    # ∂²R/∂σ² at fixed r, r′ (for SpecificHeat)
    dRdlna::M    # d/d(ln a) of the node value of R at fixed σ, the node radii moving with a (2D Tan contact)
    d2Rdσdlna::M # d/d(ln a) of the node value of ∂R/∂σ, the node radii moving with a
    virial_jump::Float64 # `virial_boundary_jump` of the table, computed once with it
    source::UInt64       # `parameter_hash` of the interaction, τ and λ the table was computed from
    function ContactPropagator(
            grid::PairTableGrid, R::M, dRdσ::M, d2Rdσ2::M, dRdlna::M, d2Rdσdlna::M, virial_jump::Float64, source::UInt64,
        ) where {M <: AbstractMatrix{Float64}}
        return new{M}(grid, R, dRdσ, d2Rdσ2, dRdlna, d2Rdσdlna, virial_jump, source)
    end
    function ContactPropagator(
            source::UInt64, τ::Float64, λ::Float64, a::Float64, Δr::Float64, rlast::Float64,
            R::Matrix{Float64}, dRdσ::Matrix{Float64},
            dRdlna::Matrix{Float64} = zeros(size(R)), d2Rdσdlna::Matrix{Float64} = zeros(size(R)),
            d2Rdσ2::Matrix{Float64} = zeros(size(R)),
        )
        n = size(R, 1)
        n >= 2 && size(R) == (n, n) && size(dRdσ) == (n, n) && size(d2Rdσ2) == (n, n) &&
            size(dRdlna) == (n, n) && size(d2Rdσdlna) == (n, n) ||
            throw(ArgumentError("the tables must be square, equal in size and at least 2 × 2"))
        grid = PairTableGrid(τ, λ, a, Δr, rlast)
        return new{Matrix{Float64}}(grid, R, dRdσ, d2Rdσ2, dRdlna, d2Rdσdlna, contact_table_jump(grid, R), source)
    end
end

# Largest fraction of the scattering correction the sampler may drop where ρ₀ + T < 0.
const NEGATIVE_WEIGHT_LIMIT = 0.05

function prepare_interaction(U::ContactInteraction, dim::Int, τ::Float64, λ::Float64)
    dim == 2 || throw(ArgumentError("ContactInteraction needs dim = 2, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    a = exp(-2π / U.g0)
    σ = 2λ * τ
    dropped = negative_weight_fraction(U.g0, σ, U.rtol)
    dropped <= NEGATIVE_WEIGHT_LIMIT || throw(
        ArgumentError(
            "ContactInteraction(g0 = $(U.g0)) at σ = 2λτ = $σ: the pair propagator is negative " *
                "for a fraction $dropped of its scattering correction (limit $NEGATIVE_WEIGHT_LIMIT); " *
                "a/√σ = $(a / sqrt(σ)) lies outside the zero-range validity range"
        ),
    )
    rs = range(a, U.rmax; length = U.ngrid)
    R = zeros(U.ngrid, U.ngrid)
    dRdσ = zeros(U.ngrid, U.ngrid)
    d2Rdσ2 = zeros(U.ngrid, U.ngrid)
    dRdlna = zeros(U.ngrid, U.ngrid)
    d2Rdσdlna = zeros(U.ngrid, U.ngrid)
    # The node rᵢ = a + (i - 1)(rmax - a)/(ngrid - 1) moves with a at drᵢ/d(ln a) = a (ngrid - i)/(ngrid - 1).
    node_speed(i) = a * (U.ngrid - i) / (U.ngrid - 1)
    for i in 1:U.ngrid, j in i:U.ngrid
        R[i, j], dRdσ[i, j], d2Rdσ2[i, j], dRdlna[i, j], d2Rdσdlna[i, j] =
            through_origin_ratios(U.g0, σ, rs[i], rs[j], node_speed(i), node_speed(j), U.rtol)
        R[j, i], dRdσ[j, i], d2Rdσ2[j, i], dRdlna[j, i], d2Rdσdlna[j, i] =
            R[i, j], dRdσ[i, j], d2Rdσ2[i, j], dRdlna[i, j], d2Rdσdlna[i, j]
    end
    return ContactPropagator(parameter_hash((U, dim, τ, λ), UInt64(0)), τ, λ, a, step(rs), a + (U.ngrid - 1) * step(rs), R, dRdσ, dRdlna, d2Rdσdlna, d2Rdσ2)
end

# Five-component integrand for `quadgk` sharing Bessel evaluations across T, σ ∂T/∂σ,
# σ² ∂²T/∂σ², ∂T/∂(ln a), and σ ∂²T/(∂σ ∂(ln a)). Its norm is hypot(T, σdT), identical to
# abs(ComplexF64), so `quadgk` takes the exact same adaptive subdivisions and leaves R and dRdσ bit-identical.
struct ContactQuad
    T::Float64
    σdT::Float64
    σ2d2T::Float64
    dTlna::Float64
    σd2T::Float64
end

Base.:+(a::ContactQuad, b::ContactQuad) = ContactQuad(a.T + b.T, a.σdT + b.σdT, a.σ2d2T + b.σ2d2T, a.dTlna + b.dTlna, a.σd2T + b.σd2T)
Base.:-(a::ContactQuad, b::ContactQuad) = ContactQuad(a.T - b.T, a.σdT - b.σdT, a.σ2d2T - b.σ2d2T, a.dTlna - b.dTlna, a.σd2T - b.σd2T)
Base.:*(c::Real, a::ContactQuad) = ContactQuad(c * a.T, c * a.σdT, c * a.σ2d2T, c * a.dTlna, c * a.σd2T)
Base.:*(a::ContactQuad, c::Real) = ContactQuad(a.T * c, a.σdT * c, a.σ2d2T * c, a.dTlna * c, a.σd2T * c)
Base.:/(a::ContactQuad, c::Real) = ContactQuad(a.T / c, a.σdT / c, a.σ2d2T / c, a.dTlna / c, a.σd2T / c)
Base.zero(::Type{ContactQuad}) = ContactQuad(0.0, 0.0, 0.0, 0.0, 0.0)
Base.zero(::ContactQuad) = ContactQuad(0.0, 0.0, 0.0, 0.0, 0.0)
contact_quad_norm(a::ContactQuad) = hypot(a.T, a.σdT)

# R = T/ρ₀ at |r - r′| = r + r′, ∂R/∂σ and ∂²R/∂σ² at fixed radii, and the derivatives of R and ∂R/∂σ with respect to ln a
# along the motion of a table node, whose radii move as dr₁/d(ln a) = w₁ and dr₂/d(ln a) = w₂ (the table
# derivative the estimators read, docs/derivations.md §10, §35). With q = 1/ρ₀ = 4πσ exp(s/(4σ)), s = (r₁ + r₂)²,
# d ln q/d(ln a) = ρ = (r₁ + r₂)(w₁ + w₂)/(2σ), cσ = ∂ ln q/∂σ = 1/σ - s/(4σ²), dcσ/dσ = -1/σ² + s/(2σ³) and
# dcσ/d(ln a) = -ρ/σ:
# ∂²R/∂σ² = q (∂²T/∂σ² + 2 cσ ∂T/∂σ + (cσ² + dcσ/dσ) T).
function through_origin_ratios(g0::Float64, σ::Float64, r1::Float64, r2::Float64, w1::Float64, w2::Float64, rtol::Float64)
    s = (r1 + r2)^2
    s <= 2σ * log(1.0e4 / rtol) || return 0.0, 0.0, 0.0, 0.0, 0.0
    T, dT, d2T, Ṫ, dṪ = scattering_correction_full(g0, σ, r1, r2, w1, w2, rtol)
    q = 4π * σ * exp(s / (4σ))   # 1/ρ₀ at |r - r′| = r + r′
    cσ = 1 / σ - s / (4σ^2)
    dcσ = -1 / σ^2 + s / (2σ^3)
    ρ = (r1 + r2) * (w1 + w2) / (2σ)
    d2R = q * (d2T + 2 * cσ * dT + (cσ^2 + dcσ) * T)
    return T * q, dT * q + T * q * cσ, d2R, q * (Ṫ + T * ρ), q * (dṪ + dT * ρ + cσ * (Ṫ + T * ρ) - T * ρ / σ)
end

# R = T/ρ₀ at |r - r′| = r + r′ and ∂R/∂σ at fixed radii (used by `negative_weight_fraction`).
function through_origin_ratio(g0::Float64, σ::Float64, r1::Float64, r2::Float64, rtol::Float64)
    s = (r1 + r2)^2
    s <= 2σ * log(1.0e4 / rtol) || return 0.0, 0.0
    T, dT = scattering_correction(g0, σ, r1, r2, rtol)
    q = 4π * σ * exp(s / (4σ))   # 1/ρ₀ at |r - r′| = r + r′
    return T * q, dT * q + T * q * (1 / σ - s / (4σ^2))
end

# Radial grid of the negative-weight fraction, in units of √σ: KAPPA_POINTS midpoints in
# u ∈ (0, 1) at r = a + KAPPA_EXTENT √σ u², dense near the hard core where the negative
# weight lies. At extent 7 the weight exp(-(r + r′)²/(4σ)) of the omitted radii is below
# 10⁻⁵ for r ≈ a; the fraction changes by less than 10⁻³ of itself from n = 48 to 96.
const KAPPA_EXTENT = 7.0
const KAPPA_POINTS = 48

# κ, the fraction of the scattering correction that lies where the propagator ρ₀ + T is
# negative and the sampler gives zero weight:
# κ = ∫∫ r dr r′ dr′ ∫dθ (ρ₀ + T)₋ / ∫∫ r dr r′ dr′ 2π |T| over a ≤ r, r′ ≤ a + 7√σ.
# With φ the angle between r and -r′ and c = r r′/(2σ),
# 4πσ (ρ₀ + T) = exp(-(r + r′)²/(4σ)) (exp(c (1 - cos φ)) + R), negative for
# c (1 - cos φ) < ln(-R) when R < -1. In units of √σ the integrand depends on a/√σ alone,
# and so does κ (derivations §10). The grid is its own, not the table's, so the guard does
# not depend on `rmax` or `ngrid`.
function negative_weight_fraction(g0::Float64, σ::Float64, rtol::Float64)
    a = exp(-2π / g0)
    n, X = KAPPA_POINTS, KAPPA_EXTENT * sqrt(σ)
    dropped, total = 0.0, 0.0
    for i in 1:n, j in i:n
        ui, uj = (i - 0.5) / n, (j - 0.5) / n
        r, r′ = a + X * ui^2, a + X * uj^2
        R, _ = through_origin_ratio(g0, σ, r, r′, rtol)
        # radial measure r dr r′ dr′ with dr = 2X u/n, both orders of an off-diagonal pair
        w = (i == j ? 1 : 2) * r * r′ * (2X * ui / n) * (2X * uj / n) * exp(-(r + r′)^2 / (4σ))
        total += w * 2π * abs(R)
        R < -1 || continue
        c = r * r′ / (2σ)
        φmax = acos(max(-1.0, 1 - log(-R) / c))
        dropped += w * 2 * quadgk(φ -> -R - exp(c * (1 - cos(φ))), 0.0, φmax)[1]
    end
    return total > 0 ? dropped / total : 0.0
end

# t(k) of the 2D T-matrix, 1/((2/π)(γ + ln(k a/2))), written with ln a = -2π/g0.
contact_t(k, g0) = 1 / ((2 / π) * (Base.MathConstants.eulergamma + log(k / 2)) - 4 / g0)

# T(r1, r2; σ) and ∂T/∂σ by one quadrature. With ∂σ e^{-σk²} = -k² e^{-σk²}, the integrand
# of σ ∂T/∂σ is -σk² times that of T, so the two are the real and imaginary parts of one
# complex integral and share the Bessel functions of every node. The tolerance bounds the
# modulus of the error, so T is resolved to atol and ∂T/∂σ to atol/σ.
function scattering_correction(g0, σ, r1, r2, rtol)
    function integrand(k)
        t = contact_t(k, g0)
        j1, j2 = besselj0(k * r1), besselj0(k * r2)
        y1, y2 = bessely0(k * r1), bessely0(k * r2)
        w = t^2 / (1 + t^2)
        f = k * exp(-σ * k^2) * (-w * j1 * j2 - t / (1 + t^2) * (j1 * y2 + j2 * y1) + w * y1 * y2) / (2π)
        return complex(f, -σ * k^2 * f)
    end
    # The T-matrix changes fastest around its pole k* = 2 exp(2π/g0 - γ); split there.
    kstar = 2 * exp(2π / g0 - Base.MathConstants.eulergamma)
    split = isfinite(kstar) && kstar < 1.0e6
    # T is compared with ρ₀ ~ 1/(4πσ); an absolute tolerance on that scale keeps the
    # far-separated entries, where T is ~1e-17, from exhausting the evaluation budget.
    atol = rtol * 1.0e-4 / (4π * σ)
    I = integrate(integrand, split, kstar, rtol, atol)
    return real(I), imag(I) / σ
end

function integrate(f, split::Bool, kstar::Float64, rtol, atol)
    split && return quadgk(f, 0.0, kstar, Inf; rtol, atol)[1]
    return quadgk(f, 0.0, Inf; rtol, atol)[1]
end

# T, ∂T/∂σ, the derivative Ṫ of T with respect to ln a along dr₁/d(ln a) = w₁, dr₂/d(ln a) = w₂, and ∂Ṫ/∂σ, from one
# quadrature pass sharing Bessel calls (J₀′ = -J₁, Y₀′ = -Y₁).
function scattering_correction_full(g0, σ, r1, r2, w1, w2, rtol)
    function integrand(k)
        t = contact_t(k, g0)
        j1, j2 = besselj0(k * r1), besselj0(k * r2)
        y1, y2 = bessely0(k * r1), bessely0(k * r2)
        w = t^2 / (1 + t^2)
        sc = t / (1 + t^2)
        f = k * exp(-σ * k^2) * (-w * j1 * j2 - sc * (j1 * y2 + j2 * y1) + w * y1 * y2) / (2π)
        # ∂t/∂(ln a) = -(2/π) t² since 1/t = (2/π)(γ + ln(k/2) + ln a)
        inv1t2 = 1 / (1 + t^2)
        dt = -(2 / π) * t^2
        dw = 2t * inv1t2^2 * dt
        dsc = (1 - t^2) * inv1t2^2 * dt
        # the motion of the radii: d(J₀(k r₁))/d(ln a) = -k J₁(k r₁) w₁, and so for Y₀ and r₂
        ḋj1, ḋy1 = -k * w1 * besselj1(k * r1), -k * w1 * bessely1(k * r1)
        ḋj2, ḋy2 = -k * w2 * besselj1(k * r2), -k * w2 * bessely1(k * r2)
        df = k * exp(-σ * k^2) * (
            -dw * j1 * j2 - dsc * (j1 * y2 + j2 * y1) + dw * y1 * y2 -
                w * (ḋj1 * j2 + j1 * ḋj2) - sc * (ḋj1 * y2 + j1 * ḋy2 + ḋj2 * y1 + j2 * ḋy1) + w * (ḋy1 * y2 + y1 * ḋy2)
        ) / (2π)
        s = σ * k^2
        return ContactQuad(f, -s * f, s * s * f, df, -s * df)
    end
    kstar = 2 * exp(2π / g0 - Base.MathConstants.eulergamma)
    split = isfinite(kstar) && kstar < 1.0e6
    atol = rtol * 1.0e-4 / (4π * σ)
    I = split ? quadgk(integrand, 0.0, kstar, Inf; rtol, atol, norm = contact_quad_norm)[1] :
        quadgk(integrand, 0.0, Inf; rtol, atol, norm = contact_quad_norm)[1]
    return I.T, I.σdT / σ, I.σ2d2T / σ^2, I.dTlna, I.σd2T / σ
end

function prepare_interaction(U::ContactPropagator, dim::Int, τ::Float64, λ::Float64)
    dim == 2 || throw(ArgumentError("ContactPropagator needs dim = 2, got $dim"))
    check_table_step("ContactPropagator", U.grid, τ, λ)
    return U
end

is_exact_propagator(::ContactPropagator) = true
has_pair_action_second_derivative(::ContactPropagator) = true
has_virial(::ContactPropagator) = true
has_pair_action_virial(::ContactPropagator) = true
has_pair_action_gradients(::ContactPropagator) = true
has_parameter_derivative(::ContactPropagator) = true
has_pair_action_mixed_derivative(::ContactPropagator) = true
interaction_range(U::ContactPropagator) = sqrt(U.grid.rmax2)
core_radius(U::ContactPropagator) = U.grid.a
@inline link_zero_beyond_range(U::ContactPropagator) = U.grid.a == 0.0

virial_boundary_jump(U::ContactPropagator) = U.virial_jump
moving_core_ratio(U::ContactPropagator) = U.grid.a / sqrt(U.grid.σ)

# The largest weighted jump of the contact table `R` on `g` at its outer cutoff (`virial_boundary_jump`).
function contact_table_jump(g::PairTableGrid, R::AbstractMatrix{Float64})
    n = size(R, 1)
    rmax = sqrt(g.rmax2)
    max_jump = 0.0
    for j in 1:n
        rj = g.a + (j - 1) * g.Δr
        # |T/ρ₀| at the collinear peak times the free-link weight exp(-(rmax - rj)²/(4σ))
        # equals |R[n, j]| * exp(-(rmax + rj)²/(4σ)).
        jump = abs(R[n, j]) * exp(-(rmax + rj)^2 / (4 * g.σ))
        jump > max_jump && (max_jump = jump)
    end
    return max_jump
end

# The cell (i, j) of the uniform grid shared by both tables that holds (r1, r2), and the
# position (fx, fy) in it; callers guarantee a ≤ r1, r2 ≤ rmax. The energy estimator reads
# both tables at one point, so the cell is located once.
@inline function table_cell(U::ContactPropagator, r1::Float64, r2::Float64)
    ngrid = size(U.R, 1)
    x = (r1 - U.grid.a) / U.grid.Δr + 1
    y = (r2 - U.grid.a) / U.grid.Δr + 1
    i = clamped_floor(x, 1, ngrid - 1)
    j = clamped_floor(y, 1, ngrid - 1)
    return i, j, x - i, y - j
end

# Bilinear interpolation of `table` in a cell from `table_cell`.
Base.@propagate_inbounds @inline function interpolate_table(table::AbstractMatrix{Float64}, (i, j, fx, fy)::Tuple{Int, Int, Float64, Float64})
    @boundscheck checkbounds(table, i, j)
    @boundscheck checkbounds(table, i + 1, j + 1)
    # bounds: the two corners checked above (or guaranteed by table_cell on U.R) span the cell
    @inbounds return (1 - fx) * (1 - fy) * table[i, j] + fx * (1 - fy) * table[i + 1, j] +
        (1 - fx) * fy * table[i, j + 1] + fx * fy * table[i + 1, j + 1]
end

@inline function pair_action(U::ContactPropagator, rr, rr′, dd, τ, λ)
    inside_core(U.grid, rr, rr′) && return -Inf
    beyond_table(U.grid, rr, rr′) && return 0.0
    return contact_pair_action_table(U, rr, rr′, dd)
end

function contact_pair_action_table(U::ContactPropagator, rr, rr′, dd)
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = U.grid.σ
    # T/ρ₀ = R exp(-((r + r′)² - dd)/(4σ)); the exponent is ≤ 0 because dd ≤ (r + r′)²
    # bounds: table_cell clamps i, j to 1:(size(U.R, 1) - 1) on square U.R
    ratio = @inbounds(interpolate_table(U.R, table_cell(U, r, r′))) * exp(-((r + r′)^2 - dd) / (4σ))
    return ratio > -1 ? log1p(ratio) : -Inf
end

function pair_action_derivative(U::ContactPropagator, rr, rr′, dd, τ, λ)
    inside_core(U.grid, rr, rr′) && return 0.0
    beyond_table(U.grid, rr, rr′) && return 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = U.grid.σ
    gap = (r + r′)^2 - dd
    E = exp(-gap / (4σ))
    cell = table_cell(U, r, r′)
    R = interpolate_table(U.R, cell)
    F = 1 + R * E
    F > 0.0 || return 0.0
    dR = interpolate_table(U.dRdσ, cell)
    dratio = (dR + R * gap / (4σ^2)) * E    # ∂(T/ρ₀)/∂σ
    return 2U.grid.λ * dratio / F           # ∂σ/∂τ = 2λ
end

# ∂²_τ ln(1 + R E) = 4λ² (F_{σσ}/F - (F_σ/F)²) at fixed (r, r′, dd), with E = exp(-gap/(4σ)),
# g_σ = gap/(4σ²) and ∂_σ g_σ = -gap/(2σ³) (docs/derivations.md §35).
function pair_action_second_derivative(U::ContactPropagator, rr, rr′, dd, τ, λ)
    inside_core(U.grid, rr, rr′) && return 0.0
    beyond_table(U.grid, rr, rr′) && return 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = U.grid.σ
    gap = (r + r′)^2 - dd
    E = exp(-gap / (4σ))
    cell = table_cell(U, r, r′)
    R = interpolate_table(U.R, cell)
    F = 1 + R * E
    F > 0.0 || return 0.0
    dR = interpolate_table(U.dRdσ, cell)
    d2R = interpolate_table(U.d2Rdσ2, cell)
    gσ = gap / (4σ^2)
    dgσ = -gap / (2σ^3)
    Fσ = (dR + R * gσ) * E
    Fσσ = (d2R + 2 * dR * gσ + R * (gσ^2 + dgσ)) * E
    invF = inv(F)
    return 4 * U.grid.λ^2 * (Fσσ * invF - (Fσ * invF)^2)
end

@inline function pair_action_derivative_and_gradients(U::ContactPropagator, rr, rr′, dd, τ, λ)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0, 0.0, 0.0, 0.0
    beyond_table(g, rr, rr′) && return 0.0, 0.0, 0.0, 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = g.σ
    i, j, fx, fy = table_cell(U, r, r′)
    checkbounds(U.R, i, j)
    checkbounds(U.R, i + 1, j + 1)
    checkbounds(U.dRdσ, i, j)
    checkbounds(U.dRdσ, i + 1, j + 1)
    # bounds: the two corners checked above span the cell on both U.R and U.dRdσ
    @inbounds begin
        R00, R10, R01, R11 = U.R[i, j], U.R[i + 1, j], U.R[i, j + 1], U.R[i + 1, j + 1]
        dR = (1 - fx) * (1 - fy) * U.dRdσ[i, j] + fx * (1 - fy) * U.dRdσ[i + 1, j] +
            (1 - fx) * fy * U.dRdσ[i, j + 1] + fx * fy * U.dRdσ[i + 1, j + 1]
    end
    R = (1 - fx) * (1 - fy) * R00 + fx * (1 - fy) * R10 + (1 - fx) * fy * R01 + fx * fy * R11
    gap = (r + r′)^2 - dd
    E = exp(-gap / (4σ))
    F = 1 + R * E
    F > 0.0 || return 0.0, 0.0, 0.0, 0.0
    invF = inv(F)
    du_dτ = 2 * g.λ * (dR + R * gap / (4σ^2)) * E * invF
    invΔr = g.inv_Δr
    dRdr = ((1 - fy) * (R10 - R00) + fy * (R11 - R01)) * invΔr
    dRdr′ = ((1 - fx) * (R01 - R00) + fx * (R11 - R10)) * invΔr
    c = (r + r′) / (2σ)
    # u = ln(1 + R E): ∇_r u = (g_r + g_d) r - g_d r′, ∇_{r′} u = (g_{r′} + g_d) r′ - g_d r
    g_r = (dRdr - c * R) * E * invF / r
    g_r′ = (dRdr′ - c * R) * E * invF / r′
    g_d = R * E * invF / (2σ)
    return du_dτ, g_r + g_d, g_r′ + g_d, -g_d
end

function pair_action_gradients(U::ContactPropagator, rr, rr′, dd, τ, λ)
    _, A, B, C = pair_action_derivative_and_gradients(U, rr, rr′, dd, τ, λ)
    return A, B, C
end

function pair_action_virial(U::ContactPropagator, rr, rr′, dd, τ, λ)
    du, A, B, C = pair_action_derivative_and_gradients(U, rr, rr′, dd, τ, λ)
    return -du - (A * rr + B * rr′ + C * (rr + rr′ - dd)) / (2 * τ)
end

# The interpolant of `table` at fixed (r, r′) and its derivative with respect to ln a, when the node values change at
# the rates `rates` (the table of their derivatives along the moving nodes): the nodes move with the core radius a at
# drᵢ/d(ln a) = a (n - i)/(n - 1), so that the point (r, r′) moves through the grid at -a (n - x)/(n - 1) in each
# radius, x = i + fx its fractional index, and the interpolant changes by its slope times that motion. This is the
# derivative of the sampled bilinear table at fixed (r, r′), to the quadrature tolerance of the table; the core that
# moves with a adds a surface term to the expectation, which no configuration carries (docs/derivations.md §33).
@inline function table_value_and_lna_rate(U::ContactPropagator, table::AbstractMatrix{Float64}, rates::AbstractMatrix{Float64}, (i, j, fx, fy)::Tuple{Int, Int, Float64, Float64})
    n = size(table, 1)
    checkbounds(table, i, j)
    checkbounds(table, i + 1, j + 1)
    checkbounds(rates, i, j)
    checkbounds(rates, i + 1, j + 1)
    # bounds: the two corners checked above span the cell on both tables
    @inbounds begin
        T00, T10, T01, T11 = table[i, j], table[i + 1, j], table[i, j + 1], table[i + 1, j + 1]
        D00, D10, D01, D11 = rates[i, j], rates[i + 1, j], rates[i, j + 1], rates[i + 1, j + 1]
    end
    w00, w10, w01, w11 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
    value = w00 * T00 + w10 * T10 + w01 * T01 + w11 * T11
    slope_x = (1 - fy) * (T10 - T00) + fy * (T11 - T01)   # per grid step
    slope_y = (1 - fx) * (T01 - T00) + fx * (T11 - T10)
    stretch = U.grid.a / ((n - 1) * U.grid.Δr)   # -dx/d(ln a) = stretch (n - x), in grid steps
    return value, w00 * D00 + w10 * D10 + w01 * D01 + w11 * D11 - stretch * (slope_x * (n - i - fx) + slope_y * (n - j - fy))
end

function pair_action_parameter_derivative(U::ContactPropagator, rr, rr′, dd, τ, λ)
    inside_core(U.grid, rr, rr′) && return 0.0
    beyond_table(U.grid, rr, rr′) && return 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = U.grid.σ
    E = exp(-((r + r′)^2 - dd) / (4σ))
    R, dR = table_value_and_lna_rate(U, U.R, U.dRdlna, table_cell(U, r, r′))
    F = 1 + R * E
    F > 0.0 || return 0.0
    return dR * E / F
end

function pair_action_mixed_derivative(U::ContactPropagator, rr, rr′, dd, τ, λ)
    inside_core(U.grid, rr, rr′) && return 0.0
    beyond_table(U.grid, rr, rr′) && return 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    σ = U.grid.σ
    gap = (r + r′)^2 - dd
    E = exp(-gap / (4σ))
    cell = table_cell(U, r, r′)
    R, dRa = table_value_and_lna_rate(U, U.R, U.dRdlna, cell)
    F = 1 + R * E
    F > 0.0 || return 0.0
    dRσ, d2R = table_value_and_lna_rate(U, U.dRdσ, U.d2Rdσdlna, cell)
    Fσ = (dRσ + R * gap / (4σ^2)) * E
    Fa = dRa * E
    Faσ = (d2R + dRa * gap / (4σ^2)) * E
    return 2U.grid.λ * (Faσ * F - Fa * Fσ) / F^2
end

"""
    LiebLinigerInteraction(g)

One-dimensional contact interaction g δ(x₁ - x₂), the Lieb-Liniger gas, with the exact
two-body propagator as pair action (`docs/derivations.md`, §18). `g` is an energy times a
length, in the units of the kinetic term λ ∂²; the Lieb-Liniger coupling of
H = -Σ∂² + 2c Σδ is c = g/(2λ). `g` must be positive and finite. Its limit g → ∞, the
hard-core (Tonks-Girardeau) gas, is [`HardRodInteraction`](@ref)`(0)`. A [`System`](@ref)
with this interaction needs `dim = 1`.

With σ = 2λτ, κ = g/(4λ) and a link of the relative coordinate from x to x′, the pair
action is ln(1 - Q E): the factor E = exp(-(|x||x′| + x x′)/(2σ)) is the probability that the
free relative link touches contact (1 when it crosses), and Q = √π κ√σ erfcx(κ√σ + (|x| + |x′|)/(2√σ))
is the fraction of those paths that the δ reflects. The action is never positive and finite
for every link.

In a periodic box the relative link is the difference of the two particles' own links, read
against the image of contact nearest to it ([`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry)), so
one end may lie beyond L/2. The other images of the two links and of contact are left out,
terms of weight below exp(-L²/(8σ)) per link relative to a link of zero length
(`docs/derivations.md` §1, §18). [`System`](@ref) requires L ≥ 8√σ, where these are
below e⁻⁸ = 3.4·10⁻⁴, and throws an `ArgumentError` in a smaller box, where the error grows
fast: the energy of two hard-core bosons on a ring at four beads is low by 1.1·10⁻⁴ of
itself at L = 8√σ and by 20 % at L = 4√σ. At L ≥ 12√σ the terms are below 2·10⁻⁸.

The interaction has no finite range (a crossing link carries a correction at any length),
so pairs are not pruned. [`ThermodynamicEnergy`](@ref), [`VirialEnergy`](@ref) (in a confining
potential, via [`pair_action_virial`](@ref PathIntegralMonteCarlo.pair_action_virial)) and
[`CentroidVirialEnergy`](@ref) (via [`pair_action_gradients`](@ref PathIntegralMonteCarlo.pair_action_gradients),
also on a ring, with a variance that does not grow with M) are supported.

On a ring, [`canonical_moves`](@ref) cannot change the winding number once the core is
repulsive enough: in one dimension every permutation but the identity and the N-cycle has
crossing worldlines. Add [`Wind`](@ref) to canonical moves at moderate N, or use [`worm_moves`](@ref).
"""
struct LiebLinigerInteraction <: AbstractInteraction
    g::Float64
    function LiebLinigerInteraction(g::Real)
        0 < g < Inf || throw(ArgumentError("g must be positive and finite, got $g; the hard core g = Inf is HardRodInteraction(0)"))
        return new(Float64(g))
    end
end

has_virial(::LiebLinigerInteraction) = true
has_pair_action_virial(::LiebLinigerInteraction) = true
has_pair_action_gradients(::LiebLinigerInteraction) = true
has_parameter_derivative(::LiebLinigerInteraction) = true
has_pair_action_mixed_derivative(::LiebLinigerInteraction) = true
has_pair_virial_parameter_derivative(::LiebLinigerInteraction) = true
has_pair_action_gradients_parameter_derivative(::LiebLinigerInteraction) = true

function prepare_interaction(U::LiebLinigerInteraction, dim::Int, ::Float64, ::Float64)
    dim == 1 || throw(ArgumentError("LiebLinigerInteraction needs dim = 1, got $dim"))
    return U
end

is_exact_propagator(::LiebLinigerInteraction) = true
has_pair_action_second_derivative(::LiebLinigerInteraction) = true

# Chebyshev coefficients of √π erfcx(z) on [0, 8] in t = (z - 4)/4, the first one halved,
# computed in 256-bit arithmetic from SpecialFunctions; truncated where the remaining terms
# are below 10⁻¹⁷ of the smallest value, √π erfcx(8) = 0.070. The evaluation is accurate to
# 1.1·10⁻¹⁵ relative on [0, 8] (derivations §18), and keeps the hot path on Base alone.
const ERFCX_CHEBYSHEV = (
    0.4999189734800696, -0.5898341056185011, 0.33008147515702235, -0.176591898809955,
    0.09083316455379119, -0.0451155223583057, 0.021712139976828186, -0.010152648182087934,
    0.0046233112187345, -0.0020542976827913934, 0.0008921277595006031, -0.00037919637047982303,
    0.00015794889473560563, -6.454494385164168e-5, 2.5901564140831954e-5, -1.0216175531357907e-5,
    3.963620848582176e-6, -1.51372814584605e-6, 5.69427672643888e-7, -2.1111686955847444e-7,
    7.718603255827748e-8, -2.7842300473452022e-8, 9.913453078149438e-9, -3.485671855406799e-9,
    1.2107793572760753e-9, -4.156464474107522e-10, 1.410641903291186e-10, -4.734637335428472e-11,
    1.5720590593504994e-11, -5.165237868813996e-12, 1.6798522809096698e-12, -5.409094546433426e-13,
    1.724877117524252e-13, -5.448459375655401e-14, 1.7051712126391867e-14, -5.288506145490675e-15,
    1.6257599931330956e-15, -4.954751035147616e-16, 1.497300733411108e-16, -4.487395215093264e-17,
    1.3339842035161424e-17, -3.9341241670662625e-18, 1.1512071975709041e-18,
)

# The Chebyshev series Σₖ cₖ Tₖ(t), the first coefficient halved, by Clenshaw's recurrence.
function clenshaw(coefficients::NTuple{N, Float64}, t::Float64) where {N}
    b1, b2 = 0.0, 0.0
    for k in N:-1:2
        b1, b2 = muladd(2t, b1, -b2) + coefficients[k], b1
    end
    return muladd(t, b1, -b2) + coefficients[1]
end

"""√π erfcx(z) = √π exp(z²) erfc(z) for 0 ≤ z ≤ 8."""
scaled_erfcx(z::Float64) = clenshaw(ERFCX_CHEBYSHEV, (z - 4) / 4)

# Above this argument `reflection_terms` sums the asymptotic series; below, the closed form
# loses up to 1.5·10⁻¹³ of h and 10⁻¹¹ of h′ to cancellation (9.6·10⁻¹² at z = 7.97), and
# 20 terms of the series are exact to rounding from here on (derivations §18).
const SERIES_ONSET = 8.0
const SERIES_TERMS = 20

# q = √π erfcx(z), h = 1 - z q and h′ = dh/dz = 2z h - q for z ≥ 0. For large z, h ≈ 1/(2z²)
# and h′ ≈ -1/z³ are differences of nearly equal terms, so they come from the asymptotic
# series h = Σₙ (-1)ⁿ⁺¹ (2n - 1)!!/(2z²)ⁿ there, and q = (1 - h)/z; below, from the
# Chebyshev series of q.
function reflection_terms(z::Float64)
    if z < SERIES_ONSET
        q = scaled_erfcx(z)
        h = 1 - z * q
        return q, h, 2z * h - q
    end
    t = 1 / (2z^2)
    h, h′, c = 0.0, 0.0, 1.0
    for n in 1:SERIES_TERMS
        c *= (2n - 1) * t   # (2n - 1)!! tⁿ
        sign = isodd(n) ? 1.0 : -1.0
        h += sign * c
        h′ -= sign * 2n * c / z
    end
    return (1 - h) / z, h, h′
end

# (q, h, h′, h″) with h″ = dh′/dz = 4h + 2z h′, summed directly from the asymptotic series
# above `SERIES_ONSET` so the leading 2/z² cancellation never occurs (docs/derivations.md §35).
function reflection_terms_second(z::Float64)
    if z < SERIES_ONSET
        q = scaled_erfcx(z)
        h = 1 - z * q
        h′ = 2z * h - q
        return q, h, h′, 4h + 2z * h′
    end
    t = 1 / (2z^2)
    invz = inv(z)
    invz2 = invz * invz
    h, h′, h″, c = 0.0, 0.0, 0.0, 1.0
    for n in 1:SERIES_TERMS
        c *= (2n - 1) * t
        sign = isodd(n) ? 1.0 : -1.0
        h += sign * c
        h′ -= sign * 2n * c * invz
        h″ += sign * 2n * (2n + 1) * c * invz2
    end
    return (1 - h) * invz, h, h′, h″
end

function pair_action(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * sqrt(σ)
    u = (sqrt(rr) + sqrt(rr′)) / (2 * sqrt(σ))
    q, h, _ = reflection_terms(w + u)
    E = exp(-a)
    EQ = E * w * q
    # 1 - EQ = (1 - E) + E P with P = 1 - Q = h + u q, both terms ≥ 0, when EQ is close to 1
    return EQ < 0.5 ? log1p(-EQ) : log(-expm1(-a) + E * (h + u * q))
end

function pair_action_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * sqrt(σ)
    u = (sqrt(rr) + sqrt(rr′)) / (2 * sqrt(σ))
    q, h, h′ = reflection_terms(w + u)
    E = exp(-a)
    Q, P = w * q, h + u * q
    F = -expm1(-a) + E * P               # ρ/ρ₀ = 1 - E Q
    dP = w / (2σ) * (h′ - 4u * h)        # ∂P/∂σ
    dF = E * (dP - a / σ * Q)            # ∂F/∂σ, with ∂E/∂σ = E a/σ
    return 2λ * dF / F                   # ∂σ/∂τ = 2λ
end

# ∂²_τ ln F = 4λ² (F_{σσ}/F - (F_σ/F)²) with F = 1 - E Q = (1 - E) + E P,
# P_{σσ} = (w / (4σ²)) [(w - u) h″ - (1 + 4u (w - u)) h′ + 8u h], and
# F_{σσ} = E [P_{σσ} + (2a/σ) P_σ + (a (2 - a) / σ²) Q] (docs/derivations.md §35).
function pair_action_second_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * s
    u = (sqrt(rr) + sqrt(rr′)) / (2s)
    q, h, h′, h″ = reflection_terms_second(w + u)
    E = exp(-a)
    Q, P = w * q, h + u * q
    F = -expm1(-a) + E * P
    dP = w / (2σ) * (h′ - 4u * h)
    d2P = w / (4σ^2) * ((w - u) * h″ - (1 + 4u * (w - u)) * h′ + 8u * h)
    Fσ = E * (dP - a / σ * Q)
    Fσσ = E * (d2P + 2a / σ * dP + a * (2 - a) / σ^2 * Q)
    invF = inv(F)
    return 4λ^2 * (Fσσ * invF - (Fσ * invF)^2)
end

# u = ln F with F = 1 - E Q, so ∂u = (E/F)(Q ∂a + 2w h ∂z) for either end, by ∂E = -E ∂a and
# ∂Q = w q′ ∂z = -2w h ∂z. With z = w + (|x| + |x′|)/(2√σ), ∂z/∂x = sgn(x)/(2√σ); a link that
# stays on one side has a = |x||x′|/σ and ∂a/∂x = x′/σ, and a crossing link has a = 0
# (docs/derivations.md §18). In the form ∇ᵣ u = A r + C r′ of `pair_action_gradients`:
# A = E w h/(F √σ |x|), B the same in |x′|, and C = E Q/(F σ) when the link stays on one side.
function pair_action_gradients(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    r, r′ = sqrt(rr), sqrt(rr′)
    w = U.g / (4λ) * s
    u = (r + r′) / (2s)
    q, h, _ = reflection_terms(w + u)
    E = exp(-a)
    F = -expm1(-a) + E * (h + u * q)
    EwhF = E * w * h / (F * s)
    # A r → ±EwhF as r → 0±: the gradient jumps at contact, and A = 0 there is its mean, which keeps A r finite
    return r > 0 ? EwhF / r : 0.0, r′ > 0 ? EwhF / r′ : 0.0, a > 0 ? E * w * q / (F * σ) : 0.0
end

# ∂_g of the coefficients of `pair_action_gradients`: only w = g√σ/(4λ) depends on g, ∂_g w = w/g, and through
# z = w + u, ∂_g q = -2h w/g and ∂_g h = h′ w/g, so that ∂_g (w h) = (w/g)(h + w h′), ∂_g (w q) = (w/g)(q - 2w h) and
# ∂_g F = E (h′ - 2u h) w/g; ∂_g ∂_τ u is `pair_action_mixed_derivative`.
function pair_action_derivative_and_gradients_parameter_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    r, r′ = sqrt(rr), sqrt(rr′)
    w = U.g / (4λ) * s
    u = (r + r′) / (2s)
    q, h, h′ = reflection_terms(w + u)
    E = exp(-a)
    F = -expm1(-a) + E * (h + u * q)
    k = w / U.g
    dF = E * (h′ - 2u * h) * k
    dwh = k * (h + w * h′)
    dEwhF = E * (dwh / F - w * h * dF / F^2) / s
    dC = a > 0 ? E * (k * (q - 2w * h) / F - w * q * dF / F^2) / σ : 0.0
    return pair_action_mixed_derivative(U, rr, rr′, dd, τ, λ), r > 0 ? dEwhF / r : 0.0, r′ > 0 ? dEwhF / r′ : 0.0, dC
end

# Under a uniform scale of the endpoints, the exact propagator's dimensionless variables
# transform as τ → τ/a² and g → ag. The τ derivative cancels the kinetic virial, leaving the
# pair-link term -g/(2τ) ∂g ln(ρ/ρ₀). With q = √π erfcx(w + u), q′ = -2h, and
# F = ρ/ρ₀ = -expm1(-a) + E(h + u q), this derivative is evaluated without differencing.
function pair_action_virial(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * sqrt(σ)
    u = (sqrt(rr) + sqrt(rr′)) / (2 * sqrt(σ))
    q, h, _ = reflection_terms(w + u)
    E = exp(-a)
    F = -expm1(-a) + E * (h + u * q)
    return E * w * (q - 2w * h) / (2τ * F)
end

# ∂_g ln(ρ/ρ₀) = -(√σ/(4λ)) E (q - 2w h) / F (docs/derivations.md §33).
function pair_action_parameter_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * s
    u = (sqrt(rr) + sqrt(rr′)) / (2s)
    q, h, _ = reflection_terms(w + u)
    E = exp(-a)
    F = -expm1(-a) + E * (h + u * q)
    return -E * s * (q - 2w * h) / (4λ * F)
end

# ∂_τ ∂_g ln(ρ/ρ₀) from F_κ, F_σ and F_{κσ} using only (q, h, h′) (docs/derivations.md §33).
function pair_action_mixed_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * s
    u = (sqrt(rr) + sqrt(rr′)) / (2s)
    q, h, h′ = reflection_terms(w + u)
    E = exp(-a)
    Q, P = w * q, h + u * q
    F = -expm1(-a) + E * P
    dP = w / (2σ) * (h′ - 4u * h)
    Fσ = E * (dP - a / σ * Q)
    A = q - 2w * h
    Fκ = -E * s * A
    dA_dσ = ((u - 2w) * h - w * (w - u) * h′) / σ
    Fκσ = -E * s * ((a + 0.5) / σ * A + dA_dσ)
    return 0.5 * (Fκσ * F - Fκ * Fσ) / F^2
end

# ∂_g pair_action_virial = (√σ / (8λτ)) [E (q - 6w h - 2w² h′) / F + w (E A / F)²]
# with A = q - 2w h and ∂_w F = -E A (docs/derivations.md §33).
function pair_action_virial_parameter_derivative(U::LiebLinigerInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    s = sqrt(σ)
    a = rod_exponent(0.0, rr, rr′, dd, σ)
    w = U.g / (4λ) * s
    u = (sqrt(rr) + sqrt(rr′)) / (2s)
    q, h, h′ = reflection_terms(w + u)
    E = exp(-a)
    F = -expm1(-a) + E * (h + u * q)
    A = q - 2w * h
    EA_F = E * A / F
    return s / (8λ * τ) * (E * (q - 6w * h - 2w * w * h′) / F + w * EA_F * EA_F)
end

"""
    HardRodInteraction(a)

One-dimensional hard rods of length `a ≥ 0`: two particles cannot come closer than `a`, and
`a = 0` is the hard-core point gas, the g → ∞ limit of [`LiebLinigerInteraction`](@ref)
(Tonks-Girardeau). The pair action is that of the exact two-body propagator
(`docs/derivations.md` §18). Outside the core the relative coordinate is free, and the wall
at |x| = a is a node: by the method of images about the wall, for a link from x to x′ on one
side of contact,

    ρ(x, x′) = ρ₀(x - x′) - ρ₀(|x| + |x′| - 2a),   ln(ρ/ρ₀) = ln(1 - exp(-(|x| - a)(|x′| - a)/σ)),

with σ = 2λτ, and ρ = 0 for a link with an end inside the core, |x| ≤ a, or one that crosses
contact. The moves accept a proposal with the pair weights Π (ρ/ρ₀) of its links, so a
proposal that puts a bead inside a core or lets two rods pass is rejected. A
[`System`](@ref) with this interaction needs `dim = 1`.

The rods map onto hard points in the reduced length L - N a, the gaps between neighbours
(Tonks): on a ring the spectrum is that of N free fermions on a ring of length L - N a
whose momenta are twisted by the total momentum K, kⱼ (L - N a) = 2π Iⱼ - K a (Iⱼ integer
for odd N, half-integer for even N), so for a > 0 the energy differs from that of hard
points on L - N a. For two rods the pair-product weight is the exact propagator; for
N > 2 it carries the error of the hard-core pair product when three rods meet within √σ
(`docs/derivations.md` §18).

In a periodic box the relative link is read as for every pair propagator
([`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry)). The relative coordinate of a pair moves on a
ring of length L - 2a between the two faces of the core, and the image of the far face,
left out, weighs exp(-(L - 2a)²/(4σ)) per link at the antipode, so [`System`](@ref) requires
L - 2a ≥ 8√σ, the bound of every pair propagator on the free length. The rods must fit:
the worldlines start straight and ordered at spacing 2 `initial_extent`/N, and N a at least
the box side (or that spacing at most `a`) throws an `ArgumentError`. The interaction has no finite range, so pairs are not pruned. Both
[`ThermodynamicEnergy`](@ref) and [`VirialEnergy`](@ref) are supported (via
[`pair_action_virial`](@ref PathIntegralMonteCarlo.pair_action_virial)). On a ring,
[`canonical_moves`](@ref) alone cannot reach the winding sectors because intermediate exchanges
cross; add [`Wind`](@ref) at moderate N or use [`worm_moves`](@ref).
"""
struct HardRodInteraction <: AbstractInteraction
    a::Float64
    function HardRodInteraction(a::Real)
        0 <= a < Inf || throw(ArgumentError("the rod length a must be non-negative and finite, got $a"))
        return new(Float64(a))
    end
end

has_virial(::HardRodInteraction) = true
has_pair_action_virial(::HardRodInteraction) = true
has_parameter_derivative(::HardRodInteraction) = true
has_pair_action_mixed_derivative(::HardRodInteraction) = true
has_pair_virial_parameter_derivative(::HardRodInteraction) = true
has_pair_action_gradients(::HardRodInteraction) = true
has_pair_action_gradients_parameter_derivative(::HardRodInteraction) = true

function prepare_interaction(U::HardRodInteraction, dim::Int, ::Float64, ::Float64)
    dim == 1 || throw(ArgumentError("HardRodInteraction needs dim = 1, got $dim"))
    return U
end

is_exact_propagator(::HardRodInteraction) = true
has_pair_action_second_derivative(::HardRodInteraction) = true
core_radius(U::HardRodInteraction) = U.a
has_impenetrable_core(::HardRodInteraction) = true
has_finite_correlator_variance(::HardRodInteraction) = false

# b = (|x| - a)(|x′| - a)/σ for a link on one side of contact with both ends outside the
# core, and 0 otherwise: ρ/ρ₀ = 1 - e⁻ᵇ. At a = 0 it is |x||x′|/σ when the link stays on one
# side and 0 when it crosses, (|x||x′| + x x′)/(2σ), the exponent of the probability e⁻ᵇ that
# the free link touches contact (`LiebLinigerInteraction`). 2x x′ = |x|² + |x′|² - |x - x′|²,
# so the side is read from the squared lengths exactly, without the rounding of
# (|x| + |x′|)² - dd.
@inline function rod_exponent(a::Float64, rr, rr′, dd, σ)
    rr + rr′ > dd || return 0.0
    gap, gap′ = sqrt(rr) - a, sqrt(rr′) - a
    gap > 0 && gap′ > 0 || return 0.0
    return a == 0 ? sqrt(rr * rr′) / σ : gap * gap′ / σ
end

# The image factor W = 1 - e⁻ᵇ of a flat hard wall, for a link whose ends lie at distances
# d and d′ from it, b = d d′/σ (`rod_exponent`, and the hard core of a
# `PairPotentialPropagator`): ln W, -Inf for a link of zero weight (b = 0).
@inline wall_log_weight(b::Float64) = log(-expm1(-b))

# σ ∂ ln W/∂σ = -b/(eᵇ - 1), since b ∝ 1/σ; -1 in the limit b → 0 at the wall.
@inline wall_log_derivative(b::Float64) = b > 0 ? -b / expm1(b) : -1.0

# (σ ∂_σ)² ln W = -b φ′(b) with φ(b) = -b/(eᵇ - 1) = -b e⁻ᵇ/(1 - e⁻ᵇ); written in e⁻ᵇ and
# 1 - e⁻ᵇ = -expm1(-b) so it never overflows for any b > 0, with a Taylor series for small b
# to avoid cancellation in (1 - e⁻ᵇ) - b.
@inline function wall_log_second_operator(b::Float64)
    b <= 0.0 && return 0.0
    if b < 1.0e-3
        b2 = b * b
        return -0.5 * b + b2 * (1 / 6 - b2 * (1 / 180 - b2 / 5040))
    end
    em = exp(-b)
    em == 0.0 && return 0.0
    om = -expm1(-b)
    return b * em * (om - b) / (om * om)
end

# ln(1 - e⁻ᵇ). Enters the acceptance of every move through the change of the summed pair
# action, exp(ΔS_pair).
pair_action(U::HardRodInteraction, rr, rr′, dd, τ, λ) = wall_log_weight(rod_exponent(U.a, rr, rr′, dd, 2λ * τ))

# ∂τ ln(1 - e⁻ᵇ) = (2λ/σ) σ ∂σ ln(1 - e⁻ᵇ), with ∂σ/∂τ = 2λ. A link of zero weight is never
# sampled; its derivative is returned as 0.
function pair_action_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0 || return 0.0
    return 2λ / σ * wall_log_derivative(b)
end

# ∂²_τ ln(1 - e⁻ᵇ) = (1/τ²) [(σ ∂_σ)² ln W - σ ∂_σ ln W] = (b / (τ² E)) (2 - b(E + 1)/E)
# with E = eᵇ - 1 (docs/derivations.md §35).
function pair_action_second_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0.0 || return 0.0
    return (wall_log_second_operator(b) - wall_log_derivative(b)) / (τ * τ)
end

# A dilation of endpoints at fixed rod length is equivalent to τ → τ/a² and a → a/a. The
# τ derivative cancels the kinetic virial, leaving a/(2τ) ∂a ln(ρ/ρ₀). A point hard core has
# no length scale and contributes zero.
function pair_action_virial(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    U.a == 0 && return 0.0
    rr + rr′ > dd || return 0.0
    gap, gap′ = sqrt(rr) - U.a, sqrt(rr′) - U.a
    gap > 0 && gap′ > 0 || return 0.0
    σ = 2λ * τ
    b = gap * gap′ / σ
    return -U.a * (gap + gap′) / (2τ * σ * expm1(b))
end

# ∇u = A r + C r′ of docs/derivations.md §18.1: with E = eᵇ - 1, ∂_b u = 1/E and ∂_x b = sgn(x)(|x′| - a)/σ,
# so A = -a/(σ E |x|), B = -a/(σ E |x′|) and C = 1/(σ E). A link of zero weight is never sampled.
function pair_action_gradients(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0 || return 0.0, 0.0, 0.0
    w = inv(σ * expm1(b))
    return -U.a * w / sqrt(rr), -U.a * w / sqrt(rr′), w
end

# The parameter of `Parameter.Interaction` is the rod length a. With b = (|x| - a)(|x′| - a)/σ,
# ∂_a b = -(g + g′)/σ for the gaps g = |x| - a, g′ = |x′| - a, so that
# ∂_a ln(1 - e⁻ᵇ) = ∂_a b/(eᵇ - 1). A link of zero weight is never sampled; its derivatives are 0.
function pair_action_parameter_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0 || return 0.0
    gaps = sqrt(rr) + sqrt(rr′) - 2U.a
    return -gaps / (σ * expm1(b))
end

# ∂_τ ln W = φ(b)/τ with φ(b) = -b/(eᵇ - 1) (`pair_action_derivative`, 2λ/σ = 1/τ), so
# ∂_a ∂_τ ln W = φ′(b) ∂_a b/τ with φ′(b) = -wall_log_second_operator(b)/b = e⁻ᵇ(b - (1 - e⁻ᵇ))/(1 - e⁻ᵇ)².
# Written via `wall_log_second_operator` so it never overflows for large b and stays free of cancellation for small b.
function pair_action_mixed_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0 || return 0.0
    gaps = sqrt(rr) + sqrt(rr′) - 2U.a
    return wall_log_second_operator(b) * gaps / (b * σ * τ)
end

# ∂_a of the link coefficients (`pair_action_gradients`): with w = 1/(σE) = e⁻ᵇ/(σ(1 - e⁻ᵇ)),
# E = eᵇ - 1 and h = g + g′, ∂_a w = (E + 1) h/(σ²E²) = e⁻ᵇ h/(σ(1 - e⁻ᵇ))², and
# ∂_a A = -(w + a ∂_a w)/|x|, ∂_a B = -(w + a ∂_a w)/|x′|, ∂_a C = ∂_a w; ∂_a ∂_τ u is
# `pair_action_mixed_derivative`. Written in e⁻ᵇ and 1 - e⁻ᵇ = -expm1(-b) so large b never
# overflows to NaN. The weight vanishes at contact, which moves with a, so the expectation has
# no surface term there.
function pair_action_derivative_and_gradients_parameter_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    σ = 2λ * τ
    b = rod_exponent(U.a, rr, rr′, dd, σ)
    b > 0 || return 0.0, 0.0, 0.0, 0.0
    em = exp(-b)
    em == 0.0 && return 0.0, 0.0, 0.0, 0.0
    r, r′ = sqrt(rr), sqrt(rr′)
    h = r + r′ - 2U.a
    om = -expm1(-b)
    w = em / (σ * om)
    dw = em * h / (σ * om)^2
    k = -(w + U.a * dw)
    return pair_action_mixed_derivative(U, rr, rr′, dd, τ, λ), k / r, k / r′, dw
end

# ∂_a of `pair_action_virial` = -a h/(2τσ E) with h = g + g′ and E = eᵇ - 1: ∂_a h = -2 and
# ∂_a E = eᵇ ∂_a b = -(E + 1) h/σ. Written in e⁻ᵇ and 1 - e⁻ᵇ = -expm1(-b) to avoid overflow.
function pair_action_virial_parameter_derivative(U::HardRodInteraction, rr, rr′, dd, τ, λ)
    rr + rr′ > dd || return 0.0
    gap, gap′ = sqrt(rr) - U.a, sqrt(rr′) - U.a
    gap > 0 && gap′ > 0 || return 0.0
    σ = 2λ * τ
    b = gap * gap′ / σ
    em = exp(-b)
    em == 0.0 && return 0.0
    h = gap + gap′
    om = -expm1(-b)
    return -((h - 2U.a) * em / om + U.a * em * h^2 / (σ * om^2)) / (2τ * σ)
end

# Zero-size tag for unchecked device-side reconstruction of validated structs in `Chains` (`rung_at`).
struct Unchecked end

"""
    ScaledInteraction(interaction, scale)

Pair interaction whose pair action (along with its τ-derivative, gradient, Hessian and
virial) is multiplied by a non-negative finite `scale`, bridging the non-interacting ideal
Bose gas (`scale = 0`) to the full `interaction` (`scale = 1`) within one concrete
[`System`](@ref) type for interaction-strength replica exchange ([`Tempering`](@ref); Zhao &
Todo, Phys. Rev. E 113, 065304 (2026), arXiv:2602.05500).

Preparing `ScaledInteraction(U, scale)` prepares `U`; passing an already-prepared interaction
(such as a [`ContactPropagator`](@ref PathIntegralMonteCarlo.ContactPropagator) or
[`PairPotentialPropagator`](@ref PathIntegralMonteCarlo.PairPotentialPropagator)) shares its immutable table
across every rung of the ladder without rebuilding it. At `scale = 0` every pair link has
zero action (including inside any hard core of `U`), so that rung samples the exact ideal
Bose gas. For primitive pair potentials such as [`HarmonicInteraction`](@ref), every
`scale >= 0` is exact under both [`Primitive`](@ref) and [`TakahashiImada`](@ref); for exact
pair propagators, intermediate rungs `0 < scale < 1` sample the power-tempered pair weight
ρ₀ (ρ/ρ₀)^scale while `scale = 1` reproduces `U` exactly.
"""
struct ScaledInteraction{U <: AbstractInteraction} <: AbstractInteraction
    interaction::U
    scale::Float64
    ScaledInteraction(::Unchecked, interaction::U, scale::Float64) where {U <: AbstractInteraction} = new{U}(interaction, scale)
    function ScaledInteraction(interaction::U, scale::Real) where {U <: AbstractInteraction}
        0 <= scale < Inf || throw(ArgumentError("scale must be non-negative and finite, got $scale"))
        return new{U}(interaction, Float64(scale))
    end
end

harmonic_coupling(S::ScaledInteraction) = S.scale * harmonic_coupling(S.interaction)
Base.:(==)(a::ScaledInteraction, b::ScaledInteraction) = a.scale == b.scale && a.interaction == b.interaction
interacting(S::ScaledInteraction) = interacting(S.interaction)
has_bead_terms(S::ScaledInteraction) = has_bead_terms(S.interaction)
is_anisotropic(S::ScaledInteraction) = is_anisotropic(S.interaction)
@inline has_tau_table(::Type{<:ScaledInteraction{U}}) where {U} = has_tau_table(U)
has_vector_gradient(S::ScaledInteraction) = has_vector_gradient(S.interaction)
# the derivative with respect to the scale is the gradient of the wrapped interaction itself
has_vector_gradient_parameter_derivative(S::ScaledInteraction) = has_vector_gradient(S.interaction)
has_unbounded_attraction(S::ScaledInteraction) = S.scale > 0.0 && has_unbounded_attraction(S.interaction)
needs_fixed_particle_number(S::ScaledInteraction) = S.scale > 0.0 && needs_fixed_particle_number(S.interaction)
repulsion_order(S::ScaledInteraction) = S.scale > 0.0 ? repulsion_order(S.interaction) : 0.0
attraction_order(S::ScaledInteraction) = S.scale > 0.0 ? attraction_order(S.interaction) : 0.0
interaction_self_energy(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : S.scale * interaction_self_energy(S.interaction)
interaction_tail_energy(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : S.scale * interaction_tail_energy(S.interaction)
interaction_tail_virial(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : S.scale * interaction_tail_virial(S.interaction)
cutoff_action_scale(S::ScaledInteraction, τ::Float64) = S.scale * cutoff_action_scale(S.interaction, τ)
is_exact_propagator(S::ScaledInteraction) = is_exact_propagator(S.interaction)
@inline link_zero_beyond_range(S::ScaledInteraction) =
    (S.scale == 0.0 && isfinite(interaction_range(S))) || link_zero_beyond_range(S.interaction)
has_pair_action_second_derivative(S::ScaledInteraction) = has_pair_action_second_derivative(S.interaction)
has_cell_scaling(S::ScaledInteraction) = has_cell_scaling(S.interaction)
cell_scaling_degree(S::ScaledInteraction) = cell_scaling_degree(S.interaction)
box_moving_core_ratio(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : box_moving_core_ratio(S.interaction)
has_virial(S::ScaledInteraction) = has_virial(S.interaction)
has_centroid_virial_gradient(S::ScaledInteraction) = has_centroid_virial_gradient(S.interaction)
has_pair_action_virial(S::ScaledInteraction) = has_pair_action_virial(S.interaction)
has_pair_action_gradients(S::ScaledInteraction) = has_pair_action_gradients(S.interaction)
virial_boundary_jump(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : S.scale * virial_boundary_jump(S.interaction)
has_impenetrable_core(S::ScaledInteraction) = S.scale > 0.0 && has_impenetrable_core(S.interaction)
scaled_away_core(S::ScaledInteraction) = S.scale == 0.0 && has_impenetrable_core(S.interaction)
has_gradient(S::ScaledInteraction) = has_gradient(S.interaction)
has_hessian(S::ScaledInteraction) = has_hessian(S.interaction)
has_vector_hessian(S::ScaledInteraction) = has_vector_hessian(S.interaction)
has_parameter_derivative(S::ScaledInteraction) = interacting(S.interaction)
has_linear_parameter_derivative(S::ScaledInteraction) = interacting(S.interaction)
@inline derivative_interaction(S::ScaledInteraction) = (S.interaction, 1.0)
has_pair_action_mixed_derivative(S::ScaledInteraction) = interacting(S.interaction)
has_pair_virial_parameter_derivative(S::ScaledInteraction) = has_virial(S.interaction)
has_centroid_virial_parameter_derivative(S::ScaledInteraction) = has_centroid_virial_gradient(S.interaction)
interaction_self_energy_parameter_derivative(S::ScaledInteraction) = interaction_self_energy(S.interaction)
interaction_tail_energy_parameter_derivative(S::ScaledInteraction) = interaction_tail_energy(S.interaction)
interaction_range(S::ScaledInteraction) = interaction_range(S.interaction)
potential_range(S::ScaledInteraction) = potential_range(S.interaction)
pair_cutoff(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : pair_cutoff(S.interaction)
core_radius(S::ScaledInteraction) = S.scale == 0.0 ? 0.0 : core_radius(S.interaction)

function prepare_interaction(S::ScaledInteraction, dim::Int, τ::Float64, λ::Float64)
    Up = prepare_interaction(S.interaction, dim, τ, λ)
    return Up === S.interaction ? S : ScaledInteraction(Up, S.scale)
end

function prepare_interaction(S::ScaledInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    Up = prepare_interaction(S.interaction, dim, τ, λ, cell)
    return Up === S.interaction ? S : ScaledInteraction(Up, S.scale)
end

@inline function bead_term(S::ScaledInteraction, rr)
    S.scale == 0.0 && return 0.0
    return S.scale * bead_term(S.interaction, rr)
end

@inline function bead_term_vec(S::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64)
    S.scale == 0.0 && return 0.0
    return S.scale * bead_term_vec(S.interaction, dx, dy, dz)
end

@inline bead_pair_action(S::ScaledInteraction, g, g′, τ) = bead_pair_action(S.interaction, g, g′, τ)
@inline bead_pair_action_derivative(S::ScaledInteraction, g, g′, τ) = bead_pair_action_derivative(S.interaction, g, g′, τ)

@inline function pair_value_and_gradient_vec(S::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64)
    S.scale == 0.0 && return (0.0, 0.0, 0.0, 0.0)
    v, gx, gy, gz = pair_value_and_gradient_vec(S.interaction, dx, dy, dz)
    return (S.scale * v, S.scale * gx, S.scale * gy, S.scale * gz)
end

@inline function pair_action(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action(S.interaction, rr, rr′, dd, τ, λ)
end

@inline function pair_action_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
end

@inline function pair_action_derivative(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_derivative(S.interaction, rr, rr′, dd, τ, λ)
end

@inline function pair_action_derivative_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_derivative_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
end

@inline function pair_action_second_derivative(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_second_derivative(S.interaction, rr, rr′, dd, τ, λ)
end

@inline function pair_action_second_derivative_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_second_derivative_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
end

@inline function pair_action_scaling(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_scaling(S.interaction, rr, rr′, dd, τ, λ)
end

@inline function pair_action_scaling_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_scaling_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
end

@inline function pair_virial(S::ScaledInteraction, rr)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_virial(S.interaction, rr)
end

@inline function pair_action_virial(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_virial(S.interaction, rr, rr′, dd, τ, λ)
end

@inline function pair_action_virial_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_action_virial_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
end

@inline function pair_action_gradients(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0, 0.0, 0.0
    A, B, C = pair_action_gradients(S.interaction, rr, rr′, dd, τ, λ)
    return S.scale * A, S.scale * B, S.scale * C
end

@inline function pair_action_gradients_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    g1, g2, g3, g1′, g2′, g3′ = pair_action_gradients_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    return S.scale * g1, S.scale * g2, S.scale * g3, S.scale * g1′, S.scale * g2′, S.scale * g3′
end

@inline function pair_action_derivative_and_gradients(S::ScaledInteraction, rr, rr′, dd, τ, λ)
    S.scale == 0.0 && return 0.0, 0.0, 0.0, 0.0
    du, A, B, C = pair_action_derivative_and_gradients(S.interaction, rr, rr′, dd, τ, λ)
    return S.scale * du, S.scale * A, S.scale * B, S.scale * C
end

@inline function pair_action_derivative_and_gradients_vec(S::ScaledInteraction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    S.scale == 0.0 && return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    du, g1, g2, g3, g1′, g2′, g3′ = pair_action_derivative_and_gradients_vec(S.interaction, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    return S.scale * du, S.scale * g1, S.scale * g2, S.scale * g3, S.scale * g1′, S.scale * g2′, S.scale * g3′
end

@inline function pair_gradient(S::ScaledInteraction, rr)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_gradient(S.interaction, rr)
end

@inline function pair_hessian(S::ScaledInteraction, rr)
    S.scale == 0.0 && return 0.0
    return S.scale * pair_hessian(S.interaction, rr)
end

@inline function pair_hessian_vec(S::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64)
    S.scale == 0.0 && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return map(h -> S.scale * h, pair_hessian_vec(S.interaction, dx, dy, dz))
end

@inline pair_action_parameter_derivative(S::ScaledInteraction, rr, rr′, dd, τ, λ) =
    pair_action(S.interaction, rr, rr′, dd, τ, λ)

@inline pair_action_mixed_derivative(S::ScaledInteraction, rr, rr′, dd, τ, λ) =
    pair_action_derivative(S.interaction, rr, rr′, dd, τ, λ)

@inline function pair_gradient_parameter_derivative(S::ScaledInteraction, rr)
    has_gradient(S.interaction) || throw(ArgumentError("pair_gradient_parameter_derivative of a ScaledInteraction needs an inner interaction with has_gradient == true, got $(typeof(S.interaction))"))
    return pair_gradient(S.interaction, rr)
end

@inline pair_hessian_parameter_derivative(S::ScaledInteraction, rr) =
    pair_hessian(S.interaction, rr)

@inline pair_virial_parameter_derivative(S::ScaledInteraction, rr) =
    pair_virial(S.interaction, rr)

@inline pair_action_virial_parameter_derivative(S::ScaledInteraction, rr, rr′, dd, τ, λ) =
    pair_action_virial(S.interaction, rr, rr′, dd, τ, λ)

@inline pair_value_and_gradient_parameter_derivative(S::ScaledInteraction, rr, τ, λ) =
    pair_value_and_gradient(S.interaction, rr, τ, λ)

@inline pair_value_and_gradient_vec_parameter_derivative(S::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64) =
    pair_value_and_gradient_vec(S.interaction, dx, dy, dz)

# Exact finite-M parameter derivatives of free energy and observables
# (docs/architecture/decisions/0118-parameter-derivatives.md, docs/derivations.md §33).

"""
    Parameter

Model parameter with respect to which [`FreeEnergyDerivative`](@ref),
[`ParameterDerivative`](@ref), [`ParameterOperator`](@ref), [`FidelitySusceptibility`](@ref),
and [`action_parameter_derivative`](@ref PathIntegralMonteCarlo.action_parameter_derivative)
differentiate at fixed bead count `M`, a value of type
`Parameter.T`:

- `Parameter.Interaction`: the primary coupling parameter of the system's pair interaction
  (`κ` for [`HarmonicInteraction`](@ref), `g` for [`LiebLinigerInteraction`](@ref),
  `ln a = -2π/g0` for [`ContactInteraction`](@ref) giving the 2D Tan contact, `g` for
  [`EwaldCoulombInteraction`](@ref), `D` for [`EwaldDipolarInteraction`](@ref), `a` for
  [`HardRodInteraction`](@ref), `g` for [`InverseSquareInteraction`](@ref), and `scale` for
  [`ScaledInteraction`](@ref)). An interaction without a coupling of its own (a primitive pair potential or a
  tabulated pair propagator, `has_strength_parameter`) has the strength α of `ScaledInteraction(U, α)` at
  α = 1, and an [`InteractionSum`](@ref) the common strength α of `α Σₖ uₖ` at α = 1.
  [`NoInteraction`](@ref) has no parameter and is refused;
- `Parameter.InteractionTerm(k)`: the parameter of `Parameter.Interaction` of the term `k` of
  [`interaction_terms`](@ref PathIntegralMonteCarlo.interaction_terms)`(U)` alone, the other terms held fixed: the
  dipole strength `D` of `InteractionSum(ContactInteraction(g0), EwaldDipolarInteraction(D))` with `k = 2`. A term
  of a nested sum is a term of the flattened sum, and a term of `ScaledInteraction(S, α)` of a sum `S` is
  `ScaledInteraction(Sₖ, α)`, whose parameter is its own scale. An interaction that is not a sum is its one
  term, `Parameter.InteractionTerm(1)` is then `Parameter.Interaction`;
- `Parameter.Potential`: the primary amplitude parameter of the external potential
  (`k` for [`HarmonicTrap`](@ref), `depth` for [`OpticalLattice`](@ref), and overall
  amplitude scale `α` at `α = 1` for [`StandingWaves`](@ref));
- `Parameter.ChemicalPotential`: the chemical potential `μ` in the [`GrandCanonical`](@ref)
  ensemble.
"""
module Parameter
    using EnumX: @enumx
    # the kind of parameter; `T` adds the term of the interaction, 0 for the whole of it
    @enumx Kind Interaction Potential ChemicalPotential
    # a term (≥ 1) only for the interaction; the potential and the chemical potential have term 0
    struct T
        kind::Kind.T
        term::Int
        function T(kind::Kind.T, term::Integer)
            term >= 0 || throw(ArgumentError("a parameter term is ≥ 0 (0 for the whole interaction), got $term"))
            kind == Kind.Interaction || term == 0 ||
                throw(ArgumentError("only Parameter.Interaction has terms; $kind has term 0, got $term"))
            return new(kind, Int(term))
        end
    end
    const Interaction = T(Kind.Interaction, 0)
    const Potential = T(Kind.Potential, 0)
    const ChemicalPotential = T(Kind.ChemicalPotential, 0)
    function InteractionTerm(k::Integer)
        k >= 1 || throw(ArgumentError("Parameter.InteractionTerm(k) needs a term k ≥ 1, got $k"))
        return T(Kind.Interaction, Int(k))
    end
    function Base.show(io::IO, p::T)
        p.term == 0 ? print(io, "Parameter.", p.kind) : print(io, "Parameter.InteractionTerm(", p.term, ")")
        return nothing
    end
end

# whether `parameter` is a parameter of the interaction, of the whole or of one term
is_interaction(parameter::Parameter.T) = parameter.kind == Parameter.Kind.Interaction

# `f(D)` with D the interaction whose parameter `term` of `Parameter.T` is: `U` itself for 0, its term `term` otherwise.
# The terms are a tuple of concrete types, unrolled here, so that `f` is compiled for each and the call is inferred.
# A term beyond the terms of `U` is refused: every public entry that takes a `Parameter.T` reaches the interaction here.
# The message is a constant, since the kernels compile this function through `observe!`.
@inline function with_differentiated(f::F, U::AbstractInteraction, term::Int) where {F}
    term == 0 && return f(U)
    return with_term(f, interaction_terms(U), term)
end
@inline with_term(f::F, t::Tuple, k::Int) where {F} = k == 1 ? f(first(t)) : with_term(f, Base.tail(t), k - 1)
with_term(::F, ::Tuple{}, ::Int) where {F} = throw_missing_term()
@noinline throw_missing_term() = throw(ArgumentError("Parameter.InteractionTerm(k) names a term the interaction does not have"))

# ---------------------------------------------------------------------------------------------
# Action and thermodynamic-energy parameter derivatives (exact at finite M)

# Pair-link ∂_θ u of the differentiated interaction `D` (`with_differentiated`) on the reading `link` of the interaction of
# `s`, which D takes in its own convention (`term_link`), with the Chin slice weights c_j, c_{j+1} where D is a pair
# potential whose force term couples the slice.
@inline function slice_pair_action_parameter_derivative(s::System, D::AbstractInteraction, link::Tuple, j::Int)
    # the weight of a sum or linear-parameter anisotropic interaction is linear in its strength: the derivative is the pair action of the base interaction
    if summed(D) || (is_anisotropic(D) && has_linear_parameter_derivative(D))
        U0, factor = derivative_interaction(D)
        return factor * slice_pair_action_at(s, U0, link, s.τ, j)
    end
    rr, rr′, dd = term_link(D, link)
    if s.action isa Chin && coupled_forces(s.action, D)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        u1 = pair_action_parameter_derivative(D, rr, rr, 0.0, s.τ, s.λ)
        u2 = pair_action_parameter_derivative(D, rr′, rr′, 0.0, s.τ, s.λ)
        return 0.5 * (c1 * u1 + c2 * u2)
    end
    return pair_action_parameter_derivative(D, rr, rr′, dd, s.τ, s.λ)
end

# Pair-link ∂_τ ∂_θ u of `D`, as above.
@inline function slice_pair_action_mixed_derivative(s::System, D::AbstractInteraction, link::Tuple, j::Int)
    if summed(D) || (is_anisotropic(D) && has_linear_parameter_derivative(D))
        U0, factor = derivative_interaction(D)
        return factor * slice_pair_action_derivative(s, U0, link, j)
    end
    rr, rr′, dd = term_link(D, link)
    if s.action isa Chin && coupled_forces(s.action, D)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        u1 = pair_action_mixed_derivative(D, rr, rr, 0.0, s.τ, s.λ)
        u2 = pair_action_mixed_derivative(D, rr′, rr′, 0.0, s.τ, s.λ)
        return 0.5 * (c1 * u1 + c2 * u2)
    end
    return pair_action_mixed_derivative(D, rr, rr′, dd, s.τ, s.λ)
end

# Sum the link derivatives of `D` over all links of pair (p, q), or use the unwrapped bead terms
# for interactions with a linear parameter derivative (such as `ScaledInteraction` or Ewald).
function add_pair_link_derivative(s::System, D::AbstractInteraction, p::Int, q::Int, total::Float64, mixed::Bool)
    U = s.interaction
    if has_linear_parameter_derivative(D) && has_bead_terms(D)
        U_base, factor = derivative_interaction(D)
        return add_beaded_pair_link_derivative(s, U_base, factor, p, q, total, mixed)
    end
    @inbounds for j in 1:link_count(s) # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        link = link_geometry(
            U, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
        )
        total += mixed ? slice_pair_action_mixed_derivative(s, D, link, j) :
            slice_pair_action_parameter_derivative(s, D, link, j)
    end
    return total
end

function add_beaded_pair_link_derivative(s::System, U0::AbstractInteraction, factor::Float64, p::Int, q::Int, total::Float64, mixed::Bool)
    M = s.M
    rr_buf = s.work.pair_rr
    acc = 0.0
    if is_anisotropic(U0)
        g = @inbounds bead_term_at(U0, view(s.r, :, 1, p), view(s.r, :, 1, q), s.cell)
        @inbounds for j in 1:(M - 1) # bounds: p, q ∈ 1:N and j, j+1 ∈ 1:M under the System shape invariant
            g′ = bead_term_at(U0, view(s.r, :, j + 1, p), view(s.r, :, j + 1, q), s.cell)
            acc += scaled_bead_link_term(s, U0, g, g′, j, mixed)
            g = g′
        end
        is_open_time(s) && return total + factor * acc
        p′, q′ = @inbounds s.next[p], s.next[q]
        g′ = @inbounds bead_term_at(U0, view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell)
        acc += scaled_bead_link_term(s, U0, g, g′, M, mixed)
        return total + factor * acc
    end
    worldline_squared_distances!(rr_buf, s.r, p, s.r, q, s.cell, M)
    g = @inbounds bead_term(U0, rr_buf[1])
    @inbounds for j in 1:(M - 1) # bounds: p, q ∈ 1:N and j, j+1 ∈ 1:M under the System shape invariant
        g′ = bead_term(U0, rr_buf[j + 1])
        acc += scaled_bead_link_term(s, U0, g, g′, j, mixed)
        g = g′
    end
    is_open_time(s) && return total + factor * acc
    p′, q′ = @inbounds s.next[p], s.next[q]
    g′ = @inbounds bead_term(U0, squared_distance(view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell))
    acc += scaled_bead_link_term(s, U0, g, g′, M, mixed)
    return total + factor * acc
end

@inline function scaled_bead_link_term(s::System, U0::AbstractInteraction, g::Float64, g′::Float64, j::Int, mixed::Bool)
    if s.action isa Chin && coupled_forces(s)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        return mixed ?
            0.5 * (c1 * bead_pair_action_derivative(U0, g, g, s.τ) + c2 * bead_pair_action_derivative(U0, g′, g′, s.τ)) :
            0.5 * (c1 * bead_pair_action(U0, g, g, s.τ) + c2 * bead_pair_action(U0, g′, g′, s.τ))
    end
    return mixed ? bead_pair_action_derivative(U0, g, g′, s.τ) : bead_pair_action(U0, g, g′, s.τ)
end

function sum_pair_link_derivatives(s::System, D::AbstractInteraction, mixed::Bool)
    return fold_interacting_pairs(s, 0.0) do acc, p, q
        add_pair_link_derivative(s, D, p, q, acc, mixed)
    end
end

# Coupled-force term Σ_j d_j (2 Σ_p F_{p,j} ⋅ ∂_θ F_{p,j}) on slice j for the parameter of the differentiated
# interaction `D`: Σ_p F_p ⋅ Σ_{q≠p} ∂_θ ∇U(r_{pq}) = Σ_{p<q} (F_p - F_q) ⋅ ∂_θ ∇U(r_{pq}), with the vector
# gradient `pair_gradient_vec_parameter_derivative` of D and F the total force of the interaction of `s`.
function coupled_interaction_force_dot(s::System, D::AbstractInteraction, j::Int)
    load_forces!(s, j)
    F = s.work.forces
    dim, cell = s.dim, s.cell
    total = fold_interacting_pairs(s, 0.0) do acc, p, q
        # bounds: p, q ∈ 1:n ≤ capacity and j ∈ 1:M under the System shape invariant
        @inbounds begin
            Δv = Separation(view(s.r, :, j, p), view(s.r, :, j, q), cell)
            h = pair_gradient_vec_parameter_derivative(D, Δv, squared_norm(Δv))
            acc + gradient_force_difference(h, Δv, F, p, q, dim)
        end
    end
    return 2.0 * total
end

# Populate `dF[:, 1:n]` with ∂_θ F_{p,j} on slice j for the parameter of the differentiated interaction `D`.
function fill_interaction_force_derivative!(dF::AbstractMatrix{Float64}, s::System, D::AbstractInteraction, j::Int)
    n, dim, cell = nparticles(s), s.dim, s.cell
    checkbounds(dF, 1:dim, 1:n)
    @inbounds for p in 1:n, a in 1:dim # bounds: checked above
        dF[a, p] = 0.0
    end
    foreach_interacting_pair(s) do p, q
        # bounds: dF checked above; s.r by System shape invariant with p, q ∈ 1:n ≤ capacity, j ∈ 1:M
        @inbounds begin
            Δv = Separation(view(s.r, :, j, p), view(s.r, :, j, q), cell)
            h = pair_gradient_vec_parameter_derivative(D, Δv, squared_norm(Δv))
            for a in 1:dim
                f = gradient_component(h, Δv, a)
                dF[a, p] += f
                dF[a, q] -= f
            end
        end
    end
    return nothing
end

# `dF` filled as above for the parameter of the interaction `parameter`, when that parameter enters the force term;
# returns whether it does (an exact propagator is not part of the force term).
function fill_interaction_force_derivative!(dF::AbstractMatrix{Float64}, s::System, parameter::Parameter.T, j::Int)
    return with_differentiated(s.interaction, parameter.term) do D
        coupled_forces(s.action, D) || return false
        fill_interaction_force_derivative!(dF, s, D, j)
        true
    end
end

# Per-slice (pot_part, force_part) for Parameter.Potential on slice j:
#   ∂_θ s_j = τ * pot_part + τ³ λ * force_part
Base.@propagate_inbounds @inline function potential_slice_derivative_parts(s::System, j::Int)
    @boundscheck (1 <= j <= s.M || throw(BoundsError(s.r, (:, j, :))))
    n, dim = nparticles(s), s.dim
    c, d = action_slice_weights(s, j)
    if s.action isa Primitive || d == 0.0
        pot = 0.0
        # bounds: j checked above; p ∈ 1:n ≤ capacity under the System shape invariant
        @inbounds for p in 1:n
            pot += potential_parameter_derivative(s.potential, view(s.r, :, j, p))
        end
        return c * pot, 0.0
    end
    if coupled_forces(s)
        load_forces!(s, j)
        F = s.work.forces
        dg = s.work.gradient
        pot, dot = 0.0, 0.0
        # bounds: j checked above; p ∈ 1:n ≤ capacity and a ∈ 1:dim under the System shape invariant
        @inbounds for p in 1:n
            pot += potential_and_gradient_parameter_derivative!(dg, s.potential, view(s.r, :, j, p))
            for a in 1:dim
                dot += F[a, p] * dg[a]
            end
        end
        return c * pot, d * (2.0 * dot)
    end
    g = s.work.gradient
    dg = view(s.work.hessian, :, 1)
    pot, dot = 0.0, 0.0
    # bounds: j checked above; p ∈ 1:n ≤ capacity and a ∈ 1:dim under the System shape invariant
    @inbounds for p in 1:n
        x = view(s.r, :, j, p)
        pot += potential_and_gradient_parameter_derivative!(dg, s.potential, x)
        potential_and_gradient!(g, s.potential, x)
        for a in 1:dim
            dot += g[a] * dg[a]
        end
    end
    return c * pot, d * (2.0 * dot)
end

# Sum (pot_part, force_part) for Parameter.Potential across all beads and slices:
#   ∂_θ S   = τ * pot_part + τ³ λ * force_part
#   ∂_θ E_th = (pot_part + 3 τ² λ * force_part) / M
function potential_action_derivative_parts(s::System)
    pot_part, force_part = 0.0, 0.0
    # bounds: j ∈ 1:s.M
    @inbounds for j in 1:s.M
        pot_j, force_j = potential_slice_derivative_parts(s, j)
        pot_part += pot_j
        force_part += force_j
    end
    return pot_part, force_part
end

# An exact propagator is not part of the force term, so its parameter leaves the force unchanged.
function interaction_force_derivative_part(s::System, D::AbstractInteraction)
    coupled_forces(s.action, D) || return 0.0
    total = 0.0
    for j in 1:s.M
        _, d = action_slice_weights(s, j)
        d != 0.0 && (total += d * coupled_interaction_force_dot(s, D, j))
    end
    return total
end

"""
    action_parameter_derivative(s::System, parameter::Parameter.T) -> Float64

Exact finite-`M` derivative ∂_θ S(X; θ) = -∂_θ ln W(X; θ) of the path-integral action of
the current configuration of `s` with respect to `parameter`. Zero-allocation on the
hot path. See [`FreeEnergyDerivative`](@ref) and [`ParameterDerivative`](@ref).
"""
function action_parameter_derivative(s::System, parameter::Parameter.T)
    if parameter.kind == Parameter.Kind.ChemicalPotential
        return -s.β * Float64(nparticles(s))
    elseif parameter.kind == Parameter.Kind.Potential
        pot_part, force_part = potential_action_derivative_parts(s)
        return s.τ * pot_part + s.τ^3 * s.λ * force_part
    else # Parameter.Interaction, of the whole or of one term
        return with_differentiated(s.interaction, parameter.term) do D
            pair_du = sum_pair_link_derivatives(s, D, false)
            n = nparticles(s)
            self_d = s.β * (Float64(n) * interaction_self_energy_parameter_derivative(D) + 0.5 * n * (n - 1) * interaction_tail_energy_parameter_derivative(D))
            force_d = interaction_force_derivative_part(s, D)
            -pair_du + self_d + s.τ^3 * s.λ * force_d
        end
    end
end

# Exact finite-M explicit derivative ∂_θ E_th(X; θ) = (1/n) ∂_τ (∂_θ S(X; θ)) for n links per worldline.
function thermodynamic_energy_parameter_derivative(s::System, parameter::Parameter.T)
    if parameter.kind == Parameter.Kind.ChemicalPotential
        return 0.0
    elseif parameter.kind == Parameter.Kind.Potential
        pot_part, force_part = potential_action_derivative_parts(s)
        return (pot_part + 3.0 * s.τ^2 * s.λ * force_part) / link_count(s)
    else # Parameter.Interaction, of the whole or of one term
        return with_differentiated(s.interaction, parameter.term) do D
            pair_d2u = sum_pair_link_derivatives(s, D, true)
            n = nparticles(s)
            self_d = Float64(n) * interaction_self_energy_parameter_derivative(D) + 0.5 * n * (n - 1) * interaction_tail_energy_parameter_derivative(D)
            force_d = interaction_force_derivative_part(s, D)
            -pair_d2u / link_count(s) + self_d + 3.0 * s.τ^2 * s.λ * force_d / link_count(s)
        end
    end
end

function check_parameter_support(f::SystemFacts, parameter::Parameter.T)
    if parameter.kind == Parameter.Kind.ChemicalPotential
        f.canonical && throw(ArgumentError("Parameter.ChemicalPotential requires the GrandCanonical ensemble"))
    elseif parameter.kind == Parameter.Kind.Potential
        f.potential_parameter_derivative || throw(ArgumentError("potential $(f.potential_type) does not implement has_parameter_derivative"))
    else # Parameter.Interaction, of the whole or of one term
        k = parameter.term
        f.interacting || throw(ArgumentError("the system has no interaction, so Parameter.Interaction has no parameter to differentiate"))
        k <= f.interaction_terms || throw(ArgumentError("$parameter: the interaction $(f.interaction_type) has $(f.interaction_terms) term(s)"))
        selected(f.interaction_parameter_derivative, k) || throw(ArgumentError("interaction $(f.interaction_type) does not implement has_parameter_derivative" * (k == 0 ? "" : " for term $k")))
        f.coupled_forces && !selected(f.vector_force_parameter_derivative, k) &&
            throw(ArgumentError("the derivative of the total force of $(nameof(f.action_type)) needs the derivative of the vector pair gradient: implement PathIntegralMonteCarlo.pair_value_and_gradient_vec_parameter_derivative and declare PathIntegralMonteCarlo.has_vector_gradient_parameter_derivative(U) = true for $(f.interaction_type)"))
        selected(f.scaled_away_core, k) &&
            throw(ArgumentError("$parameter on ScaledInteraction at scale = 0 is undefined when the wrapped interaction has an impenetrable core"))
        selected(f.moving_core_bounded, k) || throw(
            ArgumentError(
                "$parameter of $(f.interaction_type) moves its hard core, on which the weight jumps, and leaves out the surface term " *
                    "of that motion, which no configuration carries: at a/√(2λτ) above $MOVING_CORE_LIMIT the term exceeds 10⁻⁶ " *
                    "of the estimator (docs/derivations.md §33); use a smaller scattering length or a larger time step",
            ),
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# FreeEnergyDerivative

"""
    FreeEnergyDerivative(s; parameter = Parameter.Interaction)

Exact finite-`M` derivative of the free energy F = -(1/β) ln Z (or grand potential Ω in the
[`GrandCanonical`](@ref) ensemble) with respect to `parameter` ([`Parameter`](@ref)):

    ∂F/∂θ = (1/β) ⟨∂_θ S⟩,

with ∂_θ S = [`action_parameter_derivative`](@ref PathIntegralMonteCarlo.action_parameter_derivative)`(s, parameter)`.

Notable physical cases:
- `LiebLinigerInteraction(g)` with `Parameter.Interaction`: ∂F/∂g, proportional to the
  exact finite-`M` 1D Tan contact;
- `ContactInteraction(g0)` with `Parameter.Interaction`: ∂F/∂(ln a) = (λ/2π) C_{2D}, the
  2D Tan contact. Each sample is the exact derivative of the sampled weight of its configuration,
  but the hard core moves with a and the weight jumps on it, so the expectation leaves out the
  surface term of that motion; it is refused where a/√(2λτ) > 0.02, and below that the term is
  under 10⁻⁶ of the estimate (about 0.6 (a/√(2λτ))^3.5 for two particles, `docs/derivations.md` §33);
- `ScaledInteraction(U, scale)` with `Parameter.Interaction`: ∂F/∂scale for thermodynamic
  integration from the ideal gas (`scale = 0`) to the interacting system (`scale = 1`); a primitive
  pair potential or a tabulated pair propagator on its own gives the same at `scale = 1`;
- `HardRodInteraction(a)` with `Parameter.Interaction`: ∂F/∂a, the rod length;
- `EwaldCoulombInteraction(g)` / `EwaldDipolarInteraction(D)` with `Parameter.Interaction`:
  ∂F/∂g or ∂F/∂D directly (linear in the coupling, including the Madelung self-energy);
- `HarmonicTrap(k)` / `OpticalLattice(depth, ...)` with `Parameter.Potential`: ∂F/∂k or
  ∂F/∂depth (exact under [`Primitive`](@ref), [`TakahashiImada`](@ref) and [`Chin`](@ref));
- `GrandCanonical(μ)` with `Parameter.ChemicalPotential`: ∂Ω/∂μ = -⟨N⟩.

`estimate(d)` returns `(; mean, error, effective_samples, slow_excess, chains, plateau)` via [`BinningAccumulator`](@ref).
Throws an `ArgumentError` at construction if `s` does not support `parameter`, and on [`OpenTime`](@ref), where
the mean of [`ParameterOperator`](@ref) at the middle of the path is the derivative of the ground-state energy.
"""
struct FreeEnergyDerivative{A <: BinningAccumulator}
    parameter::Parameter.T
    acc::A
end

FreeEnergyDerivative(s::System; kwargs...) = FreeEnergyDerivative(SystemFacts(s); kwargs...)
@noinline function FreeEnergyDerivative(f::SystemFacts; parameter::Parameter.T = Parameter.Interaction)
    d = FreeEnergyDerivative(parameter, BinningAccumulator())
    check_observable(d, f)
    return d
end

const FREE_ENERGY_OF_OPEN_PATH = "⟨ψ_T|e^{-βH}|ψ_T⟩ is no partition function, and the derivative of its logarithm reaches that of the ground-state energy only as 1/β; average ParameterOperator(parameter)(s, j) over the slices cld(M, 2) and cld(M, 2) + 1 in a function channel of TimeSeries, which converges exponentially"
function check_observable(d::FreeEnergyDerivative, f::SystemFacts)
    refuse_open_time_observable("FreeEnergyDerivative", f, FREE_ENERGY_OF_OPEN_PATH)
    return check_parameter_support(f, d.parameter)
end

function observe!(d::FreeEnergyDerivative, s::System)
    push!(d.acc, action_parameter_derivative(s, d.parameter) / s.β)
    return nothing
end

estimate(d::FreeEnergyDerivative) = estimate(d.acc)
replica_error(d::FreeEnergyDerivative) = replica_error(d.acc)

struct FreeEnergyDerivativeSample <: StatelessSampleToken
    parameter::Parameter.T
end

has_observable_sample(::FreeEnergyDerivative) = true
stateless_sample_token(d::FreeEnergyDerivative) = FreeEnergyDerivativeSample(d.parameter)
observable_sample(d::FreeEnergyDerivativeSample, s::System) = (action_parameter_derivative(s, d.parameter) / s.β, 1.0)
observable_sample(d::FreeEnergyDerivative, s::System) = observable_sample(stateless_sample_token(d), s)

# ---------------------------------------------------------------------------------------------
# ParameterDerivative

"""
    observable_sample_and_derivative(obs, s::System, parameter::Parameter.T) -> NTuple{4, Float64}

Configuration sample `(A, B, ∂_θ A, ∂_θ B)` for a scalar observable `obs` whose expectation
value is `⟨A⟩ / ⟨B⟩` (with `B = 1.0`, `∂_θ B = 0.0` for a direct average). Used by
[`ParameterDerivative`](@ref) to compute the exact finite-`M` derivative

    ∂_θ (⟨A⟩ / ⟨B⟩) = ⟨∂_θ A - A ∂_θ S⟩ / ⟨B⟩ - (⟨A⟩ / ⟨B⟩²) ⟨∂_θ B - B ∂_θ S⟩.

User-defined scalar observables can extend this function to support [`ParameterDerivative`](@ref).
Implementations must leave `s` unmodified; [`ParameterDerivative`](@ref) isolates non-built-in
observables across replicas and batched chains so mutable scratch fields on `obs` do not alias
or race.
"""
function observable_sample_and_derivative end

"""
    has_observable_derivative(obs) -> Bool

Whether `obs` implements [`observable_sample_and_derivative`](@ref
PathIntegralMonteCarlo.observable_sample_and_derivative) for use with [`ParameterDerivative`](@ref). Default
`false`.
"""
has_observable_derivative(::Any) = false
has_observable_derivative(::ThermodynamicEnergy) = true
has_observable_derivative(::VirialEnergy) = true
has_observable_derivative(::CentroidVirialEnergy) = true
has_observable_derivative(::ParticleNumber) = true
has_observable_derivative(::PairDistance) = true
has_observable_derivative(::PermutationCycles) = true
has_observable_derivative(::WindingNumber) = true
has_observable_derivative(::WindingSuperfluidFraction) = true
has_observable_derivative(::RotationalSuperfluidFraction) = true

function check_observable_derivative_support(::ThermodynamicEnergy, f::SystemFacts, parameter::Parameter.T)
    if is_interaction(parameter) && !selected(f.pair_action_mixed_derivative, parameter.term)
        throw(ArgumentError("ParameterDerivative of ThermodynamicEnergy with $parameter requires has_pair_action_mixed_derivative of the interaction"))
    end
    return nothing
end
function check_observable_derivative_support(::VirialEnergy, f::SystemFacts, parameter::Parameter.T)
    if is_interaction(parameter) && !selected(f.pair_virial_parameter_derivative, parameter.term)
        throw(ArgumentError("ParameterDerivative of VirialEnergy with $parameter is not supported for $(f.interaction_type)"))
    end
    return nothing
end
function check_observable_derivative_support(::CentroidVirialEnergy, f::SystemFacts, parameter::Parameter.T)
    if is_interaction(parameter) && !selected(f.centroid_virial_parameter_derivative, parameter.term)
        throw(ArgumentError("ParameterDerivative of CentroidVirialEnergy with $parameter is not supported for $(f.interaction_type)"))
    end
    return nothing
end
function check_observable_derivative_support(::PairDistance, f::SystemFacts, ::Parameter.T)
    return refuse_open_time_observable("ParameterDerivative of PairDistance", f, "its sample averages over every slice of a ring")
end
function check_observable_derivative_support(obs, ::SystemFacts, ::Parameter.T)
    has_observable_derivative(obs) ||
        throw(ArgumentError("ParameterDerivative does not support observable $(typeof(obs)); implement PathIntegralMonteCarlo.has_observable_derivative and PathIntegralMonteCarlo.observable_sample_and_derivative"))
    return nothing
end

function observable_sample_and_derivative(::StatelessSample{StatelessSampleKind.ThermodynamicEnergy}, s::System, parameter::Parameter.T)
    return (thermodynamic_energy(s), 1.0, thermodynamic_energy_parameter_derivative(s, parameter), 0.0)
end

function observable_sample_and_derivative(::StatelessSample{StatelessSampleKind.VirialEnergy}, s::System, parameter::Parameter.T)
    return (virial_energy(s), 1.0, virial_energy_parameter_derivative(s, parameter), 0.0)
end

observable_sample_and_derivative(o::ThermodynamicEnergy, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::VirialEnergy, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)

function observable_sample_and_derivative(e::CentroidVirialEnergy, s::System, parameter::Parameter.T)
    val = centroid_virial_energy(e, s)
    return (val, 1.0, centroid_virial_energy_parameter_derivative(e.delta, s, parameter), 0.0)
end

# ---------------------------------------------------------------------------------------------
# Exact finite-M explicit derivatives of VirialEnergy and CentroidVirialEnergy

# `total` plus ∂_θ of the virial of the pair (p, q) for the parameter of the differentiated interaction `D`
function add_pair_virial_derivatives(s::System, D::AbstractInteraction, p::Int, q::Int, total::Float64)
    U = D
    # linear in the strength of a sum or anisotropic exact propagator: the derivative of the virial of a pair is the virial of the base interaction
    if summed(U) || (is_anisotropic(U) && has_pair_action_virial(U))
        U0, factor = derivative_interaction(U)
        return total + factor * add_pair_virials(s, U0, p, q, 0.0)
    end
    if has_pair_action_virial(U)
        @inbounds for j in 1:s.M # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            link = link_geometry(
                s.interaction, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
            )
            total += pair_action_virial_parameter_derivative(U, term_link(U, link)..., s.τ, s.λ)
        end
    elseif is_anisotropic(U)
        # linear in the coupling: ∂_θ (V + r·∇V/2) = factor (V + r·∇V/2) of the base interaction
        U_base, factor = derivative_interaction(U)
        @inbounds for j in 1:s.M # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant, and the coordinate 3 ≤ dim since `check_bead_terms` requires dim = 3 of an anisotropic interaction when the System is built
            rx = min_image(s.r[1, j, p] - s.r[1, j, q], s.cell, 1)
            ry = min_image(s.r[2, j, p] - s.r[2, j, q], s.cell, 2)
            rz = min_image(s.r[3, j, p] - s.r[3, j, q], s.cell, 3)
            u, gx, gy, gz = pair_value_and_gradient_vec(U_base, rx, ry, rz)
            total += factor * slice_position_weight(s, j) * (u + 0.5 * (rx * gx + ry * gy + rz * gz))
        end
    else
        @inbounds for j in 1:s.M # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
            total += slice_position_weight(s, j) * pair_virial_parameter_derivative(U, squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), s.cell))
        end
    end
    return total
end

# ∂_θ of the Hessian tensor of the differentiated interaction `D` (the whole interaction or one term): factor × the tensor
# of its base for an anisotropic `D`, linear in θ, and g′ δ + (h′ - g′) r r / r² from the parameter derivatives of the
# radial gradient and Hessian for an isotropic one
@inline function pair_hessian_vec_parameter_derivative(D::AbstractInteraction, rx::Float64, ry::Float64, rz::Float64)
    if is_anisotropic(D)
        U0, factor = derivative_interaction(D)
        return map(h -> factor * h, pair_hessian_vec(U0, rx, ry, rz))
    end
    rr = (rx * rx + ry * ry) + rz * rz
    g = pair_gradient_parameter_derivative(D, rr)
    k = rr > 0.0 ? (pair_hessian_parameter_derivative(D, rr) - g) / rr : 0.0
    return (g + k * rx * rx, g + k * ry * ry, g + k * rz * rz, k * rx * ry, k * rx * rz, k * ry * rz)
end

function virial_coupled_slice_derivative(s::System, D::AbstractInteraction, dF::AbstractMatrix{Float64}, j::Int, is_potential::Bool)
    x, F, H = s.work.trial, s.work.forces, s.work.hessian
    n, dim, cell = nparticles(s), s.dim, s.cell
    F_dot, dQ = 0.0, 0.0
    @inbounds for p in 1:n # bounds: p ∈ 1:n ≤ capacity, a, b ∈ 1:dim on x, F, dF, H
        for a in 1:dim
            F_dot += F[a, p] * dF[a, p]
        end
        xp = view(x, :, p)
        hessian!(H, s.potential, xp)
        for a in 1:dim, b in 1:dim
            dQ += xp[a] * H[a, b] * dF[b, p]
        end
        if is_potential
            hessian_parameter_derivative!(H, s.potential, xp)
            for a in 1:dim, b in 1:dim
                dQ += xp[a] * H[a, b] * F[b, p]
            end
        end
    end
    dQ = fold_interacting_pairs(s, dQ) do acc, p, q
        # bounds: p, q ∈ 1:n ≤ capacity, a ∈ 1:dim on x, F, dF under the System shape invariant, and dim = 3 for a
        # primitive anisotropic interaction (`check_bead_terms`)
        @inbounds begin
            if has_primitive_anisotropic(s.interaction)
                # r·H·(dF_p - dF_q) + r·∂_θH·(F_p - F_q), with ∂_θH that of the differentiated interaction D
                rx, ry, rz = min_image(x[1, p] - x[1, q], cell, 1), min_image(x[2, p] - x[2, q], cell, 2), min_image(x[3, p] - x[3, q], cell, 3)
                acc += hessian_form(pair_hessian_vec(s.interaction, rx, ry, rz), rx, ry, rz, dF[1, p] - dF[1, q], dF[2, p] - dF[2, q], dF[3, p] - dF[3, q])
                is_potential || (acc += hessian_form(pair_hessian_vec_parameter_derivative(D, rx, ry, rz), rx, ry, rz, F[1, p] - F[1, q], F[2, p] - F[2, q], F[3, p] - F[3, q]))
                return acc
            end
            rr, rF, r_dF = 0.0, 0.0, 0.0
            for a in 1:dim
                Δ = min_image(x[a, p] - x[a, q], cell, a)
                rr += Δ * Δ
                rF += Δ * (F[a, p] - F[a, q])
                r_dF += Δ * (dF[a, p] - dF[a, q])
            end
            acc += pair_hessian(s.interaction, rr) * r_dF
            is_potential || (acc += pair_hessian_parameter_derivative(D, rr) * rF)
            acc
        end
    end
    return 6.0 * F_dot + dQ
end

function virial_energy_parameter_derivative(s::System, parameter::Parameter.T)
    parameter.kind == Parameter.Kind.ChemicalPotential && return 0.0
    n, M, dim = nparticles(s), s.M, s.dim
    n == 0 && return 0.0
    total = 0.0
    if parameter.kind == Parameter.Kind.Potential
        if s.action isa Primitive
            dg = s.work.gradient
            @inbounds for j in 1:M, p in 1:n # bounds: p ∈ 1:n ≤ capacity, j ∈ 1:M, a ∈ 1:dim
                x = view(s.r, :, j, p)
                dv = potential_and_gradient_parameter_derivative!(dg, s.potential, x)
                xdg = 0.0
                for a in 1:dim
                    xdg += x[a] * dg[a]
                end
                total += dv + 0.5 * xdg
            end
            return total / M
        end
        if coupled_forces(s)
            dg = s.work.gradient
            dF = s.work.slice
            @inbounds for j in 1:M # bounds: j ∈ 1:M, p ∈ 1:n ≤ capacity, a ∈ 1:dim
                c, d = action_slice_weights(s.action, j)
                for p in 1:n
                    x = view(s.r, :, j, p)
                    dv = potential_and_gradient_parameter_derivative!(dg, s.potential, x)
                    xdg = 0.0
                    for a in 1:dim
                        xdg += x[a] * dg[a]
                        dF[a, p] = dg[a]
                    end
                    total += c * (dv + 0.5 * xdg)
                end
                if d != 0.0
                    load_forces!(s, j)
                    total += d * s.τ^2 * s.λ * virial_coupled_slice_derivative(s, s.interaction, dF, j, true)
                end
            end
            return total / M
        end
        g = s.work.gradient
        dg = view(s.work.slice, :, 1)
        H = s.work.hessian
        @inbounds for j in 1:M # bounds: j ∈ 1:M, p ∈ 1:n ≤ capacity, a, b ∈ 1:dim
            c, d = action_slice_weights(s.action, j)
            for p in 1:n
                x = view(s.r, :, j, p)
                dv = potential_and_gradient_parameter_derivative!(dg, s.potential, x)
                xdg = 0.0
                for a in 1:dim
                    xdg += x[a] * dg[a]
                end
                total += c * (dv + 0.5 * xdg)
                if d != 0.0
                    potential_and_gradient!(g, s.potential, x)
                    hessian!(H, s.potential, x)
                    Gdot, xHdg, xdHg = 0.0, 0.0, 0.0
                    for a in 1:dim
                        Gdot += g[a] * dg[a]
                        for b in 1:dim
                            xHdg += x[a] * H[a, b] * dg[b]
                        end
                    end
                    hessian_parameter_derivative!(H, s.potential, x)
                    for a in 1:dim, b in 1:dim
                        xdHg += x[a] * H[a, b] * g[b]
                    end
                    total += d * s.τ^2 * s.λ * (6.0 * Gdot + xHdg + xdHg)
                end
            end
        end
        return total / M
    end
    # Parameter.Interaction, of the whole or of one term
    return with_differentiated(D -> interaction_virial_energy_derivative(s, D), s.interaction, parameter.term)
end

function interaction_virial_energy_derivative(s::System, D::AbstractInteraction)
    n, M = nparticles(s), s.M
    init = Float64(M) * (Float64(n) * interaction_self_energy_parameter_derivative(D) + 0.5 * n * (n - 1) * interaction_tail_energy_parameter_derivative(D))
    total = fold_interacting_pairs(s, init) do acc, p, q
        add_pair_virial_derivatives(s, D, p, q, acc)
    end
    if coupled_forces(s.action, D)
        dF = s.work.slice
        for j in 1:M
            _, d = action_slice_weights(s.action, j)
            d == 0.0 && continue
            load_forces!(s, j)
            fill_interaction_force_derivative!(dF, s, D, j)
            total += d * s.τ^2 * s.λ * virial_coupled_slice_derivative(s, D, dF, j, false)
        end
    end
    return total / M
end

function centroid_coupled_slice_derivative(s::System, D::AbstractInteraction, delta::AbstractArray{Float64, 3}, dF::AbstractMatrix{Float64}, j::Int, is_potential::Bool)
    x, F, H = s.work.trial, s.work.forces, s.work.hessian
    n, dim, cell = nparticles(s), s.dim, s.cell
    checkbounds(delta, 1:dim, j, 1:n)
    F_dot, dQ = 0.0, 0.0
    @inbounds for p in 1:n # bounds: delta checked above; x, F, dF, H follow System shape invariant
        for a in 1:dim
            F_dot += F[a, p] * dF[a, p]
        end
        xp = view(x, :, p)
        hessian!(H, s.potential, xp)
        for a in 1:dim, b in 1:dim
            dQ += delta[a, j, p] * H[a, b] * dF[b, p]
        end
        if is_potential
            hessian_parameter_derivative!(H, s.potential, xp)
            for a in 1:dim, b in 1:dim
                dQ += delta[a, j, p] * H[a, b] * F[b, p]
            end
        end
    end
    dQ = fold_interacting_pairs(s, dQ) do acc, p, q
        # bounds: delta checked above; p, q ∈ 1:n ≤ capacity under the System shape invariant
        @inbounds acc + centroid_coupled_pair_derivative_term(s, D, x, F, dF, delta, p, q, j, dim, cell, is_potential)
    end
    return 6.0 * F_dot + dQ
end

Base.@propagate_inbounds @inline function centroid_coupled_pair_derivative_term(
        s::System, D::AbstractInteraction, x::AbstractMatrix{Float64}, F::AbstractMatrix{Float64}, dF::AbstractMatrix{Float64},
        delta::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, dim::Int, cell::Box, is_potential::Bool,
    )
    if has_primitive_anisotropic(s.interaction)
        # δR_pq·H·(dF_p - dF_q) + δR_pq·∂_θH·(F_p - F_q), with ∂_θH that of the differentiated interaction D
        rx, ry, rz = min_image(x[1, p] - x[1, q], cell, 1), min_image(x[2, p] - x[2, q], cell, 2), min_image(x[3, p] - x[3, q], cell, 3)
        ux, uy, uz = delta[1, j, p] - delta[1, j, q], delta[2, j, p] - delta[2, j, q], delta[3, j, p] - delta[3, j, q]
        term = hessian_form(pair_hessian_vec(s.interaction, rx, ry, rz), ux, uy, uz, dF[1, p] - dF[1, q], dF[2, p] - dF[2, q], dF[3, p] - dF[3, q])
        is_potential || (term += hessian_form(pair_hessian_vec_parameter_derivative(D, rx, ry, rz), ux, uy, uz, F[1, p] - F[1, q], F[2, p] - F[2, q], F[3, p] - F[3, q]))
        return term
    end
    rr, dRdF, dRd_dF, dRr, dFr, d_dFr = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for a in 1:dim
        r_a = min_image(x[a, p] - x[a, q], cell, a)
        dR_a = delta[a, j, p] - delta[a, j, q]
        dF_a = F[a, p] - F[a, q]
        ddF_a = dF[a, p] - dF[a, q]
        rr += r_a * r_a
        dRdF += dR_a * dF_a
        dRd_dF += dR_a * ddF_a
        dRr += dR_a * r_a
        dFr += dF_a * r_a
        d_dFr += ddF_a * r_a
    end
    g1 = pair_gradient(s.interaction, rr)
    g2 = pair_hessian(s.interaction, rr)
    term = g1 * dRd_dF
    if rr > 0.0
        term += (g2 - g1) * (dRr * d_dFr / rr)
    end
    if !is_potential
        dg1 = pair_gradient_parameter_derivative(D, rr)
        dg2 = pair_hessian_parameter_derivative(D, rr)
        term += dg1 * dRdF
        if rr > 0.0
            term += (dg2 - dg1) * (dRr * dFr / rr)
        end
    end
    return term
end

Base.@propagate_inbounds @inline function centroid_pair_virial_bead_derivative(
        U::AbstractInteraction, r::AbstractArray{Float64, 3}, delta::AbstractArray{Float64, 3},
        p::Int, q::Int, j::Int, dim::Int, cell::Box, τ::Float64, λ::Float64,
    )
    if is_anisotropic(U)
        rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        ry = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        rz = min_image(r[3, j, p] - r[3, j, q], cell, 3)
        u, gx, gy, gz = pair_value_and_gradient_vec_parameter_derivative(U, rx, ry, rz)
        return u + 0.5 * (
            gx * (delta[1, j, p] - delta[1, j, q]) +
                gy * (delta[2, j, p] - delta[2, j, q]) +
                gz * (delta[3, j, p] - delta[3, j, q])
        )
    end
    rr, dRr = 0.0, 0.0
    for a in 1:dim
        r_a = min_image(r[a, j, p] - r[a, j, q], cell, a)
        rr += r_a * r_a
        dRr += (delta[a, j, p] - delta[a, j, q]) * r_a
    end
    u, g = pair_value_and_gradient_parameter_derivative(U, rr, τ, λ)
    return u + 0.5 * g * dRr
end

function add_centroid_pair_virial_derivatives(s::System, D::AbstractInteraction, delta::AbstractArray{Float64, 3}, p::Int, q::Int, total::Float64)
    U, M, dim, cell, τ, λ = D, s.M, s.dim, s.cell, s.τ, s.λ
    checkbounds(delta, 1:dim, 1:M, 1:nparticles(s))
    if summed(U)
        U0, factor = derivative_interaction(U)
        return total + factor * add_centroid_pair_virials(s, U0, delta, p, q, 0.0)
    end
    if has_pair_action_gradients(U) && has_linear_parameter_derivative(U)
        U_base, factor = derivative_interaction(U)
        acc = 0.0
        @inbounds for j in 1:M # bounds: delta checked above; s.r, s.next by System shape invariant
            acc += is_anisotropic(U_base) ?
                centroid_pair_virial_vec_link(U_base, s.r, s.next, delta, p, q, j, M, dim, cell, τ, λ) :
                centroid_pair_virial_link(U_base, s.r, s.next, delta, p, q, j, M, dim, cell, τ, λ)
        end
        total += factor * acc
    elseif has_pair_action_gradients_parameter_derivative(U)
        @inbounds for j in 1:M # bounds: delta checked above; s.r, s.next by System shape invariant
            total += centroid_pair_virial_link(U, s.r, s.next, delta, p, q, j, M, dim, cell, τ, λ, pair_action_derivative_and_gradients_parameter_derivative)
        end
    else
        @inbounds for j in 1:M # bounds: delta checked above; s.r by System shape invariant
            total += slice_position_weight(s, j) * centroid_pair_virial_bead_derivative(U, s.r, delta, p, q, j, dim, cell, τ, λ)
        end
    end
    return total
end

# Explicit derivative ∂_θ E_cvir, assuming `delta` holds the current configuration's centroid
# displacements populated by `centroid_virial_energy`. The slice weights (c_j, d_j) of the action
# are the only place that the action enters (docs/derivations.md §23.1).
function centroid_virial_energy_parameter_derivative(delta::AbstractArray{Float64, 3}, s::System, parameter::Parameter.T)
    parameter.kind == Parameter.Kind.ChemicalPotential && return 0.0
    n, M, dim = nparticles(s), s.M, s.dim
    n == 0 && return 0.0
    checkbounds(delta, 1:dim, 1:M, 1:n)
    total = 0.0
    if parameter.kind == Parameter.Kind.Potential
        dg = s.work.gradient
        dF = s.work.slice
        g = view(dF, :, 1)   # the gradient itself, where the bead term needs it (not with coupled forces)
        H = s.work.hessian
        @inbounds for j in 1:M # bounds: delta checked above; s arrays by System shape invariant
            c, d = action_slice_weights(s.action, j)
            for p in 1:n
                x = view(s.r, :, j, p)
                dv = potential_and_gradient_parameter_derivative!(dg, s.potential, x)
                dR_dg = 0.0
                for a in 1:dim
                    dR_dg += delta[a, j, p] * dg[a]
                    coupled_forces(s) && (dF[a, p] = dg[a])
                end
                total += c * (dv + 0.5 * dR_dg)
                if d != 0.0 && !coupled_forces(s)
                    potential_and_gradient!(g, s.potential, x)
                    hessian!(H, s.potential, x)
                    Gdot, dR_Hdg, dR_dHg = 0.0, 0.0, 0.0
                    for a in 1:dim
                        Gdot += g[a] * dg[a]
                        for b in 1:dim
                            dR_Hdg += delta[a, j, p] * H[a, b] * dg[b]
                        end
                    end
                    hessian_parameter_derivative!(H, s.potential, x)
                    for a in 1:dim, b in 1:dim
                        dR_dHg += delta[a, j, p] * H[a, b] * g[b]
                    end
                    total += d * s.τ^2 * s.λ * (6.0 * Gdot + dR_Hdg + dR_dHg)
                end
            end
            if d != 0.0 && coupled_forces(s)
                load_forces!(s, j)
                total += d * s.τ^2 * s.λ * centroid_coupled_slice_derivative(s, s.interaction, delta, dF, j, true)
            end
        end
        return total / M
    end
    # Parameter.Interaction, of the whole or of one term
    return with_differentiated(D -> interaction_centroid_virial_energy_derivative(delta, s, D), s.interaction, parameter.term)
end

function interaction_centroid_virial_energy_derivative(delta::AbstractArray{Float64, 3}, s::System, D::AbstractInteraction)
    n, M = nparticles(s), s.M
    init = Float64(M) * (Float64(n) * interaction_self_energy_parameter_derivative(D) + 0.5 * n * (n - 1) * interaction_tail_energy_parameter_derivative(D))
    total = fold_interacting_pairs(s, init) do acc, p, q
        add_centroid_pair_virial_derivatives(s, D, delta, p, q, acc)
    end
    if coupled_forces(s.action, D)
        dF = s.work.slice
        for j in 1:M
            _, d = action_slice_weights(s.action, j)
            d == 0.0 && continue
            load_forces!(s, j)
            fill_interaction_force_derivative!(dF, s, D, j)
            total += d * s.τ^2 * s.λ * centroid_coupled_slice_derivative(s, D, delta, dF, j, false)
        end
    end
    return total / M
end

function observable_sample_and_derivative(o::StatelessSample{StatelessSampleKind.ParticleNumber}, s::System, ::Parameter.T)
    a, b = observable_sample(o, s)
    return (a, b, 0.0, 0.0)
end

# PairDistance numerator Σ_j c_j Σ_{p<q} |x̃_{p,j} - x̃_{q,j}|² and its exact explicit derivative
# ∂_θ (non-zero under TakahashiImada/Chin where the shifted beads x̃ depend on θ through F).
function observable_sample_and_derivative(o::StatelessSample{StatelessSampleKind.PairDistance}, s::System, parameter::Parameter.T)
    if s.action isa Primitive || parameter.kind == Parameter.Kind.ChemicalPotential
        a, b = observable_sample(o, s)
        return (a, b, 0.0, 0.0)
    end
    n, dim, cell, M = nparticles(s), s.dim, s.cell, s.M
    denom = Float64(M * n * (n - 1) ÷ 2)
    n >= 2 || return (0.0, denom, 0.0, 0.0)
    total, dtotal = 0.0, 0.0
    # TakahashiImada or Chin with Parameter.Potential or Parameter.Interaction:
    # x̃_{p,j} = wrap(x_{p,j} + s_j F_{p,j}, cell), s_j = (2 d_j / c_j) τ² λ,
    # ∂_θ |Δ̃_{pq}|² = 2 s_j Δ̃_{pq} ⋅ (∂_θ F_{p,j} - ∂_θ F_{q,j}).
    dF = s.work.trial
    dg = s.work.gradient
    @inbounds for j in 1:M # bounds: j ∈ 1:M, p, q ∈ 1:n ≤ capacity, a ∈ 1:dim
        c, d = action_slice_weights(s.action, j)
        shift_factor = (2 * d / c) * s.τ^2 * s.λ
        x̃ = observed_slice(s, j)
        # Compute ∂_θ F_{p,j} for all p ∈ 1:n on slice j into dF (when coupled) or on the fly
        if parameter.kind == Parameter.Kind.Potential
            if coupled_forces(s)
                for p in 1:n
                    potential_and_gradient_parameter_derivative!(dg, s.potential, view(s.r, :, j, p))
                    for a in 1:dim
                        dF[a, p] = dg[a]
                    end
                end
            else
                # s.work.trial is empty when !coupled_forces(s); evaluate pairwise with
                # s.work.gradient and view(s.work.hessian, :, 1) directly.
                dg2 = view(s.work.hessian, :, 1)
                for p in 1:(n - 1)
                    potential_and_gradient_parameter_derivative!(dg, s.potential, view(s.r, :, j, p))
                    for q in (p + 1):n
                        potential_and_gradient_parameter_derivative!(dg2, s.potential, view(s.r, :, j, q))
                        rr, r_df = 0.0, 0.0
                        for a in 1:dim
                            Δ = min_image(x̃[a, p] - x̃[a, q], cell, a)
                            rr += Δ * Δ
                            r_df += Δ * (dg[a] - dg2[a])
                        end
                        total += c * rr
                        dtotal += c * 2 * shift_factor * r_df
                    end
                end
                continue
            end
        else # Parameter.Interaction, of the whole or of one term
            if !fill_interaction_force_derivative!(dF, s, parameter, j)
                # Exact pair propagator under TI/Chin: force F_{p,j} = ∇V does not depend on U.
                for p in 1:(n - 1), q in (p + 1):n
                    rr = 0.0
                    for a in 1:dim
                        Δ = min_image(x̃[a, p] - x̃[a, q], cell, a)
                        rr += Δ * Δ
                    end
                    total += c * rr
                end
                continue
            end
        end
        for p in 1:(n - 1), q in (p + 1):n
            rr, r_df = 0.0, 0.0
            for a in 1:dim
                Δ = min_image(x̃[a, p] - x̃[a, q], cell, a)
                rr += Δ * Δ
                r_df += Δ * (dF[a, p] - dF[a, q])
            end
            total += c * rr
            dtotal += c * 2 * shift_factor * r_df
        end
    end
    return (total, denom, dtotal, 0.0)
end

function observable_sample_and_derivative(o::StatelessSample{StatelessSampleKind.PermutationCycles}, s::System, ::Parameter.T)
    a, b = observable_sample(o, s)
    return (a, b, 0.0, 0.0)
end

function observable_sample_and_derivative(o::WindingSample{StatelessSampleKind.WindingNumber}, s::System, ::Parameter.T)
    a, b = observable_sample(o, s)
    return (a, b, 0.0, 0.0)
end

function observable_sample_and_derivative(o::WindingSample{StatelessSampleKind.WindingSuperfluidFraction}, s::System, ::Parameter.T)
    a, b = observable_sample(o, s)
    return (a, b, 0.0, 0.0)
end

# Under Chin the area estimator reads the shifted beads x̃_{p,j} = x_{p,j} + s_j F_{p,j}, s_j = (2 d_j / c_j) τ²λ, in the
# radii r̃² of its numerator (Σ_j c_j r̃²/(2λM) - Σ r²/(2λM)) and of its denominator (Σ_j c_j r̃²/(2λM)); the area and the links
# do not depend on θ. Both samples therefore have the derivative
# ∂_θ Σ_{p,j} c_j r̃²/(2λM) = Σ_{p,j} c_j s_j x̃_{p,j}·∂_θ F_{p,j}/(λM), the first two components of x̃ and ∂_θ F (docs/derivations.md §33).
function rotational_shifted_derivative(s::System, parameter::Parameter.T)
    n, M = nparticles(s), s.M
    checkbounds(s.r, 1:2, :, :)
    total = 0.0
    dg = s.work.gradient
    dF = s.work.trial
    for j in 1:M
        c, d = action_slice_weights(s.action, j)
        d == 0.0 && continue
        shift = (2d / c) * s.τ^2 * s.λ
        x̃ = observed_slice(s, j)
        if parameter.kind == Parameter.Kind.Potential
            @inbounds for p in 1:n # bounds: coordinates 1:2 of the System arrays checked at entry (`checkbounds(s.r, 1:2, :, :)`); p ∈ 1:n = 1:N under the System shape invariant
                potential_and_gradient_parameter_derivative!(dg, s.potential, view(s.r, :, j, p))
                total += c * shift * (x̃[1, p] * dg[1] + x̃[2, p] * dg[2])
            end
        elseif fill_interaction_force_derivative!(dF, s, parameter, j) # an exact propagator leaves F = ∇V independent of the interaction
            @inbounds for p in 1:n # bounds: coordinates 1:2 of the System arrays checked at entry (`checkbounds(s.r, 1:2, :, :)`); p ∈ 1:n = 1:N under the System shape invariant
                total += c * shift * (x̃[1, p] * dF[1, p] + x̃[2, p] * dF[2, p])
            end
        end
    end
    return total / (s.λ * M)
end

function observable_sample_and_derivative(::StatelessSample{StatelessSampleKind.RotationalSuperfluidFraction}, s::System, parameter::Parameter.T)
    num, den, _ = rotational_superfluid_sample(s)
    (s.action isa Chin && parameter != Parameter.ChemicalPotential) || return (num, den, 0.0, 0.0)
    d = rotational_shifted_derivative(s, parameter)
    return (num, den, d, d)
end

observable_sample_and_derivative(o::ParticleNumber, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::PairDistance, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::PermutationCycles, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::WindingNumber, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::WindingSuperfluidFraction, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)
observable_sample_and_derivative(o::RotationalSuperfluidFraction, s::System, parameter::Parameter.T) =
    observable_sample_and_derivative(stateless_sample_token(o), s, parameter)

"""
    ParameterDerivative(s, observable; parameter = Parameter.Interaction)

Exact finite-`M` derivative ∂⟨O⟩/∂θ of the expectation value of a scalar `observable`
(such as [`ThermodynamicEnergy`](@ref), [`VirialEnergy`](@ref), [`CentroidVirialEnergy`](@ref),
[`ParticleNumber`](@ref), [`PairDistance`](@ref), [`PermutationCycles`](@ref),
[`WindingNumber`](@ref), [`WindingSuperfluidFraction`](@ref), or
[`RotationalSuperfluidFraction`](@ref)) with respect to `parameter` ([`Parameter`](@ref)):

    ∂_θ (⟨A⟩ / ⟨B⟩) = ⟨∂_θ A - A ∂_θ S⟩ / ⟨B⟩ - (⟨A⟩ / ⟨B⟩²) ⟨∂_θ B - B ∂_θ S⟩,

which reduces to `⟨∂_θ O⟩ - Cov(O, ∂_θ S)` for direct observables (`B = 1`). Samples are
accumulated into a 4-channel [`HistogramAccumulator`](@ref) and read by `estimate(d)` via
the delete-one-block jackknife, giving both autocorrelation-corrected errors and O(1/k)
bias removal for the covariance product. `estimate(d)` returns `(; mean, error, slow_excess,
chains, plateau)`, the tests of the jackknife (`PathIntegralMonteCarlo.jackknife`): the slow test of the
blocks of its linearised series and, for 4 or more pooled chains, the scatter of its chain means
as a lower bound of the error and scored against the blocks. `CentroidVirialEnergy` receives an independent
scratch copy so `observable` may be measured alongside `ParameterDerivative(s, observable)`
in the same [`measure!`](@ref) call without aliasing; the other built-in observables are
never mutated during sampling. Custom observables implementing
[`PathIntegralMonteCarlo.observable_sample_and_derivative`](@ref) receive an independent copy
at construction, per replica, and per batched chain so mutable scratch fields never alias or
race.
For `ContactInteraction` with `Parameter.Interaction` the hard core moves with the scattering
length and the weight jumps on it: the samples are exact per configuration, the expectation
leaves out the surface term of the moving core (below 10⁻⁶ of the estimate where it is offered,
a/√(2λτ) ≤ 0.02, as for [`FreeEnergyDerivative`](@ref)), and the virial estimators of the table
are refused.
On [`OpenTime`](@ref) it is the derivative of the expectation value at the projection time β, and takes
[`ThermodynamicEnergy`](@ref) among the built-in observables.
Throws an `ArgumentError` at construction if `s`, `observable`, or `parameter` are incompatible.
"""
struct ParameterDerivative{O, H <: HistogramAccumulator}
    parameter::Parameter.T
    observable::O
    moments::H
end
setup_fields(::Type{<:ParameterDerivative}) = (:observable,)

ParameterDerivative(s::System, observable; kwargs...) = ParameterDerivative(SystemFacts(s), observable; kwargs...)
@noinline function ParameterDerivative(f::SystemFacts, observable; parameter::Parameter.T = Parameter.Interaction)
    check_observable(observable, f)
    d = ParameterDerivative(parameter, fresh_wrapped_observable(observable, ()), HistogramAccumulator(4))
    check_observable(d, f)
    return d
end

function check_observable(d::ParameterDerivative, f::SystemFacts)
    check_parameter_support(f, d.parameter)
    check_observable(d.observable, f)
    check_observable_derivative_support(d.observable, f, d.parameter)
    return nothing
end

function observe!(d::ParameterDerivative, s::System)
    D = action_parameter_derivative(s, d.parameter)
    A, B, dA, dB = observable_sample_and_derivative(d.observable, s, d.parameter)
    add_numerator!(d.moments, 1, dA - A * D)
    add_numerator!(d.moments, 2, A)
    add_numerator!(d.moments, 3, dB - B * D)
    add_numerator!(d.moments, 4, B)
    add_denominator!(d.moments, 1, 1.0)
    end_sample!(d.moments)
    return nothing
end

function estimate(d::ParameterDerivative)
    return jackknife(d.moments) do R
        R[4] == 0.0 && throw(ArgumentError("the mean of the denominator is zero"))
        return R[1] / R[4] - R[2] * R[3] / R[4]^2
    end
end

sample_count(d::ParameterDerivative) = length(d.moments)

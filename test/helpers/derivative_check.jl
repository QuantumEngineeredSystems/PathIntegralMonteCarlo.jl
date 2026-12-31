# The derivative check of docs/derivations.md §34: the per-configuration sample of an estimator
# against a Richardson-extrapolated central difference of `log_weight`, the brute-force weight
# of the configuration. No Monte Carlo is involved beyond the few hundred steps that make the
# configuration typical.
#
# The tolerance is `DERIVATIVE_RTOL` times the largest term that enters the comparison. A central
# difference with step h has the rounding error ε |ln W| / h and, after one Richardson step, the
# truncation error h⁴ |f⁽⁵⁾| / 30 (h is `DERIVATIVE_STEP` of the parameter). With |ln W| ≲ 10³,
# h = 5·10⁻³ and derivatives of the scale of the terms themselves both stay below 10⁻⁹ of the largest
# term, three orders under the tolerance. A tabulated interaction adds the error of its own table, so a
# failure of the check at a tabulated interaction is a finding about the table and not about the
# tolerance.
#
# The scale flows take a smaller step, `SCALE_STEP`. A cut-off interaction, even the shifted-force one whose
# potential and force vanish continuously at `rmax`, has a second derivative that jumps there, so the weight
# is C¹ and not smoother in the scale wherever a pair separation crosses `rmax` within the stencil
# (|Δr| ≈ h r): the central difference then errs by about h times the jump, not h⁴, which is 3·10⁻⁵ to 6·10⁻⁵ of
# the largest term at h = 5·10⁻³ in the helium cells. At h = 2·10⁻⁵ it is below 10⁻⁷ of it, and the rounding
# error ε |ln W| / h stays below 10⁻⁸ in absolute value.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, Centre, copy_configuration!, observable_sample_and_derivative,
    action_parameter_derivative, prepare_interaction, torus_log_propagator, observe!, interaction_terms,
    interaction_tail_energy, interaction_tail_virial

const DERIVATIVE_STEP = 5.0e-3
const SCALE_STEP = 2.0e-5
const DERIVATIVE_RTOL = 1.0e-6

# Central difference of step h and h/2, combined to remove the h² term.
function richardson(f, x, h)
    D(h) = (f(x + h) - f(x - h)) / (2h)
    return (4 * D(h / 2) - D(h)) / 3
end

# Only Ewald interactions depend on the box side L in `prepare_interaction`.
needs_box_type(::Type{T}) where {T} = T <: EwaldCoulombInteraction || T <: EwaldDipolarInteraction
needs_box_type(::Type{ScaledInteraction{U}}) where {U} = needs_box_type(U)
needs_box(U) = needs_box_type(typeof(U))
needs_box(S::InteractionSum) = any(needs_box, interaction_terms(S))
needs_box(S::ScaledInteraction{<:InteractionSum}) = any(needs_box, interaction_terms(S))

"""
The numbers of a system that the check needs and that the public API does not return: the
dimension, the box side, the kinetic scale λ, and whether the ensemble is grand canonical.
"""
struct Setting
    dim::Int
    L::Float64
    λ::Float64
    grand::Bool
    action::Any
end
Setting(dim::Int, L::Float64, λ::Float64, grand::Bool) = Setting(dim, L, λ, grand, Primitive())

"""
The derivatives of `ln W` of the configuration of `s` under the external potential `V` and the
interaction `U` as the user gave it (not prepared), each computed on first use and named by a
[`Flow`](@ref): `D(TimeStep)` at fixed M, `D(Scaling)` of the bead positions about the origin with the cell
fixed and `D(CentroidScaling)` of the centroid flow. The chemical potential term is left out, so that
the τ derivative is that of the energy.
"""
@enum Flow TimeStep SecondTimeStep Scaling CellScaling CentroidScaling

struct Derivatives{S <: System, P, I}
    s::S
    set::Setting
    V::P
    U::I
    key::Any                                   # names U in the cache of prepared interactions
    prepared::Dict{Any, Any}                   # (key, τ, L) => the interaction prepared there
    memo::Dict{Flow, Float64}
    tail_at::Any                               # optional (scale, L) -> u_tail(scale * rmax, L) for CutoffMode.TailCorrected
end
Derivatives(s::System, set::Setting, V, U, key, prepared; tail_at = nothing) =
    Derivatives(s, set, V, U, key, prepared, Dict{Flow, Float64}(), tail_at)

# the interaction prepared at τ and L once, so that the tables of one τ are shared by every cell
function weight(D::Derivatives; τ = timestep(D.s), scale = 1.0, scale_cell = false, about = Centre.Origin, μ = D.set.grand ? chemical_potential(D.s) : 0.0, sector_weight = NaN, largest_gap = nothing)
    L0 = Float64(D.set.L)
    U0 = get!(() -> prepare_interaction(D.U, D.set.dim, Float64(τ), D.set.λ, Box(Periodic(L0); dim = D.set.dim)), D.prepared, (D.key, Float64(τ), L0))
    L = scale_cell ? scale * L0 : L0
    has_tail = interaction_tail_energy(U0) != 0.0 || interaction_tail_virial(U0) != 0.0
    U = if scale_cell && (needs_box(D.U) || has_tail)
        get!(() -> prepare_interaction(D.U, D.set.dim, Float64(τ), D.set.λ, Box(Periodic(L); dim = D.set.dim)), D.prepared, (D.key, Float64(τ), Float64(L)))
    else
        U0
    end
    return log_weight(D.s; τ, scale, scale_cell, about, V = D.V, U, μ = D.set.grand ? μ : 0.0, sector_weight, (largest_gap === nothing ? (;) : (; largest_gap))...)
end

# Thermodynamic energy E(X; τ) = -(1/M) ∂_τ ln W on the configuration of D.s at time step τ,
# reusing the prepared tables cached in D.prepared by D(TimeStep). Differentiating E(X; τ) in τ
# checks ∂²_τ ln W = -M ∂_τ E with O(ε/h) rounding instead of the O(ε/h²) amplification of a
# second difference of log_weight (which hits partial-wave cancellation in Aziz tables).
function energy_at(D::Derivatives, τ::Float64)
    L0 = Float64(D.set.L)
    U = get!(() -> prepare_interaction(D.U, D.set.dim, τ, D.set.λ, Box(Periodic(L0); dim = D.set.dim)), D.prepared, (D.key, τ, L0))
    M = nslices(D.s)
    s_t = System(D.V, U; N = nparticles(D.s), M, β = M * τ, cell = Box(Periodic(D.set.L); dim = D.set.dim), λ = D.set.λ, action = D.set.action, seed = 1)
    copy_configuration!(s_t, D.s)
    return sample(ThermodynamicEnergy(s_t), s_t)
end

function (D::Derivatives)(flow::Flow)
    return get!(D.memo, flow) do
        flow == TimeStep && return richardson(t -> weight(D; τ = t, μ = 0.0), timestep(D.s), DERIVATIVE_STEP * timestep(D.s))
        flow == SecondTimeStep && return -nslices(D.s) * richardson(t -> energy_at(D, t), timestep(D.s), DERIVATIVE_STEP * timestep(D.s))
        flow == Scaling && return richardson(x -> weight(D; scale = x), 1.0, SCALE_STEP)
        flow == CellScaling && return richardson(x -> weight(D; scale = x, scale_cell = true), 1.0, SCALE_STEP)
        return richardson(x -> weight(D; scale = x, about = Centre.Centroids), 1.0, SCALE_STEP)
    end
end

# the number of permutation cycles, the divergence of the centroid flow is d (N M - K)
function cycle_count(s::System)
    next = permutation(s)
    seen = falses(length(next))
    K = 0
    for p in eachindex(next)
        seen[p] && continue
        K += 1
        q = p
        while !seen[q]
            seen[q] = true
            q = next[q]
        end
    end
    return K
end

# The per-configuration sample of an estimator, through the public API.
sample(obs, s) = first(observable_sample_and_derivative(obs, s, Parameter.ChemicalPotential))
function sample(obs::Pressure, s)
    observe!(obs, s)
    observe!(obs, s)
    return estimate(obs).mean
end
function sample(obs::SpecificHeat, s)
    observe!(obs, s)
    observe!(obs, s)
    return estimate(obs).mean
end

# The links of the cycles of `s`, each as the beads (p, j) in the order of the links, and the mean and the variance of
# every coordinate of the unwrapped link Δ + nL over the images n, weighted by exp(-(Δ + nL)²/4λτ), summed here
# over n = -4:4 and independently of the package.
function link_moments(s, L, λ)
    x, next, M, τ = positions(s), permutation(s), nslices(s), timestep(s)
    c, seen, cycles = 1 / (4 * λ * τ), falses(nparticles(s)), Tuple{Vector{Tuple{Int, Int}}, Matrix{Float64}, Matrix{Float64}}[]
    for p0 in 1:nparticles(s)
        seen[p0] && continue
        beads, p = Tuple{Int, Int}[], p0
        while !seen[p]
            seen[p] = true
            append!(beads, ((p, j) for j in 1:M))
            p = next[p]
        end
        mean, variance = zeros(size(x, 1), length(beads)), zeros(size(x, 1), length(beads))
        for k in eachindex(beads), a in axes(x, 1)
            (p, j), (q, i) = beads[k], beads[k % length(beads) + 1]
            Δ = x[a, i, q] - x[a, j, p]
            Δ -= L * round(Δ / L)
            weights = [exp(-c * (Δ + n * L)^2) for n in -4:4]
            links = [Δ + n * L for n in -4:4]
            mean[a, k] = sum(weights .* links) / sum(weights)
            variance[a, k] = sum(weights .* links .^ 2) / sum(weights) - mean[a, k]^2
        end
        push!(cycles, (beads, mean, variance))
    end
    return cycles
end

# The contract of `CentroidVirialEnergy` (docs/derivations.md §9.1, §34): the conditional expectation, given the positions
# on the torus, of the unconstrained-link estimator. Its kinetic part is
# d K/(2β) - Σ_C (|Σ_m ⟨Δ_m⟩|² + Σ_m Var Δ_m)/(4λβ² l_C), and its interaction part is the derivative of ln W less the torus
# kinetic part, ∂τ and the flow along δR̄, the deviation of the cycle path unwrapped along the mean links. With no image that
# weighs it is the derivative of ln W along the centroid flow; where one does, ln W itself is not what the estimator
# differentiates, its flow being discontinuous at a link of L/2.
function centroid_reference(D, s)
    n, M, τ, d, L, λ = nparticles(s), nslices(s), timestep(s), D.set.dim, D.set.L, D.set.λ
    β = M * τ
    cycles = link_moments(s, L, λ)
    x0 = copy(positions(s))
    shift = zeros(size(x0))
    kinetic = 0.0
    for (beads, mean, variance) in cycles
        LC = length(beads)
        winding = vec(sum(mean; dims = 2))
        kinetic += d / (2β) - (sum(abs2, winding) + sum(variance)) / (4λ * β^2 * (LC ÷ M))
        position = zeros(d)
        u = zeros(d, LC)
        for k in 1:LC
            u[:, k] = position .- (k - 1) / LC .* winding
            position += mean[:, k]
        end
        u .-= sum(u; dims = 2) ./ LC
        for k in 1:LC
            (p, j) = beads[k]
            shift[:, j, p] = u[:, k]
        end
    end
    # the normalisation (4πλτ)^(-d/2) of every link, which `torus_log_propagator` leaves out
    kinetic_log(t, τ′) = -n * M * (d / 2) * log(4π * λ * τ′) + sum(
        torus_log_propagator(view(positions(t), :, j, p), view(positions(t), :, j < M ? j + 1 : 1, j < M ? p : permutation(t)[p]), Box(Periodic(L); dim = d), λ, τ′)
            for p in 1:nparticles(t), j in 1:M
    )
    interaction(t, τ′) = weight(Derivatives(t, D.set, D.V, D.U, D.key, D.prepared); τ = τ′, μ = 0.0) - kinetic_log(t, τ′)
    moved = deepcopy(s)
    work = deepcopy(s)
    dτ = richardson(τ′ -> interaction(s, τ′), τ, DERIVATIVE_STEP * τ)
    dflow = richardson(1.0, SCALE_STEP) do σ
        parent(positions(moved))[:, :, 1:n] .= x0 .+ (σ - 1) .* shift
        copy_configuration!(work, moved)
        return interaction(work, τ)
    end
    terms = (dτ / M, dflow / (2τ * M))
    return (kinetic - sum(terms), abs(kinetic) + sum(abs, terms) + d * n / (2τ))
end

"""
One row per estimator that is a derivative of the weight: its constructor, and the value the
derivatives of `ln W` give for it together with the largest term that enters it (the scale of the
tolerance). Another estimator (the pressure, the specific heat) is a row.

- `ThermodynamicEnergy`: E = -(1/M) ∂_τ ln W, an identity per configuration.
- `VirialEnergy`: E = -(1/M) [∂_τ ln W + (∂_s ln W + dNM)/(2τ)], with ∂_s the scaling of every bead
  about the origin at fixed cell. An identity per configuration, since the kinetic part of
  the thermodynamic sample is replaced by the Jacobian dNM of the scaling plus the scale derivative
  of the rest; that dNM + ∂_s ln W has zero mean is the integration by parts of docs/derivations.md §9 and holds
  on average only.
- `CentroidVirialEnergy` (`window = 0`): the same with the centroid flow, whose Jacobian is
  d (N M - K) with K the number of permutation cycles.
"""
const ESTIMATORS = (
    (
        name = "ThermodynamicEnergy", make = s -> ThermodynamicEnergy(s),
        reference = (D, s) -> (-D(TimeStep) / nslices(s), abs(D(TimeStep)) / nslices(s)),
    ),
    (
        name = "VirialEnergy", make = s -> VirialEnergy(s),
        reference = function (D, s)
            n, M, τ, d = nparticles(s), nslices(s), timestep(s), D.set.dim
            terms = (D(TimeStep) / M, (D(Scaling) + d * n * M) / (2τ * M))
            return (-sum(terms), sum(abs, terms) + d * n / (2τ))
        end,
    ),
    (
        name = "CentroidVirialEnergy", make = s -> CentroidVirialEnergy(s),
        reference = centroid_reference,
    ),
    (
        name = "Pressure", make = s -> Pressure(s),
        reference = function (D, s)
            n, M, τ, d, L = nparticles(s), nslices(s), timestep(s), D.set.dim, D.set.L
            β = M * τ
            denom = d * β * L^d
            # For CutoffMode.TailCorrected, Pressure differentiates ln W under simultaneous
            # box and cutoff scaling (x, L, rmax) -> (s x, s L, s rmax) (docs/derivations.md §55.4).
            # D(CellScaling) holds rmax fixed, so add the independent cutoff-scaling derivative of
            # the tail energy -β (N(N-1)/2) ∂_s u_tail(s rmax, L)|_{s=1}.
            tail_ds = D.tail_at === nothing ? 0.0 :
                -β * (0.5 * n * (n - 1)) * richardson(x -> D.tail_at(x, L), 1.0, SCALE_STEP)
            ds = D(CellScaling) + tail_ds
            return ((d * n * M + ds) / denom, (d * n * M + abs(ds)) / denom)
        end,
    ),
    (
        # On two identical copies of one configuration, estimate(SpecificHeat).mean = -β² ∂_β ε = τ² ∂²_τ ln W.
        name = "SpecificHeat", make = s -> SpecificHeat(s),
        reference = function (D, s)
            τ = timestep(s)
            d2 = D(SecondTimeStep)
            return (τ^2 * d2, τ^2 * abs(d2) + abs(D(TimeStep)) * τ)
        end,
    ),
)

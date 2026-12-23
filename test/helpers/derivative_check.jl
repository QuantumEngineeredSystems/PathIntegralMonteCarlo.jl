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
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, Centre, copy_configuration!, observable_sample_and_derivative,
    action_parameter_derivative, prepare_interaction

const DERIVATIVE_STEP = 5.0e-3
const DERIVATIVE_RTOL = 1.0e-6

# Central difference of step h and h/2, combined to remove the h² term.
function richardson(f, x, h)
    D(h) = (f(x + h) - f(x - h)) / (2h)
    return (4 * D(h / 2) - D(h)) / 3
end

"""
The numbers of a system that the check needs and that the public API does not return: the
dimension, the box side, the kinetic scale λ, and whether the ensemble is grand canonical.
"""
struct Setting
    dim::Int
    L::Float64
    λ::Float64
    grand::Bool
end

"""
The derivatives of `ln W` of the configuration of `s` under the external potential `V` and the
interaction `U` as the user gave it (not prepared), each computed on first use:
`D("τ")` at fixed M, `D("scale")` of the lengths about the origin with the cell fixed,
`D("cell")` with the cell scaled along and `D("centroid")` of the centroid flow. The chemical
potential term is left out, so that the τ derivative is that of the energy.
"""
struct Derivatives{S <: System, P, I}
    s::S
    set::Setting
    V::P
    U::I
    key::Any                                   # names U in the cache of prepared interactions
    prepared::Dict{Any, Any}                   # (key, τ, L) => the interaction prepared there
    memo::Dict{String, Float64}
end
Derivatives(s::System, set::Setting, V, U, key, prepared) = Derivatives(s, set, V, U, key, prepared, Dict{String, Float64}())

# the interaction prepared at τ and L once, so that the tables of one τ are shared by every cell
function weight(D::Derivatives; τ = timestep(D.s), scale = 1.0, scale_cell = false, about = Centre.Origin, μ = 0.0)
    L = scale_cell ? scale * D.set.L : D.set.L
    U = get!(() -> prepare_interaction(D.U, D.set.dim, Float64(τ), D.set.λ, L), D.prepared, (D.key, Float64(τ), L))
    return log_weight(D.s; τ, scale, scale_cell, about, V = D.V, U, μ = D.set.grand ? μ : 0.0)
end

function (D::Derivatives)(name::String)
    return get!(D.memo, name) do
        name == "τ" && return richardson(t -> weight(D; τ = t), timestep(D.s), DERIVATIVE_STEP * timestep(D.s))
        name == "scale" && return richardson(x -> weight(D; scale = x), 1.0, DERIVATIVE_STEP)
        name == "cell" && return richardson(x -> weight(D; scale = x, scale_cell = true), 1.0, DERIVATIVE_STEP)
        name == "centroid" && return richardson(x -> weight(D; scale = x, about = Centre.Centroids), 1.0, DERIVATIVE_STEP)
        error("no derivative named $name")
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

# The per-configuration sample of an estimator, through the public sample accessor
sample(obs, s) = first(observable_sample_and_derivative(obs, s, Parameter.ChemicalPotential))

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
        reference = (D, s) -> (-D("τ") / nslices(s), abs(D("τ")) / nslices(s)),
    ),
    (
        name = "VirialEnergy", make = s -> VirialEnergy(s),
        reference = function (D, s)
            n, M, τ, d = nparticles(s), nslices(s), timestep(s), D.set.dim
            terms = (D("τ") / M, (D("scale") + d * n * M) / (2τ * M))
            return (-sum(terms), sum(abs, terms) + d * n / (2τ))
        end,
    ),
    (
        name = "CentroidVirialEnergy", make = s -> CentroidVirialEnergy(s),
        reference = function (D, s)
            n, M, τ, d = nparticles(s), nslices(s), timestep(s), D.set.dim
            terms = (D("τ") / M, (D("centroid") + d * (n * M - cycle_count(s))) / (2τ * M))
            return (-sum(terms), sum(abs, terms) + d * n / (2τ))
        end,
    ),
)

# Whether `a` and `b` agree to the tolerance of a comparison whose largest term is `magnitude`.
agrees_to(a, b, magnitude) = abs(a - b) <= DERIVATIVE_RTOL * max(magnitude, abs(a), abs(b), 1.0e-3)

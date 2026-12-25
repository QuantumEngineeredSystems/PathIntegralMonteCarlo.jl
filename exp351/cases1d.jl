using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: AbstractPairPotential, pair_potential, prepare_interaction
include(joinpath(@__DIR__, "ref1d.jl"))

struct GaussianPotential <: AbstractPairPotential
    V0::Float64
    w::Float64
end
PathIntegralMonteCarlo.pair_potential(V::GaussianPotential, r::Float64) = V.V0 * exp(-r^2 / (2V.w^2))

# name => (spec, L, λ, β, M)
const SPECS = Dict(
    "rod" => (HardRodInteraction(0.4), 8.0, 0.5, 1.0, 4),
    "rod_M8" => (HardRodInteraction(0.4), 8.0, 0.5, 1.0, 8),
    "rod_M2" => (HardRodInteraction(0.4), 8.0, 0.5, 1.0, 2),
    "hc" => (PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nsquare = 8), 8.0, 0.5, 1.0, 4),
    "soft" => (PairPotentialInteraction(GaussianPotential(3.0, 0.5); rmax = 2.0, ngrid = 40, nsquare = 8), 8.0, 0.5, 1.0, 4),
    "soft_M8" => (PairPotentialInteraction(GaussianPotential(3.0, 0.5); rmax = 2.0, ngrid = 40, nsquare = 8), 8.0, 0.5, 1.0, 8),
    "aziz" => (PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce), 10.5, 6.0596, 0.25, 4),
    "harm" => (HarmonicInteraction(1.5), 8.0, 0.5, 1.0, 4),
)

function build_case(name)
    spec, L, λ, β, M = SPECS[name]
    U = prepare_interaction(spec, 1, β / M, λ)
    # exact reference at n and 2n, extrapolated in h²
    a = relative_ref(U, L, λ, β, M; n = 1600)
    b = relative_ref(U, L, λ, β, M; n = 3200)
    exact = (r2 = b.r2 + (b.r2 - a.r2) / 3, energy = b.energy + (b.energy - a.energy) / 3, r2_coarse = a.r2, E_coarse = a.energy)
    mk(seed) = System(NoPotential(), U; dim = 1, N = 2, M, β, L, λ, seed, cache_pairs = false)
    return (; U, L, λ, β, M, exact, mk)
end

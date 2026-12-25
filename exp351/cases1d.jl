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
    "trunc" => (PairPotentialInteraction(GaussianPotential(6.0, 1.0); rmax = 1.2, ngrid = 40, nsquare = 8), 8.0, 0.5, 1.0, 4),
    "well" => (PairPotentialInteraction(GaussianPotential(-6.0, 1.0); rmax = 1.2, ngrid = 40, nsquare = 8), 8.0, 0.5, 1.0, 4),
    "harm" => (HarmonicInteraction(1.5), 8.0, 0.5, 1.0, 4),
)

# two-dimensional cases: spec, L, λ, β, M and a reference file `ref2d_<name>.txt` (line 1: r2 E; line 2: g bins)
const SPECS2D = Dict(
    "contact2" => (ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 8.0, 0.5, 1.0, 4),
    "hc2" => (PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 8.0, 0.5, 1.0, 4),
    "aziz2" => (PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce), 10.5, 6.0596, 0.25, 4),
)

function build_case_2d(name)
    spec, L, λ, β, M = SPECS2D[name]
    U = prepare_interaction(spec, 2, β / M, λ)
    lines = readlines(joinpath(@__DIR__, "ref2d_$name.ref"))
    r2, E = parse.(Float64, split(lines[1]))
    exact = (r2 = r2, energy = E, r2_coarse = r2, E_coarse = E)
    mk(seed) = System(NoPotential(), U; dim = 2, N = 2, M, β, L, λ, seed, cache_pairs = false)
    return (; U, L, λ, β, M, exact, mk, gex = parse.(Float64, split(lines[2])))
end

function build_case(name)
    haskey(SPECS2D, name) && return build_case_2d(name)
    spec, L, λ, β, M = SPECS[name]
    U = prepare_interaction(spec, 1, β / M, λ)
    # exact reference at n and 2n, extrapolated in h²
    a = relative_ref(U, L, λ, β, M; n = 1600)
    b = relative_ref(U, L, λ, β, M; n = 3200)
    exact = (r2 = b.r2 + (b.r2 - a.r2) / 3, energy = b.energy + (b.energy - a.energy) / 3, r2_coarse = a.r2, E_coarse = a.energy)
    mk(seed) = System(NoPotential(), U; dim = 1, N = 2, M, β, L, λ, seed, cache_pairs = false)
    return (; U, L, λ, β, M, exact, mk)
end

# exact g(r) in the same bins as PairCorrelation(nbins = 12, rmax = 3): L × bin-average of the relative density at
# ρ = r and ρ = L - r, by linear interpolation of the grid density integrated over the bin (point counting at the
# edges is too noisy), extrapolated in h² from n = 1600 and 3200
function exact_gbins(c; nb = 12, rmax = 3.0)
    function gb(n)
        rf = relative_ref(c.U, c.L, c.λ, c.β, c.M; n)
        h = c.L / n
        function dens(x)
            x = mod(x, c.L); t = x / h + 0.5; i = floor(Int, t); f = t - i
            return (1 - f) * rf.density[mod1(i, n)] + f * rf.density[mod1(i + 1, n)]
        end
        Δ = rmax / nb
        return map(1:nb) do q
            xs = range((q - 1) * Δ, q * Δ; length = 801)
            vals = [(dens(x) + dens(-x)) / 2 for x in xs]
            c.L * (sum(vals) - (vals[1] + vals[end]) / 2) / 800
        end
    end
    a, b = gb(1600), gb(3200)
    return b .+ (b .- a) ./ 3
end

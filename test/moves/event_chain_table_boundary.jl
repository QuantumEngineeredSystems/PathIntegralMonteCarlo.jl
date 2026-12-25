# The event chain on a tabulated pair propagator with a table that ends where the action is not zero
# (`PairPotentialInteraction` with a potential of size V(rmax) ≠ 0), against the exact finite-M result of the
# sampled weight. The table is the pair action inside r ≤ rmax and zero beyond, so the energy of a link jumps
# where an end crosses rmax, and the chain must read each jump as the limit from inside the table
# (docs/derivations.md §27). Two particles on a ring: the relative coordinate is one path of M beads on a ring
# of side L, with the link weight of the free relative motion (diffusion 2λ) times exp(pair_action), so
# Z = Tr T^M, the mean square separation is read from the diagonal of T^M and the energy is
# -Tr(T^{M-1} ∂τT)/Z plus 1/(2β) of the free centre of mass (docs/derivations.md §27, test/helpers/transfer_matrix.jl
# for the same construction with a primitive action). The attraction loses the jump at the exit of the table, the
# repulsion the jump at its entry; the exit read at the boundary itself is lost by rounding about half of the time.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, prepare_interaction
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

struct TruncatedGaussian <: PathIntegralMonteCarlo.AbstractPairPotential
    g::Float64
    s::Float64
end
PathIntegralMonteCarlo.pair_potential(V::TruncatedGaussian, r::Float64) = V.g * exp(-r^2 / (2V.s^2))

const L, λ, β, M = 8.0, 0.5, 1.0, 4

ring(x) = x - L * round(x / L)

# Mean square separation per slice and energy of two distinguishable particles on the ring, from the grid of n
# points of the relative coordinate; the error of the sums falls as 1/n², so grids of n and 2n are extrapolated.
function relative_ring(U; n)
    τ, D = β / M, 2λ
    h = L / n
    ρ = [(i - 0.5) * h for i in 1:n]
    T, dT = zeros(n, n), zeros(n, n)
    for j in 1:n, i in 1:n
        Δ = ring(ρ[j] - ρ[i])
        u = pair_action(U, ring(ρ[i])^2, ring(ρ[j])^2, Δ^2, τ, λ)
        w = exp(-Δ^2 / (4D * τ)) / sqrt(4π * D * τ) * h * exp(u)
        T[i, j] = w
        dT[i, j] = w * (-1 / (2τ) + Δ^2 / (4D * τ^2) + (isfinite(u) ? pair_action_derivative(U, ring(ρ[i])^2, ring(ρ[j])^2, Δ^2, τ, λ) : 0.0))
    end
    P = T^(M - 1)
    Z = sum(P .* transpose(T))
    diagonal = [sum(P[i, :] .* T[:, i]) for i in 1:n]
    return (; r2 = sum(diagonal .* ring.(ρ) .^ 2) / sum(diagonal), energy = -sum(P .* transpose(dT)) / Z + 1 / (2β))
end

function exact_pair(U)
    a, b = relative_ring(U; n = 400), relative_ring(U; n = 800)
    return (; r2 = b.r2 + (b.r2 - a.r2) / 3, energy = b.energy + (b.energy - a.energy) / 3)
end

@testset "EventChainDisplace on a table that ends at a nonzero action: $name" for (name, g, seed) in (("attraction", -6.0, 71), ("repulsion", 6.0, 72))
    U = prepare_interaction(PairPotentialInteraction(TruncatedGaussian(g, 1.0); rmax = 1.2, ngrid = 40, nsquare = 8), 1, β / M, λ)
    exact = exact_pair(U)
    s = System(NoPotential(), U; N = 2, M, β, L, λ, dim = 1, seed, cache_pairs = false)
    moves = (EventChainDisplace(2.0; weight = 10), Reshape(3))
    R, E = sample!(s, moves, (PairDistance(s), ThermodynamicEnergy(s)); steps = 2_000_000)
    @test agrees(estimate(R), exact.r2)
    @test agrees(estimate(E), exact.energy)
end

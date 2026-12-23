# Permute and Swap with the cell list active leave the exact distribution of ideal bosons on a
# torus invariant. A zero-strength interaction of finite range turns on pair pruning and the cell
# list, and the grid is wide enough (N = 49 on 14 cells per side, 2D) for the partner queries to
# read cells and not scan. The exact reference is the canonical ideal Bose gas on the torus
# (Z_N = (1/N) Σ_k z(kβ) Z_{N-k}, z the one-particle partition function), which at finite M
# is the same as at M → ∞ since the free propagator is exact.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, interaction_range, potential_range, has_virial
using PathIntegralMonteCarlo: prepare_interaction, cells_ready
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))

struct ZeroRangeInteraction <: PathIntegralMonteCarlo.AbstractInteraction
    rmax::Float64
end
pair_action(::ZeroRangeInteraction, rr, rr′, dd, τ, λ) = 0.0
pair_action_derivative(::ZeroRangeInteraction, rr, rr′, dd, τ, λ) = 0.0
pair_virial(::ZeroRangeInteraction, rr) = 0.0
interaction_range(u::ZeroRangeInteraction) = u.rmax
potential_range(u::ZeroRangeInteraction) = u.rmax
has_virial(::ZeroRangeInteraction) = true

# Energy of N ideal bosons on the torus of side L in `dim` dimensions at inverse temperature β.
function ideal_boson_energy(N, β, L, λ, dim)
    a = λ * (2π / L)^2
    n = -40:40
    z(b) = sum(k -> exp(-b * a * k^2), n)^dim
    dz(b) = -dim * sum(k -> exp(-b * a * k^2), n)^(dim - 1) * sum(k -> a * k^2 * exp(-b * a * k^2), n)
    Z, dZ = zeros(N + 1), zeros(N + 1)
    Z[1] = 1.0
    for m in 1:N
        Z[m + 1] = sum(k -> z(k * β) * Z[m - k + 1], 1:m) / m
        dZ[m + 1] = sum(k -> k * dz(k * β) * Z[m - k + 1] + z(k * β) * dZ[m - k + 1], 1:m) / m
    end
    return -dZ[N + 1] / Z[N + 1]
end

const N, M, β, L, λ = 49, 8, 1.0, 14.0, 0.5

function ideal_torus(seed; cell_slots = 0)
    U = ZeroRangeInteraction(0.8)
    return System(NoPotential(), U; N, M, β, L, dim = 2, λ, seed, cache_pairs = false, initial_extent = L / 2, cell_slots)
end

function run_energy(s, moves; steps = 400_000)
    E = ThermodynamicEnergy(s)
    thermalise!(s, moves; steps = 20_000)
    measure!(s, moves, (E,); steps, every = 10)
    return E
end

@testset "Permute and Swap with the cell list active leave the exact distribution invariant" begin
    exact = ideal_boson_energy(N, β, L, λ, 2)
    @testset "Permute" begin
        s = ideal_torus(61)
        @test cells_ready(s)
        E = run_energy(s, (Displace(1.0; weight = 2), Permute(5; weight = 6, cutoff = 1.0), Reshape(5)))
        @test cells_ready(s)
        @test agrees(estimate(E), exact)
    end
    @testset "Swap" begin
        s = ideal_torus(62)
        # no Permute: permutations change only through the worm
        E = run_energy(s, (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(3), Swap(4; weight = 4), Reshape(5), Displace(1.0)))
        @test cells_ready(s)
        @test agrees(estimate(E), exact)
    end
end

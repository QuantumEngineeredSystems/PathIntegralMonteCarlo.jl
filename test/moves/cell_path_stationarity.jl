# Permute, Swap and the event chain with the cell list pinned (`CellPath.Cells`) leave the exact
# distribution of ideal bosons on a torus invariant. A zero-strength interaction of finite range turns
# on pair pruning and the cell list (N = 49 on 14 cells per side, 2D), and the counters of
# `query_paths` assert that the queries of each move ran on the cells. The exact reference is the canonical ideal Bose gas on the torus
# (Z_N = (1/N) Σ_k z(kβ) Z_{N-k}, z the one-particle partition function), which at finite M
# is the same as at M → ∞ since the free propagator is exact.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, interaction_range, potential_range, has_virial
using PathIntegralMonteCarlo: prepare_interaction, cells_ready, CellPath, query_paths, reset_query_paths!, spilled_worldlines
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

function ideal_torus(seed; cell_slots = 0, U = ZeroRangeInteraction(0.8))
    return System(NoPotential(), U; N, M, β, L, dim = 2, λ, seed, cache_pairs = false, initial_extent = L / 2, cell_slots, cell_path = CellPath.Cells)
end

function run_energy(s, moves; steps = 100_000)
    E = ThermodynamicEnergy(s)
    thermalise!(s, moves; steps = 20_000)
    reset_query_paths!(s)
    measure!(s, moves, (E,); steps, every = 10)
    return E
end

# the queries of `kind` ran on the cells: nearly all of them, the rest being those of the moments at which
# a spilled worldline sent them to the scan
ran_on_cells(q) = q.cells > 0 && q.cells > 10 * q.scan

# The cycles of the ideal gas relax slowly, and a longer segment (7 of the 8 slices) with a cutoff of two
# cells exchanges far more: the energy has the error of 400 000 steps of the shorter segment (0.9) after
# 100 000 steps.
const PERMUTE_MOVES = (Displace(1.0; weight = 2), Permute(7; weight = 6, cutoff = 2.0), Reshape(5))
const EC_MOVES = (EventChainDisplace(2.0; weight = 2), Permute(7; weight = 12, cutoff = 2.0), Reshape(5))

const SCALED = ScaledInteraction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 0.0)

@testset "Permute, Swap and the event chain with the cells pinned leave the exact distribution invariant" begin
    exact = ideal_boson_energy(N, β, L, λ, 2)
    @testset "Permute" begin
        s = ideal_torus(61)
        @test cells_ready(s)
        E = run_energy(s, PERMUTE_MOVES)
        q = query_paths(s)
        @test ran_on_cells(q.near) && ran_on_cells(q.partner)
        @test agrees(estimate(E), exact)
    end
    @testset "Swap" begin
        s = ideal_torus(62)
        # no Permute: permutations change only through the worm
        E = run_energy(s, (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(3), Swap(4; weight = 4), Reshape(5), Displace(1.0)); steps = 400_000)
        q = query_paths(s)
        @test ran_on_cells(q.near) && ran_on_cells(q.partner)
        @test agrees(estimate(E), exact)
    end
    # the event chain of a zero-strength interaction translates the cycles rigidly, whatever the
    # candidates the slab walk lists; the slabs are read and the energy is that of the ideal gas
    @testset "EventChainDisplace" begin
        s = ideal_torus(63; U = SCALED)
        @test cells_ready(s)
        E = run_energy(s, EC_MOVES)
        q = query_paths(s)
        @test ran_on_cells(q.slab) && ran_on_cells(q.partner)
        @test agrees(estimate(E), exact)
    end
    # two pinned slots per cell spill worldlines from their cells now and then (mean occupancy 0.25): the
    # queries then scan, and the distribution is the same
    @testset "Permute and the event chain with spilled worldlines" begin
        for (moves, U) in ((PERMUTE_MOVES, ZeroRangeInteraction(0.8)), (EC_MOVES, SCALED))
            s = ideal_torus(64; cell_slots = 2, U)
            E = ThermodynamicEnergy(s)
            thermalise!(s, moves; steps = 20_000)
            reset_query_paths!(s)
            spilled = 0
            for _ in 1:2_500
                measure!(s, moves, (E,); steps = 40, every = 10)
                spilled += spilled_worldlines(s) > 0
            end
            q = query_paths(s)
            @test spilled > 0
            @test q.near.cells > 0 && q.near.scan > 0   # both: the cells while all worldlines fit, the scan otherwise
            @test agrees(estimate(E), exact)
        end
    end
end

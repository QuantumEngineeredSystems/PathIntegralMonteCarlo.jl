# Permute and Swap with the cell list pinned (`CellPath.Cells`) leave the exact distribution of ideal
# bosons on a torus invariant. A zero-strength interaction of finite range turns on pair pruning and the
# cell list (N = 49 on 14 cells per side, 2D), and the counters of `query_paths` assert that the queries
# of each move ran on the cells. The exact reference is the canonical ideal Bose gas on the torus
# (Z_N = (1/N) Σ_k z(kβ) Z_{N-k}, z the one-particle partition function), which at finite M
# is the same as at M → ∞ since the free propagator is exact. The event chain on the pinned cells is
# tested with pair events, against the exact finite-M values of two bosons on a ring.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, interaction_range, potential_range, has_virial
using PathIntegralMonteCarlo: prepare_interaction, cells_ready, CellPath, query_paths, reset_query_paths!, spilled_worldlines
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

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

@testset "Permute and Swap with the cells pinned leave the exact distribution invariant" begin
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
    # two pinned slots per cell spill worldlines from their cells now and then (mean occupancy 0.25): the
    # queries then scan, and the distribution is the same
    @testset "Permute with spilled worldlines" begin
        s = ideal_torus(64; cell_slots = 2)
        E = ThermodynamicEnergy(s)
        thermalise!(s, PERMUTE_MOVES; steps = 20_000)
        reset_query_paths!(s)
        spilled = 0
        for _ in 1:2_500
            measure!(s, PERMUTE_MOVES, (E,); steps = 40, every = 10)
            spilled += spilled_worldlines(s) > 0
        end
        q = query_paths(s)
        @test spilled > 0
        @test q.near.cells > 0 && q.near.scan > 0   # both: the cells while all worldlines fit, the scan otherwise
        @test agrees(estimate(E), exact)
    end
end

# A repulsive bump V₀ (1 - r²/r_c²)³, zero with its first two derivatives at r_c, through the extension interface
# of the pair potentials. The table ends at rmax = 3 r_c, where the pair action of the bump at τ = 1/8 is below
# 10⁻⁶, so the grid sums of the transfer matrix converge as h² (the action has no jump at the end of the table
# to fall between grid points).
struct CompactBump <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    rc::Float64
end
PathIntegralMonteCarlo.pair_potential(V::CompactBump, r::Float64) = r < V.rc ? V.V0 * (1 - (r / V.rc)^2)^3 : 0.0

# The mean of independent chains and its error, from the error of each chain (which accounts for autocorrelation).
pooled(e) = (sum(x -> x.mean, e) / length(e), sqrt(sum(x -> x.error^2, e)) / length(e))

# The event chain with pair events on the pinned cells: two bosons on a ring of side 6 with the exact pair
# propagator of the bump (matrix squaring), on 4 cells. The event chain dominates the chain, Permute exchanges
# the two, and the energy and the exchange probability of 3 chains per slot count are compared with the exact
# finite-M values of the transfer matrix of the pair (`pair_ring_reference`), which sums the same pair action and
# at n = 16 is within 4·10⁻⁴ of n = 24 in the exchange probability, against errors of about 0.05 in the energy
# and 0.004 in the exchange probability. The exchange crosses the bump, so it is the sharp comparison here; the thinning of the bump's
# table itself (a rate accepted at 0.9, an event placed 0.05 beyond its point) is caught far more sharply by its
# first-event survival (`moves/event_chain_table_boundary`). The scan makes the same chain bit for bit
# (`moves/cell_path_pinned`). With one pinned slot per cell the worldlines spill whenever the two share a cell,
# and the slab queries of those moments scan.
@testset "The event chain with pair events on the pinned cells, against the exact two-boson ring" begin
    Mr, βr, Lr = 8, 1.0, 6.0
    spec = PairPotentialInteraction(CompactBump(6.0, 0.5); rmax = 1.5, ngrid = 60)
    prepared = Dict{Float64, Any}()
    prepare(τ) = get!(() -> prepare_interaction(spec, 1, τ, 0.5, Lr), prepared, τ)
    ref = pair_ring_reference(prepare, Primitive(), βr, Mr; L = Lr, λ = 0.5, n = 16)
    moves = (EventChainDisplace(2.0; weight = 6), Permute(2; weight = 2), Reshape(2))
    energies, exchanges = [], []
    for slots in (0, 1), chain in 1:3
        s = System(NoPotential(), prepare(βr / Mr); N = 2, M = Mr, β = βr, L = Lr, dim = 1, λ = 0.5, seed = 1000chain + slots, cell_slots = slots, cell_path = CellPath.Cells)
        E, C = ThermodynamicEnergy(s), PermutationCycles(s)
        thermalise!(s, moves; steps = 2_000)
        reset_query_paths!(s)
        measure!(s, moves, (E, C); steps = 25_000, every = 10)
        q = query_paths(s).slab
        @test q.cells > 0 && (slots == 0 ? q.scan == 0 : q.scan > 0)
        push!(energies, estimate(E))
        push!(exchanges, estimate(C))
    end
    @test agrees(pooled(energies), ref.E[3])
    @test agrees(pooled(exchanges), ref.exchange)
end

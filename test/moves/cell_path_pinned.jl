# The path of a query (cells or scan) changes the time and never the answer (ADR 0127). Systems that
# pin `CellPath.Cells`, `CellPath.Scan` or decide by cost (`CellPath.Auto`) make the same chain bit
# for bit when the moves read the near lists and the partners, and their pair histograms equal a
# brute-force count. The event chain is the exception: each path is a valid chain with its own draws
# (issue #348), and the chain on the pinned cells has the statistics of the chain on the scan.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "replicas.jl"))
using PathIntegralMonteCarlo: CellPath, query_paths, reset_query_paths!, observe!, prepare_interaction, spilled_worldlines

const PATHS = (CellPath.Auto, CellPath.Cells, CellPath.Scan)

function torus_gap(x, y, L)
    rr = 0.0
    for d in eachindex(x)
        δ = x[d] - y[d]
        δ -= L * round(δ / L)
        rr += δ * δ
    end
    return sqrt(rr)
end

@testset "Cells, scan and the cost decision make the same chain in $(dim)D" for (dim, interaction, N, L, M, β) in (
        (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 500, 6.3, 12, 1.0),
        (3, PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 700, 5.3, 12, 1.0),
    )
    U = prepare_interaction(interaction, dim, β / M, 0.5)
    moves() = (Displace(0.8; weight = 2), Reshape(6), Permute(4))
    runs = map(PATHS) do path
        s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 21, cache_pairs = false, cell_path = path)
        thermalise!(s, moves(); steps = 200)
        reset_query_paths!(s)
        g = PairCorrelation(s; rmax = 1.6)
        d = PairDistance(s; rmax = 1.6)
        measure!(s, moves(), (g, d); steps = 40, every = 10)
        (s, g, d)
    end
    (auto, gauto, dauto), (cells, gcells, dcells), (scan, gscan, dscan) = runs
    @test positions(cells) == positions(scan) == positions(auto)
    @test permutation(cells) == permutation(scan) == permutation(auto)
    @test distribution(gcells).mean == distribution(gscan).mean == distribution(gauto).mean
    @test distribution(dcells).mean == distribution(dscan).mean == distribution(dauto).mean
    # which path answered: the pinned ones never use the other
    qc, qs = query_paths(cells), query_paths(scan)
    @test qc.near.cells > 0 && qc.near.scan == 0 && qc.partner.cells > 0 && qc.partner.scan == 0
    @test qs.near.cells == 0 && qs.near.scan > 0 && qs.partner.cells == 0 && qs.partner.scan > 0
    @test qc.pairs.scan == 0 && qs.pairs.cells == 0
    qa = query_paths(auto)
    @test qa.near.cells + qa.near.scan == qc.near.cells
end

# The pair histogram of one configuration against a count of the bead pairs, with room and with
# pinned slots that spill worldlines, on a grid of 5 cells per axis where one worldline is much
# more extended than the others. The three paths make one chain (the first testset, and here the
# spills), so the count is made once for the configuration they share.
@testset "The pair correlation equals a brute-force count in $(dim)D on either path, $(slots == 0 ? "room" : "spills")" for (dim, interaction, N, L, M, β) in (
            (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 400, 5.5, 12, 1.0),
            (3, PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 300, 5.3, 12, 1.0),
        ), slots in (0, 2)
    U = prepare_interaction(interaction, dim, β / M, 0.5)
    rmax, nb = 1.6, 16
    systems = map(PATHS) do path
        s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 22, cache_pairs = false, cell_path = path, cell_slots = slots)
        thermalise!(s, (Displace(0.8), Reshape(6)); steps = 150)
        slots > 0 && @test spilled_worldlines(s) > 0
        return s
    end
    X = positions(first(systems))
    @test all(s -> positions(s) == X, systems)
    jc = (M + 1) ÷ 2
    rad = [maximum(j -> torus_gap(view(X, :, j, q), view(X, :, jc, q), L), 1:M) for q in 1:N]
    @test maximum(rad) > 2 * sort(rad)[N ÷ 2] # one extended worldline among compact ones
    Δ = rmax / nb
    counts = zeros(nb)
    for j in 1:M, q in 2:N, p in 1:(q - 1)
        i = floor(Int, torus_gap(view(X, :, j, p), view(X, :, j, q), L) / Δ) + 1
        i <= nb && (counts[i] += 1)
    end
    shell(i) = dim == 2 ? π * (((i * Δ)^2) - (((i - 1) * Δ)^2)) : 4π / 3 * (((i * Δ)^3) - (((i - 1) * Δ)^3))
    expected = [counts[i] * 2 * L^dim / shell(i) / (M * N * (N - 1)) for i in 1:nb]
    for (path, s) in zip(PATHS, systems)
        g = PairCorrelation(s; rmax, nbins = nb)
        reset_query_paths!(s)
        observe!(g, s)
        observe!(g, s)
        @test distribution(g).mean ≈ expected rtol = 1.0e-12
        q = query_paths(s).pairs
        path == CellPath.Cells && slots == 0 && @test q.cells > 0 && q.scan == 0
        path == CellPath.Scan && @test q.cells == 0 && q.scan > 0
    end
end

# The event chain reads the slabs of the grid or scans, and each path is a valid chain with its own
# draws (the budgets come from one sequential stream, so the chain depends on the path: issue #348).
# The scan has the statistics of a Displace chain (`moves/event_chain`); the chain on the pinned cells
# has those of the chain on the scan: the energy and the pair distance of N = 12 hard-core bosons on a
# grid of 4 cells per axis. The errors come from the scatter of `CHAINS` independent chains per path, not
# from blocking: at this length the blocked error of the energy is about 35 % too small (issue #364).
# The interaction raises the pair distance from 5.50 to 6.38 and the difference below has an error of
# 0.0095, so a slab walk that removes 5 % of that effect is at 5 errors. The energy is raised by 4.5
# against an error of 1.2: it guards against errors larger than the interaction itself only. Spilled worldlines under the
# event chain are in `cell_list_spill`, the exact ideal-gas energy under the pinned cells in
# `cell_path_stationarity`.
const CHAINS = 10

@testset "The event chain on the pinned cells has the statistics of the event chain on the scan" begin
    Uec = prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 2.0 / 8, 0.5,
    )
    function run(seed, path)
        s = System(NoPotential(), Uec; dim = 2, N = 12, M = 8, β = 2.0, L = 6.0, seed, cache_pairs = false, cell_path = path)
        moves = (EventChainDisplace(2.25; weight = 8), Reshape(2; weight = 1), Permute(7; weight = 4))
        thermalise!(s, moves; steps = 500)
        reset_query_paths!(s)
        o = (E = ThermodynamicEnergy(s), R = PairDistance(s))
        measure!(s, moves, o; steps = 1_500, every = 10)
        return s, [estimate(o.E).mean, estimate(o.R).mean]
    end
    scan = [run(100 + k, CellPath.Scan) for k in 1:CHAINS]
    cells = [run(200 + k, CellPath.Cells) for k in 1:CHAINS]
    for (s, _) in scan
        q = query_paths(s)
        @test q.slab.cells == 0 && q.slab.scan > 0
    end
    for (s, _) in cells
        q = query_paths(s)
        @test q.slab.cells > 0 && q.slab.scan == 0 && q.partner.cells > 0
    end
    @test vanishes(reduce(vcat, permutedims.(last.(scan))) .- reduce(vcat, permutedims.(last.(cells))); nσ = 3.5)
end

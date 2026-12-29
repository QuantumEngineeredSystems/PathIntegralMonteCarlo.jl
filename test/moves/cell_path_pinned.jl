# The path of a query (cells or scan) changes the time and never the answer (ADR 0127). Systems that
# pin `CellPath.Cells`, `CellPath.Scan` or decide by cost (`CellPath.Auto`) make the same chain bit
# for bit when the moves read the near lists, the partners and the slabs of the event chain, whose
# budgets are keyed by candidate (ADR 0153), and their pair histograms equal a brute-force count.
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
    moves() = (Displace(0.8; weight = 2), EventChainDisplace(1.5; weight = 2), Reshape(6), Permute(4))
    runs = map(PATHS) do path
        s = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), λ = 0.5, seed = 21, cache_pairs = false, cell_path = path)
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
    @test qc.slab.cells > 0 && qc.slab.scan == 0 && qs.slab.cells == 0 && qs.slab.scan > 0
    qa = query_paths(auto)
    @test qa.near.cells + qa.near.scan == qc.near.cells
end

# The event chain on a sum of two tables, whose factors have budgets of their own. The other pair events
# with a finite range are the tables of the testset above; the infinite ranges have no cells.
@testset "The event chain on a sum is one chain on cells, scan and the cost decision" begin
    dim, N, L, M, β, λ = 2, 200, 6.3, 8, 1.0, 0.5
    interaction = InteractionSum(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.6, ngrid = 24))
    U = prepare_interaction(interaction, dim, β / M, λ)
    moves() = (EventChainDisplace(1.5; weight = 4), Reshape(4), Permute(4))
    runs = map(PATHS) do path
        s = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), λ, seed = 23, cache_pairs = false, cell_path = path)
        thermalise!(s, moves(); steps = 100)
        reset_query_paths!(s)
        measure!(s, moves(), (); steps = 40)
        return s
    end
    auto, cells, scan = runs
    @test positions(cells) == positions(scan) == positions(auto)
    @test permutation(cells) == permutation(scan) == permutation(auto)
    qc, qs = query_paths(cells).slab, query_paths(scan).slab
    @test qc.cells > 0 && qc.scan == 0 && qs.cells == 0 && qs.scan == qc.cells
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
        s = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), λ = 0.5, seed = 22, cache_pairs = false, cell_path = path, cell_slots = slots)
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

# The path of a query (cells or scan) changes the time and never the answer (ADR 0127). Systems that
# pin `CellPath.Cells`, `CellPath.Scan` or decide by cost (`CellPath.Auto`) make the same chain bit
# for bit when the moves read the near lists and the partners, their pair histograms equal a
# brute-force count, and an event chain that reads the cell slabs (the window of the transverse
# cells, clipped to the grid) keeps hard cores apart and the statistics of a reference chain.
using PathIntegralMonteCarlo, Test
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
# pinned slots that spill worldlines, on a grid of 5 to 6 cells per axis where one worldline is much
# more extended than the others.
@testset "The pair correlation equals a brute-force count in $(dim)D on either path, $(slots == 0 ? "room" : "spills")" for (dim, interaction, N, L, M, β) in (
            (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 400, 5.5, 12, 1.0),
            (3, PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 700, 5.3, 12, 1.0),
        ), slots in (0, 2)
    U = prepare_interaction(interaction, dim, β / M, 0.5)
    rmax, nb = 1.6, 16
    for path in PATHS
        s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 22, cache_pairs = false, cell_path = path, cell_slots = slots)
        thermalise!(s, (Displace(0.8), Reshape(6)); steps = 150)
        slots > 0 && @test spilled_worldlines(s) > 0
        g = PairCorrelation(s; rmax, nbins = nb)
        reset_query_paths!(s)
        observe!(g, s)
        observe!(g, s)
        X = positions(s)
        jc = (M + 1) ÷ 2
        rad = [maximum(j -> torus_gap(X[:, j, q], X[:, jc, q], L), 1:M) for q in 1:N]
        @test maximum(rad) > 2 * sort(rad)[N ÷ 2] # one extended worldline among compact ones
        Δ = rmax / nb
        counts = zeros(nb)
        for j in 1:M, q in 2:N, p in 1:(q - 1)
            i = floor(Int, torus_gap(view(X, :, j, p), view(X, :, j, q), L) / Δ) + 1
            i <= nb && (counts[i] += 1)
        end
        shell(i) = dim == 2 ? π * (((i * Δ)^2) - (((i - 1) * Δ)^2)) : 4π / 3 * (((i * Δ)^3) - (((i - 1) * Δ)^3))
        expected = [counts[i] * 2 * L^dim / shell(i) / (M * N * (N - 1)) for i in 1:nb]
        @test distribution(g).mean ≈ expected rtol = 1.0e-12
        q = query_paths(s).pairs
        path == CellPath.Cells && slots == 0 && @test q.cells > 0 && q.scan == 0
        path == CellPath.Scan && @test q.cells == 0 && q.scan > 0
    end
end

const U_HC2 = prepare_interaction(
    PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
    2, 0.25, 0.5,
)

function closest_pair(s, L)
    X = positions(s)
    d2 = Inf
    for j in axes(X, 2), q in 2:nparticles(s), p in 1:(q - 1)
        d2 = min(d2, torus_gap(view(X, :, j, p), view(X, :, j, q), L)^2)
    end
    return sqrt(d2)
end

# The event chain reads the slabs of the grid (5 cells per axis, a transverse window that covers it) or
# scans: the chain is the same bit for bit, and hard cores are never overlapped. The pinned slots spill
# worldlines (the queries then scan), and the extended worldline sets the window by the global bound.
@testset "The event chain makes the same chain on every path, with $(cell_slots == 0 ? "room" : "spills")" for cell_slots in (0, 3)
    Uec = prepare_interaction(
        PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
        2, 2.0 / 8, 0.5,
    )
    L = 7.5
    runs = map(PATHS) do path
        s = System(NoPotential(), Uec; dim = 2, N = 24, M = 8, β = 2.0, L, seed = 402, cache_pairs = false, cell_slots, cell_path = path)
        moves = (EventChainDisplace(2.25; weight = 8), Reshape(3; weight = 2))
        thermalise!(s, moves; steps = 400)
        reset_query_paths!(s)
        closest = Inf
        extended = 0.0
        for _ in 1:150
            measure!(s, moves, (); steps = 10)
            closest = min(closest, closest_pair(s, L))
            X = positions(s)
            rad = [maximum(j -> torus_gap(X[:, j, q], X[:, 4, q], L), 1:8) for q in 1:24]
            extended = max(extended, maximum(rad) / sort(rad)[12])
        end
        (s, closest, extended)
    end
    (auto, ca, ea), (cells, cc, ec), (scan, cs, es) = runs
    @test min(ca, cc, cs) >= 0.3
    @test positions(cells) == positions(scan) == positions(auto)
    @test permutation(cells) == permutation(scan) == permutation(auto)
    @test max(ea, ec, es) > 1.5 # one extended worldline among compact ones at some point of the run
    qc, qs = query_paths(cells).slab, query_paths(scan).slab
    @test qs.cells == 0 && qs.scan > 0
    if cell_slots == 0
        @test qc.cells > 0 && qc.scan == 0
    else
        @test spilled_worldlines(cells) > 0 || qc.scan > 0 # the spilled worldlines send the slab walk to the scan
    end
end

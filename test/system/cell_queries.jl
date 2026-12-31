# The public queries of the neighbour cell list (`near_worldlines`, `partner_candidates`,
# `slab_candidates`, `cell_window`) against the scan, deterministically: the cells hold every
# worldline that the scan lists, for points in the box, at its border and outside it (the box is
# periodic), on grids of 4 to 7 cells per axis in one to three dimensions, with room and with spilled
# worldlines, and with one worldline much more extended than the rest. Each system pins
# `CellPath.Cells` or `CellPath.Scan`, and the counters of `query_paths` say which path answered.
# A clustered start fills cells beyond their slots, and the host gives them room at the entry of the
# next `thermalise!`; grand-canonical inserts and removes keep the cells equal to the scan. On cubic,
# rectangular, thin and open cells the queries are held against bead distances and the chains against
# the same chain on every pair.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: CellPath, prepare_interaction, query_paths, reset_query_paths!, spilled_worldlines, cells_ready, near_worldlines, partner_candidates, slab_candidates, cell_window, default_slots, copy_configuration!, interaction_range
using Random: Xoshiro

struct SoftPair <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    σ::Float64
end
PathIntegralMonteCarlo.pair_potential(V::SoftPair, r::Float64) = V.V0 * exp(-r^2 / (2V.σ^2))

function torus_distance(x, y, L)
    rr = 0.0
    for d in eachindex(x)
        δ = x[d] - y[d]
        δ -= L * round(δ / L)
        rr += δ * δ
    end
    return sqrt(rr)
end


# The worldlines an event chain move of the cycle of `p` along `axis` can meet, by enumeration over
# the periodic images (independent of the queries): outside the cycle of `p`, not transversely apart, and
# with an image of the centre bead ahead of `p` by at most `horizon` plus the slack, or behind by at most the slack.
function worldline_bounds(s, L)
    X = positions(s)
    jc = (size(X, 2) + 1) ÷ 2
    return [maximum(j -> torus_distance(view(X, :, j, q), view(X, :, jc, q), L), axes(X, 2)) for q in axes(X, 3)]
end

function brute_slab(s, range, L, p, axis, direction, horizon; bounds = worldline_bounds(s, L))
    X, perm = positions(s), collect(permutation(s))
    jc = (size(X, 2) + 1) ÷ 2
    bound(q) = bounds[q]
    incycle = Set([p])
    q = perm[p]
    while q != p
        push!(incycle, q)
        q = perm[q]
    end
    out = Int[]
    for q in axes(X, 3)
        q in incycle && continue
        slack = bound(p) + bound(q) + range * (1 + 1.0e-9)
        perp = sqrt(sum(d -> (d == axis ? 0.0 : (δ = X[d, jc, q] - X[d, jc, p]; δ - L * round(δ / L))^2), axes(X, 1)))
        perp - bound(p) - bound(q) > range * (1 + 1.0e-9) && continue
        x0 = direction * (X[axis, jc, q] - X[axis, jc, p])
        any(k -> -slack <= x0 + k * L <= horizon + slack, -4:4) && push!(out, q)
    end
    return out
end

# one system of the scenario for each path, thermalised alike: the moves read the queries, so the
# configurations are the same on every path
function build(dim, N, L, M, β, slots, path; rmax = 1.5, steps = 400, kwargs...)
    U = prepare_interaction(PairPotentialInteraction(SoftPair(2.0, 0.5); rmax, ngrid = 24, nangle = 8, nsquare = 6), dim, β / M, 0.5)
    s = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), seed = 11, cache_pairs = false, cell_slots = slots, cell_path = path, kwargs...)
    steps > 0 && thermalise!(s, (Displace(0.9; weight = 2), Reshape(4), Permute(3)); steps)
    return s
end

# the near and partner sets of `cells` equal those of `scan` at the centre bead of every worldline
function check_same_sets(cells, scan)
    X, M = positions(cells), size(positions(cells), 2)
    for p in 1:nparticles(cells)
        x = X[:, (M + 1) ÷ 2, p]
        for radius in (0.0, 0.6, 1.4)
            @test near_worldlines(cells, x; radius) == near_worldlines(scan, x; radius)
        end
        for slice in (1, M + 2)
            a = partner_candidates(cells, x; slice, time = 0.2, radius = 1.2)
            b = partner_candidates(scan, x; slice, time = 0.2, radius = 1.2)
            @test a.labels == b.labels && a.logweights == b.logweights
        end
    end
    return nothing
end

# the slab walk: both paths list every worldline that the enumeration over the images finds
function check_slabs(cells, scan, auto, dim, N, L, range)
    bounds = worldline_bounds(cells, L)
    for p in 1:N, axis in 1:dim, direction in (-1, 1), horizon in (0.3, L / 2)
        a = slab_candidates(cells, p; axis, direction, horizon)
        b = slab_candidates(scan, p; axis, direction, horizon)
        ref = brute_slab(cells, range, L, p, axis, direction, horizon; bounds)
        @test issorted(a) && issorted(b) && allunique(a) && allunique(b)
        @test issubset(ref, a) && issubset(ref, b)
        @test issubset(b, a)
        @test p ∉ a
        @test issubset(ref, slab_candidates(auto, p; axis, direction, horizon))
    end
    # horizons at the edge of the reach of one worldline: the walk must not stop before its slab
    X = positions(cells)
    jc = (size(X, 2) + 1) ÷ 2
    for p in 1:N, axis in 1:dim, direction in (-1, 1), q in 1:max(1, N ÷ 10):N
        q == p && continue
        δ = X[axis, jc, q] - X[axis, jc, p]
        x0 = direction * (δ - L * round(δ / L))
        horizon = x0 - (bounds[p] + bounds[q] + range) * (1 + 1.0e-9) + 1.0e-7
        0 <= horizon <= L / 2 || continue
        ref = brute_slab(cells, range, L, p, axis, direction, horizon; bounds)
        @test issubset(ref, slab_candidates(cells, p; axis, direction, horizon))
        @test issubset(ref, slab_candidates(scan, p; axis, direction, horizon))
    end
    return nothing
end

# worldline of the largest and the median extent about its centre bead
function extent_ratio(s, L)
    X = positions(s)
    M = size(X, 2)
    rad = [maximum(j -> torus_distance(view(X, :, j, q), view(X, :, M ÷ 2, q), L), 1:M) for q in axes(X, 3)]
    return maximum(rad) / sort(rad)[length(rad) ÷ 2]
end

# points in the box, at its border and outside it, in a fixed order
function query_points(dim, L, n, rng)
    pts = Vector{Float64}[]
    for _ in 1:n
        push!(pts, (rand(rng, dim) .- 0.5) .* L)
    end
    push!(pts, fill(-L / 2, dim), fill(prevfloat(L / 2), dim), fill(0.0, dim))
    for _ in 1:n
        push!(pts, (rand(rng, dim) .- 0.5) .* L .+ L .* rand(rng, -2:2, dim))
    end
    return pts
end

@testset "cell queries against the scan, $(dim)D, $(nc_label) cells, slots $(slots)" for (dim, N, L, M, β, nc_label) in (
            (1, 40, 7.0, 8, 2.0, "4"), (1, 36, 10.5, 8, 2.0, "7"),
            (2, 60, 7.5, 8, 2.0, "5"), (2, 70, 9.0, 8, 3.0, "6"),
            (3, 90, 6.5, 8, 2.0, "4"), (3, 100, 8.0, 8, 2.0, "5"),
        ), slots in (0, 1, 3)
    cells = build(dim, N, L, M, β, slots, CellPath.Cells)
    scan = build(dim, N, L, M, β, slots, CellPath.Scan)
    auto = build(dim, N, L, M, β, slots, CellPath.Auto)
    @test positions(cells) == positions(scan) == positions(auto)
    @test permutation(cells) == permutation(scan) == permutation(auto)
    @test extent_ratio(cells, L) > 1.5
    spilled = spilled_worldlines(cells) > 0
    slots == 1 && @test spilled # one slot per cell cannot hold the worldlines
    reset_query_paths!(cells)
    reset_query_paths!(scan)
    rng = Xoshiro(7)
    pts = query_points(dim, L, 25, rng)
    for x in pts
        # a query at a point answers for its image in the box
        xb = [x[d] - L * floor((x[d] + L / 2) / L) for d in 1:dim]
        for radius in (0.0, 0.6, 1.4)
            a = near_worldlines(cells, x; radius)
            @test a == near_worldlines(scan, x; radius)
            @test a == near_worldlines(cells, xb; radius)
        end
        for slice in (1, M + 1)
            a = partner_candidates(cells, x; slice, time = 0.2, radius = 1.2)
            b = partner_candidates(scan, x; slice, time = 0.2, radius = 1.2)
            @test a.labels == b.labels && a.logweights == b.logweights
        end
        @test (cell_window(cells, x, 0.8) > 0) == (cell_window(cells, xb, 0.8) > 0)
        @test cell_window(scan, x, 0.8) == 0
    end
    check_slabs(cells, scan, auto, dim, N, L, 1.5)
    # the slab decision of `Auto`: the cells whenever they are ready (here more than `CELL_COST * 3^dim` worldlines)
    reset_query_paths!(auto)
    slab_candidates(auto, 1; axis = 1, direction = 1, horizon = 0.3)
    qa = query_paths(auto).slab
    if spilled
        @test qa.cells == 0 && qa.scan > 0
    else
        @test cells_ready(auto) && qa.cells > 0 && qa.scan == 0
    end
    qc, qs = query_paths(cells), query_paths(scan)
    @test qs.near.cells == 0 && qs.partner.cells == 0 && qs.slab.cells == 0
    @test qs.near.scan > 0 && qs.partner.scan > 0 && qs.slab.scan > 0
    if spilled
        # the queries scan while a worldline is spilled, and answer the same
        @test cells_ready(cells) == false
        @test qc.near.cells == 0 && qc.near.scan > 0
    else
        @test cells_ready(cells)
        @test qc.near.cells > 0 && qc.near.scan == 0
        @test qc.partner.cells > 0 && qc.partner.scan == 0
        @test qc.slab.cells > 0 && qc.slab.scan == 0
    end
end

@testset "the slab of Auto scans with no more than CELL_COST * 3^dim worldlines" begin
    s = build(2, 6, 7.5, 8, 2.0, 0, CellPath.Auto)
    @test cells_ready(s) && nparticles(s) <= 2 * 3^2
    reset_query_paths!(s)
    slab_candidates(s, 1; axis = 1, direction = 1, horizon = 0.3)
    qa = query_paths(s).slab
    @test qa.scan > 0 && qa.cells == 0
end

@testset "a non-finite point throws on every path" for path in (CellPath.Cells, CellPath.Scan, CellPath.Auto)
    s = build(2, 40, 7.5, 8, 2.0, 0, path)
    for bad in ([NaN, 0.0], [0.0, Inf], [-Inf, 0.0])
        @test_throws ArgumentError near_worldlines(s, bad; radius = 0.5)
        @test_throws ArgumentError partner_candidates(s, bad; slice = 1, time = 0.2, radius = 1.2)
        @test_throws ArgumentError cell_window(s, bad, 0.8)
    end
end

# compact worldlines on a grid of `nc` cells per axis (the width is √(2λβ)): a window of 2k + 1 < nc cells is clipped to the grid, so the
# cells outside it must be left out and those across the border wrapped
@testset "clipped slab windows in $(dim)D" for (dim, N, L, nc) in ((1, 60, 9.0, 12), (2, 100, 8.0, 11), (3, 250, 7.5, 10))
    cells = build(dim, N, L, 8, 0.5, 0, CellPath.Cells; rmax = 0.5)
    scan = build(dim, N, L, 8, 0.5, 0, CellPath.Scan; rmax = 0.5)
    auto = build(dim, N, L, 8, 0.5, 0, CellPath.Auto; rmax = 0.5)
    @test positions(cells) == positions(scan) == positions(auto)
    @test cells_ready(cells)
    reset_query_paths!(cells)
    check_slabs(cells, scan, auto, dim, N, L, 0.5)
    @test query_paths(cells).slab.cells > 0 && query_paths(cells).slab.scan == 0
    @test 2 * cell_window(cells, zeros(dim), 0.5 + 0.6) + 1 < nc
end

# a clustered start fills cells beyond their slots: the queries scan while the cells wait, and the entry
# of the next `thermalise!` gives the cells room, unless the slots are pinned
@testset "a clustered start spills, and the host gives the cells room" begin
    cells = build(2, 48, 9.0, 8, 2.0, 0, CellPath.Auto; steps = 0, initial_extent = 1.0)
    scan = build(2, 48, 9.0, 8, 2.0, 0, CellPath.Scan; steps = 0, initial_extent = 1.0)
    @test !cells_ready(cells) && spilled_worldlines(cells) > 0
    check_same_sets(cells, scan)
    moves = (Displace(0.9; weight = 2), Reshape(4), Permute(3))
    thermalise!(cells, moves; steps = 5)
    thermalise!(scan, moves; steps = 5)
    @test positions(cells) == positions(scan)
    @test spilled_worldlines(cells) == 0 && cells_ready(cells)
    check_same_sets(cells, scan)
    pinned = build(2, 48, 9.0, 8, 2.0, 2, CellPath.Auto; steps = 200, initial_extent = 1.0)
    @test spilled_worldlines(pinned) > 0 && !cells_ready(pinned)
end

@testset "cell queries against the scan after grand-canonical inserts and removes" begin
    dim, M, β, L = 2, 8, 2.0, 9.0
    U = prepare_interaction(PairPotentialInteraction(SoftPair(2.0, 0.5); rmax = 1.5, ngrid = 24, nangle = 8, nsquare = 6), dim, β / M, 0.5)
    make(path) = System(
        NoPotential(), U; N = 24, M, β, cell = Box(Periodic(L); dim), seed = 7, cache_pairs = false, cell_path = path,
        ensemble = GrandCanonical(0.3; capacity = 80),
    )
    cells, scan = make(CellPath.Cells), make(CellPath.Scan)
    moves() = (Displace(0.8; weight = 2), Reshape(3), OpenClose(4; sector_weight = 0.4), AdvanceRecede(3), Swap(3))
    mc, ms = moves(), moves()
    counts = Set{Int}()
    for _ in 1:12
        thermalise!(cells, mc; steps = 150)
        thermalise!(scan, ms; steps = 150)
        @test positions(cells) == positions(scan) && nparticles(cells) == nparticles(scan)
        push!(counts, nparticles(cells))
        @test PathIntegralMonteCarlo.check_invariants(cells)
        nparticles(cells) >= 2 && check_same_sets(cells, scan)
    end
    @test length(counts) > 1
end

@testset "the queries check their arguments" begin
    s = build(2, 40, 7.5, 8, 2.0, 0, CellPath.Auto)
    @test_throws ArgumentError near_worldlines(s, [0.0, 0.0, 0.0])
    @test_throws ArgumentError near_worldlines(s, [0.0, 0.0]; radius = -1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0]; slice = 1, time = 0.1, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 17, time = 0.1, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.0, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 1.0, skip = (1, 2, 3))
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 1.0, skip = (41,))
    # every worldline within reach of a huge radius, and no particle twice, with the skips left out
    found = partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 100.0, skip = (3, 3))
    @test sort(found.labels) == setdiff(1:40, 3)
    @test_throws ArgumentError build(2, 4, 7.5, 8, 2.0, -1, CellPath.Auto)
end

# The default slots per cell are the least s with cells * P(X > s) <= 1e-3 for a Poisson count of mean n / cells.
# The tail is summed here term by term, and the slots are stated as numbers: n = 64 worldlines in 16 cells
# (mean 4) take 14, the contact gas at N = 4096 in 7225 cells 8, and N = 65536 in 65536 cells 10.
@testset "Default slots per cell: the union bound over the cells" begin
    overfull(n, cells, s) = cells * (1 - sum(exp(-n / cells) * (n / cells)^k / factorial(k) for k in 0:s))
    for (n, cells, slots) in ((64, 16, 14), (4096, 7225, 8), (65536, 65536, 10))
        @test default_slots(n, cells) == slots
        @test overfull(n, cells, slots) <= 1.0e-3 < overfull(n, cells, slots - 1)
    end
end

# `SoftPair` propagator with the default infinite range: no pair is skipped, no cell list is built.
struct EveryPair{I <: PathIntegralMonteCarlo.AbstractInteraction} <: PathIntegralMonteCarlo.AbstractInteraction
    U::I
end
PathIntegralMonteCarlo.pair_action(w::EveryPair, rr, rr′, dd, τ, λ) = PathIntegralMonteCarlo.pair_action(w.U, rr, rr′, dd, τ, λ)
PathIntegralMonteCarlo.is_exact_propagator(w::EveryPair) = PathIntegralMonteCarlo.is_exact_propagator(w.U)

image(x, L) = isfinite(L) ? x - L * round(x / L) : x
separation(x, y, Ls) = sqrt(sum(d -> image(x[d] - y[d], Ls[d])^2, eachindex(Ls)))

# Compact worldlines over the cell, one stretched over several cells, and on an open axis a few far beyond
# the grid at both ends, with some worldlines linked into cycles.
function scattered_configuration(rng, Ls, spread, M, N)
    r = zeros(length(Ls), M, N)
    fold(x, L) = isfinite(L) ? clamp(x - L * floor((x + L / 2) / L), -L / 2, prevfloat(L / 2)) : x
    for p in 1:N
        centre = [(rand(rng) - 0.5) * (isfinite(L) ? L : spread) for L in Ls]
        p % 25 == 2 && (centre = [isfinite(L) ? c : 4 * rand(rng, (-1, 1)) * spread for (c, L) in zip(centre, Ls)])
        width = p == 1 ? 3.0 : 0.3
        for j in 1:M, d in eachindex(Ls)
            r[d, j, p] = fold(centre[d] + width * (2 * rand(rng) - 1), Ls[d])
        end
    end
    perm = collect(1:N)
    perm[1:7] = [2, 3, 1, 5, 4, 7, 6]
    return r, perm
end

@testset "Queries and chains against every pair on a $label cell" for (label, V, Ls, M, β, rmax) in (
        ("cubic", NoPotential(), (15.0, 15.0, 15.0), 8, 0.5, 1.5),
        ("rectangular", NoPotential(), (18.0, 13.0, 8.0), 8, 0.5, 1.5),
        ("one cell thin", NoPotential(), (18.0, 14.0, 1.9), 32, 1.0, 0.9),
        ("two cells thin", NoPotential(), (18.0, 14.0, 3.2), 8, 0.5, 1.5),
        ("open 3D", HarmonicTrap(0.2), (Inf, Inf, Inf), 8, 0.5, 1.5),
        ("open strip", HarmonicTrap(0.2), (12.0, Inf), 8, 0.5, 1.0),
        ("open line", HarmonicTrap(0.2), (Inf,), 8, 0.5, 0.5),
    )
    dim, N = length(Ls), 150
    cell = Box(map(L -> isfinite(L) ? Periodic(L) : Open(), Ls)...)
    U = prepare_interaction(PairPotentialInteraction(SoftPair(1.5, 0.4); rmax, ngrid = 24, nangle = 8, nsquare = 6), dim, β / M, 0.5)
    build(U, path) = System(V, U; N, M, β, cell, seed = 41, cache_pairs = false, cell_path = path, cell_slots = N)
    @test interaction_range(U) ≈ rmax
    rng = Xoshiro(99)
    jc = (M + 1) ÷ 2
    for _ in 1:3
        cells, scan, every_pair = build(U, CellPath.Cells), build(U, CellPath.Scan), build(EveryPair(U), CellPath.Auto)
        r, perm = scattered_configuration(rng, Ls, 12.0, M, N)
        foreach(s -> copy_configuration!(s, r, perm), (cells, scan, every_pair))
        @test cells_ready(cells)
        bound = [maximum(j -> separation(view(r, :, j, q), view(r, :, jc, q), Ls), 1:M) for q in 1:N]
        for p in 1:6:N, radius in (0.0, 0.7, 2.0)
            x = r[:, 1, p]
            near = near_worldlines(cells, x; radius)
            @test near == near_worldlines(scan, x; radius)
            reached = [q for q in 1:N if any(j -> separation(view(r, :, j, q), x, Ls) <= radius + rmax, 1:M)]
            @test issubset(reached, near)
            a = partner_candidates(cells, x; slice = 3, time = 0.1, radius = radius + 0.5)
            @test sort(a.labels) == [q for q in 1:N if separation(view(r, :, 3, q), x, Ls) <= radius + 0.5]
        end
        # every image along the axis of a worldline that is not transversely apart
        for p in 1:10:N, axis in 1:dim, direction in (-1, 1), horizon in (0.4, isfinite(Ls[axis]) ? Ls[axis] / 2 : 60.0)
            cycle = p <= 3 ? (1, 2, 3) : p <= 5 ? (4, 5) : p <= 7 ? (6, 7) : (p,)
            met = Int[]
            for q in setdiff(1:N, cycle)
                slack = bound[p] + bound[q] + rmax
                δ = [r[d, jc, q] - r[d, jc, p] for d in 1:dim]
                sqrt(sum(d -> d == axis ? 0.0 : image(δ[d], Ls[d])^2, 1:dim)) > slack && continue
                images = isfinite(Ls[axis]) ? (δ[axis] .+ Ls[axis] .* (-4:4)) : (δ[axis],)
                any(x -> -slack <= direction * x <= horizon + slack, images) && push!(met, q)
            end
            @test issubset(met, slab_candidates(cells, p; axis, direction, horizon))
        end
        reset_query_paths!(cells)
        # shifts short and long against the reach of a worldline: one ball and two
        moves() = (
            Displace(0.3; weight = 2), Displace(isfinite(Ls[1]) ? Ls[1] / 2 : 8.0; weight = 4), MultiTryDisplace(2.0; trials = 3),
            DelayedAcceptance(Displace(3.0; weight = 2), CoarseSliceScreen(2)), Reshape(4), Permute(4),
        )
        for s in (cells, scan, every_pair)
            measure!(s, moves(), (); steps = 300)
            @test PathIntegralMonteCarlo.check_invariants(s)
        end
        @test positions(cells) == positions(scan) == positions(every_pair)
        @test positions(cells) != r
        @test permutation(cells) == permutation(scan) == permutation(every_pair)
        @test query_paths(cells).near.cells > 0 && query_paths(cells).near.scan == 0
        # the event chain on the cells and on the scan
        for s in (cells, scan)
            measure!(s, (EventChainDisplace(1.0), Reshape(4)), (); steps = 40)
        end
        @test positions(cells) == positions(scan)
        @test query_paths(cells).slab.cells > 0
    end
end

@testset "Worm moves against every pair on a mixed cell" begin
    M, β = 8, 0.5
    cell = Box(Periodic(12.0), Periodic(9.0), Open())
    U = prepare_interaction(PairPotentialInteraction(SoftPair(1.5, 0.4); rmax = 1.2, ngrid = 24, nangle = 8, nsquare = 6), 3, β / M, 0.5)
    runs = map((U, EveryPair(U))) do interaction
        s = System(
            HarmonicTrap(0.2), interaction; N = 60, M, β, cell, seed = 43, cache_pairs = false, cell_path = CellPath.Cells,
            ensemble = GrandCanonical(4.0; capacity = 150),
        )
        moves = (Displace(4.0; weight = 2), Displace(0.4), Reshape(3), OpenClose(6; sector_weight = 0.4), AdvanceRecede(3), Swap(3))
        measure!(s, moves, (); steps = 6_000)
        @test PathIntegralMonteCarlo.check_invariants(s)
        @test all(>(0), map(acceptance_rate, moves))
        s
    end
    pruned, every_pair = runs
    @test query_paths(pruned).near.cells > 0
    @test nparticles(pruned) == nparticles(every_pair) != 60
    @test positions(pruned) == positions(every_pair)
end

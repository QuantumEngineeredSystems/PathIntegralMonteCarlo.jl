# The public queries of the neighbour cell list (`near_worldlines`, `partner_candidates`,
# `slab_candidates`, `cell_window`) against the scan, deterministically: the cells hold every
# worldline that the scan lists, for points in the box, at its border and outside it (the box is
# periodic), on grids of 4 to 7 cells per axis in one to three dimensions, with room and with spilled
# worldlines, and with one worldline much more extended than the rest. Each system pins
# `CellPath.Cells` or `CellPath.Scan`, and the counters of `query_paths` say which path answered.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: CellPath, prepare_interaction, query_paths, reset_query_paths!, spilled_worldlines, cells_ready, near_worldlines, partner_candidates, slab_candidates, cell_window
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
function build(dim, N, L, M, β, slots, path; rmax = 1.5)
    U = prepare_interaction(PairPotentialInteraction(SoftPair(2.0, 0.5); rmax, ngrid = 24, nangle = 8, nsquare = 6), dim, β / M, 0.5)
    s = System(NoPotential(), U; dim, N, M, β, L, seed = 11, cache_pairs = false, cell_slots = slots, cell_path = path)
    thermalise!(s, (Displace(0.9; weight = 2), Reshape(4), Permute(3)); steps = 400)
    return s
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

# The neighbour and partner sets of the cell list, stored as slots per cell (ADR 0127), against a
# brute-force scan over all worldlines, for random and for clustered configurations in one, two
# and three dimensions, canonical and grand canonical after inserts and removes. A clustered start
# fills cells beyond their slots: the queries then scan (`cells_ready` is false) and stay exact,
# and the host gives the cells room at the entry of the next `thermalise!`.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, interaction_range, potential_range, has_virial
using PathIntegralMonteCarlo: ChainFirst, HostLoop, prepare_interaction, interaction_range, near_worldlines, partner_candidates, cell_window,
    cells_ready, spilled_worldlines, check_invariants, CellPath, query_paths, reset_query_paths!, slab_candidates, default_slots

# A zero-valued interaction of finite range: the cell list in one dimension, where no pair action
# of the package has a finite range, and the neighbour sets do not depend on the action.
struct ZeroRangeInteraction <: PathIntegralMonteCarlo.AbstractInteraction
    rmax::Float64
end
pair_action(::ZeroRangeInteraction, rr, rr′, dd, τ, λ) = 0.0
pair_action_derivative(::ZeroRangeInteraction, rr, rr′, dd, τ, λ) = 0.0
pair_virial(::ZeroRangeInteraction, rr) = 0.0
interaction_range(u::ZeroRangeInteraction) = u.rmax
potential_range(u::ZeroRangeInteraction) = u.rmax
has_virial(::ZeroRangeInteraction) = true

function torus_gap(x, y, L)
    rr = 0.0
    for d in eachindex(x)
        δ = x[d] - y[d]
        δ -= L * round(δ / L)
        rr += δ * δ
    end
    return sqrt(rr)
end

# The particles whose worldline bound, padded by `R` around `centre`, reaches within the range.
function brute_near(s, U, L, centre, R)
    X = positions(s)
    M = size(X, 2)
    jc = (M + 1) ÷ 2
    return [
        q for q in 1:nparticles(s) if
            torus_gap(centre, X[:, jc, q], L) - R - maximum(j -> torus_gap(X[:, j, q], X[:, jc, q], L), 1:M) <=
            interaction_range(U) * (1 + 1.0e-9)
    ]
end

# The worldlines an event chain move of the cycle of `p` along `axis` can meet, by enumeration over
# the periodic images (independent of the queries): outside the cycle of `p`, not transversely apart, and
# with an image of the centre bead ahead of `p` by at most `horizon` plus the slack, or behind by at most the slack.
function brute_slab(s, range, L, p, axis, direction, horizon)
    X, perm = positions(s), collect(permutation(s))
    jc = (size(X, 2) + 1) ÷ 2
    bound(q) = maximum(j -> torus_gap(X[:, j, q], X[:, jc, q], L), axes(X, 2))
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

# The particles whose end bead on the slice `jm` of the chain is within `Rp` of `origin`.
function brute_partners(s, L, origin, jm, Rp, skip1, skip2)
    X, M = positions(s), size(positions(s), 2)
    prev = invperm(collect(permutation(s))[1:nparticles(s)])
    wrap = jm > M
    α = wrap ? jm - M : jm
    return sort(
        [
            k for q in 1:nparticles(s) for k in (wrap ? prev[q] : q) if
                k != skip1 && k != skip2 && torus_gap(origin, X[:, α, q], L) <= Rp
        ]
    )
end

function check_queries(s, U, L, M, β; radii)
    N, jc = nparticles(s), (M + 1) ÷ 2
    X = positions(s)
    for p in 1:N, R in radii
        centre = X[:, jc, p]
        @test near_worldlines(s, centre; radius = R) == brute_near(s, U, L, centre, R)
    end
    t = 2 * β / M
    Rp = 4 * sqrt(2 * 0.5 * t)
    for p in 1:N, jm in (jc, M + 2), (skip1, skip2) in ((0, 0), (p, mod1(p + 1, N)))
        origin = X[:, jc, p]
        skip = skip1 == 0 ? () : (skip1, skip2)
        found = partner_candidates(s, origin; slice = jm, time = t, radius = Rp, skip)
        @test sort(found.labels) == brute_partners(s, L, origin, jm, Rp, skip1, skip2)
        @test length(found.logweights) == length(found.labels)
    end
    return nothing
end

# (dimension, interaction, particles, box, beads, β, initial extent of the clustered start)
scenarios = (
    (1, ZeroRangeInteraction(0.8), 36, 30.0, 8, 1.0, 0.5),
    (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 48, 24.0, 8, 1.0, 1.5),
    (3, PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 128, 24.0, 8, 0.5, 3.0),
)

@testset "Cell-list neighbour and partner sets equal a brute-force scan in $(dim)D" for (dim, interaction, N, L, M, β, extent) in scenarios
    U = interaction isa ZeroRangeInteraction ? interaction : prepare_interaction(interaction, dim, β / M, 0.5)
    moves = (Displace(0.8; weight = 2), Reshape(3), Permute(3))
    radii = (0.1, 0.9, 2.5)
    @testset "random configuration" begin
        s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 5, cache_pairs = false)
        @test cells_ready(s)
        thermalise!(s, moves; steps = 300)
        @test check_invariants(s)
        check_queries(s, U, L, M, β; radii)
    end
    @testset "clustered configuration fills cells beyond their slots" begin
        s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 6, cache_pairs = false, initial_extent = extent)
        @test !cells_ready(s)
        @test spilled_worldlines(s) > 0
        @test check_invariants(s)
        check_queries(s, U, L, M, β; radii)
        # the scan answers exactly while the cells wait, and the next call gives them room
        thermalise!(s, moves; steps = 5)
        @test spilled_worldlines(s) == 0
        @test cells_ready(s)
        @test check_invariants(s)
        check_queries(s, U, L, M, β; radii)
        thermalise!(s, moves; steps = 300)
        @test cells_ready(s)
        @test check_invariants(s)
        check_queries(s, U, L, M, β; radii)
    end
end

@testset "Cell-list neighbour sets after grand-canonical inserts and removes" begin
    dim, L, M, β = 2, 24.0, 8, 1.0
    interaction = ContactInteraction(2.0; rmax = 0.8, ngrid = 24)
    U = prepare_interaction(interaction, dim, β / M, 0.5)
    s = System(
        NoPotential(), U; N = 24, M, β, L, dim, λ = 0.5, seed = 7, cache_pairs = false,
        ensemble = GrandCanonical(0.3; capacity = 80),
    )
    moves = (Displace(0.8; weight = 2), Reshape(3), OpenClose(4; sector_weight = 0.4), AdvanceRecede(3), Swap(3))
    thermalise!(s, moves; steps = 400)
    counts = Set(nparticles(s))
    for _ in 1:12
        thermalise!(s, moves; steps = 150)
        push!(counts, nparticles(s))
        @test check_invariants(s)
        nparticles(s) >= 2 && check_queries(s, U, L, M, β; radii = (0.3, 1.2))
    end
    @test length(counts) > 1
end

@testset "The queries check their arguments" begin
    U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, 1.0 / 8, 0.5)
    s = System(NoPotential(), U; N = 48, M = 8, β = 1.0, L = 24.0, dim = 2, λ = 0.5, seed = 9, cache_pairs = false)
    @test_throws ArgumentError near_worldlines(s, [0.0, 0.0, 0.0])
    @test_throws ArgumentError near_worldlines(s, [0.0, 0.0]; radius = -1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0]; slice = 1, time = 0.1, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 17, time = 0.1, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.0, radius = 1.0)
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 1.0, skip = (1, 2, 3))
    @test_throws ArgumentError partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 1.0, skip = (49,))
    # every worldline within reach of a huge radius, and no particle twice, with the skips left out
    found = partner_candidates(s, [0.0, 0.0]; slice = 1, time = 0.1, radius = 100.0, skip = (3, 3))
    @test sort(found.labels) == setdiff(1:48, 3)
    @test_throws ArgumentError System(NoPotential(), U; N = 4, M = 8, β = 1.0, L = 24.0, cell_slots = -1)
end

@testset "A batch whose chains cannot grow their cells stays exact when a cell overflows" begin
    U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, 1.0 / 8, 0.5)
    # pinned slots, so that the chains of the batch and the replicas spill cells during the call
    s = System(NoPotential(), U; N = 48, M = 8, β = 1.0, L = 24.0, dim = 2, λ = 0.5, seed = 9, cache_pairs = false, cell_slots = 2)
    moves = (Displace(0.8; weight = 2), Reshape(3), Permute(3))
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    r = Replicas(s, moves; count = 4, executor = ex)
    thermalise!(r; steps = 600, executor = ex)
    @test check_invariants(r)
end

@testset "A pinned cell list does not grow; the queries stay exact" begin
    U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, 1.0 / 8, 0.5)
    s = System(NoPotential(), U; N = 48, M = 8, β = 1.0, L = 24.0, dim = 2, λ = 0.5, seed = 6, cache_pairs = false, cell_slots = 2, initial_extent = 1.5)
    moves = (Displace(0.8; weight = 2), Reshape(3), Permute(3))
    thermalise!(s, moves; steps = 200)
    @test spilled_worldlines(s) > 0
    @test !cells_ready(s)
    check_queries(s, U, 24.0, 8, 1.0; radii = (0.3, 1.2))
end

# Windows of the cell queries that are wider than the grid, grids of 4 and 5 cells per axis, and
# worldlines of very different extent (the bound is per cell): the sets stay those of the scan, each
# worldline once. `cell_window` tells which path a query took (0 is the scan).
@testset "Cell-list queries with windows wider than the grid in $(dim)D, $(L) box" for (dim, interaction, N, L, M, β) in (
        (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 100, 4.2, 12, 1.0), # 4 cells per axis
        (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 400, 5.5, 12, 1.0),
        (2, ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 500, 6.3, 12, 1.0),
        (3, PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 700, 5.3, 12, 1.0),
    )
    U = prepare_interaction(interaction, dim, β / M, 0.5)
    s = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 11, cache_pairs = false, cell_path = CellPath.Cells)
    @test cells_ready(s)
    moves = (Displace(0.8; weight = 2), Reshape(6), Permute(3))
    thermalise!(s, moves; steps = 600)
    reset_query_paths!(s)
    X, jc = positions(s), (M + 1) ÷ 2
    rad = [maximum(j -> torus_gap(X[:, j, q], X[:, jc, q], L), 1:M) for q in 1:N]
    @test maximum(rad) > 2 * sort(rad)[N ÷ 2] # one extended worldline among compact ones
    paths = Set{Bool}()
    ks = Int[]
    for p in 1:N, R in (0.0, 0.5, 1.5, 3.0)
        centre = X[:, jc, p]
        k = cell_window(s, centre, R + interaction_range(U) * (1 + 1.0e-9))
        push!(paths, k > 0)
        k > 0 && push!(ks, k)
        got = near_worldlines(s, centre; radius = R)
        @test got == brute_near(s, U, L, centre, R)
        @test allunique(got)
    end
    @test paths == Set([true]) # the cells are pinned
    @test maximum(ks; init = 0) >= 2 # a window of 2k + 1 ≥ 5 cells covers the grid
    check_queries(s, U, L, M, β; radii = (0.0, 0.5, 1.5, 3.0))
    # the slab walk of the event chain reaches round the grid more than once when the window is wider
    # than it: both paths list every worldline that the enumeration over the images finds
    sc = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 11, cache_pairs = false, cell_path = CellPath.Scan)
    thermalise!(sc, (Displace(0.8; weight = 2), Reshape(6), Permute(3)); steps = 600)
    @test positions(sc) == X
    for p in 1:N, axis in 1:dim, direction in (-1, 1), horizon in (0.5, L / 2)
        a = slab_candidates(s, p; axis, direction, horizon)
        b = slab_candidates(sc, p; axis, direction, horizon)
        ref = brute_slab(s, interaction_range(U), L, p, axis, direction, horizon)
        @test issubset(ref, a) && issubset(ref, b) && issubset(b, a)
        @test allunique(a)
    end
    q = query_paths(s)
    @test q.near.cells > 0 && q.near.scan == 0 && q.partner.cells > 0 && q.partner.scan == 0
    # the same with spilled worldlines: pinned slots, and the queries scan while one is spilled
    s2 = System(NoPotential(), U; N, M, β, L, dim, λ = 0.5, seed = 12, cache_pairs = false, cell_slots = 2, cell_path = CellPath.Cells)
    thermalise!(s2, moves; steps = 300)
    @test spilled_worldlines(s2) > 0
    reset_query_paths!(s2)
    check_queries(s2, U, L, M, β; radii = (0.0, 0.5, 1.5, 3.0))
    q2 = query_paths(s2)
    @test q2.near.scan > 0 && q2.near.cells == 0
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

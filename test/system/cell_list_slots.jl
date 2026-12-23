# The neighbour and partner sets of the cell list, stored as slots per cell (ADR 0127), against a
# brute-force scan over all worldlines, for random and for clustered configurations in one, two
# and three dimensions, canonical and grand canonical after inserts and removes. A clustered start
# fills cells beyond their slots: the queries then scan (`cells_ready` is false) and stay exact,
# and the host gives the cells room at the entry of the next `thermalise!`.
using PathIntegralMonteCarlo, Test
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, interaction_range, potential_range, has_virial
using PathIntegralMonteCarlo: ChainFirst, HostLoop, prepare_interaction, interaction_range, near_worldlines, partner_candidates,
    cells_ready, spilled_worldlines, check_invariants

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

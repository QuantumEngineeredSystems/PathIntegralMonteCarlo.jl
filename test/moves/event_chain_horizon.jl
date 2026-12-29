# The event of a pair does not depend on the horizon of the search (docs/derivations.md §27, ADR 0153): for a fixed
# configuration, ray and key, `pair_event_distance` returns the same distance d for every horizon beyond d by more
# than the precision of the root (the rounding of the energy over its slope, 10⁻⁹ where the Aziz action is flat),
# bit for bit. The partner search hands each pair the first event found so far as its horizon, so the slab walk, the scan
# and the lanes of a kernel, which visit the partners in different orders, find the same first event only with this
# property. Each family of pair events has a case: the thinning of the tables, the inversion of the primitive Aziz
# action, the harmonic links and a sum of two terms.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: prepare_interaction, pair_event_distance, keyed_exponential

function horizon_free(U, dim, L, λ; N = 6, M = 4, β = 1.0, smax = 2.5, nsnap = 4, nkeys = 100, seed = 1)
    Up = prepare_interaction(U, dim, β / M, λ)
    s = System(NoPotential(), Up; N, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false, initial_extent = 1.0)
    moves = (Displace(0.5; weight = 4), Reshape(2))
    thermalise!(s, moves; steps = 200)
    rng = Xoshiro(seed)
    found = same = 0
    for _ in 1:nsnap
        measure!(s, moves, (); steps = 20, every = 20)
        for p in 1:N, q in 1:N, α in 1:dim, dir in (-1.0, 1.0)
            p == q && continue
            for _ in 1:(nkeys ÷ (N * (N - 1)) + 1)
                key = rand(rng, UInt64)
                d = pair_event_distance(Up, s, p, q, α, dir, smax, key, 1.0)
                d < smax || continue
                found += 1
                same += all(h -> pair_event_distance(Up, s, p, q, α, dir, h, key, 1.0) === d, (d + 1.0e-6, d + 1.0e-3, 0.5 * (d + smax)))
            end
        end
    end
    return found, same
end

@testset "the event of a pair is the same for every horizon beyond it" begin
    cases = (
        ("pair-potential table", PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.2, ngrid = 16, nangle = 6, nsquare = 6), 2, 6.0, 0.5),
        ("contact table", ContactInteraction(2.0; rmax = 0.6, ngrid = 12), 2, 6.0, 0.5),
        ("primitive Aziz", PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce), 3, 12.0, 6.0596),
        ("harmonic", HarmonicInteraction(0.5), 2, 6.0, 0.5),
        ("sum", InteractionSum(ContactInteraction(2.0; rmax = 0.6, ngrid = 12), HarmonicInteraction(0.5)), 2, 6.0, 0.5),
    )
    for (name, U, dim, L, λ) in cases
        @testset "$name" begin
            found, same = horizon_free(U, dim, L, λ; β = name == "primitive Aziz" ? 0.25 : 1.0)
            @test found > 100
            @test same == found
        end
    end
end

# The first event of a particle is the first of the events of its partners, so the budgets of two partners must be
# independent: the joint survival of the events of p against q and against r is the product of the two survivals.
# A key shared by the two (the seed of a pair that ignores its partner) makes the two events comonotone, and the
# joint survival at the medians twice the product, tens of errors off. The images of one pair and the two pieces
# of a link that wraps are the jumps and wrap cases of `moves/event_chain_table_boundary`.
@testset "the budgets of two partners are independent" begin
    L, nkeys = 5.0, 4000
    U = HarmonicInteraction(4.0)
    s = System(NoPotential(), U; N = 3, M = 4, β = 1.0, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 7, initial_extent = 1.0)
    moves = (Displace(0.5; weight = 4), Reshape(2))
    thermalise!(s, moves; steps = 200)
    rng = Xoshiro(8)
    z = Float64[]
    for _ in 1:20
        measure!(s, moves, (); steps = 20, every = 20)
        for dir in (-1.0, 1.0)
            keys = rand(rng, UInt64, nkeys)
            d2 = [pair_event_distance(U, s, 1, 2, 1, dir, 0.5 * L, k, 1.0) for k in keys]
            d3 = [pair_event_distance(U, s, 1, 3, 1, dir, 0.5 * L, k, 1.0) for k in keys]
            for t in (sort(d2)[nkeys ÷ 2], sort(d3)[nkeys ÷ 2])
                S2, S3, S23 = count(>(t), d2) / nkeys, count(>(t), d3) / nkeys, count(i -> d2[i] > t && d3[i] > t, 1:nkeys) / nkeys
                (0.1 < S2 < 0.9 && 0.1 < S3 < 0.9) || continue
                push!(z, (S23 - S2 * S3) / sqrt(S2 * S3 * (1 - S2 * S3) / nkeys))
            end
        end
    end
    @test length(z) >= 30
    @test maximum(abs, z) < 4.5
end

# The budgets are Exp(1) deviates drawn from one 64-bit word each by the ziggurat of `keyed_exponential`. On 10⁷
# uniform words: the raw moments E[xᵏ] = k! for k ≤ 4 within 4.5 standard errors, the counts beyond the edge R of the
# base layer (the tail branch) and beyond R + 3 against n e⁻ᵗ, and the Kolmogorov-Smirnov distance below its 0.1 %
# quantile.
@testset "a keyed budget is Exp(1)" begin
    n = 10^7
    rng = Xoshiro(11)
    x = [keyed_exponential(rand(rng, UInt64)) for _ in 1:n]
    for k in 1:4
        @test abs(sum(y -> y^k, x) / n - factorial(k)) < 4.5 * sqrt(factorial(2k) - factorial(k)^2) / sqrt(n)
    end
    for t in (7.697117470131487, 10.697117470131487)
        expected = n * exp(-t)
        @test abs(count(>(t), x) - expected) < 4.5 * sqrt(expected)
    end
    sort!(x)
    D = maximum(i -> max(i / n + expm1(-x[i]), -expm1(-x[i]) - (i - 1) / n), 1:n)
    @test sqrt(n) * D < 1.95
end

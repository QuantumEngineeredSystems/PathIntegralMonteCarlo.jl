using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, lane_sum, lane_logsumexp, lane_logsumexp!, lane_argmin, lane_for, lane_hist!, once, share, propose!, accept!, reject!, log_acceptance, is_possible, pair_potential

# The order of `lane_sum` written out from its definition (docs/architecture/decisions/0136-lane-primitives.md):
# term t of T goes to partial sum mod1(t, V), V the power of two that holds T terms, at most 64,
# added in increasing t; the V partial sums are halved:
# q[v] += q[v + k] for k = V/2, ..., 1.
function ordered_sum(terms::Vector{Float64})
    T = length(terms)
    T == 0 && return 0.0
    V = min(64, nextpow(2, T))
    q = zeros(V)
    for t in 1:T
        v = mod1(t, V)
        q[v] += terms[t]
    end
    k = V ÷ 2
    while k >= 1
        for v in 1:k
            q[v] += q[v + k]
        end
        k ÷= 2
    end
    return q[1]
end

@testset "lane primitives on one thread" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 5)
    ctx = Solo(s)
    # terms of very different size, so that another order of the additions changes the bits
    term(t) = sinpi(0.37t) * 10.0^(3 * (t % 5) - 6) + cospi(0.11t)
    for n in (0, 1, 2, 3, 4, 5, 8, 9, 17, 63, 64, 65, 100, 256, 257, 1000)
        terms = [term(t) for t in 1:n]
        @test lane_sum(t -> terms[t], ctx, n) === ordered_sum(terms)
        for hit in (1, n)
            n >= 1 || continue
            @test lane_sum(t -> t == hit ? -Inf : term(t), ctx, n) == -Inf
        end
    end

    for n in (5, 70)
        @test lane_sum(_ -> -0.0, ctx, n) === -0.0
    end

    @test share(ctx, ((1, 2), (0.5,))) === ((1, 2), (0.5,))
    @test_throws ArgumentError share(ctx, (ntuple(identity, 8), (0.0,)))
    @test_throws ArgumentError share(ctx, ((1,), (1.0, 2.0, 3.0, 4.0)))
    @test once(() -> 3, ctx, 0) === 3
    @test once(() -> (1, 2.5), ctx, (0, 0.0)) === (1, 2.5)
    @test once(() -> lane_sum(t -> 0.5t, ctx, 5), ctx, 0.0) === lane_sum(t -> 0.5t, ctx, 5)
    done = Ref(0)
    @test once(ctx) do
        done[] += 1
    end === nothing
    @test done[] == 1

    # lane_logsumexp! and lane_logsumexp match ordered_sum of shifted exponentials bit for bit
    lterm(t) = -0.13 * ((t * 17) % 23) + sinpi(0.19t) * 2.0
    for n in (0, 1, 2, 3, 4, 5, 8, 9, 17, 63, 64, 65, 100, 256, 257)
        vals = [lterm(t) for t in 1:n]
        buf = copy(vals)
        if n == 0
            @test lane_logsumexp(ctx, buf, 0) === -Inf
            @test lane_logsumexp!(ctx, buf, 0) === (-Inf, 0.0)
        else
            expected_max = maximum(vals)
            expected_exp = [exp(v - expected_max) for v in vals]
            expected_tot = ordered_sum(expected_exp)
            @test lane_logsumexp(ctx, buf, n) === expected_max + log(expected_tot)
            @test buf == vals
            @test lane_logsumexp!(ctx, buf, n) === (expected_max, expected_tot)
            @test buf == expected_exp
        end
    end
    all_neg_inf = fill(-Inf, 9)
    @test lane_logsumexp(ctx, all_neg_inf, 9) === -Inf
    @test lane_logsumexp!(ctx, all_neg_inf, 9) === (-Inf, 0.0)
    @test all(==(0.0), all_neg_inf)
    mixed = [-Inf, -3.5, -Inf, -1.25, -4.0]
    mixed_copy = copy(mixed)
    m_max = -1.25
    m_exp = [exp(v - m_max) for v in mixed]
    @test lane_logsumexp(ctx, mixed_copy, 5) === m_max + log(ordered_sum(m_exp))
    @test lane_logsumexp!(ctx, mixed_copy, 5) === (m_max, ordered_sum(m_exp))
    @test mixed_copy == m_exp
    with_nan = [-1.0, NaN, -2.0]
    @test isnan(lane_logsumexp(ctx, with_nan, 3))
    nan_max, nan_tot = lane_logsumexp!(ctx, with_nan, 3)
    @test isnan(nan_max) && isnan(nan_tot)

    # lane_argmin (3-arg and 4-arg with shrinking horizon) and deterministic tie-breaking
    @test lane_argmin(i -> (Float64(i), i), ctx, 0) === (Inf, 0)
    @test lane_argmin((i, _) -> (Float64(i), i), ctx, 0, (1.5, -1)) === (1.5, -1)
    for n in (1, 2, 3, 4, 5, 8, 9, 17, 64, 65, 100)
        dists = [sinpi(0.31 * i) + 2.0 for i in 1:n]
        keys_vec = [mod(i * 17, 29) - 10 for i in 1:n]
        best_i = 1
        for i in 2:n
            if isless(dists[i], dists[best_i]) || (isequal(dists[i], dists[best_i]) && keys_vec[i] < keys_vec[best_i])
                best_i = i
            end
        end
        @test lane_argmin(i -> (dists[i], keys_vec[i]), ctx, n) === (dists[best_i], keys_vec[best_i])
        # 4-arg with shrinking horizon
        @test lane_argmin(ctx, n, (Inf, 0)) do i, h
            dists[i] < h ? (dists[i], keys_vec[i]) : (Inf, 0)
        end === (dists[best_i], keys_vec[best_i])
        # Tight horizon below minimum preserves init
        tight = dists[best_i] - 0.5
        @test lane_argmin(ctx, n, (tight, -7)) do i, h
            dists[i] < h ? (dists[i], keys_vec[i]) : (Inf, 0)
        end === (tight, -7)
    end
    # Exact tie-breaking: smaller key wins (negative, zero, positive), -0.0 precedes +0.0, NaN last
    tie_vals = [(0.5, 4), (0.5, -2), (0.5, 0), (0.5, 3)]
    @test lane_argmin(i -> tie_vals[i], ctx, 4) === (0.5, -2)
    z_vals = [(0.0, 1), (-0.0, 9), (0.0, -5)]
    @test lane_argmin(i -> z_vals[i], ctx, 3) === (-0.0, 9)
    special_vals = [(NaN, -100), (Inf, 5), (Inf, 2)]
    @test lane_argmin(i -> special_vals[i], ctx, 3) === (Inf, 2)
    all_nan = [(NaN, 3), (NaN, -1), (NaN, 0)]
    nd, nk = lane_argmin(i -> all_nan[i], ctx, 3)
    @test isnan(nd) && nk == -1
    neg_inf_vals = [(1.0, 1), (-Inf, 4), (-Inf, -3)]
    @test lane_argmin(i -> neg_inf_vals[i], ctx, 3) === (-Inf, -3)

    # lane_for writes disjoint indices and returns nothing
    for n in (0, 1, 5, 17)
        out = zeros(Int, max(n, 1))
        @test lane_for(i -> (out[i] = 3 * i + 1), ctx, n) === nothing
        @test out[1:n] == [3 * i + 1 for i in 1:n]
    end

    # lane_hist! (5-arg flat-item form and 4-arg tiled form): counts in-range bins and skips out-of-range bins
    for (n, nbins) in ((0, 10), (10, 0), (1, 5), (25, 7), (120, 13))
        bin_of(i) = mod(i * 5 + 1, nbins + 4) - 1   # produces -1, 0, 1..nbins, nbins+1, nbins+2
        expected = zeros(Int, max(nbins, 1))
        for i in 1:n
            b = bin_of(i)
            1 <= b <= nbins && (expected[b] += 1)
        end
        counts5 = zeros(Int, max(nbins, 1))
        @test lane_hist!(bin_of, (b, c) -> (counts5[b] += c), ctx, n, nbins) === nothing
        @test counts5 == expected

        counts4 = zeros(Int, max(nbins, 1))
        @test lane_hist!((b, c) -> (counts4[b] += c), ctx, nbins) do record!
            for i in 1:n
                record!(bin_of(i))
            end
        end === nothing
        @test counts4 == expected
    end
end

# The log acceptance of a window of `Reshape` is the change of the interaction between the
# beads, which the leading lane adds over the links of the window: a term more or fewer than
# the window has changes it. The weight is written out from the positions alone, with the pair
# potential of helium in the primitive approximation, U(r) per pair of beads of a slice.
function bead_pair_weight(s, U, L)
    x = positions(s)
    total = 0.0
    for j in 1:nslices(s), p in 1:nparticles(s), q in (p + 1):nparticles(s)
        r2 = sum(a -> (d = x[a, j, p] - x[a, j, q]; d -= L * round(d / L); d^2), axes(x, 1))
        total += U(sqrt(r2))
    end
    return -timestep(s) * total
end

@testset "Reshape log acceptance is the brute-force change of the pair weight" begin
    rmax, L = 3.5, 7.2
    U(r) = r <= rmax ? pair_potential(AzizPotential(), r) : 0.0
    s = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax); N = 8, M = 8, β = 0.5, cell = Box(Periodic(L); dim = 3), λ = 6.0596, seed = 11)
    thermalise!(s, (Displace(0.3), Reshape(4)); steps = 200)
    move = Reshape(6)
    checked = 0
    for _ in 1:200
        before = bead_pair_weight(s, U, L)
        plan = propose!(move, s, Solo(s))
        is_possible(plan) || continue
        lr = log_acceptance(plan)
        isfinite(lr) || (reject!(move, s, plan); continue)
        accept!(move, s, plan)
        @test lr ≈ bead_pair_weight(s, U, L) - before atol = 1.0e-8 rtol = 1.0e-8
        checked += 1
    end
    @test checked > 50
end

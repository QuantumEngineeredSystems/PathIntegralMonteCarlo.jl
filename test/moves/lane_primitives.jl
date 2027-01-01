using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, Solo, in_workgroup, lane_sum, lane_logsumexp, lane_logsumexp!, once, share, propose!, accept!, reject!, log_acceptance, is_possible, pair_potential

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
            # a weight of zero wins over an infinite one, before and after it in the order
            n >= 2 && @test lane_sum(t -> t == hit ? -Inf : Inf, ctx, n) == -Inf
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
    done = Ref(0)
    @test once(ctx) do
        done[] += 1
    end === nothing
    @test done[] == 1
    # the host executor has no workgroups
    @test_throws ArgumentError in_workgroup(_ -> 0.0, KernelEx(HostLoop()))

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

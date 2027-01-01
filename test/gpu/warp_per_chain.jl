# Workgroup/warp-per-chain execution (`KernelEx(...; lanes_per_chain = W)`):
# verifies argument validation, exact numerical agreement against `HostLoop` and
# 1-thread-per-chain `KernelEx` across cached/uncached pairs and dense/pruned+CellList
# interactions (hard core, TakahashiImada and the exact energy are in warp_per_chain_hard_core.jl;
# the bit identity of the chains is in lane_parity.jl).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop, check_invariants, in_workgroup, lane_logsumexp, lane_logsumexp!, lane_sum, once, share

@testset "lanes_per_chain argument validation" begin
    for bad in (0, -1, 3, 5, 12, 128)
        @test_throws ArgumentError KernelEx(HostLoop(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(), identity, [1]; lanes_per_chain = bad)
    end
    for good in (1, 2, 4, 8, 16, 32, 64)
        @test KernelEx(HostLoop(); lanes_per_chain = good) isa KernelEx
        @test KernelEx(KernelAbstractions.CPU(); lanes_per_chain = good) isa KernelEx
    end
end

@testset "workgroup-per-chain matches HostLoop and 1-thread-per-chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # 1. Dense Harmonic interaction, both cache_pairs = false (W = 4 and W = 8) and cache_pairs = true (W = 4)
    for (cache_pairs, kaW_ex) in ((false, ka4_ex), (false, ka8_ex), (true, ka4_ex))
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 2.0, cache_pairs)
        r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, canonical_moves(s_1); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = kaW_ex)
        thermalise!(r_h; steps = 100, executor = host_ex)
        thermalise!(r_1; steps = 100, executor = ka1_ex)
        thermalise!(r_w; steps = 100, executor = kaW_ex)
        o_h = (ThermodynamicEnergy(s_h), VirialEnergy(s_h))
        o_1 = (ThermodynamicEnergy(s_1), VirialEnergy(s_1))
        o_w = (ThermodynamicEnergy(s_w), VirialEnergy(s_w))
        measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 200, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 200, every = 10, executor = kaW_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_1[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end

    # 2. Short-range ContactInteraction with active CellList and cache_pairs = false
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 72, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 72, cache_pairs = false)
    r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
    r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = ka4_ex)
    o_h = (ThermodynamicEnergy(s_h), PairDistance(s_h; rmax = 5.0))
    o_w = (ThermodynamicEnergy(s_w), PairDistance(s_w; rmax = 5.0))
    measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 200, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)
end

# The sum of `lane_sum` in a workgroup has the bits of the order that it is defined by, for every
# number of lanes: term t of T goes to the partial sum mod1(t, V), V the power of two that holds T
# terms, at most 64, added in increasing t, and the partial sums are halved. A sum that a lane
# adds in blocks of its own, or in reverse, changes the last bits of terms of mixed size.
function ordered_sum(terms::Vector{Float64})
    T = length(terms)
    T == 0 && return 0.0
    V = min(64, nextpow(2, T))
    q = zeros(V)
    for t in 1:T
        q[mod1(t, V)] += terms[t]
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

# terms of mixed size and sign from correctly rounded operations that no device fuses (a product
# added to a term is contracted to an fma on a GPU), so that the device and the host evaluate them
# to the same bits
lane_term(t) = (isodd(t) ? -1.0 : 1.0) * ldexp((Float64(t) + 0.1) / (t % 7 + 1.5), 9 * (t % 5) - 20)

@testset "lane_sum in a workgroup: the order is that of the host for every number of lanes" begin
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast())
    for lanes in (2, 4, 8, 16), n in (0, 1, 2, 3, 5, 8, 9, 17, 64, 65, 100, 257)
        @test in_workgroup(ctx -> lane_sum(lane_term, ctx, n), ex; lanes) === ordered_sum([lane_term(t) for t in 1:n])
    end
    # signed zero matches Solo bit-for-bit both below and above MAX_PARTIALS
    for lanes in (2, 4), n in (5, 70)
        @test in_workgroup(ctx -> lane_sum(_ -> -0.0, ctx, n), ex; lanes) === -0.0
    end
    for lanes in (2, 4), hit in (1, 6, 9)
        @test in_workgroup(ctx -> lane_sum(t -> t == hit ? -Inf : lane_term(t), ctx, 9), ex; lanes) == -Inf
    end
    # a weight of zero wins over an infinite one, in the same partial sum (n = 70) and in another
    for n in (9, 70), hit in (1, 6, n)
        @test in_workgroup(ctx -> lane_sum(t -> t == hit ? -Inf : Inf, ctx, n), ex; lanes = 4) == -Inf
    end
    # the default is a workgroup of at least two lanes, also for an executor of one lane per chain
    @test in_workgroup(ctx -> lane_sum(lane_term, ctx, 9), ex) === ordered_sum([lane_term(t) for t in 1:9])
    # consecutive `share` calls (`share -> share` and `share -> once -> share`) are fenced against
    # write-after-read races on the workgroup scratch, and `lane_sum(..., 0)` fences prior `once`
    # writes without corrupting subsequent sums
    for lanes in (2, 8)
        value = in_workgroup(ex; lanes) do ctx
            first_staged = once(ctx, ((0,), (0.0,))) do
                ((7,), (0.25,))
            end
            (k1,), (x1,) = share(ctx, first_staged)
            (k2,), (x2,) = share(ctx, ((k1 + 3,), (x1 + 0.5,)))
            third_staged = once(ctx, ((0,), (0.0,))) do
                ((k2 * 2,), (x2 + 1.0,))
            end
            (k3,), (x3,) = share(ctx, third_staged)
            empty_sum = lane_sum(t -> lane_term(t), ctx, 0)
            head = lane_sum(t -> t * x1 + k1, ctx, 6)
            tail = lane_sum(t -> lane_term(t) + x3, ctx, 40)
            return empty_sum + head + 0.5 * tail + Float64(k3)
        end
        expected = ordered_sum([t * 0.25 + 7 for t in 1:6]) + 0.5 * ordered_sum([lane_term(t) + 1.75 for t in 1:40]) + 20.0
        @test value === expected
    end
end

@testset "lane_logsumexp in a workgroup: exact parity with host order" begin
    backend = KernelAbstractions.CPU()
    ex = KernelEx(backend; layout = ChainLast())
    lval(t) = -0.25 * ((t * 11) % 19) - ldexp(Float64((t * 7) % 13), -3)
    for n in (1, 2, 3, 5, 8, 9, 17, 64, 65, 100, 257)
        vals = [lval(t) for t in 1:n]
        expected_max = maximum(vals)
        expected_exp = [exp(v - expected_max) for v in vals]
        expected_lse = expected_max + log(ordered_sum(expected_exp))
        # Evaluate at 2 lanes as the device reference, verify exact ordered_sum reduction on the
        # device's own exp values, then require bit-identical results across 2, 4, 8 and 16 lanes.
        ref_buf = adapt(backend, copy(vals))
        ref_lse = in_workgroup(ctx -> lane_logsumexp(ctx, ref_buf, n), ex; lanes = 2)
        @test Array(ref_buf) == vals
        @test isapprox(ref_lse, expected_lse; rtol = 1.0e-15)
        ref_tot = in_workgroup(ctx -> last(lane_logsumexp!(ctx, ref_buf, n)), ex; lanes = 2)
        ref_exp = Array(ref_buf)
        @test ref_tot === ordered_sum(ref_exp)
        @test isapprox(ref_exp, expected_exp; rtol = 1.0e-15)
        for lanes in (4, 8, 16)
            buf = adapt(backend, copy(vals))
            @test in_workgroup(ctx -> lane_logsumexp(ctx, buf, n), ex; lanes) === ref_lse
            @test Array(buf) == vals
            tot = in_workgroup(ctx -> last(lane_logsumexp!(ctx, buf, n)), ex; lanes)
            @test tot === ref_tot
            @test Array(buf) == ref_exp
        end
    end
    for lanes in (2, 8)
        neg = adapt(backend, fill(-Inf, 10))
        @test in_workgroup(ctx -> lane_logsumexp(ctx, neg, 10), ex; lanes) === -Inf
        @test in_workgroup(ctx -> first(lane_logsumexp!(ctx, neg, 10)), ex; lanes) === -Inf
        @test all(==(0.0), Array(neg))
        @test in_workgroup(ctx -> lane_logsumexp(ctx, neg, 0), ex; lanes) === -Inf
        nan_buf = adapt(backend, [-1.0, NaN, -2.0, -0.5])
        @test isnan(in_workgroup(ctx -> lane_logsumexp(ctx, nan_buf, 4), ex; lanes))
    end
    # Regression test: compile-time constant n in lane_logsumexp! -> once -> share -> lane_logsumexp
    # (the Swap/Permute sequence) across 2, 4 and 8 lanes.
    vals_a = [lval(t) for t in 1:8]
    vals_b = [lval(t + 10) for t in 1:8]
    max_a, max_b = maximum(vals_a), maximum(vals_b)
    expected_diff = (max_a + log(ordered_sum([exp(v - max_a) for v in vals_a]))) -
        (max_b + log(ordered_sum([exp(v - max_b) for v in vals_b])))
    ref_diff = NaN
    for lanes in (2, 4, 8)
        buf_a = adapt(backend, copy(vals_a))
        buf_b = adapt(backend, copy(vals_b))
        diff_val = in_workgroup(ex; lanes) do ctx
            maxw, tot = lane_logsumexp!(ctx, buf_a, 8)
            staged = once(ctx, ((0,), (0.0,))) do
                ((8,), (maxw + log(tot),))
            end
            (n2,), (log_a,) = share(ctx, staged)
            log_b = lane_logsumexp(ctx, buf_b, n2)
            return once(() -> log_a - log_b, ctx, 0.0)
        end
        @test isapprox(diff_val, expected_diff; rtol = 1.0e-15)
        if lanes == 2
            ref_diff = diff_val
        else
            @test diff_val === ref_diff
        end
    end
end

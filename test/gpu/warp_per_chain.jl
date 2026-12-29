# Workgroup/warp-per-chain execution (`KernelEx(...; lanes_per_chain = W)`):
# verifies argument validation, exact numerical agreement against `HostLoop` and
# 1-thread-per-chain `KernelEx` across cached/uncached pairs and dense/pruned+CellList
# interactions (hard core, TakahashiImada and the exact energy are in warp_per_chain_hard_core.jl).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainFirst, ChainLast, HostLoop, check_invariants, in_workgroup, lane_logsumexp, lane_logsumexp!, lane_sum, once, query_paths, reset_query_paths!, share, worm_state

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

# Reshape runs as the one body of the host in the lanes of a workgroup (the lane primitives of
# docs/architecture/decisions/0136-lane-primitives.md), whose sums add in one order for every
# width, one lane being the per-chain kernel on the host context: the chains agree to the bit,
# not only in their energies.
@testset "Reshape: host, one, two and four lanes take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    cases = (
        (
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 81, initial_extent = 2.0, cache_pairs = true),
            s -> (Displace(0.8), Reshape(4), Permute(4)),
        ),
        (
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 82, cache_pairs = false),
            canonical_moves,
        ),
        (
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 12, β = 2.0, cell = Box(Periodic(16.0); dim = 2), seed = 83, initial_extent = 2.0),
            s -> (Displace(1.0), Reshape(4), OpenClose(6; sector_weight = 0.2), AdvanceRecede(3), Swap(4)),
        ),
        (   # windows of up to 10 links: the sum of a window has up to 16 partial sums, owned by the lanes
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 24, M = 12, β = 1.0, cell = Box(Periodic(20.0); dim = 2), seed = 84, initial_extent = 2.0, cache_pairs = true),
            s -> (Displace(0.8), Reshape(10)),
        ),
    )
    for (build, moves_of) in cases, lanes in (1, 2, 4)
        ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
        s_h, s_w = build(), build()
        r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
        r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
        thermalise!(r_h; steps = 300, executor = host_ex)
        thermalise!(r_w; steps = 300, executor = ex)
        for c in 1:4
            @test positions(r_h[c]) == positions(r_w[c])
            @test permutation(r_h[c]) == permutation(r_w[c])
        end
        @test check_invariants(r_w)
    end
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

# Permute and Swap run through the same lane primitives on host and workgroup (1, 4 and 8 lanes):
# every chain takes the exact same configurations bit for bit across scan and CellList partner
# paths, cached/uncached pairs (both m * n <= 64 item sums and m * n > 64 link sums), and bead terms.
# Sharing the `(Permute, Swap, Reshape)` tuple lets Sector.Z (Permute) and Sector.G (Swap) reuse
# the same compiled kernel per system type without executing non-lane moves.
@testset "Permute and Swap: host, 1, 4 and 8 lanes take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    lane_moves(m; cutoff = 6.0) = (Permute(max(m, 2); weight = 6, cutoff), Swap(m; weight = 6, cutoff), Reshape(max(m, 2)))
    function bead_term_system(seed)
        r_tab = collect(range(0.1, 3.0; length = 24))
        U = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 2.5)
        return System(NoPotential(), U; N = 6, M = 6, β = 0.5, cell = Box(Periodic(7.2); dim = 3), seed, cache_pairs = true)
    end

    permute_cases = (
        (
            "Permute scan, cached (m * n <= 64)",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 91, initial_extent = 2.0, cache_pairs = true),
            s -> lane_moves(4),
            CellPath.Scan,
        ),
        (
            "Permute scan, cached (m * n > 64)",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 24, M = 10, β = 1.0, cell = Box(Periodic(20.0); dim = 2), seed = 92, initial_extent = 2.0, cache_pairs = true),
            s -> lane_moves(4),
            CellPath.Scan,
        ),
        (
            "Permute CellList partner cutoff, uncached",
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 20, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 93, cache_pairs = false, cell_path = CellPath.Cells),
            s -> lane_moves(4; cutoff = 3.0),
            CellPath.Cells,
        ),
        (
            "Permute scan partner cutoff, uncached",
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 20, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 93, cache_pairs = false, cell_path = CellPath.Scan),
            s -> lane_moves(4; cutoff = 3.0),
            CellPath.Scan,
        ),
        (
            "Permute bead terms",
            () -> bead_term_system(94),
            s -> lane_moves(3),
            CellPath.Scan,
        ),
    )
    for (label, build, moves_of, expected_path) in permute_cases
        @testset "$label" begin
            s_h = build()
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            measure!(r_h, (); steps = 200, executor = host_ex)
            for lanes in (1, 4, 8)
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = build()
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                measure!(r_w, (); steps = 200, executor = ex)
                for c in 1:4
                    @test positions(r_h[c]) == positions(r_w[c])
                    @test permutation(r_h[c]) == permutation(r_w[c])
                end
                if expected_path == CellPath.Cells
                    @test query_paths(r_w[1]).partner.cells > 0
                else
                    @test query_paths(r_w[1]).partner.scan > 0
                end
                @test check_invariants(r_w)
            end
        end
    end

    # Open a worm on the host once, then run pure (Permute, Swap, Reshape) chains in Sector.G on host and 1/4/8 lanes.
    function open_worm_system(build)
        s = build()
        thermalise!(s, (Displace(0.4), Reshape(min(4, nslices(s) - 1))); steps = 100)
        to_sector!(s, (OpenClose(min(4, nslices(s) - 1); sector_weight = 1.0),), Sector.G)
        reset_query_paths!(s)
        return s
    end

    swap_cases = (
        (
            "Swap scan, cached",
            open_worm_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 95, initial_extent = 2.0, cache_pairs = true)),
            s -> lane_moves(4),
            CellPath.Scan,
        ),
        (
            "Swap single link (m = 1), uncached",
            open_worm_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 96, initial_extent = 2.0, cache_pairs = false)),
            s -> lane_moves(1),
            CellPath.Scan,
        ),
        (
            "Swap CellList partner cutoff, uncached",
            open_worm_system(() -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 20, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 97, cache_pairs = false, cell_path = CellPath.Cells)),
            s -> lane_moves(4; cutoff = 3.0),
            CellPath.Cells,
        ),
        (
            "Swap scan partner cutoff, uncached",
            open_worm_system(() -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 20, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 97, cache_pairs = false, cell_path = CellPath.Scan)),
            s -> lane_moves(4; cutoff = 3.0),
            CellPath.Scan,
        ),
        (
            "Swap bead terms",
            open_worm_system(() -> bead_term_system(98)),
            s -> lane_moves(3),
            CellPath.Scan,
        ),
    )
    for (label, s0, moves_of, expected_path) in swap_cases
        @testset "$label" begin
            s_h = deepcopy(s0)
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            measure!(r_h, (); steps = 200, executor = host_ex)
            for lanes in (1, 4, 8)
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = deepcopy(s0)
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                measure!(r_w, (); steps = 200, executor = ex)
                for c in 1:4
                    @test positions(r_h[c]) == positions(r_w[c])
                    @test permutation(r_h[c]) == permutation(r_w[c])
                    @test worm_state(r_h[c]) == worm_state(r_w[c])
                end
                if expected_path == CellPath.Cells
                    @test query_paths(r_w[1]).partner.cells > 0
                else
                    @test query_paths(r_w[1]).partner.scan > 0
                end
                @test check_invariants(r_w)
            end
        end
    end
end

# Displace runs through the same lane primitives on host and workgroup (1, 4 and 8 lanes): every
# chain takes the exact same configurations bit for bit across single-particle and multi-particle
# exchange cycles, Canonical and GrandCanonical Sector.G (including an open worm with head at slice
# 1 exercising the B1 predecessor guard), cached and uncached pairs, CellPath.Cells and
# CellPath.Scan, Primitive / TakahashiImada (coupled and uncoupled) / Chin actions, isotropic and
# anisotropic bead-term interactions (TabulatedPairPotential, EwaldCoulomb), and vector_link sums.
@testset "Displace: host, 1, 4 and 8 lanes take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    displace_only(step = 0.8) = (Displace(step),)

    function exchanged_system(build; step = 0.5, perm_weight = 8)
        s = build()
        m = min(4, nslices(s) - 1)
        mix = (Displace(step), Reshape(m), Permute(m; weight = perm_weight))
        for _ in 1:6
            thermalise!(s, mix; steps = 100)
            any(p -> permutation(s)[p] != p, 1:nparticles(s)) && break
        end
        @test any(p -> permutation(s)[p] != p, 1:nparticles(s))
        reset_query_paths!(s)
        return s
    end

    function open_worm_for_displace(build; require_slice1::Bool = false)
        s = build()
        m = min(4, nslices(s) - 1)
        measure!(s, (Displace(0.4), Reshape(m)), (); steps = 80)
        oc = (OpenClose(m; sector_weight = 1.0),)
        to_sector!(s, oc, Sector.G)
        if require_slice1
            ar = (AdvanceRecede(max(1, m - 1)),)
            for _ in 1:300
                worm_state(s).slice == 1 && break
                measure!(s, ar, (); steps = 5)
            end
            @test worm_state(s).slice == 1
        end
        @test sector(s) == Sector.G
        reset_query_paths!(s)
        return s
    end

    function bead_term_displace_system(seed; cache_pairs::Bool)
        r_tab = collect(range(0.1, 3.0; length = 24))
        U = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 2.5)
        return System(NoPotential(), U; N = 6, M = 6, β = 0.5, cell = Box(Periodic(7.2); dim = 3), seed, cache_pairs)
    end

    # `path_mode`: 0 = unchecked, 1 = CellPath.Cells active, 2 = CellPath.Scan (no cell queries)
    displace_cases = (
        (
            "Canonical multi-particle cycles, cached, Primitive",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 111, initial_extent = 2.0, cache_pairs = true)),
            s -> displace_only(0.8),
            0,
        ),
        (
            "Canonical multi-particle cycles, uncached, Primitive",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 112, initial_extent = 2.0, cache_pairs = false)),
            s -> displace_only(0.8),
            0,
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 113, cache_pairs = false, cell_path = CellPath.Cells),
            s -> displace_only(0.8),
            1,
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Scan",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 113, cache_pairs = false, cell_path = CellPath.Scan),
            s -> displace_only(0.8),
            2,
        ),
        (
            "Short-range ContactInteraction, cached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 114, cache_pairs = true, cell_path = CellPath.Cells),
            s -> displace_only(0.8),
            1,
        ),
        (
            "Canonical Sector.G, cached",
            open_worm_for_displace(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 115, initial_extent = 2.0, cache_pairs = true)),
            s -> displace_only(0.8),
            0,
        ),
        (
            "GrandCanonical Sector.G (slice-1 head B1), uncached CellPath.Cells",
            open_worm_for_displace(() -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 116, cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 14)); require_slice1 = true),
            s -> displace_only(0.8),
            1,
        ),
        (
            "TakahashiImada coupled, multi-particle cycles",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 117, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = true)),
            s -> displace_only(0.8),
            0,
        ),
        (
            "TakahashiImada uncoupled, CellPath.Cells",
            System(HarmonicTrap(1.0), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 118, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = false, cell_path = CellPath.Cells),
            s -> displace_only(0.6),
            1,
        ),
        (
            "Chin coupled, multi-particle cycles",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 119, initial_extent = 2.0, action = Chin(; α = 0.3), cache_pairs = false)),
            s -> displace_only(0.8),
            0,
        ),
        (
            "Isotropic bead terms, cached",
            bead_term_displace_system(120; cache_pairs = true),
            s -> displace_only(0.6),
            0,
        ),
        (
            "Isotropic bead terms, uncached",
            bead_term_displace_system(121; cache_pairs = false),
            s -> displace_only(0.6),
            0,
        ),
        (
            "EwaldCoulomb anisotropic bead terms, cached",
            System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 122, cache_pairs = true),
            s -> displace_only(0.6),
            0,
        ),
        (
            "vector_link InteractionSum (EwaldCoulomb + Harmonic), cached",
            System(HarmonicTrap(1.0), InteractionSum(EwaldCoulombInteraction(1.5; tol = 1.0e-4), HarmonicInteraction(0.3)); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 123, initial_extent = 1.5, cache_pairs = true),
            s -> displace_only(0.6),
            0,
        ),
    )

    for (label, s0, moves_of, path_mode) in displace_cases
        @testset "$label" begin
            tune_run = sector(s0) == Sector.Z
            s_h = deepcopy(s0)
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            if tune_run
                thermalise!(r_h; steps = 150, executor = host_ex)
            else
                measure!(r_h, (); steps = 150, executor = host_ex)
            end
            for lanes in (1, 4, 8)
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = deepcopy(s0)
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                if tune_run
                    thermalise!(r_w; steps = 150, executor = ex)
                else
                    measure!(r_w, (); steps = 150, executor = ex)
                end
                for c in 1:4
                    @test nparticles(r_h[c]) == nparticles(r_w[c])
                    @test sector(r_h[c]) == sector(r_w[c])
                    @test positions(r_h[c]) == positions(r_w[c])
                    @test permutation(r_h[c]) == permutation(r_w[c])
                    @test worm_state(r_h[c]) == worm_state(r_w[c])
                end
                if path_mode == 1
                    @test query_paths(r_w[1]).near.cells > 0
                elseif path_mode == 2
                    @test query_paths(r_w[1]).near.cells == 0
                end
                @test check_invariants(r_w)
            end
        end
    end
end

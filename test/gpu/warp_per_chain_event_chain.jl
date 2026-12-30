# Multi-lane bit-for-bit parity for `lane_argmin`, `lane_for`, `EventChainDisplace`, and `Wind` on
# `Lanes` primitives (docs/architecture/decisions/0136-lane-primitives.md, ADR 0153, ADR 0163):
# verifies `lane_argmin` and `lane_for` via `in_workgroup` across 2, 4, 8 and 16 lanes, and
# verifies EventChainDisplace parity across HostLoop and workgroups (1, 4 and 8 lanes) for
# single- and multi-particle exchange cycles, cached and uncached pairs, CellPath.Cells and
# CellPath.Scan slab walks, Primitive / TakahashiImada (coupled and uncoupled) / Chin actions,
# pure rigid translation, GrandCanonical (Sector.Z, Sector.G skip, and N = 0), and Wind.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainLast, HostLoop, check_invariants, in_workgroup, lane_argmin, lane_for, once, query_paths, reset_query_paths!, worm_state

@testset "lane_argmin and lane_for in a workgroup: exact parity with host" begin
    backend = KernelAbstractions.CPU()
    ex = KernelEx(backend; layout = ChainLast())
    # Pure arithmetic (no transcendental rounding differences between host and device).
    argmin_dist(i::Int) = ldexp(Float64(((i * 37 + 11) % 23) - 11), -3)
    argmin_key(i::Int) = ((i * 19 + 5) % 17) - 8

    for n in (0, 1, 2, 3, 5, 8, 9, 17, 65)
        ref_d, ref_k = Inf, 0
        if n >= 1
            ref_d, ref_k = argmin_dist(1), argmin_key(1)
            for i in 2:n
                d, k = argmin_dist(i), argmin_key(i)
                if isless(d, ref_d) || (isequal(d, ref_d) && k < ref_k)
                    ref_d, ref_k = d, k
                end
            end
        end
        for lanes in (2, 4, 8, 16)
            got_d = in_workgroup(ctx -> first(lane_argmin(i -> (argmin_dist(i), argmin_key(i)), ctx, n)), ex; lanes)
            got_k = in_workgroup(ctx -> Float64(last(lane_argmin(i -> (argmin_dist(i), argmin_key(i)), ctx, n))), ex; lanes)
            @test got_d === ref_d
            @test got_k === Float64(ref_k)
        end
    end

    # Deterministic tie-breaking: smaller key wins, -0.0 precedes +0.0, NaN sorts last,
    # 4-arg shrinking horizon, and consecutive lane_argmin + lane_for calls across 2, 4, 8 lanes.
    for lanes in (2, 4, 8)
        @test in_workgroup(ex; lanes) do ctx
            d, k = lane_argmin(i -> (0.5, i == 3 ? -4 : (i == 1 ? 0 : 7 - i)), ctx, 6)
            return d === 0.5 && k == -4 ? 1.0 : 0.0
        end === 1.0
        @test in_workgroup(ex; lanes) do ctx
            d, k = lane_argmin(i -> (i == 5 ? -0.0 : 0.0, i == 5 ? 9 : -i), ctx, 6)
            return d === -0.0 && k == 9 ? 1.0 : 0.0
        end === 1.0
        @test in_workgroup(ex; lanes) do ctx
            d, k = lane_argmin(i -> (i == 1 ? NaN : Inf, i == 4 ? 2 : 5), ctx, 5)
            return d === Inf && k == 2 ? 1.0 : 0.0
        end === 1.0
        # 4-arg shrinking horizon + n = 0 + consecutive lane_argmin calls
        @test in_workgroup(ex; lanes) do ctx
            d0, k0 = lane_argmin((i, _) -> (Float64(i), i), ctx, 0, (1.25, -3))
            d1, k1 = lane_argmin(ctx, 12, (0.0, 0)) do i, h
                v = argmin_dist(i)
                v < h ? (v, i) : (Inf, 0)
            end
            d2, k2 = lane_argmin(ctx, 12, (d1, k1)) do i, h
                v = argmin_dist(i) - 0.5
                v < h ? (v, -i) : (Inf, 0)
            end
            return d0 === 1.25 && k0 == -3 && d2 === d1 - 0.5 && k2 == -k1 ? 1.0 : 0.0
        end === 1.0
        # lane_for writing disjoint entries followed by lane_argmin reading them
        for n in (0, 1, 5, 17)
            buf = adapt(backend, zeros(Float64, max(n, 1)))
            res = in_workgroup(ex; lanes) do ctx
                lane_for(ctx, n) do i
                    @inbounds buf[i] = Float64((i * 7) % 11) - 5.0
                end
                d, k = lane_argmin(i -> (@inbounds(buf[i]), i), ctx, n)
                return once(() -> n == 0 ? (d === Inf && k == 0 ? 1.0 : 0.0) : d + 0.01 * Float64(k), ctx, 0.0)
            end
            if n == 0
                @test res === 1.0
            else
                arr = Array(buf)
                @test arr == [Float64((i * 7) % 11) - 5.0 for i in 1:n]
                best_i = argmin(arr)
                @test res === arr[best_i] + 0.01 * Float64(best_i)
            end
        end
    end
end

@testset "EventChainDisplace and Wind: host, 1, 4 and 8 lanes parity" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ec_only(len = 1.5) = (EventChainDisplace(len),)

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

    # Harmonic and pure-translation cases have no transcendental rounding divergence between host
    # libm and OpenCL/PoCL, so HostLoop, 1L, 4L and 8L agree bit-for-bit.
    exact_host_cases = (
        (
            "Canonical multi-particle cycles, cached, Primitive",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 311, initial_extent = 2.0, cache_pairs = true)),
            s -> ec_only(1.5),
            (1, 4, 8),
        ),
        (
            "Canonical multi-particle cycles, uncached, Primitive",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 312, initial_extent = 2.0, cache_pairs = false)),
            s -> ec_only(1.5),
            (1, 4, 8),
        ),
        (
            "TakahashiImada coupled, multi-particle cycles, uncached",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 313, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = false)),
            s -> ec_only(1.2),
            (1, 4, 8),
        ),
        (
            "Chin uncoupled (pot_serial gradient buffer), uncached",
            System(HarmonicTrap(1.0), NoInteraction(); N = 5, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 314, initial_extent = 2.0, action = Chin(; α = 0.3)),
            s -> ec_only(1.5),
            (1, 4, 8),
        ),
        (
            "Pure rigid translation (NoPotential, NoInteraction)",
            System(NoPotential(), NoInteraction(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 315),
            s -> ec_only(2.0),
            (1, 4),
        ),
        (
            "GrandCanonical N = 0 early exit",
            System(NoPotential(), NoInteraction(); N = 0, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 316, ensemble = GrandCanonical(-1.0; capacity = 4)),
            s -> ec_only(1.0),
            (1, 4),
        ),
        (
            "Wind move on Lanes (1D harmonic)",
            System(NoPotential(), HarmonicInteraction(0.5); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 317, cache_pairs = true),
            s -> (Wind(),),
            (1, 4),
        ),
    )

    for (label, s0, moves_of, lane_counts) in exact_host_cases
        @testset "$label" begin
            s_h = deepcopy(s0)
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            measure!(r_h, (); steps = 60, executor = host_ex)
            for lanes in lane_counts
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = deepcopy(s0)
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                measure!(r_w, (); steps = 60, executor = ex)
                for c in 1:4
                    @test nparticles(r_h[c]) == nparticles(r_w[c])
                    @test sector(r_h[c]) == sector(r_w[c])
                    @test positions(r_h[c]) == positions(r_w[c])
                    @test permutation(r_h[c]) == permutation(r_w[c])
                    @test worm_state(r_h[c]) == worm_state(r_w[c])
                end
                @test check_invariants(r_w)
            end
        end
    end

    # Interactions with transcendental device calls (ContactInteraction with CellPath.Cells /
    # CellPath.Scan slab walk, and GrandCanonical worm with Sector.Z / Sector.G): 1L, 4L and 8L
    # share the device math library and must match bit-for-bit, while also matching HostLoop to
    # floating-point rounding over a short horizon.
    U_c2 = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(0.5; rmax = 1.2, ngrid = 16), 2, 0.125, 0.5)
    # `path_mode`: 0 = unchecked, 1 = slab cells active, 2 = slab scan only
    device_parity_cases = (
        (
            "ContactInteraction uncached CellPath.Cells slab walk",
            System(NoPotential(), U_c2; N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 321, cache_pairs = false, cell_path = CellPath.Cells),
            s -> ec_only(2.0),
            (4, 8),
            1,
        ),
        (
            "ContactInteraction uncached CellPath.Scan",
            System(NoPotential(), U_c2; N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 321, cache_pairs = false, cell_path = CellPath.Scan),
            s -> ec_only(2.0),
            (4,),
            2,
        ),
        (
            "GrandCanonical worm (Sector.Z + Sector.G skip) + EventChainDisplace",
            System(NoPotential(), U_c2; N = 6, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 322, cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 12)),
            s -> (EventChainDisplace(2.0; weight = 3), OpenClose(4; sector_weight = 0.5), AdvanceRecede(3), Swap(4)),
            (4, 8),
            1,
        ),
    )

    for (label, s0, moves_of, lane_counts, path_mode) in device_parity_cases
        @testset "$label" begin
            ex1 = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
            s_1 = deepcopy(s0)
            r_1 = Replicas(s_1, moves_of(s_1); count = 4, executor = ex1)
            measure!(r_1, (); steps = 50, executor = ex1)
            @test check_invariants(r_1)
            for lanes in lane_counts
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = deepcopy(s0)
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                measure!(r_w, (); steps = 50, executor = ex)
                for c in 1:4
                    @test nparticles(r_1[c]) == nparticles(r_w[c])
                    @test sector(r_1[c]) == sector(r_w[c])
                    @test positions(r_1[c]) == positions(r_w[c])
                    @test permutation(r_1[c]) == permutation(r_w[c])
                    @test worm_state(r_1[c]) == worm_state(r_w[c])
                end
                if path_mode == 1
                    @test query_paths(r_w[1]).slab.cells > 0
                elseif path_mode == 2
                    @test query_paths(r_w[1]).slab.cells == 0
                end
                @test check_invariants(r_w)
            end
        end
    end

    # CellPath.Cells slab walk and CellPath.Scan must agree bit-for-bit on 4 lanes (ADR 0153).
    @testset "ContactInteraction CellPath.Cells vs CellPath.Scan bit-for-bit on 4 lanes" begin
        ex4 = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
        s_cells = System(NoPotential(), U_c2; N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 321, cache_pairs = false, cell_path = CellPath.Cells)
        s_scan = System(NoPotential(), U_c2; N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 321, cache_pairs = false, cell_path = CellPath.Scan)
        r_cells = Replicas(s_cells, ec_only(2.0); count = 4, executor = ex4)
        r_scan = Replicas(s_scan, ec_only(2.0); count = 4, executor = ex4)
        measure!(r_cells, (); steps = 50, executor = ex4)
        measure!(r_scan, (); steps = 50, executor = ex4)
        @test query_paths(r_cells[1]).slab.cells > 0
        @test query_paths(r_scan[1]).slab.cells == 0
        for c in 1:4
            @test positions(r_cells[c]) == positions(r_scan[c])
            @test permutation(r_cells[c]) == permutation(r_scan[c])
        end
    end
end

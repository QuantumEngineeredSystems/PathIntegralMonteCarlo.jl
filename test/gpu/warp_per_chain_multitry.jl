# Multi-lane bit-for-bit parity for MultiTryDisplace on `Lanes` primitives
# (docs/architecture/decisions/0136-lane-primitives.md): every chain takes the exact same
# configurations across HostLoop and workgroups (1, 4 and 8 lanes) across single-particle and
# multi-particle exchange cycles, Canonical and GrandCanonical ensembles (including Sector.G with
# slice-1 head B1), cached and uncached pairs, CellPath.Cells and CellPath.Scan, Primitive /
# TakahashiImada (coupled and uncoupled) / Chin actions, hard-core -Inf rejections, isotropic and
# anisotropic bead-term interactions, vector_link sums, and trials = 1.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainLast, HostLoop, check_invariants, query_paths, reset_query_paths!, worm_state

@testset "MultiTryDisplace: host, 1, 4 and 8 lanes take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    multitry_only(step = 0.8; trials = 4) = (MultiTryDisplace(step; trials),)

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

    function open_worm_for_multitry(build; require_slice1::Bool = false)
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

    function bead_term_multitry_system(seed; cache_pairs::Bool)
        r_tab = collect(range(0.1, 3.0; length = 24))
        U = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 2.5)
        return System(NoPotential(), U; N = 6, M = 6, β = 0.5, cell = Box(Periodic(7.2); dim = 3), seed, cache_pairs)
    end

    # `path_mode`: 0 = unchecked, 1 = CellPath.Cells active, 2 = CellPath.Scan (no cell queries)
    multitry_cases = (
        (
            "Canonical multi-particle cycles, cached, Primitive (K=4)",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 211, initial_extent = 2.0, cache_pairs = true)),
            s -> multitry_only(0.8; trials = 4),
            (1, 4, 8),
            0,
        ),
        (
            "Canonical multi-particle cycles, uncached, Primitive (K=8)",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 212, initial_extent = 2.0, cache_pairs = false)),
            s -> multitry_only(0.8; trials = 8),
            (1, 4, 8),
            0,
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 213, cache_pairs = false, cell_path = CellPath.Cells),
            s -> multitry_only(0.8; trials = 4),
            (1, 4, 8),
            1,
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Scan",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 213, cache_pairs = false, cell_path = CellPath.Scan),
            s -> multitry_only(0.8; trials = 4),
            (4,),
            2,
        ),
        (
            "Short-range ContactInteraction, cached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 214, cache_pairs = true, cell_path = CellPath.Cells),
            s -> multitry_only(0.8; trials = 4),
            (4,),
            1,
        ),
        (
            "Canonical Sector.G, cached",
            open_worm_for_multitry(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 215, initial_extent = 2.0, cache_pairs = true)),
            s -> multitry_only(0.8; trials = 4),
            (4,),
            0,
        ),
        (
            "GrandCanonical Sector.G (slice-1 head B1), uncached CellPath.Cells",
            open_worm_for_multitry(() -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 216, cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 14)); require_slice1 = true),
            s -> multitry_only(0.8; trials = 4),
            (1, 4, 8),
            1,
        ),
        (
            "Hard-core -Inf rejection (HardRodInteraction)",
            System(NoPotential(), HardRodInteraction(0.6); N = 5, M = 10, β = 1.0, cell = Box(Periodic(4.5); dim = 1), seed = 217, cache_pairs = false),
            s -> multitry_only(1.2; trials = 4),
            (1, 4, 8),
            0,
        ),
        (
            "TakahashiImada coupled, multi-particle cycles, cached",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 218, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = true)),
            s -> multitry_only(0.8; trials = 4),
            (1, 4, 8),
            0,
        ),
        (
            "TakahashiImada uncoupled, CellPath.Cells, uncached",
            System(HarmonicTrap(1.0), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 219, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = false, cell_path = CellPath.Cells),
            s -> multitry_only(0.6; trials = 4),
            (4,),
            1,
        ),
        (
            "Chin coupled, multi-particle cycles, uncached",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 220, initial_extent = 2.0, action = Chin(; α = 0.3), cache_pairs = false)),
            s -> multitry_only(0.8; trials = 4),
            (4,),
            0,
        ),
        (
            "Chin uncoupled, NoInteraction",
            System(HarmonicTrap(1.0), NoInteraction(); N = 4, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 221, initial_extent = 2.0, action = Chin(; α = 0.3)),
            s -> multitry_only(0.8; trials = 4),
            (4,),
            0,
        ),
        (
            "Isotropic bead terms, cached",
            bead_term_multitry_system(222; cache_pairs = true),
            s -> multitry_only(0.6; trials = 4),
            (4,),
            0,
        ),
        (
            "Isotropic bead terms, uncached",
            bead_term_multitry_system(223; cache_pairs = false),
            s -> multitry_only(0.6; trials = 4),
            (4,),
            0,
        ),
        (
            "EwaldCoulomb anisotropic bead terms, cached",
            System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 224, cache_pairs = true),
            s -> multitry_only(0.6; trials = 4),
            (4,),
            0,
        ),
        (
            "vector_link InteractionSum (EwaldCoulomb + Harmonic), cached",
            System(HarmonicTrap(1.0), InteractionSum(EwaldCoulombInteraction(1.5; tol = 1.0e-4), HarmonicInteraction(0.3)); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 225, initial_extent = 1.5, cache_pairs = true),
            s -> multitry_only(0.6; trials = 4),
            (4,),
            0,
        ),
        (
            "GrandCanonical varying N (MultiTryDisplace + OpenClose + AdvanceRecede), cached",
            System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 1, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 227, initial_extent = 2.0, cache_pairs = true, ensemble = GrandCanonical(0.2; capacity = 6)),
            s -> (MultiTryDisplace(0.8; trials = 4, weight = 3), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3)),
            (4,),
            0,
        ),
        (
            "Single-trial edge case (K=1), cached, Primitive",
            System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 226, initial_extent = 2.0, cache_pairs = true),
            s -> multitry_only(0.8; trials = 1),
            (1, 4),
            0,
        ),
    )

    for (label, s0, moves_of, lane_counts, path_mode) in multitry_cases
        @testset "$label" begin
            tune_run = sector(s0) == Sector.Z
            s_h = deepcopy(s0)
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            if tune_run
                thermalise!(r_h; steps = 120, executor = host_ex)
            else
                measure!(r_h, (); steps = 120, executor = host_ex)
            end
            for lanes in lane_counts
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = deepcopy(s0)
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                if tune_run
                    thermalise!(r_w; steps = 120, executor = ex)
                else
                    measure!(r_w, (); steps = 120, executor = ex)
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

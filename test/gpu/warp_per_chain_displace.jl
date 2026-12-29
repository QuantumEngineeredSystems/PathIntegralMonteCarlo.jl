# Multi-lane bit-for-bit parity for Displace on `Lanes` primitives
# (docs/architecture/decisions/0136-lane-primitives.md): every chain takes the exact same
# configurations across HostLoop and workgroups across single-particle and multi-particle exchange
# cycles, Canonical and GrandCanonical Sector.G (including an open worm with head at slice 1
# exercising the B1 predecessor guard), cached and uncached pairs, CellPath.Cells and CellPath.Scan,
# Primitive / TakahashiImada (coupled and uncoupled) / Chin actions, isotropic and anisotropic
# bead-term interactions (TabulatedPairPotential, EwaldCoulomb), vector_link sums, non-interacting
# systems, and hard-core -Inf rejections.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainLast, HostLoop, check_invariants, query_paths, reset_query_paths!, worm_state

@testset "Displace: host and workgroup take the same chain" begin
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
            (1, 4, 8),
        ),
        (
            "Canonical multi-particle cycles, uncached, Primitive",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 112, initial_extent = 2.0, cache_pairs = false)),
            s -> displace_only(0.8),
            0,
            (1, 4, 8),
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 113, cache_pairs = false, cell_path = CellPath.Cells),
            s -> displace_only(0.8),
            1,
            (1, 4, 8),
        ),
        (
            "Short-range ContactInteraction, uncached CellPath.Scan",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 113, cache_pairs = false, cell_path = CellPath.Scan),
            s -> displace_only(0.8),
            2,
            (1, 4, 8),
        ),
        (
            "Short-range ContactInteraction, cached CellPath.Cells",
            System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 114, cache_pairs = true, cell_path = CellPath.Cells),
            s -> displace_only(0.8),
            1,
            (1, 4, 8),
        ),
        (
            "Canonical Sector.G, cached",
            open_worm_for_displace(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 115, initial_extent = 2.0, cache_pairs = true)),
            s -> displace_only(0.8),
            0,
            (1, 4, 8),
        ),
        (
            "GrandCanonical Sector.G (slice-1 head B1), uncached CellPath.Cells",
            open_worm_for_displace(() -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 116, cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 14)); require_slice1 = true),
            s -> displace_only(0.8),
            1,
            (4,),
        ),
        (
            "TakahashiImada coupled, multi-particle cycles",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 117, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = true)),
            s -> displace_only(0.8),
            0,
            (4,),
        ),
        (
            "TakahashiImada uncoupled, CellPath.Cells",
            System(HarmonicTrap(1.0), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 118, initial_extent = 2.0, action = TakahashiImada(), cache_pairs = false, cell_path = CellPath.Cells),
            s -> displace_only(0.6),
            1,
            (4,),
        ),
        (
            "TakahashiImada uncoupled, HarmonicTrap + NoInteraction",
            System(HarmonicTrap(1.0), NoInteraction(); N = 6, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 124, initial_extent = 2.0, action = TakahashiImada()),
            s -> displace_only(0.6),
            0,
            (4,),
        ),
        (
            "Chin coupled, multi-particle cycles",
            exchanged_system(() -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 119, initial_extent = 2.0, action = Chin(; α = 0.3), cache_pairs = false)),
            s -> displace_only(0.8),
            0,
            (4,),
        ),
        (
            "Isotropic bead terms, cached",
            bead_term_displace_system(120; cache_pairs = true),
            s -> displace_only(0.6),
            0,
            (4,),
        ),
        (
            "Isotropic bead terms, uncached",
            bead_term_displace_system(121; cache_pairs = false),
            s -> displace_only(0.6),
            0,
            (4,),
        ),
        (
            "EwaldCoulomb anisotropic bead terms, cached",
            System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 122, cache_pairs = true),
            s -> displace_only(0.6),
            0,
            (4,),
        ),
        (
            "vector_link InteractionSum (EwaldCoulomb + Harmonic), cached",
            System(HarmonicTrap(1.0), InteractionSum(EwaldCoulombInteraction(1.5; tol = 1.0e-4), HarmonicInteraction(0.3)); N = 6, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 123, initial_extent = 1.5, cache_pairs = true),
            s -> displace_only(0.6),
            0,
            (4,),
        ),
        (
            "HardRodInteraction hard-core -Inf rejection",
            System(NoPotential(), HardRodInteraction(0.6); N = 4, M = 10, β = 1.0, cell = Box(Periodic(4.5); dim = 1), seed = 125, cache_pairs = false),
            s -> displace_only(1.5),
            0,
            (4,),
        ),
    )

    for (label, s0, moves_of, path_mode, lane_counts) in displace_cases
        @testset "$label" begin
            tune_run = sector(s0) == Sector.Z
            s_h = deepcopy(s0)
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            if tune_run
                thermalise!(r_h; steps = 150, executor = host_ex)
            else
                measure!(r_h, (); steps = 150, executor = host_ex)
            end
            for lanes in lane_counts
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

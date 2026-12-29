# Multi-lane bit-for-bit parity for OpenClose and AdvanceRecede on `Lanes` primitives
# (docs/architecture/decisions/0136-lane-primitives.md): every chain takes the exact same
# configurations across HostLoop and workgroups across Canonical and GrandCanonical ensembles,
# cached (both m * n <= 64 item sums and m * n > 64 link sums) and uncached/CellList-pruned pairs,
# Primitive/TakahashiImada/Chin actions, bead-term interactions, non-interacting systems, hard-core
# -Inf rejections, and SectorLedger tuning during thermalise!.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainLast, HostLoop, check_invariants, worm_state

@testset "OpenClose and AdvanceRecede: host and workgroup take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    worm_lane_moves(m; sector_weight = 0.25) = (
        OpenClose(m; sector_weight, weight = 3),
        AdvanceRecede(max(1, m - 2); weight = 3),
    )
    function bead_term_worm_system(seed; cache_pairs::Bool, ensemble = Canonical())
        r_tab = collect(range(0.1, 3.0; length = 24))
        U = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 2.5)
        N = ensemble isa GrandCanonical ? 4 : 6
        return System(NoPotential(), U; N, M = 6, β = 0.5, cell = Box(Periodic(7.2); dim = 3), seed, cache_pairs, ensemble)
    end

    worm_cases = (
        (
            "Canonical, cached (m * n <= 64), Primitive",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 6, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 101, initial_extent = 2.0, cache_pairs = true),
            s -> worm_lane_moves(5; sector_weight = 0.2),
            (1, 4, 8),
        ),
        (
            "Canonical, cached (m * n > 64), Primitive",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 20, M = 10, β = 1.0, cell = Box(Periodic(20.0); dim = 2), seed = 102, initial_extent = 2.0, cache_pairs = true),
            s -> worm_lane_moves(6; sector_weight = 0.2),
            (1, 4, 8),
        ),
        (
            "Canonical, uncached CellList pruned, Primitive",
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 103, cache_pairs = false, cell_path = CellPath.Cells),
            s -> worm_lane_moves(5; sector_weight = 0.2),
            (1, 4, 8),
        ),
        (
            "GrandCanonical, cached, Primitive",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 104, initial_extent = 2.0, cache_pairs = true, ensemble = GrandCanonical(1.0; capacity = 8)),
            s -> worm_lane_moves(5; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, uncached CellList pruned, Primitive",
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 8, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 105, cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 16)),
            s -> worm_lane_moves(5; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, TakahashiImada",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 106, initial_extent = 2.0, action = TakahashiImada(), ensemble = GrandCanonical(1.0; capacity = 6)),
            s -> worm_lane_moves(5; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, Chin",
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 107, initial_extent = 2.0, action = Chin(; α = 0.3), ensemble = GrandCanonical(1.0; capacity = 6)),
            s -> worm_lane_moves(5; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, bead terms cached",
            () -> bead_term_worm_system(108; cache_pairs = true, ensemble = GrandCanonical(0.5; capacity = 8)),
            s -> worm_lane_moves(4; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, bead terms uncached",
            () -> bead_term_worm_system(109; cache_pairs = false, ensemble = GrandCanonical(0.5; capacity = 8)),
            s -> worm_lane_moves(4; sector_weight = 0.3),
            (4,),
        ),
        (
            "GrandCanonical, NoInteraction",
            () -> System(HarmonicTrap(1.0), NoInteraction(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 110, initial_extent = 2.0, ensemble = GrandCanonical(0.5; capacity = 6)),
            s -> worm_lane_moves(5; sector_weight = 0.3),
            (4,),
        ),
        (
            "Canonical, hard-core -Inf rejection",
            () -> System(NoPotential(), HardRodInteraction(0.6); N = 4, M = 10, β = 1.0, cell = Box(Periodic(4.5); dim = 1), seed = 111, cache_pairs = false),
            s -> worm_lane_moves(5; sector_weight = 0.2),
            (4,),
        ),
    )

    for (label, build, moves_of, lane_counts) in worm_cases
        @testset "$label" begin
            s_h = build()
            r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
            thermalise!(r_h; steps = 250, executor = host_ex)
            for lanes in lane_counts
                ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
                s_w = build()
                r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
                thermalise!(r_w; steps = 250, executor = ex)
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
end

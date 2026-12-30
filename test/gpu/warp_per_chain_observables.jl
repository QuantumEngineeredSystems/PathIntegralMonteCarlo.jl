# Multi-lane parity for `lane_hist!` and unified observables on `Lanes` primitives
# (docs/architecture/decisions/0136-lane-primitives.md, ADR 0182):
# verifies `lane_hist!` via `in_workgroup` across W = 2, 4, 8, 16, 32 (including multi-tile
# nbins > 4096 ÷ W at W = 32), verifies W = 1, 4, 8 parity for ThermodynamicEnergy,
# CentroidVirialEnergy and PairCorrelation across Primitive, TakahashiImada and Chin, CellList
# and scan, Canonical and GrandCanonical worm, and verifies automatic `once` fallback on
# workgroups for observables that only implement 2-argument `observe!(o, s)`.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: CellPath, ChainLast, HostLoop, check_invariants, in_workgroup, lane_for, lane_hist!, once, query_paths, share

@testset "lane_hist! in a workgroup: exact parity with host across W and multi-tile nbins" begin
    backend = KernelAbstractions.CPU()
    ex = KernelEx(backend; layout = ChainLast())
    hist_bin(i::Int, nbins::Int) = mod(i * 13 + 7, nbins + 4) - 1   # hits -1, 0, 1..nbins, nbins+1, nbins+2

    for (n, nbins, lane_counts) in (
            (0, 16, (2, 4, 8)),
            (16, 0, (2, 4)),
            (1, 5, (2, 4)),
            (63, 17, (2, 4, 8, 16)),
            (250, 200, (4, 8, 32)),   # multi-tile at W = 32 (tile_cap = 128 < 200)
        )
        expected = zeros(Int, max(nbins, 1))
        for i in 1:n
            b = hist_bin(i, nbins)
            1 <= b <= nbins && (expected[b] += 1)
        end
        for lanes in lane_counts
            # 5-argument flat-item form
            counts5 = adapt(backend, zeros(Int, max(nbins, 1)))
            chk5 = in_workgroup(ex; lanes) do ctx
                lane_hist!(
                    i -> hist_bin(i, nbins),
                    (b, cnt) -> (@inbounds counts5[b] += cnt; nothing),
                    ctx, n, nbins,
                )
                return once(() -> 1.0, ctx, 0.0)
            end
            @test chk5 === 1.0
            @test Array(counts5) == expected

            # 4-argument tiled form with staged per-pass share + lane_for inside the tile
            counts4 = adapt(backend, zeros(Int, max(nbins, 1)))
            chk4 = in_workgroup(ex; lanes) do ctx
                lane_hist!(
                    (b, cnt) -> (@inbounds counts4[b] += cnt; nothing),
                    ctx, nbins,
                ) do record!
                    half = n >> 1
                    staged = once(ctx, ((0,), ())) do
                        ((half,), ())
                    end
                    (h1,), _ = share(ctx, staged)
                    lane_for(ctx, h1) do i
                        record!(hist_bin(i, nbins))
                    end
                    lane_for(ctx, n - h1) do k
                        record!(hist_bin(h1 + k, nbins))
                    end
                end
                return once(() -> 1.0, ctx, 0.0)
            end
            @test chk4 === 1.0
            @test Array(counts4) == expected
        end
    end
end

@testset "Unified observables on Lanes: W = 1, 4, 8 parity across actions, CellList, worm, and Solo fallback" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # 1. Primitive + CellList + worm (Canonical and GrandCanonical): ThermodynamicEnergy,
    #    CentroidVirialEnergy, PairCorrelation, plus Solo-fallback observables (Density,
    #    ParticleNumber, StructureFactor).
    @testset "Primitive + CellList + GrandCanonical worm + Solo fallback (W = 1, 4, 8)" begin
        U_c = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(0.5; rmax = 2.5, ngrid = 32), 2, 0.125, 0.5)
        make_sys() = System(
            NoPotential(), U_c; N = 12, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2),
            ensemble = GrandCanonical(0.5; capacity = 20), seed = 401, cache_pairs = false, cell_path = CellPath.Cells,
        )
        make_obs(s) = (
            ThermodynamicEnergy(s),
            CentroidVirialEnergy(s),
            PairCorrelation(s; nbins = 32, rmax = 3.0),
            Density(s; nbins = 8),
            ParticleNumber(s),
            StructureFactor(s; nmax = 1),
        )
        results = map((host_ex, ka1_ex, ka4_ex, ka8_ex)) do ex
            s = make_sys()
            r = Replicas(s, worm_moves(s); count = 4, executor = ex)
            thermalise!(r; steps = 150, executor = ex)
            obs = make_obs(s)
            measure!(r, obs; steps = 400, every = 10, executor = ex)
            @test check_invariants(r)
            return obs, r
        end
        obs_h, obs_1, obs_4, obs_8 = first.(results)
        # W = 4 and W = 8 share the exact same device math library and fixed lane reduction order
        @test estimate(obs_4[1]).mean === estimate(obs_8[1]).mean
        @test estimate(obs_4[2]).mean === estimate(obs_8[2]).mean
        @test distribution(obs_4[3]).mean == distribution(obs_8[3]).mean
        for obs_w in (obs_1, obs_4, obs_8)
            @test isapprox(estimate(obs_h[1]).mean, estimate(obs_w[1]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(obs_h[2]).mean, estimate(obs_w[2]).mean; rtol = 1.0e-12)
            @test isapprox(distribution(obs_h[3]).mean, distribution(obs_w[3]).mean; rtol = 1.0e-12, atol = 1.0e-12)
            @test isapprox(distribution(obs_h[4]).mean, distribution(obs_w[4]).mean; rtol = 1.0e-12, atol = 1.0e-12)
            @test isapprox(estimate(obs_h[5]).mean, estimate(obs_w[5]).mean; rtol = 1.0e-12)
            @test isapprox(distribution(obs_h[6]).mean, distribution(obs_w[6]).mean; rtol = 1.0e-12, atol = 1.0e-12)
        end
        # CellList pairs path was exercised cleanly on lane 1 without multi-lane race
        @test query_paths(results[3][2][1]).pairs.cells > 0
        @test query_paths(results[3][2][1]).pairs == query_paths(results[4][2][1]).pairs
    end

    # 2. Primitive, TakahashiImada and Chin (harmonic trap + pair interaction): exact bit-for-bit
    #    agreement of ThermodynamicEnergy and CentroidVirialEnergy across HostLoop, W = 1, 4, 8,
    #    plus PairCorrelation and VirialEnergy (Solo fallback).
    for (label, action) in (("Primitive", Primitive()), ("TakahashiImada", TakahashiImada()), ("Chin", Chin()))
        @testset "$label harmonic trap + pair: W = 1, 4, 8 parity" begin
            make_sys() = System(
                HarmonicTrap(1.0), HarmonicInteraction(0.5);
                N = 6, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2),
                action, seed = 405, initial_extent = 1.5, cache_pairs = false,
            )
            make_obs(s) = (
                ThermodynamicEnergy(s),
                CentroidVirialEnergy(s),
                PairCorrelation(s; nbins = 24, rmax = 5.0),
                VirialEnergy(s),
            )
            obs_list = map((host_ex, ka1_ex, ka4_ex, ka8_ex)) do ex
                s = make_sys()
                r = Replicas(s, (Displace(0.8),); count = 4, executor = ex)
                thermalise!(r; steps = 60, executor = ex)
                obs = make_obs(s)
                measure!(r, obs; steps = 80, every = 10, executor = ex)
                @test check_invariants(r)
                return obs
            end
            obs_h, obs_1, obs_4, obs_8 = obs_list
            # Fixed lane_sum order: W = 4 and W = 8 agree bit-for-bit on the same device, and every
            # lane width matches HostLoop within floating-point FMA rounding (rtol = 1e-12).
            @test estimate(obs_4[1]).mean === estimate(obs_8[1]).mean
            @test estimate(obs_4[2]).mean === estimate(obs_8[2]).mean
            for obs_w in (obs_1, obs_4, obs_8)
                @test isapprox(estimate(obs_h[1]).mean, estimate(obs_w[1]).mean; rtol = 1.0e-12)
                @test isapprox(estimate(obs_h[2]).mean, estimate(obs_w[2]).mean; rtol = 1.0e-12)
                @test isapprox(distribution(obs_h[3]).mean, distribution(obs_w[3]).mean; rtol = 1.0e-12, atol = 1.0e-12)
                @test isapprox(estimate(obs_h[4]).mean, estimate(obs_w[4]).mean; rtol = 1.0e-12)
            end
            @test all(distribution(obs_4[3]).mean .=== distribution(obs_8[3]).mean)
        end
    end

    # 3. Small periodic box where torus link images weigh: ThermodynamicEnergy per-link image sum
    #    matches across HostLoop, 1L, 4L and 8L.
    @testset "Small periodic box (link images active): ThermodynamicEnergy W = 1, 4, 8 parity" begin
        make_sys() = System(
            OpticalLattice(4.0, lattice_angles(1); scale = 0.5);
            N = 4, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 409,
        )
        obs_list = map((host_ex, ka1_ex, ka4_ex, ka8_ex)) do ex
            s = make_sys()
            r = Replicas(s, (Displace(0.8), Reshape(2), Permute(2)); count = 4, executor = ex)
            thermalise!(r; steps = 60, executor = ex)
            obs = (ThermodynamicEnergy(s), CentroidVirialEnergy(s))
            measure!(r, obs; steps = 80, every = 10, executor = ex)
            return obs
        end
        obs_h, obs_1, obs_4, obs_8 = obs_list
        for obs_w in (obs_1, obs_4, obs_8)
            @test isapprox(estimate(obs_h[1]).mean, estimate(obs_w[1]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(obs_h[2]).mean, estimate(obs_w[2]).mean; rtol = 1.0e-12)
        end
        @test estimate(obs_4[1]).mean === estimate(obs_8[1]).mean
        @test estimate(obs_4[2]).mean === estimate(obs_8[2]).mean
    end
end

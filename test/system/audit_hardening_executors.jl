# compile-bound
# Focused regression tests for executor, tempering, population annealing, checkerboard,
# and checkpoint hardening fixes (B2, B5, B6, B7, B8, B14, NB-5, NB-6, NB-7, NB-9, NB-15, NH-3).
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: AbstractInteraction, HostLoop, check_invariants, chain, replica_moves,
    log_weight, log_weight_ratio, log_weight_difference, copy_configuration!,
    interaction_range, interaction_self_energy, pair_action, pair_action_derivative,
    has_virial, pair_virial, has_gradient, pair_gradient, is_exact_propagator

struct SelfEnergyFiniteInteraction <: AbstractInteraction
    rcut::Float64
    vself::Float64
end
PathIntegralMonteCarlo.interaction_range(u::SelfEnergyFiniteInteraction) = u.rcut
PathIntegralMonteCarlo.interaction_self_energy(u::SelfEnergyFiniteInteraction) = u.vself
PathIntegralMonteCarlo.is_exact_propagator(::SelfEnergyFiniteInteraction) = false
PathIntegralMonteCarlo.pair_action(u::SelfEnergyFiniteInteraction, rr, rr′, dd, τ, λ) =
    -0.5 * τ * ((rr <= u.rcut^2 ? 0.25 * (u.rcut^2 - rr) : 0.0) + (rr′ <= u.rcut^2 ? 0.25 * (u.rcut^2 - rr′) : 0.0))
PathIntegralMonteCarlo.pair_action_derivative(u::SelfEnergyFiniteInteraction, rr, rr′, dd, τ, λ) =
    0.5 * ((rr <= u.rcut^2 ? 0.25 * (u.rcut^2 - rr) : 0.0) + (rr′ <= u.rcut^2 ? 0.25 * (u.rcut^2 - rr′) : 0.0))
PathIntegralMonteCarlo.has_virial(::SelfEnergyFiniteInteraction) = true
PathIntegralMonteCarlo.pair_virial(u::SelfEnergyFiniteInteraction, rr) = rr <= u.rcut^2 ? -0.5 * rr : 0.0
PathIntegralMonteCarlo.has_gradient(::SelfEnergyFiniteInteraction) = true
PathIntegralMonteCarlo.pair_gradient(u::SelfEnergyFiniteInteraction, rr) = rr <= u.rcut^2 ? -0.5 : 0.0

@testset "B2: worm-move anneal! heterogeneous sector_weight reweighting and equilibration" begin
    # 1. Exact zero-step oracle with heterogeneous initial sector weights w_c
    sgc = System(
        HarmonicTrap(1.0);
        N = 2, M = 4, β = 0.8, cell = Box(Periodic(16.0); dim = 2),
        ensemble = GrandCanonical(0.7; capacity = 6), seed = 9101,
    )
    for ex in (SerialEx(), KernelEx(HostLoop()))
        wm_base = (Displace(1.0), Reshape(2), OpenClose(2; weight = 4.0), AdvanceRecede(2), Swap(2))
        r = Replicas(sgc, wm_base; count = 6, executor = ex)
        # Thermalise each replica individually so each tunes to its own distinct sector_weight w_c
        for i in 1:6
            thermalise!(r[i], replica_moves(r, i); steps = 2_000)
        end
        # Ensure mixed Z/G sectors and heterogeneous sector weights across replicas
        for i in 1:3
            to_sector!(r[i], replica_moves(r, i), Sector.Z)
        end
        for i in 4:6
            to_sector!(r[i], replica_moves(r, i), Sector.G)
        end
        w_before = [sector_weight(replica_moves(r, i)[3]) for i in 1:6]
        @test any(w -> !isapprox(w, first(w_before); rtol = 1.0e-12), w_before)
        n_z_before = count(i -> sector(r[i]) == Sector.Z, 1:6)
        @test n_z_before == 3

        β_next = 1.2
        τ_next = β_next / 4
        # Run zero-step anneal!; the unified weight w0 is read from the moves after the call
        sys_copies = [deepcopy(r[i]) for i in 1:6]
        res = anneal!(r, [0.8, β_next]; steps_per_stage = 0, thermalise_initial = 0, executor = ex)
        w0 = sector_weight(replica_moves(r, 1)[3])
        @test all(i -> sector_weight(replica_moves(r, i)[3]) == w0, 1:6)
        n_z_after = count(i -> sector(r[i]) == Sector.Z, 1:6)
        exact_lw = [
            log_weight(sys_copies[i]; τ = τ_next, sector_weight = w0) -
                log_weight(sys_copies[i]; sector_weight = w_before[i])
                for i in 1:6
        ]
        expected_log_Q_ext = log(sum(exp.(exact_lw)) / 6)
        expected_log_Z = expected_log_Q_ext + log(n_z_after / 6) - log(n_z_before / 6)
        @test isapprox(res.log_Z_ratio, expected_log_Z; rtol = 1.0e-12, atol = 1.0e-12)
        @test check_invariants(r)
    end

    # 2. Identity schedule with strongly heterogeneous initial w_c and thermalise_initial = 0: zero bias
    for ex in (SerialEx(), KernelEx(HostLoop()))
        dβΩs = Float64[]
        for run in 1:6
            s0 = System(
                HarmonicTrap(1.0);
                N = 2, M = 4, β = 0.8, cell = Box(Periodic(16.0); dim = 2),
                ensemble = GrandCanonical(0.5; capacity = 6), seed = 9200 + run,
            )
            r = Replicas(s0, worm_moves(s0); count = 32, executor = ex)
            # Thermalise each replica individually so each tunes to its own w_c
            thermalise!(r; steps = 300, executor = ex)
            res = anneal!(r, [0.8, 0.8]; steps_per_stage = 120, thermalise_initial = 0, executor = ex)
            push!(dβΩs, res.free_energy_diff)
            @test check_invariants(r)
        end
        mean_val = sum(dβΩs) / length(dβΩs)
        se_val = sqrt(sum(x -> (x - mean_val)^2, dβΩs) / (length(dβΩs) * (length(dβΩs) - 1)))
        @test abs(mean_val) < max(4 * se_val, 0.05)
    end

    # 3. thermalise_initial > 0: identity schedule with initial worm tuning has zero pre-equilibration bias
    for ex in (SerialEx(), KernelEx(HostLoop()))
        dβΩs = Float64[]
        for run in 1:6
            s0 = System(
                HarmonicTrap(1.0);
                N = 2, M = 4, β = 0.8, cell = Box(Periodic(16.0); dim = 2),
                ensemble = GrandCanonical(0.5; capacity = 6), seed = 9300 + run,
            )
            r = Replicas(s0, worm_moves(s0); count = 32, executor = ex)
            res = anneal!(r, [0.8, 0.8]; steps_per_stage = 120, thermalise_initial = 300, executor = ex)
            push!(dβΩs, res.free_energy_diff)
            @test check_invariants(r)
        end
        mean_val = sum(dβΩs) / length(dβΩs)
        se_val = sqrt(sum(x -> (x - mean_val)^2, dβΩs) / (length(dβΩs) * (length(dβΩs) - 1)))
        @test abs(mean_val) < max(4 * se_val, 0.05)
    end
end

@testset "B5, B6, B7: CheckerboardEx bitfield bounds, Tempering checks, and independent choices" begin
    # B6: constructor bounds on worldline_sweeps and permute_sweeps (< 32_768)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); worldline_sweeps = 32_768)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); permute_sweeps = 32_768)
    @test CheckerboardEx(HostLoop(); worldline_sweeps = 32_767, permute_sweeps = 32_767) isa CheckerboardEx

    # B6: ncells^dim > 65_536 refused in 3D (52^3, 42^3) and 2D (258^2)
    s3 = System(NoPotential(), NoInteraction(); N = 4, M = 4, β = 0.5, cell = Box(Periodic(100.0); dim = 3), seed = 9401, cache_pairs = false)
    r3 = Replicas(s3, (Displace(0.5), Reshape(2)); count = 1, executor = SerialEx())
    @test_throws ArgumentError thermalise!(r3; steps = 1, executor = CheckerboardEx(HostLoop(); ncells = 52))
    @test_throws ArgumentError thermalise!(r3; steps = 1, executor = CheckerboardEx(HostLoop(); ncells = 42))

    s2 = System(NoPotential(), NoInteraction(); N = 4, M = 4, β = 0.5, cell = Box(Periodic(500.0); dim = 2), seed = 9402, cache_pairs = false)
    r2 = Replicas(s2, (Displace(0.5), Reshape(2)); count = 1, executor = SerialEx())
    @test_throws ArgumentError thermalise!(r2; steps = 1, executor = CheckerboardEx(HostLoop(); ncells = 258))

    # B6: M >= 32_768 refused
    s_many = System(NoPotential(), NoInteraction(); N = 1, M = 32_768, β = 1.0, cell = Box(Periodic(10.0); dim = 1), seed = 9403, cache_pairs = false)
    r_many = Replicas(s_many, (Displace(0.5), Reshape(2)); count = 1, executor = SerialEx())
    @test_throws ArgumentError thermalise!(r_many; steps = 1, executor = CheckerboardEx(HostLoop(); ncells = 4))

    # B7: Tempering on CheckerboardEx refuses mismatched static move parameters across rungs
    sa = System(NoPotential(), NoInteraction(); N = 4, M = 6, β = 0.5, cell = Box(Periodic(8.0); dim = 2), seed = 9411, cache_pairs = false)
    sb = System(NoPotential(), NoInteraction(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 9412, cache_pairs = false)
    t_bad_moves = Tempering(
        [sa, sb],
        [(Displace(0.5; weight = 1.0), Reshape(2)), (Displace(0.5; weight = 2.0), Reshape(2))],
    )
    cb_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    @test_throws ArgumentError thermalise!(t_bad_moves; steps = 2, swap_every = 2, executor = cb_ex)

    t_bad_trials = Tempering(
        [sa, sb],
        [(MultiTryDisplace(0.5; trials = 2), Reshape(2)), (MultiTryDisplace(0.5; trials = 4), Reshape(2))],
    )
    @test_throws ArgumentError thermalise!(t_bad_trials; steps = 2, swap_every = 2, executor = cb_ex)

    # B7: check_batch_rungs catches mismatched cache_pairs on CheckerboardEx Tempering
    sc_cached = System(NoPotential(), ContactInteraction(0.4; rmax = 1.0, ngrid = 8); N = 4, M = 6, β = 0.5, cell = Box(Periodic(8.0); dim = 2), seed = 9413, cache_pairs = true)
    sc_uncached = System(NoPotential(), ContactInteraction(0.4; rmax = 1.0, ngrid = 8); N = 4, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 9414, cache_pairs = false)
    t_bad_rungs = Tempering([sc_cached, sc_uncached], (Displace(0.5), Reshape(2)))
    @test_throws ArgumentError thermalise!(t_bad_rungs; steps = 2, swap_every = 2, executor = cb_ex)

    # B5: Tempering with GrandCanonical worm moves on CheckerboardEx runs with independent choices
    sg1 = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 0.8, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 8), seed = 9421, cache_pairs = false)
    sg2 = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.4, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 8), seed = 9422, cache_pairs = false)
    t_gc = Tempering([sg1, sg2], worm_moves(sg1))
    thermalise!(t_gc; steps = 20, swap_every = 5, executor = cb_ex)
    obs_gc = [(ThermodynamicEnergy(t_gc[1]), ParticleNumber(t_gc[1])), (ThermodynamicEnergy(t_gc[2]), ParticleNumber(t_gc[2]))]
    measure!(t_gc, obs_gc; steps = 40, swap_every = 5, every = 2, executor = cb_ex)
    @test all(check_invariants, [t_gc[1], t_gc[2]])
    @test sample_count(obs_gc[1][1]) > 0 && sample_count(obs_gc[2][1]) > 0
end

@testset "B8: WindingNumber beta-ladder sizing and kernel observable static parameter validation" begin
    # Ascending beta-ladder where image_reach increases from rung 1 to rung 3:
    # small L = 3.0, M = 4, λ = 0.5, β ∈ [0.2, 2.0, 8.0] => τ ∈ [0.05, 0.5, 2.0]
    betas = [0.2, 2.0, 8.0]
    s0 = System(NoPotential(), NoInteraction(); N = 2, M = 4, β = betas[1], cell = Box(Periodic(3.0); dim = 2), λ = 0.5, seed = 9501, cache_pairs = false)
    moves = (Displace(0.5), Reshape(2))

    # TemperingBatch on KernelEx(HostLoop())
    tb = TemperingBatch(s0, moves, betas; ladders = 2)
    thermalise!(tb; steps = 40, swap_every = 10, executor = KernelEx(HostLoop()))
    obs_tb = [(WindingNumber(chain(tb, k); wmax = 4),) for k in 1:3]
    measure!(tb, obs_tb; steps = 60, every = 2, swap_every = 10, executor = KernelEx(HostLoop()))
    for k in 1:3
        @test sample_count(obs_tb[k][1]) == 2 * 30
        @test isfinite(estimate(obs_tb[k][1]).mean)
    end

    # Tempering on KernelEx(HostLoop()) and CheckerboardEx(HostLoop())
    for ex in (KernelEx(HostLoop()), CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1))
        systems = [System(NoPotential(), NoInteraction(); N = 2, M = 4, β = b, cell = Box(Periodic(3.0); dim = 2), λ = 0.5, seed = 9510 + k, cache_pairs = false) for (k, b) in enumerate(betas)]
        t = Tempering(systems, moves)
        thermalise!(t; steps = 40, swap_every = 10, executor = ex)
        obs_t = [(WindingNumber(t[k]; wmax = 4),) for k in 1:3]
        measure!(t, obs_t; steps = 60, every = 2, swap_every = 10, executor = ex)
        for k in 1:3
            @test sample_count(obs_t[k][1]) == 30
            @test isfinite(estimate(obs_t[k][1]).mean)
        end
    end

    # Mismatched static observable parameters across rungs must throw ArgumentError
    build_beta(β, seed) = System(NoPotential(), NoInteraction(); N = 2, M = 4, β, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, seed, cache_pairs = false)
    tb_m = TemperingBatch(build_beta, moves, [0.5, 1.0]; ladders = 1, seed = 9520)
    thermalise!(tb_m; steps = 20, swap_every = 5, executor = KernelEx(HostLoop()))
    @test_throws ArgumentError measure!(
        tb_m,
        [(PairCorrelation(chain(tb_m, 1); rmax = 2.0, nbins = 10),), (PairCorrelation(chain(tb_m, 2); rmax = 2.5, nbins = 10),)];
        steps = 10, every = 2, swap_every = 5, executor = KernelEx(HostLoop()),
    )
    @test_throws ArgumentError measure!(
        tb_m,
        [(WindingNumber(chain(tb_m, 1); wmax = 4),), (WindingNumber(chain(tb_m, 2); wmax = 6),)];
        steps = 10, every = 2, swap_every = 5, executor = KernelEx(HostLoop()),
    )
    @test_throws ArgumentError measure!(
        tb_m,
        [(Density(chain(tb_m, 1); nbins = 8),), (Density(chain(tb_m, 2); nbins = 12),)];
        steps = 10, every = 2, swap_every = 5, executor = KernelEx(HostLoop()),
    )
    @test_throws ArgumentError measure!(
        tb_m,
        [(CentroidVirialEnergy(chain(tb_m, 1); window = 0),), (CentroidVirialEnergy(chain(tb_m, 2); window = 2),)];
        steps = 10, every = 2, swap_every = 5, executor = KernelEx(HostLoop()),
    )
    # Refused measure! must not have frozen tb_m
    thermalise!(tb_m; steps = 40, swap_every = 5, adapt = 1, executor = KernelEx(HostLoop()))

    for ex in (KernelEx(HostLoop()), CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1))
        t_m = Tempering(build_beta, moves, [0.5, 1.0]; seed = 9530)
        thermalise!(t_m; steps = 20, swap_every = 5, executor = ex)
        @test_throws ArgumentError measure!(
            t_m,
            [(PairCorrelation(t_m[1]; rmax = 2.0, nbins = 10),), (PairCorrelation(t_m[2]; rmax = 2.0, nbins = 16),)];
            steps = 10, every = 2, swap_every = 5, executor = ex,
        )
        # NB-5: refused measure! must not freeze Tempering
        thermalise!(t_m; steps = 40, swap_every = 5, adapt = 1, executor = ex)
    end
end

@testset "B14 and NH-3: log_weight_ratio with NoInteraction vs interacting and open worm without OpenClose" begin
    function check_exact_ratio(sa, ma, sb, mb)
        tmp_ab = deepcopy(sb)
        copy_configuration!(tmp_ab, sa)
        exact_ab = log_weight(tmp_ab) - log_weight(sa)
        tmp_rev = deepcopy(sa)
        copy_configuration!(tmp_rev, sb)
        exact_rev = log_weight(tmp_rev) - log_weight(sb)
        @test isapprox(log_weight_ratio(sa, ma, sb, mb), exact_ab; rtol = 1.0e-11, atol = 1.0e-11)
        @test isapprox(log_weight_ratio(sb, mb, sa, ma), exact_rev; rtol = 1.0e-11, atol = 1.0e-11)
        @test isapprox(log_weight_difference(sa, ma, sb, mb), exact_ab + exact_rev; rtol = 1.0e-11, atol = 1.0e-11)
    end

    # Primitive and TakahashiImada: NoInteraction vs HarmonicInteraction
    for act in (Primitive(), TakahashiImada())
        sa = System(HarmonicTrap(1.0), NoInteraction(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action = act, seed = 9601, initial_extent = 1.5)
        sb = System(HarmonicTrap(1.0), HarmonicInteraction(0.8); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action = act, seed = 9602, initial_extent = 1.5)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 30)
        thermalise!(sb, mb; steps = 30)
        check_exact_ratio(sa, ma, sb, mb)
    end

    # NoInteraction vs EwaldCoulombInteraction (includes interaction_self_energy)
    let
        sa = System(NoPotential(), NoInteraction(); N = 3, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), seed = 9611, cache_pairs = false)
        sb = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 3, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), seed = 9612, cache_pairs = false)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 20)
        thermalise!(sb, mb; steps = 20)
        check_exact_ratio(sa, ma, sb, mb)
    end

    # NoInteraction vs HardCorePotential with overlap -> -Inf
    let
        sa = System(NoPotential(), NoInteraction(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 9621, initial_extent = 0.1)
        sb = System(NoPotential(), PairPotentialInteraction(HardCorePotential(0.5); rmax = 1.2, ngrid = 8); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 9622, initial_extent = 1.5)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        @test log_weight_ratio(sa, ma, sb, mb) == -Inf
        @test log_weight_difference(sa, ma, sb, mb) == -Inf
    end

    # NH-3: open worm on s with OpenClose vs o without OpenClose returns -Inf (does not throw)
    let
        sa = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 9631)
        sb = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.2, cell = Box(Periodic(12.0); dim = 2), seed = 9632)
        ma = (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.8))
        mb = (Displace(0.5), Reshape(3))
        thermalise!(sa, ma; steps = 40)
        to_sector!(sa, ma, Sector.G)
        @test log_weight_ratio(sa, ma, sb, mb) == -Inf
        @test log_weight_difference(sa, ma, sb, mb) == -Inf
    end
end

@testset "NB-6: atomic read_state! and read_observables! on failure" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 9701)
    m = (Displace(0.5), Reshape(2))
    thermalise!(s, m; steps = 40)
    obs = (ThermodynamicEnergy(s), PairCorrelation(s; rmax = 4.0, nbins = 10))
    measure!(s, m, obs; steps = 60, every = 2)
    e_before = estimate(obs[1])
    n_before = sample_count(obs[1])
    g_before = distribution(obs[2]).mean

    # Write a stream with matching first observable but mismatched second observable (different nbins)
    s2 = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 9702)
    m2 = (Displace(0.5), Reshape(2))
    thermalise!(s2, m2; steps = 40)
    obs_bad = (ThermodynamicEnergy(s2), PairCorrelation(s2; rmax = 4.0, nbins = 16))
    measure!(s2, m2, obs_bad; steps = 40, every = 2)
    io = IOBuffer()
    write_state(io, obs_bad)

    @test_throws ArgumentError read_state!(seekstart(io), obs)
    @test sample_count(obs[1]) == n_before
    @test estimate(obs[1]).mean === e_before.mean
    @test estimate(obs[1]).error === e_before.error
    @test distribution(obs[2]).mean == g_before

    @test_throws ArgumentError read_observables!(seekstart(io), obs)
    @test sample_count(obs[1]) == n_before
    @test estimate(obs[1]).mean === e_before.mean
    @test distribution(obs[2]).mean == g_before
end

@testset "NB-7: BetaRungs TemperingBatch enforces strictly monotone points" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 9801)
    m = (Displace(0.5), Reshape(2))
    @test_throws ArgumentError TemperingBatch(s, m, [1.0, 2.0, 1.5])
    @test_throws ArgumentError TemperingBatch(s, m, [1.0, 1.0])
    @test TemperingBatch(s, m, [0.5, 1.0, 1.5]) isa TemperingBatch
    @test TemperingBatch(s, m, [1.5, 1.0, 0.5]) isa TemperingBatch
end

@testset "NB-9: check_anneal validates CheckerboardEx future stages with cb_effective_cutoff and capacity" begin
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_small = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
    U_wide = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.0 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    # Under TakahashiImada, cb_effective_cutoff = 2 * r_cut = 2.4, so L = 9.0 fails 4 * 2.4 = 9.6 > 9.0
    s_ti = System(NoPotential(), U_wide; N = 4, M = 4, β = 0.5, cell = Box(Periodic(9.0); dim = 2), action = TakahashiImada(), seed = 9901, cache_pairs = false)
    r_ti = Replicas(s_ti, (Displace(0.5), Reshape(2)); count = 2, executor = SerialEx())
    @test_throws ArgumentError anneal!(r_ti, [0.5, 1.0]; steps_per_stage = 2, executor = CheckerboardEx(HostLoop()))
end

@testset "NB-15: CheckerboardEx CentroidVirialEnergy includes N * interaction_self_energy" begin
    U_se = SelfEnergyFiniteInteraction(1.2, 0.75)
    s_ref = System(NoPotential(), U_se; N = 4, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 2), seed = 9951, cache_pairs = false)
    s_cb = System(NoPotential(), U_se; N = 4, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 2), seed = 9951, cache_pairs = false)
    frozen = (Displace(1.0e-300), Reshape(2))
    # Use worldline_sweeps = 0 and a custom fixed configuration: compare CentroidVirialEnergy via CheckerboardEx vs SerialEx
    # With step size 0, measure! only updates beads on checkerboard; instead compare directly on a thermalised configuration
    # by running 0 moves on a single-step measure? No, every = 1 with 1 step still runs a bead pass.
    # Instead verify both SerialEx and CheckerboardEx agree statistically on the same finite-M system!
    r_cb = Replicas(s_cb, (Displace(0.5), Reshape(2)); count = 8, executor = CheckerboardEx(HostLoop(); ncells = 4))
    r_serial = Replicas(s_ref, (Displace(0.5), Reshape(2)); count = 8, executor = SerialEx())
    thermalise!(r_cb; steps = 60, executor = CheckerboardEx(HostLoop(); ncells = 4))
    thermalise!(r_serial; steps = 600, executor = SerialEx())
    o_cb = (ThermodynamicEnergy(s_cb), CentroidVirialEnergy(s_cb))
    o_serial = (ThermodynamicEnergy(s_ref), CentroidVirialEnergy(s_ref))
    measure!(r_cb, o_cb; steps = 300, every = 2, executor = CheckerboardEx(HostLoop(); ncells = 4))
    measure!(r_serial, o_serial; steps = 3_000, every = 10, executor = SerialEx())
    eth_cb = estimate(o_cb[1])
    ecv_cb = estimate(o_cb[2])
    ecv_serial = estimate(o_serial[2])
    # Without N * vself = 4 * 0.75 = 3.0, ecv_cb would be off by 3.0 (> 100 standard errors!)
    @test abs(ecv_cb.mean - eth_cb.mean) < 4 * hypot(ecv_cb.error, eth_cb.error)
    @test abs(ecv_cb.mean - ecv_serial.mean) < 4 * hypot(ecv_cb.error, ecv_serial.error)
end

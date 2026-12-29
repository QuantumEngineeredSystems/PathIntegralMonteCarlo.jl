# Checkerboard spatial domain decomposition (CheckerboardEx) on HostLoop:
# argument and boundary validation, and exact finite-M harmonic-trap stationarity.
# (KernelAbstractions.CPU() parity is in test/gpu/smoke.jl and test/gpu/checkerboard.jl.)
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, check_invariants, pool!, replica_moves
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "CheckerboardEx argument and boundary validation" begin
    for bad in (-2, -1, 1, 2, 3, 5, 7)
        @test_throws ArgumentError CheckerboardEx(HostLoop(); ncells = bad)
    end
    @test_throws ArgumentError CheckerboardEx(HostLoop(); worldline_sweeps = -1)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); permute_sweeps = -1)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); permute_slices = -1)

    for good in (0, 4, 6, 8, 16)
        @test CheckerboardEx(HostLoop(); ncells = good) isa CheckerboardEx
    end
    @test CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2) isa CheckerboardEx

    ex = CheckerboardEx(HostLoop())

    # Infinite-range interaction is rejected
    s_harm = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 1, cache_pairs = false)
    r_harm = Replicas(s_harm, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "finite-range interaction" thermalise!(r_harm; steps = 2, executor = ex)

    # Coupled fourth-order actions couple beads up to 2 * r_cut, so L > 8 * r_cut and L / ncells > 2 * r_cut
    U_c = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_prim = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.5 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    s_ti_small = System(NoPotential(), U_prim; N = 4, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed = 2, cache_pairs = false)
    r_ti_small = Replicas(s_ti_small, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "too small for checkerboard" thermalise!(r_ti_small; steps = 2, executor = ex)
    s_ti_ok = System(HarmonicTrap(1.0), U_prim; N = 4, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = Chin(), seed = 2, initial_extent = 1.5, cache_pairs = false)
    r_ti_ok = Replicas(s_ti_ok, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "must exceed interaction cutoff" thermalise!(r_ti_ok; steps = 2, executor = CheckerboardEx(HostLoop(); ncells = 6))
    thermalise!(r_ti_ok; steps = 3, executor = ex)
    @test check_invariants(r_ti_ok)

    # A tuple that is not what the checkerboard runs is rejected, and the tuples it runs are accepted
    s_mv = System(NoPotential(), U_c; N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 4, cache_pairs = false)
    bosons = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2)
    no_wl = CheckerboardEx(HostLoop(); worldline_sweeps = 0)
    for (moves, executor, msg) in (
            ((Displace(0.5), Reshape(2), Wind()), ex, "accepts only"),
            ((Displace(0.5), MultiTryDisplace(0.5; trials = 2), Reshape(2)), ex, "exactly one worldline move"),
            ((Displace(0.5), EventChainDisplace(0.5), Reshape(2)), ex, "exactly one worldline move"),
            ((Displace(0.5), Reshape(2), Permute(2)), ex, "Permute move exactly when"),
            ((Displace(0.5), Reshape(2)), bosons, "Permute move exactly when"),
            ((Reshape(2),), ex, "exactly one worldline move"),
            ((Displace(0.5),), ex, "requires a Reshape"),
        )
        @test_throws msg thermalise!(Replicas(s_mv, moves; count = 1, executor); steps = 2, executor)
    end
    for (moves, executor) in (
            ((Displace(0.5), Reshape(2)), ex),
            ((Displace(0.5), Reshape(2)), no_wl),
            ((Displace(0.5), Reshape(2), Permute(2)), bosons),
            ((MultiTryDisplace(0.5; trials = 3), Reshape(2)), ex),
            ((MultiTryDisplace(0.5; trials = 3), Reshape(2), Permute(2)), bosons),
            ((EventChainDisplace(0.5), Reshape(2)), ex),
            ((EventChainDisplace(0.5), Reshape(2), Permute(2)), bosons),
        )
        s_acc = System(NoPotential(), U_c; N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 4, cache_pairs = false)
        r_acc = Replicas(s_acc, moves; count = 1, executor)
        thermalise!(r_acc; steps = 3, executor)
        @test check_invariants(r_acc)
    end
    # EventChainDisplace supports fourth-order actions via the per-chain fallback path on Replicas and Tempering
    r_ec_ti = Replicas(s_ti_ok, (EventChainDisplace(0.5), Reshape(2)); count = 1, executor = ex)
    thermalise!(r_ec_ti; steps = 3, executor = ex)
    @test check_invariants(r_ec_ti) && attempts(replica_moves(r_ec_ti, 1)[1]) > 0
    s_ti_a = deepcopy(s_ti_ok)
    s_ti_b = deepcopy(s_ti_ok)
    t_ec_ti = Tempering([s_ti_a, s_ti_b], (EventChainDisplace(0.5), Reshape(2)))
    thermalise!(t_ec_ti; steps = 3, swap_every = 1, executor = ex)
    @test check_invariants(s_ti_a) && check_invariants(s_ti_b)

    # GrandCanonical with worm moves pairs with permute_sweeps = 0, or with Permute when permute_sweeps > 0
    s_gc = System(NoPotential(), NoInteraction(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), ensemble = GrandCanonical(-0.5; capacity = 12), seed = 3, cache_pairs = false)
    r_gc = Replicas(s_gc, worm_moves(s_gc); count = 1, executor = ex)
    thermalise!(r_gc; steps = 3, executor = ex)
    @test check_invariants(r_gc)
    @test_throws "Permute move exactly when" thermalise!(Replicas(s_gc, worm_moves(s_gc); count = 1, executor = bosons); steps = 2, executor = bosons)
    r_gc_p = Replicas(s_gc, (worm_moves(s_gc)..., Permute(2)); count = 1, executor = bosons)
    thermalise!(r_gc_p; steps = 3, executor = bosons)
    @test check_invariants(r_gc_p)

    # Box too small for 4 cells of width > r_cut
    s_small = System(NoPotential(), U_c; N = 4, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 4, cache_pairs = false)
    r_small = Replicas(s_small, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "too small for checkerboard" thermalise!(r_small; steps = 2, executor = ex)

    # Explicit ncells too fine (L / ncells <= r_cut)
    s_ok = System(NoPotential(), U_c; N = 8, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 5, cache_pairs = false)
    r_ok = Replicas(s_ok, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "must exceed interaction cutoff" thermalise!(r_ok; steps = 2, executor = CheckerboardEx(HostLoop(); ncells = 10))

    # Explicit permute_slices >= M is rejected
    r_bos = Replicas(s_ok, (Displace(0.5), Reshape(2), Permute(2)); count = 1, executor = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2))
    @test_throws "permute_slices must be at most" thermalise!(r_bos; steps = 2, executor = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 6))

    # Non-HostLoop backend without loaded extension throws ArgumentError (not MethodError)
    ex_dummy = CheckerboardEx(:fake_backend)
    @test_throws "load Adapt and KernelAbstractions" thermalise!(r_ok; steps = 2, executor = ex_dummy)
    @test_throws "load Adapt and KernelAbstractions" measure!(r_ok, (ThermodynamicEnergy(s_ok),); steps = 2, every = 1, executor = ex_dummy)
end

@testset "CheckerboardEx(HostLoop()) exact finite-M harmonic trap" begin
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s = System(HarmonicTrap(1.0), NoInteraction(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 201, initial_extent = 1.5, cache_pairs = false)
    r = Replicas(s, (Displace(0.6), Reshape(4)); count = 8, executor = ex)
    thermalise!(r; steps = 200, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 800, every = 2, executor = ex)
    exact_ho = 3 * exact_energy_1(1.0, 8, 2)
    e = estimate(o[1])
    @test abs(e.mean - exact_ho) < 4 * max(e.error, replica_error(o[1]))
    @test check_invariants(r)
end

# A chain is a replica of the batch, and a second call goes on with it (see test/moves/chains.jl).
@testset "CheckerboardEx(HostLoop()) calls of measure! go on with the same chains" begin
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s = System(HarmonicTrap(1.0), NoInteraction(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 211, initial_extent = 1.5, cache_pairs = false)
    r = Replicas(s, (Displace(0.6), Reshape(4)); count = 6, executor = ex)
    thermalise!(r; steps = 200, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 600, every = 2, executor = ex)
    measure!(r, o; steps = 600, every = 2, executor = ex)
    measure!(r, o; steps = 300, every = 2, executor = ex)
    @test sample_count(o[1]) == 6 * 750
    # the chain of the stream of replica i starts with 50 i samples: a batch that starts a chain from another, or stores
    # it back to another, changes the total
    pre_obs = (ThermodynamicEnergy(s),)
    for i in 1:6
        pre = (ThermodynamicEnergy(s),)
        measure!(Replicas(s, (Displace(0.6), Reshape(4)); count = 1, offset = i - 1, executor = SerialEx()), pre; steps = 100i, every = 2, executor = SerialEx())
        pool!(pre_obs, pre)
    end
    measure!(r, pre_obs; steps = 600, every = 2, executor = ex)
    @test sample_count(pre_obs[1]) == 6 * 300 + 50 * sum(1:6)
    @test replica_error(o[1]) > 0
    exact = 3 * exact_energy_1(1.0, 8, 2)
    @test abs(estimate(o[1]).mean - exact) < 4 * max(estimate(o[1]).error, replica_error(o[1]))
end

@testset "CheckerboardEx(HostLoop()) bosonic permutations and superfluidity" begin
    N_id, M_id, β_id, L_id, λ_id = 4, 8, 2.0, 4.0, 0.5
    bos_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 2, permute_slices = 2)
    s_id = System(NoPotential(), NoInteraction(); N = N_id, M = M_id, β = β_id, cell = Box(Periodic(L_id); dim = 2), λ = λ_id, seed = 401, cache_pairs = false)
    r_id = Replicas(s_id, (Displace(0.5), Reshape(3), Permute(3)); count = 8, executor = bos_ex)
    thermalise!(r_id; steps = 300, executor = bos_ex)
    o_id = (
        ThermodynamicEnergy(s_id),
        CentroidVirialEnergy(s_id),
        WindingSuperfluidFraction(s_id),
        WindingNumber(s_id; wmax = 3),
        PermutationCycles(s_id),
    )
    measure!(r_id, o_id; steps = 1_500, every = 2, executor = bos_ex)
    w2_exact, _ = free_boson_winding(β_id, L_id, λ_id, 2, N_id; wmax = 3)
    rho_s_exact = L_id^2 * w2_exact / (2 * 2 * λ_id * β_id * N_id)
    @test rho_s_exact > 0.3
    rs_cb = estimate(o_id[3])
    w2_cb = estimate(o_id[4])
    et_cb = estimate(o_id[1])
    ec_cb = estimate(o_id[2])
    @test abs(rs_cb.mean - rho_s_exact) < 4 * max(rs_cb.error, replica_error(o_id[3]))
    @test abs(w2_cb.mean - w2_exact) < 4 * max(w2_cb.error, replica_error(o_id[4]))
    @test abs(et_cb.mean - ec_cb.mean) < 4 * hypot(max(et_cb.error, replica_error(o_id[1])), max(ec_cb.error, replica_error(o_id[2])))
    @test estimate(o_id[5]).mean > 0.2
    @test check_invariants(r_id)
end

@testset "CheckerboardEx(HostLoop()) adaptive step tuning freezes during measure!" begin
    host_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s_t = System(HarmonicTrap(1.0), NoInteraction(); N = 8, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 610, initial_extent = 1.5, cache_pairs = false)
    s_fr = System(HarmonicTrap(1.0), NoInteraction(); N = 8, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 610, initial_extent = 1.5, cache_pairs = false)
    r_t = Replicas(s_t, (Displace(0.01), Reshape(2)); count = 2, executor = host_ex)
    r_fr = Replicas(s_fr, (Displace(0.01), Reshape(2)); count = 2, executor = host_ex)
    thermalise!(r_t; steps = 60, executor = host_ex)
    measure!(r_fr, (ThermodynamicEnergy(s_fr),); steps = 60, every = 60, executor = host_ex)
    o_t = (ThermodynamicEnergy(s_t),)
    o_fr = (ThermodynamicEnergy(s_fr),)
    measure!(r_t, o_t; steps = 20, every = 2, executor = host_ex)
    measure!(r_fr, o_fr; steps = 20, every = 2, executor = host_ex)
    @test estimate(o_t[1]).mean != estimate(o_fr[1]).mean
    @test check_invariants(r_t)
    @test check_invariants(r_fr)
end

@testset "CheckerboardEx(HostLoop()) CentroidVirialEnergy on exact pair propagators" begin
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    ref_ex = ThreadedEx()

    # 2D ContactInteraction
    U_c = ContactInteraction(1.5; rmax = 2.0, ngrid = 48)
    s_cb = System(NoPotential(), U_c; N = 6, M = 16, β = 0.8, cell = Box(Periodic(9.0); dim = 2), λ = 0.5, seed = 701, cache_pairs = false)
    s_rf = System(NoPotential(), U_c; N = 6, M = 16, β = 0.8, cell = Box(Periodic(9.0); dim = 2), λ = 0.5, seed = 801, cache_pairs = false)
    r_cb = Replicas(s_cb, (Displace(0.5), Reshape(4)); count = 8, executor = ex)
    r_rf = Replicas(s_rf, (Displace(0.5), Reshape(4)); count = 8, executor = ref_ex)
    thermalise!(r_cb; steps = 150, executor = ex)
    thermalise!(r_rf; steps = 3_000, executor = ref_ex)
    o_cb = (ThermodynamicEnergy(s_cb), CentroidVirialEnergy(s_cb))
    o_rf = (ThermodynamicEnergy(s_rf), CentroidVirialEnergy(s_rf))
    measure!(r_cb, o_cb; steps = 500, every = 2, executor = ex)
    measure!(r_rf, o_rf; steps = 12_000, every = 16, executor = ref_ex)
    ec_cb, ec_rf = estimate(o_cb[2]), estimate(o_rf[2])
    et_cb = estimate(o_cb[1])
    @test isfinite(ec_cb.mean)
    @test abs(ec_cb.mean - ec_rf.mean) < 4 * hypot(max(ec_cb.error, replica_error(o_cb[2])), max(ec_rf.error, replica_error(o_rf[2])))
    @test abs(ec_cb.mean - et_cb.mean) < 4 * hypot(max(ec_cb.error, replica_error(o_cb[2])), max(et_cb.error, replica_error(o_cb[1])))
    @test check_invariants(r_cb)

    # 3D PairPotentialInteraction (ShiftedForce AzizPotential)
    U_p = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 32, nangle = 12, nsquare = 6, cutoff = CutoffMode.ShiftedForce)
    s_pcb = System(NoPotential(), U_p; N = 6, M = 8, β = 0.25, cell = Box(Periodic(16.0); dim = 3), λ = 6.0596, seed = 702, cache_pairs = false)
    s_prf = System(NoPotential(), U_p; N = 6, M = 8, β = 0.25, cell = Box(Periodic(16.0); dim = 3), λ = 6.0596, seed = 802, cache_pairs = false)
    r_pcb = Replicas(s_pcb, (Displace(0.5), Reshape(3)); count = 8, executor = ex)
    r_prf = Replicas(s_prf, (Displace(0.5), Reshape(3)); count = 8, executor = ref_ex)
    thermalise!(r_pcb; steps = 150, executor = ex)
    thermalise!(r_prf; steps = 3_000, executor = ref_ex)
    o_pcb = (ThermodynamicEnergy(s_pcb), CentroidVirialEnergy(s_pcb))
    o_prf = (ThermodynamicEnergy(s_prf), CentroidVirialEnergy(s_prf))
    measure!(r_pcb, o_pcb; steps = 500, every = 2, executor = ex)
    measure!(r_prf, o_prf; steps = 12_000, every = 16, executor = ref_ex)
    epc_cb, epc_rf = estimate(o_pcb[2]), estimate(o_prf[2])
    ept_cb = estimate(o_pcb[1])
    @test isfinite(epc_cb.mean)
    @test abs(epc_cb.mean - epc_rf.mean) < 4 * hypot(max(epc_cb.error, replica_error(o_pcb[2])), max(epc_rf.error, replica_error(o_prf[2])))
    @test abs(epc_cb.mean - ept_cb.mean) < 4 * hypot(max(epc_cb.error, replica_error(o_pcb[2])), max(ept_cb.error, replica_error(o_pcb[1])))
    @test check_invariants(r_pcb)
end

@testset "CheckerboardEx(HostLoop()) ScaledInteraction(PrimitivePairInteraction)" begin
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    ref_ex = ThreadedEx()
    U_sc = ScaledInteraction(PrimitivePairInteraction(AzizPotential(); rmax = 4.5, cutoff = CutoffMode.ShiftedForce), 0.5)
    s_cb = System(NoPotential(), U_sc; N = 8, M = 6, β = 0.25, cell = Box(Periodic(19.0); dim = 3), λ = 6.0596, seed = 703, cache_pairs = false)
    s_rf = System(NoPotential(), U_sc; N = 8, M = 6, β = 0.25, cell = Box(Periodic(19.0); dim = 3), λ = 6.0596, seed = 803, cache_pairs = false)
    r_cb = Replicas(s_cb, (Displace(0.5), Reshape(2)); count = 8, executor = ex)
    r_rf = Replicas(s_rf, (Displace(0.5), Reshape(2)); count = 8, executor = ref_ex)
    thermalise!(r_cb; steps = 150, executor = ex)
    thermalise!(r_rf; steps = 3_000, executor = ref_ex)
    o_cb = (ThermodynamicEnergy(s_cb), CentroidVirialEnergy(s_cb))
    o_rf = (ThermodynamicEnergy(s_rf), CentroidVirialEnergy(s_rf))
    measure!(r_cb, o_cb; steps = 500, every = 2, executor = ex)
    measure!(r_rf, o_rf; steps = 12_000, every = 16, executor = ref_ex)
    et_cb, et_rf = estimate(o_cb[1]), estimate(o_rf[1])
    ec_cb = estimate(o_cb[2])
    @test abs(et_cb.mean - et_rf.mean) < 4 * hypot(max(et_cb.error, replica_error(o_cb[1])), max(et_rf.error, replica_error(o_rf[1])))
    @test abs(et_cb.mean - ec_cb.mean) < 4 * hypot(max(et_cb.error, replica_error(o_cb[1])), max(ec_cb.error, replica_error(o_cb[2])))
    @test check_invariants(r_cb)
end

# On a box too small for four worldline cells, or for a permutation window, the passes are
# skipped, so a fixture must be large enough: a chain with the worldline pass differs from one
# without it, and the permutation pass puts weight on cycles longer than 1.
@testset "CheckerboardEx(HostLoop()) counts k exchanges in a cell of k particles" begin
    # three particles in a cluster far narrower than a cell of a box of four cells: every permutation pass of one slice
    # finds the three in one cell and proposes three exchanges, the bead pass regrows each of the N M beads once a sweep
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 0, permute_sweeps = 1, permute_slices = 1)
    s = System(NoPotential(), NoInteraction(); N = 3, M = 4, β = 0.01, cell = Box(Periodic(400.0); dim = 1), seed = 7, initial_extent = 0.01, cache_pairs = false)
    r = Replicas(s, (Displace(1.0e-3), Reshape(2), Permute(2)); count = 1, executor = ex)
    measure!(r, (ThermodynamicEnergy(s),); steps = 10, every = 1, executor = ex)
    d, b, p = replica_moves(r, 1)
    @test attempts(b) == 3 * 4 * 10
    @test attempts(p) == 3 * 10
    @test attempts(d) == 0
end

@testset "CheckerboardEx(HostLoop()) worldline and permutation passes run and sample exactly" begin
    U_c = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    function box(; ws, ps, seed = 101)
        ex = CheckerboardEx(HostLoop(); worldline_sweeps = ws, permute_sweeps = ps)
        s = System(NoPotential(), U_c; N = 64, M = 8, β = 0.5, cell = Box(Periodic(30.0); dim = 2), seed, cache_pairs = false)
        moves = ps > 0 ? (Displace(0.4), Reshape(2), Permute(2)) : (Displace(0.4), Reshape(2))
        r = Replicas(s, moves; count = 2, executor = ex)
        thermalise!(r; steps = 40, executor = ex)
        o = (ThermodynamicEnergy(s), PermutationCycles(s))
        measure!(r, o; steps = 40, every = 2, executor = ex)
        return o, r
    end
    o_on, r_on = box(; ws = 1, ps = 1)
    o_nowl, _ = box(; ws = 0, ps = 1)
    o_noperm, _ = box(; ws = 1, ps = 0)
    @test estimate(o_on[1]).mean != estimate(o_nowl[1]).mean
    @test sum(distribution(o_on[2]).mean[2:end]) > 0
    @test sum(distribution(o_noperm[2]).mean[2:end]) == 0
    @test check_invariants(r_on)
    # the passes count in the moves they stand for: each bead once a sweep in Reshape, the worldline shifts in
    # Displace (each worldline at most once a pass) and the exchanges in Permute, over the 80 sweeps of thermalise!
    # and measure!
    for i in 1:2
        d, b, p = replica_moves(r_on, i)
        @test attempts(b) == 64 * 8 * 80
        @test 0 < attempts(d) <= 64 * 80 && attempts(p) > 0
        @test all(m -> 0 < acceptance_rate(m) < 1, (d, b, p))
    end

    # the counts go to the totals of the moves, not to their tuning windows: a thermalisation with fewer attempts of each
    # move than a tuning window holds leaves every size where the checkerboard left it
    sizes = map(move_size, replica_moves(r_on, 1))
    thermalise!(r_on; steps = 60, executor = SerialEx())
    @test map(move_size, replica_moves(r_on, 1)) == sizes

    # the passes sample the exact finite-M energy of ideal particles in a trap
    ex = CheckerboardEx(HostLoop(); worldline_sweeps = 1)
    s = System(HarmonicTrap(1.0), NoInteraction(); N = 6, M = 8, β = 1.0, cell = Box(Periodic(30.0); dim = 2), seed = 205, initial_extent = 1.5, cache_pairs = false)
    r = Replicas(s, (Displace(0.6), Reshape(4)); count = 8, executor = ex)
    thermalise!(r; steps = 300, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 1_500, every = 2, executor = ex)
    e = estimate(o[1])
    @test abs(e.mean - 6 * exact_energy_1(1.0, 8, 2)) < 4 * max(e.error, replica_error(o[1]))
end

@testset "CheckerboardEx(HostLoop()) wide-worldline Displace fallback (#408)" begin
    # Exact #408 regime: 3D He-4 Aziz with L = 19, r_cut = 4.5, where r_cut + 2 * max_radius > L / 4
    U_sc = ScaledInteraction(PrimitivePairInteraction(AzizPotential(); rmax = 4.5, cutoff = CutoffMode.ShiftedForce), 0.5)
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s = System(NoPotential(), U_sc; N = 16, M = 8, β = 0.5, cell = Box(Periodic(19.0); dim = 3), λ = 6.0596, seed = 408, cache_pairs = false)
    r = Replicas(s, (Displace(0.4), Reshape(2)); count = 2, executor = ex)
    thermalise!(r; steps = 10, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 20, every = 2, executor = ex)
    for i in 1:2
        d, b = replica_moves(r, i)
        @test attempts(d) == 16 * 30
        @test 0 < acceptance_rate(d) < 1
        @test attempts(b) == 16 * 8 * 30
    end
    @test check_invariants(r)
end

@testset "CheckerboardEx(HostLoop()) fourth-order actions and mixed interactions" begin
    # 1. Dense trapped 2D Chin(; α = 0.4) bosons with Permute dominating vs ThreadedEx:
    #    overlapping U_soft_c with τ = 0.7, λ = 2.0, and HarmonicTrap(2.0) keeps all N = 5
    #    particles within r_cut so both single-bead coupled force penalties and third-party
    #    neighbour force updates in cb_permute_force_delta are O(1).
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_soft_c = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 4.0 .* exp.(-1.6 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    ex_cb = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 0, permute_sweeps = 16, permute_slices = 2)
    ref_ex = ThreadedEx()
    s_cb = System(HarmonicTrap(2.0), U_soft_c; N = 5, M = 4, β = 2.8, cell = Box(Periodic(12.0); dim = 2), λ = 2.0, action = Chin(; α = 0.4), seed = 822, initial_extent = 0.4, cache_pairs = false)
    s_rf = System(HarmonicTrap(2.0), U_soft_c; N = 5, M = 4, β = 2.8, cell = Box(Periodic(12.0); dim = 2), λ = 2.0, action = Chin(; α = 0.4), seed = 922, initial_extent = 0.4, cache_pairs = false)
    r_cb = Replicas(s_cb, (Displace(0.6), Reshape(2), Permute(2)); count = 8, executor = ex_cb)
    r_rf = Replicas(s_rf, (Displace(0.6), Reshape(2), Permute(2)); count = 8, executor = ref_ex)
    thermalise!(r_cb; steps = 200, executor = ex_cb)
    thermalise!(r_rf; steps = 4_000, executor = ref_ex)
    o_cb = (ThermodynamicEnergy(s_cb), PermutationCycles(s_cb))
    o_rf = (ThermodynamicEnergy(s_rf), PermutationCycles(s_rf))
    measure!(r_cb, o_cb; steps = 1_500, every = 2, executor = ex_cb)
    measure!(r_rf, o_rf; steps = 24_000, every = 16, executor = ref_ex)
    et_cb, et_rf = estimate(o_cb[1]), estimate(o_rf[1])
    @test abs(et_cb.mean - et_rf.mean) < 4 * hypot(max(et_cb.error, replica_error(o_cb[1])), max(et_rf.error, replica_error(o_rf[1])))
    pc_cb, pc_rf = distribution(o_cb[2]), distribution(o_rf[2])
    @test abs(pc_cb.mean[1] - pc_rf.mean[1]) < 4 * hypot(pc_cb.error[1], pc_rf.error[1])
    @test attempts(replica_moves(r_cb, 1)[3]) > 0
    @test check_invariants(r_cb)

    # 2. Mixed InteractionSum(PrimitivePairInteraction, ContactInteraction) with Primitive
    #    and Permute: guards exact bead-term vs link-term split in cb_permute_pair_delta.
    U_trunc = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 8.0 .* exp.(-0.2 .* r_tab)); rmax = 0.8, cutoff = CutoffMode.Hard)
    U_mix = InteractionSum(U_trunc, ContactInteraction(0.5; rmax = 0.8, ngrid = 16))
    s_mcb = System(HarmonicTrap(0.6), U_mix; N = 6, M = 4, β = 2.0, cell = Box(Periodic(10.5); dim = 2), λ = 1.5, action = Primitive(), seed = 824, initial_extent = 0.8, cache_pairs = false)
    s_mrf = System(HarmonicTrap(0.6), U_mix; N = 6, M = 4, β = 2.0, cell = Box(Periodic(10.5); dim = 2), λ = 1.5, action = Primitive(), seed = 924, initial_extent = 0.8, cache_pairs = false)
    r_mcb = Replicas(s_mcb, (Displace(0.6), Reshape(2), Permute(2)); count = 8, executor = ex_cb)
    r_mrf = Replicas(s_mrf, (Displace(0.6), Reshape(2), Permute(2)); count = 8, executor = ref_ex)
    thermalise!(r_mcb; steps = 200, executor = ex_cb)
    thermalise!(r_mrf; steps = 4_000, executor = ref_ex)
    o_mcb = (ThermodynamicEnergy(s_mcb), PermutationCycles(s_mcb))
    o_mrf = (ThermodynamicEnergy(s_mrf), PermutationCycles(s_mrf))
    measure!(r_mcb, o_mcb; steps = 1_500, every = 2, executor = ex_cb)
    measure!(r_mrf, o_mrf; steps = 24_000, every = 16, executor = ref_ex)
    em_cb, em_rf = estimate(o_mcb[1]), estimate(o_mrf[1])
    @test abs(em_cb.mean - em_rf.mean) < 4 * hypot(max(em_cb.error, replica_error(o_mcb[1])), max(em_rf.error, replica_error(o_mrf[1])))
    pm_cb, pm_rf = distribution(o_mcb[2]), distribution(o_mrf[2])
    @test abs(pm_cb.mean[1] - pm_rf.mean[1]) < 4 * hypot(pm_cb.error[1], pm_rf.error[1])
    @test check_invariants(r_mcb)
end

@testset "CheckerboardEx(HostLoop()) GrandCanonical worm moves and estimators" begin
    # 1. Ideal 2D bosons vs exact analytic grand-canonical references
    M_gc, β_gc, L_gc, λ_gc, μ_gc, cap_gc = 6, 1.5, 4.0, 0.5, -0.5, 20
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s = System(NoPotential(), NoInteraction(); N = 2, M = M_gc, β = β_gc, cell = Box(Periodic(L_gc); dim = 2), λ = λ_gc, ensemble = GrandCanonical(μ_gc; capacity = cap_gc), seed = 901, cache_pairs = false)
    moves = worm_moves(s)
    r = Replicas(s, moves; count = 8, executor = ex)
    thermalise!(r; steps = 200, executor = ex)
    o = (
        ThermodynamicEnergy(s),
        ParticleNumber(s),
        Compressibility(s),
        CondensateFraction(s, moves),
        GreensFunction(s, moves; nmax = 1),
    )
    measure!(r, o; steps = 1_000, every = 2, executor = ex)

    Z_ex, E_ex = ideal_boson_ladder(k -> free_cycle(k, β_gc, L_gc, λ_gc).z^2, k -> 2 * free_cycle(k, β_gc, L_gc, λ_gc).energy, cap_gc)
    mom = grand_canonical_moments(Z_ex, E_ex, β_gc, μ_gc; V = L_gc^2)
    g0_exact = sum(mom.P[N + 1] * sum(Z_ex[N - k + 1] / Z_ex[N + 1] for k in 1:N) for N in 1:cap_gc)
    cond_exact = g0_exact / mom.N

    e_est = estimate(o[1])
    n_est = estimate(o[2])
    k_est = estimate(o[3])
    c_est = estimate(o[4])
    g_est = distribution(o[5])
    @test abs(e_est.mean - mom.energy) < 4 * max(e_est.error, replica_error(o[1]))
    @test abs(n_est.mean - mom.N) < 4 * max(n_est.error, replica_error(o[2]))
    @test abs(k_est.mean - mom.compressibility) < 4 * max(k_est.error, replica_error(o[3]))
    @test abs(c_est.mean - cond_exact) < 4 * max(c_est.error, replica_error(o[4]))
    @test abs(g_est.mean[1, 1] - g0_exact) < 4 * g_est.error[1, 1]
    for m in replica_moves(r, 1)
        @test attempts(m) > 0
    end
    @test check_invariants(r)

    # 2. Interacting trapped 2D GrandCanonical bosons with cache_pairs = true vs ThreadedEx:
    #    hard-cutoff U_gc at M = 3 keeps particles packed inside r_cut so open-worm head/tail
    #    beads (2/3 of the worm's beads) strongly overlap neighbours, exercising head/tail
    #    half-weight in cb_bead_pair_delta and cache synchronisation before worm moves.
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_gc = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 6.0 .* exp.(-0.6 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.Hard)
    ex_gc = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 0)
    ref_ex = ThreadedEx()
    s_icb = System(HarmonicTrap(2.0), U_gc; N = 3, M = 3, β = 2.4, cell = Box(Periodic(10.5); dim = 2), λ = 0.5, ensemble = GrandCanonical(10.0; capacity = 8), seed = 915, initial_extent = 0.4, cache_pairs = true)
    s_irf = System(HarmonicTrap(2.0), U_gc; N = 3, M = 3, β = 2.4, cell = Box(Periodic(10.5); dim = 2), λ = 0.5, ensemble = GrandCanonical(10.0; capacity = 8), seed = 916, initial_extent = 0.4, cache_pairs = true)
    m_icb = (Displace(0.6), Reshape(2), OpenClose(1; sector_weight = 0.5, weight = 0.25), AdvanceRecede(1; weight = 1.0), Swap(1; weight = 0.5))
    m_irf = (Displace(0.6), Reshape(2), OpenClose(1; sector_weight = 0.5, weight = 0.25), AdvanceRecede(1; weight = 1.0), Swap(1; weight = 0.5))
    r_icb = Replicas(s_icb, m_icb; count = 8, executor = ex_gc)
    r_irf = Replicas(s_irf, m_irf; count = 8, executor = ref_ex)
    thermalise!(r_icb; steps = 300, executor = ex_gc)
    thermalise!(r_irf; steps = 6_000, executor = ref_ex)
    o_icb = (ThermodynamicEnergy(s_icb), ParticleNumber(s_icb), GreensFunction(s_icb, m_icb; nmax = 1))
    o_irf = (ThermodynamicEnergy(s_irf), ParticleNumber(s_irf), GreensFunction(s_irf, m_irf; nmax = 1))
    measure!(r_icb, o_icb; steps = 1_500, every = 10, executor = ex_gc)
    measure!(r_irf, o_irf; steps = 30_000, every = 20, executor = ref_ex)
    ec, er = estimate(o_icb[1]), estimate(o_irf[1])
    @test abs(ec.mean - er.mean) < 4 * hypot(max(ec.error, replica_error(o_icb[1])), max(er.error, replica_error(o_irf[1])))
    nc, nr = estimate(o_icb[2]), estimate(o_irf[2])
    @test abs(nc.mean - nr.mean) <= 4 * hypot(max(nc.error, replica_error(o_icb[2])), max(nr.error, replica_error(o_irf[2]))) + 1.0e-12
    gc_est, gr_est = distribution(o_icb[3]), distribution(o_irf[3])
    @test abs(gc_est.mean[1, 1] - gr_est.mean[1, 1]) < 4 * hypot(gc_est.error[1, 1], gr_est.error[1, 1])
    @test check_invariants(r_icb)

    # 3. Canonical ensemble + worm_moves(s) with an interaction vs SerialEx():
    #    verifies open-worm head/tail and absent-bead handling works on Canonical() too,
    #    not only GrandCanonical().
    s_cw_cb = System(NoPotential(), U_gc; N = 4, M = 4, β = 1.6, cell = Box(Periodic(5.5); dim = 2), λ = 0.5, seed = 931, cache_pairs = false)
    s_cw_rf = System(NoPotential(), U_gc; N = 4, M = 4, β = 1.6, cell = Box(Periodic(5.5); dim = 2), λ = 0.5, seed = 932, cache_pairs = false)
    m_cw_cb = (Displace(0.6), Reshape(2), OpenClose(2; sector_weight = 0.5, weight = 0.25), AdvanceRecede(2; weight = 1.0), Swap(2; weight = 0.5))
    m_cw_rf = (Displace(0.6), Reshape(2), OpenClose(2; sector_weight = 0.5, weight = 0.25), AdvanceRecede(2; weight = 1.0), Swap(2; weight = 0.5))
    r_cw_cb = Replicas(s_cw_cb, m_cw_cb; count = 8, executor = ex_gc)
    r_cw_rf = Replicas(s_cw_rf, m_cw_rf; count = 8, executor = SerialEx())
    thermalise!(r_cw_cb; steps = 250, executor = ex_gc)
    thermalise!(r_cw_rf; steps = 5_000, executor = SerialEx())
    o_cw_cb = (ThermodynamicEnergy(s_cw_cb), GreensFunction(s_cw_cb, m_cw_cb; nmax = 1))
    o_cw_rf = (ThermodynamicEnergy(s_cw_rf), GreensFunction(s_cw_rf, m_cw_rf; nmax = 1))
    measure!(r_cw_cb, o_cw_cb; steps = 1_200, every = 2, executor = ex_gc)
    measure!(r_cw_rf, o_cw_rf; steps = 24_000, every = 16, executor = SerialEx())
    ecw_cb, ecw_rf = estimate(o_cw_cb[1]), estimate(o_cw_rf[1])
    @test abs(ecw_cb.mean - ecw_rf.mean) < 4 * hypot(max(ecw_cb.error, replica_error(o_cw_cb[1])), max(ecw_rf.error, replica_error(o_cw_rf[1])))
    gcw_cb, gcw_rf = distribution(o_cw_cb[2]), distribution(o_cw_rf[2])
    @test abs(gcw_cb.mean[1, 1] - gcw_rf.mean[1, 1]) < 4 * hypot(gcw_cb.error[1, 1], gcw_rf.error[1, 1])
    @test check_invariants(r_cw_cb)
end

@testset "CheckerboardEx(HostLoop()) cell-parallel and fallback MultiTryDisplace (#353)" begin
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 3.0 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
    ref_ex = ThreadedEx()

    # 1. Cell-parallel narrow mode (wl_mode == 1) with MultiTryDisplace dominating:
    #    L = 12.0, r_cut = 1.0, β = 0.6, M = 4 keeps r_cut + 2 * max_radius < L / 4 = 3.0.
    ex_mt = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 6)
    s_cb = System(HarmonicTrap(1.5), U_soft; N = 6, M = 4, β = 0.6, cell = Box(Periodic(12.0); dim = 2), seed = 1001, initial_extent = 1.2, cache_pairs = false)
    s_rf = System(HarmonicTrap(1.5), U_soft; N = 6, M = 4, β = 0.6, cell = Box(Periodic(12.0); dim = 2), seed = 1101, initial_extent = 1.2, cache_pairs = false)
    r_cb = Replicas(s_cb, (MultiTryDisplace(0.8; trials = 4), Reshape(2)); count = 8, executor = ex_mt)
    r_rf = Replicas(s_rf, (MultiTryDisplace(0.8; trials = 4), Reshape(2)); count = 8, executor = ref_ex)
    thermalise!(r_cb; steps = 150, executor = ex_mt)
    thermalise!(r_rf; steps = 3_000, executor = ref_ex)
    o_cb = (ThermodynamicEnergy(s_cb), Density(s_cb; nbins = 16))
    o_rf = (ThermodynamicEnergy(s_rf), Density(s_rf; nbins = 16))
    measure!(r_cb, o_cb; steps = 800, every = 2, executor = ex_mt)
    measure!(r_rf, o_rf; steps = 16_000, every = 16, executor = ref_ex)
    ec, er = estimate(o_cb[1]), estimate(o_rf[1])
    @test abs(ec.mean - er.mean) < 4 * hypot(max(ec.error, replica_error(o_cb[1])), max(er.error, replica_error(o_rf[1])))
    mt_m, rs_m = replica_moves(r_cb, 1)
    @test attempts(mt_m) == 6 * 6 * (150 + 800)
    @test 0 < acceptance_rate(mt_m) < 1
    @test attempts(rs_m) == 6 * 4 * (150 + 800)
    @test check_invariants(r_cb)

    # 2. Coupled fourth-order Chin fallback mode (wl_mode == 0) with MultiTryDisplace dominating
    ex_mt4 = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 4)
    s_c4 = System(HarmonicTrap(1.5), U_soft; N = 4, M = 4, β = 1.2, cell = Box(Periodic(10.0); dim = 2), action = Chin(; α = 0.4), seed = 1002, initial_extent = 1.0, cache_pairs = false)
    s_r4 = System(HarmonicTrap(1.5), U_soft; N = 4, M = 4, β = 1.2, cell = Box(Periodic(10.0); dim = 2), action = Chin(; α = 0.4), seed = 1102, initial_extent = 1.0, cache_pairs = false)
    r_c4 = Replicas(s_c4, (MultiTryDisplace(0.8; trials = 4), Reshape(2)); count = 8, executor = ex_mt4)
    r_r4 = Replicas(s_r4, (MultiTryDisplace(0.8; trials = 4), Reshape(2)); count = 8, executor = ref_ex)
    thermalise!(r_c4; steps = 150, executor = ex_mt4)
    thermalise!(r_r4; steps = 3_000, executor = ref_ex)
    o_c4 = (ThermodynamicEnergy(s_c4),)
    o_r4 = (ThermodynamicEnergy(s_r4),)
    measure!(r_c4, o_c4; steps = 800, every = 2, executor = ex_mt4)
    measure!(r_r4, o_r4; steps = 16_000, every = 16, executor = ref_ex)
    e4c, e4r = estimate(o_c4[1]), estimate(o_r4[1])
    @test abs(e4c.mean - e4r.mean) < 4 * hypot(max(e4c.error, replica_error(o_c4[1])), max(e4r.error, replica_error(o_r4[1])))
    mt4_m = replica_moves(r_c4, 1)[1]
    @test attempts(mt4_m) == 4 * 4 * (150 + 800)
    @test 0 < acceptance_rate(mt4_m) < 1
    @test check_invariants(r_c4)

    # 3. Adaptive step tuning during thermalise! and frozen during measure!, plus observer invariance (#413)
    ex_t = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s_t1 = System(HarmonicTrap(1.0), NoInteraction(); N = 8, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1003, initial_extent = 1.5, cache_pairs = false)
    s_t2 = System(HarmonicTrap(1.0), NoInteraction(); N = 8, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1003, initial_extent = 1.5, cache_pairs = false)
    r_t1 = Replicas(s_t1, (MultiTryDisplace(0.01; trials = 4), Reshape(2)); count = 2, executor = ex_t)
    r_t2 = Replicas(s_t2, (MultiTryDisplace(0.01; trials = 4), Reshape(2)); count = 2, executor = ex_t)
    thermalise!(r_t1; steps = 60, executor = ex_t)
    step_after_therm = move_size(replica_moves(r_t1, 1)[1])
    @test step_after_therm > 0.01
    measure!(r_t1, (ThermodynamicEnergy(s_t1),); steps = 30, every = 2, executor = ex_t)
    @test move_size(replica_moves(r_t1, 1)[1]) == step_after_therm
    # Frozen during measure! without thermalise!
    measure!(r_t2, (ThermodynamicEnergy(s_t2),); steps = 60, every = 60, executor = ex_t)
    @test move_size(replica_moves(r_t2, 1)[1]) == 0.01
    # Observer-stream invariance: adding observables does not alter the chain trajectory
    r_inv1 = Replicas(deepcopy(s_t1), (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 2, executor = ex_t)
    r_inv2 = Replicas(deepcopy(s_t1), (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 2, executor = ex_t)
    measure!(r_inv1, (ThermodynamicEnergy(s_t1),); steps = 20, every = 2, executor = ex_t)
    measure!(r_inv2, (ThermodynamicEnergy(s_t1), Density(s_t1; nbins = 8)); steps = 20, every = 2, executor = ex_t)
    @test positions(r_inv1[1]) == positions(r_inv2[1])
    @test positions(r_inv1[2]) == positions(r_inv2[2])

    # 4. Tempering and anneal! with MultiTryDisplace on CheckerboardEx
    s_ta = System(NoPotential(), U_soft; N = 4, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 2), seed = 1004, cache_pairs = false)
    s_tb = System(NoPotential(), U_soft; N = 4, M = 4, β = 0.8, cell = Box(Periodic(10.0); dim = 2), seed = 1005, cache_pairs = false)
    t_mt = Tempering([s_ta, s_tb], (MultiTryDisplace(0.5; trials = 3), Reshape(2)))
    thermalise!(t_mt; steps = 16, swap_every = 4, executor = ex_t)
    @test check_invariants(s_ta) && check_invariants(s_tb)
    r_an = Replicas(s_ta, (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 4, executor = ex_t)
    res_an = anneal!(r_an, [0.5, 0.7, 0.9]; steps_per_stage = 4, thermalise_initial = 4, executor = ex_t, interaction = U_soft)
    @test isfinite(res_an.log_Z_ratio) && check_invariants(r_an)
end

@testset "CheckerboardEx(HostLoop()) cell-parallel and fallback EventChainDisplace (#353)" begin
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 3.0 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
    ref_ex = ThreadedEx()

    # 1. Cell-parallel narrow mode (wl_mode == 1) with EventChainDisplace dominating + Permute:
    #    exercises cell-wall reflection, external-potential reflection, same-cell 1-cycle pair
    #    lifting, and frozen-neighbour + multi-particle-cycle reflection simultaneously.
    ex_ec = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 6, permute_sweeps = 1, permute_slices = 2)
    s_cb = System(HarmonicTrap(1.0), U_soft; N = 6, M = 4, β = 0.8, cell = Box(Periodic(12.0); dim = 2), seed = 1011, initial_extent = 1.2, cache_pairs = false)
    s_rf = System(HarmonicTrap(1.0), U_soft; N = 6, M = 4, β = 0.8, cell = Box(Periodic(12.0); dim = 2), seed = 1111, initial_extent = 1.2, cache_pairs = false)
    r_cb = Replicas(s_cb, (EventChainDisplace(1.2), Reshape(2), Permute(2)); count = 8, executor = ex_ec)
    r_rf = Replicas(s_rf, (EventChainDisplace(1.2), Reshape(2), Permute(2)); count = 8, executor = ref_ex)
    thermalise!(r_cb; steps = 150, executor = ex_ec)
    thermalise!(r_rf; steps = 3_000, executor = ref_ex)
    o_cb = (ThermodynamicEnergy(s_cb), PermutationCycles(s_cb))
    o_rf = (ThermodynamicEnergy(s_rf), PermutationCycles(s_rf))
    measure!(r_cb, o_cb; steps = 800, every = 2, executor = ex_ec)
    measure!(r_rf, o_rf; steps = 16_000, every = 16, executor = ref_ex)
    ec, er = estimate(o_cb[1]), estimate(o_rf[1])
    @test abs(ec.mean - er.mean) < 4 * hypot(max(ec.error, replica_error(o_cb[1])), max(er.error, replica_error(o_rf[1])))
    pc_cb, pc_rf = distribution(o_cb[2]), distribution(o_rf[2])
    @test abs(pc_cb.mean[1] - pc_rf.mean[1]) < 4 * hypot(pc_cb.error[1], pc_rf.error[1])
    ec_m, rs_m, pm_m = replica_moves(r_cb, 1)
    @test attempts(ec_m) > 0 && acceptance_rate(ec_m) == 1.0
    @test attempts(rs_m) == 6 * 4 * (150 + 800) && attempts(pm_m) > 0
    @test check_invariants(r_cb)

    # 2. Wide-worldline fallback mode (wl_mode == 0) with EventChainDisplace dominating:
    #    L = 6.0, rmax = 1.2, λ = 1.5, β = 1.6 makes r_cut + 2 * max_radius > L / 4 = 1.5.
    U_wide = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.0 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    ex_ec_fb = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 4)
    s_wcb = System(NoPotential(), U_wide; N = 4, M = 4, β = 1.6, cell = Box(Periodic(6.0); dim = 2), λ = 1.5, seed = 1012, cache_pairs = false)
    s_wrf = System(NoPotential(), U_wide; N = 4, M = 4, β = 1.6, cell = Box(Periodic(6.0); dim = 2), λ = 1.5, seed = 1112, cache_pairs = false)
    r_wcb = Replicas(s_wcb, (EventChainDisplace(1.0), Reshape(2)); count = 8, executor = ex_ec_fb)
    r_wrf = Replicas(s_wrf, (EventChainDisplace(1.0), Reshape(2)); count = 8, executor = ref_ex)
    thermalise!(r_wcb; steps = 150, executor = ex_ec_fb)
    thermalise!(r_wrf; steps = 3_000, executor = ref_ex)
    o_wcb = (ThermodynamicEnergy(s_wcb),)
    o_wrf = (ThermodynamicEnergy(s_wrf),)
    measure!(r_wcb, o_wcb; steps = 800, every = 2, executor = ex_ec_fb)
    measure!(r_wrf, o_wrf; steps = 16_000, every = 16, executor = ref_ex)
    ewc, ewr = estimate(o_wcb[1]), estimate(o_wrf[1])
    @test abs(ewc.mean - ewr.mean) < 4 * hypot(max(ewc.error, replica_error(o_wcb[1])), max(ewr.error, replica_error(o_wrf[1])))
    ec_fb_m = replica_moves(r_wcb, 1)[1]
    @test attempts(ec_fb_m) == 4 * 4 * (150 + 800) && acceptance_rate(ec_fb_m) == 1.0
    @test check_invariants(r_wcb)

    # 3. Observer-stream invariance (#413) + Tempering and anneal! with EventChainDisplace
    ex_t = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    s_inv = System(HarmonicTrap(1.0), U_soft; N = 4, M = 4, β = 0.6, cell = Box(Periodic(12.0); dim = 2), seed = 1013, initial_extent = 1.0, cache_pairs = false)
    r_inv1 = Replicas(deepcopy(s_inv), (EventChainDisplace(0.8), Reshape(2)); count = 2, executor = ex_t)
    r_inv2 = Replicas(deepcopy(s_inv), (EventChainDisplace(0.8), Reshape(2)); count = 2, executor = ex_t)
    measure!(r_inv1, (ThermodynamicEnergy(s_inv),); steps = 20, every = 2, executor = ex_t)
    measure!(r_inv2, (ThermodynamicEnergy(s_inv), Density(s_inv; nbins = 8)); steps = 20, every = 2, executor = ex_t)
    @test positions(r_inv1[1]) == positions(r_inv2[1])
    @test positions(r_inv1[2]) == positions(r_inv2[2])

    s_ta = System(NoPotential(), U_soft; N = 4, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 2), seed = 1014, cache_pairs = false)
    s_tb = System(NoPotential(), U_soft; N = 4, M = 4, β = 0.8, cell = Box(Periodic(10.0); dim = 2), seed = 1015, cache_pairs = false)
    t_ec = Tempering([s_ta, s_tb], (EventChainDisplace(0.8), Reshape(2)))
    thermalise!(t_ec; steps = 16, swap_every = 4, executor = ex_t)
    @test check_invariants(s_ta) && check_invariants(s_tb)
    r_an = Replicas(s_ta, (EventChainDisplace(0.8), Reshape(2)); count = 4, executor = ex_t)
    res_an = anneal!(r_an, [0.5, 0.7, 0.9]; steps_per_stage = 4, thermalise_initial = 4, executor = ex_t, interaction = U_soft)
    @test isfinite(res_an.log_Z_ratio) && check_invariants(r_an)

    # 4. Fourth-order Chin action (both uncoupled and coupled) routes EventChainDisplace through
    #    the per-chain fallback path cleanly with exact finite-M stationarity against SerialEx()
    ex_ec4 = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 4)
    for (U_case, seed_cb, seed_rf) in ((NoInteraction(), 1021, 1121), (U_soft, 1022, 1122))
        s_4cb = System(HarmonicTrap(1.5), U_case; N = 4, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), action = Chin(; α = 0.4), seed = seed_cb, initial_extent = 1.0, cache_pairs = false)
        s_4rf = System(HarmonicTrap(1.5), U_case; N = 4, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), action = Chin(; α = 0.4), seed = seed_rf, initial_extent = 1.0, cache_pairs = false)
        r_4cb = Replicas(s_4cb, (EventChainDisplace(0.8), Reshape(2)); count = 8, executor = ex_ec4)
        r_4rf = Replicas(s_4rf, (EventChainDisplace(0.8), Reshape(2)); count = 8, executor = SerialEx())
        thermalise!(r_4cb; steps = 150, executor = ex_ec4)
        thermalise!(r_4rf; steps = 3_000, executor = SerialEx())
        o_4cb = (ThermodynamicEnergy(s_4cb),)
        o_4rf = (ThermodynamicEnergy(s_4rf),)
        measure!(r_4cb, o_4cb; steps = 800, every = 2, executor = ex_ec4)
        measure!(r_4rf, o_4rf; steps = 16_000, every = 16, executor = SerialEx())
        e4c, e4r = estimate(o_4cb[1]), estimate(o_4rf[1])
        @test abs(e4c.mean - e4r.mean) < 4 * hypot(max(e4c.error, replica_error(o_4cb[1])), max(e4r.error, replica_error(o_4rf[1])))
        ec4_m = replica_moves(r_4cb, 1)[1]
        @test attempts(ec4_m) == 4 * 4 * (150 + 800) && acceptance_rate(ec4_m) == 1.0
        @test check_invariants(r_4cb)
    end
end

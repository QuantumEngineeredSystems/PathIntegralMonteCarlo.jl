# Checkerboard spatial domain decomposition (`CheckerboardEx`): boundary validation, and exact numerical agreement
# between `HostLoop` and `KernelAbstractions.CPU()` with invariants, in 2D and 3D across ContactInteraction,
# HardCorePotential and bulk He-4 AzizPotential, on cubes and on a rectangular box. The other worldline moves, actions
# and ensembles are in checkerboard_moves.jl, open cells in checkerboard_cells.jl, the exact finite-M statistics in checkerboard_exact.jl.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: HostLoop, check_invariants, replica_moves

@testset "CheckerboardEx argument and boundary validation" begin
    for bad in (-2, -1, 1, 2, 3, 5, 7)
        @test_throws ArgumentError CheckerboardEx(HostLoop(); ncells = bad)
        @test_throws ArgumentError CheckerboardEx(KernelAbstractions.CPU(); ncells = bad)
    end
    @test_throws ArgumentError CheckerboardEx(HostLoop(); worldline_sweeps = -1)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); permute_sweeps = -1)
    @test_throws ArgumentError CheckerboardEx(HostLoop(); permute_slices = -1)

    for good in (0, 4, 6, 8, 16)
        @test CheckerboardEx(HostLoop(); ncells = good) isa CheckerboardEx
        @test CheckerboardEx(KernelAbstractions.CPU(); ncells = good) isa CheckerboardEx
    end
    @test CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2) isa CheckerboardEx

    ex = CheckerboardEx(KernelAbstractions.CPU())

    # Infinite-range interaction is rejected
    s_harm = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 1, cache_pairs = false)
    r_harm = Replicas(s_harm, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "finite-range interaction" thermalise!(r_harm; steps = 2, executor = ex)

    # Coupled fourth-order actions enforce L > 8 * r_cut on KernelAbstractions.CPU()
    U_c = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_prim = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.5 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    s_ti_small = System(NoPotential(), U_prim; N = 4, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed = 2, cache_pairs = false)
    r_ti_small = Replicas(s_ti_small, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "too small for checkerboard" thermalise!(r_ti_small; steps = 2, executor = ex)

    # A tuple that is not what the checkerboard runs is rejected, and the tuples it runs are accepted
    s_mv = System(NoPotential(), U_c; N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 4, cache_pairs = false)
    bosons = CheckerboardEx(KernelAbstractions.CPU(); permute_sweeps = 1, permute_slices = 2)
    no_wl = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 0)
    for (moves, executor, msg) in (
            ((Displace(0.5), Reshape(2), Wind()), ex, "accepts only"),
            ((Displace(0.5), MultiTryDisplace(0.5; trials = 2), Reshape(2)), ex, "exactly one worldline move"),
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
        )
        s_acc = System(NoPotential(), U_c; N = 4, M = 6, β = 0.5, cell = Box(Periodic(16.0); dim = 2), seed = 4, cache_pairs = false)
        r_acc = Replicas(s_acc, moves; count = 1, executor)
        thermalise!(r_acc; steps = 3, executor)
        @test check_invariants(r_acc)
    end

    # GrandCanonical with worm moves is accepted on KernelAbstractions.CPU()
    s_gc = System(NoPotential(), NoInteraction(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), ensemble = GrandCanonical(-0.5; capacity = 12), seed = 3, cache_pairs = false)
    r_gc = Replicas(s_gc, worm_moves(s_gc); count = 1, executor = ex)
    thermalise!(r_gc; steps = 3, executor = ex)
    @test check_invariants(r_gc)

    # Box too small for 4 cells of width > r_cut
    s_small = System(NoPotential(), U_c; N = 4, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 4, cache_pairs = false)
    r_small = Replicas(s_small, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "too small for checkerboard" thermalise!(r_small; steps = 2, executor = ex)

    # Explicit ncells too fine (L / ncells <= r_cut)
    s_ok = System(NoPotential(), U_c; N = 8, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 5, cache_pairs = false)
    r_ok = Replicas(s_ok, (Displace(0.5), Reshape(2)); count = 1, executor = ex)
    @test_throws "must exceed interaction cutoff" thermalise!(r_ok; steps = 2, executor = CheckerboardEx(KernelAbstractions.CPU(); ncells = 10))

    # Explicit permute_slices >= M is rejected
    r_bos = Replicas(s_ok, (Displace(0.5), Reshape(2), Permute(2)); count = 1, executor = CheckerboardEx(KernelAbstractions.CPU(); permute_sweeps = 1, permute_slices = 2))
    @test_throws "permute_slices must be at most" thermalise!(r_bos; steps = 2, executor = CheckerboardEx(KernelAbstractions.CPU(); permute_sweeps = 1, permute_slices = 6))
end

@testset "CheckerboardEx HostLoop matches KernelAbstractions.CPU()" begin
    for ws in (0, 1)
        host_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = ws)
        ka_ex = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = ws)

        # 1. 2D ContactInteraction
        U_c = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
        s_h = System(NoPotential(), U_c; N = 16, M = 8, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 101 + ws, cache_pairs = false)
        s_k = System(NoPotential(), U_c; N = 16, M = 8, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 101 + ws, cache_pairs = false)
        r_h = Replicas(s_h, (Displace(0.4), Reshape(2)); count = 2, executor = host_ex)
        r_k = Replicas(s_k, (Displace(0.4), Reshape(2)); count = 2, executor = ka_ex)
        thermalise!(r_h; steps = 10, executor = host_ex)
        thermalise!(r_k; steps = 10, executor = ka_ex)
        o_h = (ThermodynamicEnergy(s_h), PairCorrelation(s_h; rmax = 4.0, nbins = 20), DensityITCF(s_h; nmax = 2), DensityITCF(s_h, MomentumGrid(); nmax = 1))
        o_k = (ThermodynamicEnergy(s_k), PairCorrelation(s_k; rmax = 4.0, nbins = 20), DensityITCF(s_k; nmax = 2), DensityITCF(s_k, MomentumGrid(); nmax = 1))
        measure!(r_h, o_h; steps = 20, every = 2, executor = host_ex)
        measure!(r_k, o_k; steps = 20, every = 2, executor = ka_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_k[1]).mean; rtol = 1.0e-12)
        @test isapprox(distribution(o_h[2]).mean, distribution(o_k[2]).mean; rtol = 1.0e-12)
        @test isapprox(distribution(o_h[3]).mean, distribution(o_k[3]).mean; rtol = 1.0e-12)
        @test isapprox(distribution(o_h[4]).mean, distribution(o_k[4]).mean; rtol = 1.0e-12)
        @test check_invariants(r_h)
        @test check_invariants(r_k)
    end

    # 2. 3D HardCorePotential (-Inf rejection)
    host_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    ka_ex = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1)
    U_hc = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.0, ngrid = 16)
    s_h = System(NoPotential(), U_hc; N = 12, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 103, cache_pairs = false)
    s_k = System(NoPotential(), U_hc; N = 12, M = 6, β = 0.5, cell = Box(Periodic(6.0); dim = 3), seed = 103, cache_pairs = false)
    r_h = Replicas(s_h, (Displace(0.3), Reshape(2)); count = 2, executor = host_ex)
    r_k = Replicas(s_k, (Displace(0.3), Reshape(2)); count = 2, executor = ka_ex)
    thermalise!(r_h; steps = 10, executor = host_ex)
    thermalise!(r_k; steps = 10, executor = ka_ex)
    o_h = (ThermodynamicEnergy(s_h),)
    o_k = (ThermodynamicEnergy(s_k),)
    measure!(r_h, o_h; steps = 20, every = 2, executor = host_ex)
    measure!(r_k, o_k; steps = 20, every = 2, executor = ka_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_k[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_k)

    # 3. 3D AzizPotential with PrimitivePairInteraction (CutoffMode.ShiftedForce)
    U_az = PrimitivePairInteraction(AzizPotential(); rmax = 4.5, cutoff = CutoffMode.ShiftedForce)
    s_ah = System(NoPotential(), U_az; N = 16, M = 6, β = 0.25, cell = Box(Periodic(20.0); dim = 3), λ = 6.0596, seed = 104, cache_pairs = false)
    s_ak = System(NoPotential(), U_az; N = 16, M = 6, β = 0.25, cell = Box(Periodic(20.0); dim = 3), λ = 6.0596, seed = 104, cache_pairs = false)
    r_ah = Replicas(s_ah, (Displace(0.4), Reshape(2)); count = 2, executor = host_ex)
    r_ak = Replicas(s_ak, (Displace(0.4), Reshape(2)); count = 2, executor = ka_ex)
    thermalise!(r_ah; steps = 10, executor = host_ex)
    thermalise!(r_ak; steps = 10, executor = ka_ex)
    o_ah = (ThermodynamicEnergy(s_ah),)
    o_ak = (ThermodynamicEnergy(s_ak),)
    measure!(r_ah, o_ah; steps = 20, every = 2, executor = host_ex)
    measure!(r_ak, o_ak; steps = 20, every = 2, executor = ka_ex)
    @test isapprox(estimate(o_ah[1]).mean, estimate(o_ak[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ak)

    # 4. Odd M = 5 (3-group time-slice scheduling)
    U_odd = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    s_ch = System(NoPotential(), U_odd; N = 12, M = 5, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 105, cache_pairs = false)
    s_ck = System(NoPotential(), U_odd; N = 12, M = 5, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 105, cache_pairs = false)
    r_ch = Replicas(s_ch, (Displace(0.5), Reshape(2)); count = 2, executor = host_ex)
    r_ck = Replicas(s_ck, (Displace(0.5), Reshape(2)); count = 2, executor = ka_ex)
    thermalise!(r_ch; steps = 10, executor = host_ex)
    thermalise!(r_ck; steps = 10, executor = ka_ex)
    o_ch = (ThermodynamicEnergy(s_ch),)
    o_ck = (ThermodynamicEnergy(s_ck),)
    measure!(r_ch, o_ch; steps = 20, every = 2, executor = host_ex)
    measure!(r_ck, o_ck; steps = 20, every = 2, executor = ka_ex)
    @test isapprox(estimate(o_ch[1]).mean, estimate(o_ck[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ck)

    # 5. Bosonic permutations (m = 1 and m = 3) + all parallel observables, on a cube and on a rectangular box whose
    #    axes hold different numbers of cells
    cube, rectangular = Box(Periodic(20.0); dim = 3), Box(Periodic(20.0), Periodic(24.0), Periodic(30.0))
    for (pm, cell, ncells, seed) in ((1, cube, 4, 111), (3, cube, 4, 113), (2, rectangular, 0, 112))
        h_bos = CheckerboardEx(HostLoop(); ncells, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = pm)
        k_bos = CheckerboardEx(KernelAbstractions.CPU(); ncells, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = pm)
        U_az2 = PrimitivePairInteraction(AzizPotential(); rmax = 4.5, cutoff = CutoffMode.ShiftedForce)
        s_bh = System(NoPotential(), U_az2; N = 16, M = 8, β = 0.4, cell, λ = 6.0596, seed, cache_pairs = false)
        s_bk = System(NoPotential(), U_az2; N = 16, M = 8, β = 0.4, cell, λ = 6.0596, seed, cache_pairs = false)
        r_bh = Replicas(s_bh, (Displace(0.4), Reshape(3), Permute(3)); count = 2, executor = h_bos)
        r_bk = Replicas(s_bk, (Displace(0.4), Reshape(3), Permute(3)); count = 2, executor = k_bos)
        thermalise!(r_bh; steps = 15, executor = h_bos)
        thermalise!(r_bk; steps = 15, executor = k_bos)
        o_bh = (
            ThermodynamicEnergy(s_bh),
            CentroidVirialEnergy(s_bh),
            WindingSuperfluidFraction(s_bh),
            WindingNumber(s_bh; wmax = 3),
            PairCorrelation(s_bh; rmax = 8.0, nbins = 20),
            DensityITCF(s_bh; nmax = 1),
            WindingNumber(s_bh; axis = 1),
            WindingNumber(s_bh; axis = 2),
            WindingSuperfluidFraction(s_bh; axis = 1),
        )
        o_bk = (
            ThermodynamicEnergy(s_bk),
            CentroidVirialEnergy(s_bk),
            WindingSuperfluidFraction(s_bk),
            WindingNumber(s_bk; wmax = 3),
            PairCorrelation(s_bk; rmax = 8.0, nbins = 20),
            DensityITCF(s_bk; nmax = 1),
            WindingNumber(s_bk; axis = 1),
            WindingNumber(s_bk; axis = 2),
            WindingSuperfluidFraction(s_bk; axis = 1),
        )
        measure!(r_bh, o_bh; steps = 30, every = 2, executor = h_bos)
        measure!(r_bk, o_bk; steps = 30, every = 2, executor = k_bos)
        @test isapprox(estimate(o_bh[1]).mean, estimate(o_bk[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_bh[2]).mean, estimate(o_bk[2]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_bh[3]).mean, estimate(o_bk[3]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(estimate(o_bh[4]).mean, estimate(o_bk[4]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(distribution(o_bh[5]).mean, distribution(o_bk[5]).mean; rtol = 1.0e-12)
        @test isapprox(distribution(o_bh[6]).mean, distribution(o_bk[6]).mean; rtol = 1.0e-12)
        for i in 7:9
            @test isapprox(estimate(o_bh[i]).mean, estimate(o_bk[i]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        end
        # the passes count the same attempts and acceptances in the moves on both backends: each bead once a sweep,
        # exchanges, and whole-cycle Displace fallback on wide worldlines (#408)
        for i in 1:2
            @test map(attempts, replica_moves(r_bh, i)) == map(attempts, replica_moves(r_bk, i))
            @test map(acceptance_rate, replica_moves(r_bh, i)) == map(acceptance_rate, replica_moves(r_bk, i))
            @test attempts(replica_moves(r_bk, i)[1]) == 16 * 45
            @test attempts(replica_moves(r_bk, i)[2]) == 16 * 8 * 45 && attempts(replica_moves(r_bk, i)[3]) > 0
        end
        @test check_invariants(r_bh)
        @test check_invariants(r_bk)
    end
end

# The other fixtures fit too few cells for the worldline pass (and, in 3D, the permutation pass).
# On these boxes both run, and a chain without them differs.
@testset "CheckerboardEx HostLoop matches KernelAbstractions.CPU() with the worldline and permutation passes running" begin
    cases = (
        (ContactInteraction(0.5; rmax = 1.2, ngrid = 16), (N = 64, M = 8, β = 0.5, cell = Box(Periodic(30.0); dim = 2), seed = 101)),
        (PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.0, ngrid = 16), (N = 64, M = 8, β = 0.3, cell = Box(Periodic(16.0); dim = 3), seed = 103)),
    )
    for (U, kw) in cases
        energies = Float64[]
        for (backend, ws, ps) in ((HostLoop(), 1, 1), (KernelAbstractions.CPU(), 1, 1), (HostLoop(), 0, 1), (HostLoop(), 1, 0))
            ex = CheckerboardEx(backend; worldline_sweeps = ws, permute_sweeps = ps)
            s = System(NoPotential(), U; kw..., cache_pairs = false)
            moves = ps > 0 ? (Displace(0.4), Reshape(2), Permute(2)) : (Displace(0.4), Reshape(2))
            r = Replicas(s, moves; count = 2, executor = ex)
            thermalise!(r; steps = 40, executor = ex)
            o = (ThermodynamicEnergy(s),)
            measure!(r, o; steps = 20, every = 2, executor = ex)
            @test check_invariants(r)
            push!(energies, estimate(o[1]).mean)
        end
        @test isapprox(energies[1], energies[2]; rtol = 1.0e-12)
        @test energies[1] != energies[3]
        @test energies[1] != energies[4]
    end
end

using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo:
    Solo, CellPath, PhiloxStream, HistogramAccumulator, BinningAccumulator,
    add_numerator!, add_denominator!, end_sample!, jackknife, pool!,
    log_weight, log_weight_ratio, log_weight_difference, copy_configuration!,
    prepare_interaction, check_invariants, near_worldlines, worm_state,
    propose!, accept!, reject!, is_possible, log_acceptance,
    pair_action, pair_action_derivative, pair_action_mixed_derivative,
    pair_action_derivative_and_gradients_parameter_derivative, pair_action_virial_parameter_derivative,
    pair_value_and_gradient_vec, has_gradient, has_hessian,
    has_vector_gradient_parameter_derivative, repulsion_order,
    pair_event_distance, external_event_distance, force_event_distance,
    thinning_step, thinning_rate, force_thinning_step, force_thinning_rate

@testset "B1: Sector.G slice-1 worm-head hard-core pruning" begin
    U = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.0, ngrid = 16)
    for cell_path in (CellPath.Scan, CellPath.Cells), cache_pairs in (true, false)
        s = System(NoPotential(), U; N = 3, M = 4, β = 0.4, cell = Box(Periodic(12.0); dim = 2), λ = 0.5, seed = 17, cache_pairs, cell_path)
        oc = OpenClose(3; sector_weight = 1.0)
        moves = (Displace(0.4), Reshape(3), oc, AdvanceRecede(2), Swap(3))
        # Reach an open configuration with worm head on slice 1 and prev[head] != head.
        reached = false
        for _ in 1:50_000
            if sector(s) == Sector.G
                ws = worm_state(s)
                perm = permutation(s)
                if ws.slice == 1 && perm[ws.head] != ws.head
                    reached = true
                    break
                end
            end
            thermalise!(s, moves; steps = 1)
        end
        @test reached
        @test check_invariants(s)

        # Place prev[head] far away (-4.0, 0.0), head at (0.0, 0.0), and the remaining particle
        # at (0.45, 0.0): outside core 0.3 of head, within Displace reach, far beyond rmax = 1.0
        # from prev[head].
        ws = worm_state(s)
        h = ws.head
        perm = permutation(s)
        ph = findfirst(p -> perm[p] == h, 1:nparticles(s))
        other = only(setdiff(1:nparticles(s), (h, ph)))
        tmp = deepcopy(s)
        r_raw = parent(positions(tmp))
        for j in 1:nslices(s)
            r_raw[1, j, ph] = -4.0
            r_raw[2, j, ph] = 0.0
            r_raw[1, j, h] = 0.0
            r_raw[2, j, h] = 0.0
            r_raw[1, j, other] = 0.45
            r_raw[2, j, other] = 0.0
        end
        copy_configuration!(s, tmp)
        w_sec = sector_weight(oc)
        @test check_invariants(s)
        @test isfinite(log_weight(s; sector_weight = w_sec))

        # near_worldlines around `other` must include `ph` even though `ph` is 4.45 away.
        @test ph in near_worldlines(s, [0.45, 0.0]; radius = 0.2)

        # Propose many displacements and multi-try displacements; every accepted step must stay
        # outside the hard core at (head, 1) and keep caches and invariants exact.
        for mv in (Displace(0.35), MultiTryDisplace(0.35; trials = 4))
            for _ in 1:200
                plan = propose!(mv, s, Solo(s))
                if is_possible(plan)
                    if isfinite(log_acceptance(plan)) && log_acceptance(plan) > -5.0
                        accept!(mv, s, plan)
                    else
                        reject!(mv, s, plan)
                    end
                end
                @test isfinite(log_weight(s; sector_weight = w_sec))
                @test check_invariants(s)
            end
        end
    end

    # Sector.Z Insert into a 2-cycle whose head lands on slice 1 must include prev[r]
    # for slice-1 neighbours so link-M hard-core overlaps are rejected.
    s_gc = System(
        HarmonicTrap(2.0), U; N = 2, M = 4, β = 0.4, cell = Box(Periodic(12.0); dim = 2), λ = 0.5,
        ensemble = GrandCanonical(1.0; capacity = 4), seed = 29, cache_pairs = false, cell_path = CellPath.Scan,
    )
    oc_gc = OpenClose(3; sector_weight = 1.0)
    pmv = (Displace(0.4), Reshape(3), Permute(3), oc_gc, AdvanceRecede(2), Swap(3))
    exchanged = false
    for _ in 1:50_000
        if sector(s_gc) == Sector.Z && nparticles(s_gc) == 2
            perm = permutation(s_gc)
            if perm[1] == 2 && perm[2] == 1
                exchanged = true
                break
            end
        end
        thermalise!(s_gc, pmv; steps = 1)
    end
    @test exchanged
    tmp_gc = deepcopy(s_gc)
    r_gc = parent(positions(tmp_gc))
    for j in 1:nslices(s_gc)
        r_gc[1, j, 1] = -4.0
        r_gc[2, j, 1] = 0.0
        r_gc[1, j, 2] = 0.0
        r_gc[2, j, 2] = 0.0
    end
    copy_configuration!(s_gc, tmp_gc)
    @test check_invariants(s_gc)
    for _ in 1:500
        plan = propose!(oc_gc, s_gc, Solo(s_gc))
        if is_possible(plan) && isfinite(log_acceptance(plan)) && log_acceptance(plan) > -20.0
            accept!(oc_gc, s_gc, plan)
            @test isfinite(log_weight(s_gc; sector_weight = sector_weight(oc_gc)))
            @test check_invariants(s_gc)
            copy_configuration!(s_gc, tmp_gc)
        else
            reject!(oc_gc, s_gc, plan)
        end
    end
end

@testset "B9: HardRodInteraction parameter derivatives at large b" begin
    a = 0.25
    U = HardRodInteraction(a)
    τ, λ = 0.1, 0.5
    σ = 2 * λ * τ

    # Large b > 709.78: must return exact finite 0.0 without Inf/Inf -> NaN.
    for b_target in (750.0, 1000.0)
        gap = sqrt(b_target * σ)
        r = a + gap
        rr = r * r
        @test pair_action_mixed_derivative(U, rr, rr, 0.0, τ, λ) === 0.0
        dm, da, db, dc = pair_action_derivative_and_gradients_parameter_derivative(U, rr, rr, 0.0, τ, λ)
        @test dm === 0.0 && da === 0.0 && db === 0.0 && dc === 0.0
        @test pair_action_virial_parameter_derivative(U, rr, rr, 0.0, τ, λ) === 0.0
    end

    # Moderate b: verify against central finite differences in rod length `a`.
    h = 1.0e-6
    r, r′ = 0.7, 0.85
    rr, rr′, dd = r * r, r′ * r′, (r - r′)^2
    Up = HardRodInteraction(a + h)
    Um = HardRodInteraction(a - h)
    dm_fd = (pair_action_derivative(Up, rr, rr′, dd, τ, λ) - pair_action_derivative(Um, rr, rr′, dd, τ, λ)) / (2h)
    @test isapprox(pair_action_mixed_derivative(U, rr, rr′, dd, τ, λ), dm_fd; rtol = 1.0e-7)

    dm, dA, dB, dC = pair_action_derivative_and_gradients_parameter_derivative(U, rr, rr′, dd, τ, λ)
    Ap, Bp, Cp = PathIntegralMonteCarlo.pair_action_gradients(Up, rr, rr′, dd, τ, λ)
    Am, Bm, Cm = PathIntegralMonteCarlo.pair_action_gradients(Um, rr, rr′, dd, τ, λ)
    @test isapprox(dm, dm_fd; rtol = 1.0e-7)
    @test isapprox(dA, (Ap - Am) / (2h); rtol = 1.0e-7)
    @test isapprox(dB, (Bp - Bm) / (2h); rtol = 1.0e-7)
    @test isapprox(dC, (Cp - Cm) / (2h); rtol = 1.0e-7)

    dv_fd = (PathIntegralMonteCarlo.pair_action_virial(Up, rr, rr′, dd, τ, λ) - PathIntegralMonteCarlo.pair_action_virial(Um, rr, rr′, dd, τ, λ)) / (2h)
    @test isapprox(pair_action_virial_parameter_derivative(U, rr, rr′, dd, τ, λ), dv_fd; rtol = 1.0e-7)
end

@testset "B10: scaled_away_core refuses zero-radius 1D impenetrable cores" begin
    for U_inner in (HardRodInteraction(0.0), InverseSquareInteraction(1.0))
        s = System(HarmonicTrap(1.0), ScaledInteraction(U_inner, 0.0); N = 2, M = 4, β = 0.4, cell = Box(Periodic(12.0); dim = 1), seed = 1)
        @test_throws ArgumentError FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        @test_throws ArgumentError ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)
    end
    # Also inside InteractionSum wrapped by ScaledInteraction(..., 0.0).
    s_sum = System(
        HarmonicTrap(1.0), ScaledInteraction(InteractionSum(HardRodInteraction(0.0), HarmonicInteraction(0.5)), 0.0);
        N = 2, M = 4, β = 0.4, cell = Box(Periodic(12.0); dim = 1), seed = 1,
    )
    @test_throws ArgumentError FreeEnergyDerivative(s_sum; parameter = Parameter.Interaction)
end

@testset "B11: ScaledInteraction centroid virial & InteractionSum exact-only gradient/hessian" begin
    # Sum of two exact propagators has no potential terms, so has_gradient and has_hessian must be false.
    S_exact = prepare_interaction(InteractionSum(HardRodInteraction(0.1), LiebLinigerInteraction(1.0)), 1, 0.1, 0.5, Box(Periodic(12.0); dim = 1))
    @test !has_gradient(S_exact)
    @test !has_hessian(S_exact)

    # ScaledInteraction forwards has_centroid_virial_gradient: wrapping an InteractionSum containing a
    # ContactPropagator (which lacks centroid virial gradient) must refuse CentroidVirialEnergy.
    U_mix = InteractionSum(ContactInteraction(1.0; rmax = 1.5, ngrid = 16), HarmonicInteraction(0.5))
    s_mix = System(HarmonicTrap(1.0), ScaledInteraction(U_mix, 0.5); N = 2, M = 4, β = 0.4, cell = Box(Periodic(12.0); dim = 2), seed = 2)
    @test_throws ArgumentError CentroidVirialEnergy(s_mix)
end

@testset "B12: 1D InverseSquarePropagator derivative accuracy at large z" begin
    τ, λ, g = 0.1, 0.5, 2.0
    U = prepare_interaction(InverseSquareInteraction(g), 1, τ, λ, Box(Periodic(1.0e6); dim = 1))
    σ = 2 * λ * τ
    γ = g / (2λ)
    ν = sqrt(0.25 + γ)
    z = 5.0e7
    r = sqrt(2 * σ * z)
    rr = r * r
    du_dτ = pair_action_derivative(U, rr, rr, 0.0, τ, λ)
    # Asymptotic expansion of F(z) = √(2πz) Ĩ_ν(z) = 1 - (4ν²-1)/(8z) + (4ν²-1)(4ν²-9)/(128z²) - ...
    # ∂_τ ln F = -(z/τ) F'(z)/F(z), with z F'(z) = +(4ν²-1)/(8z) - 2*(4ν²-1)(4ν²-9)/(128z²) + ...
    μ4 = 4 * ν^2
    a1 = -(μ4 - 1) / (8 * z)
    a2 = (μ4 - 1) * (μ4 - 9) / (128 * z^2)
    F_asym = 1 + a1 + a2
    z_dF_asym = -a1 - 2 * a2
    expected = -(z_dF_asym / F_asym) / τ
    @test isapprox(du_dτ, expected; rtol = 1.0e-10)
end

@testset "B13: log_weight_ratio includes GrandCanonical β μ N" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 6, β = 0.6, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(1.5; capacity = 6), seed = 11)
    τ_new = 1.15 * timestep(s)
    @test isapprox(log_weight_ratio(s, τ_new), log_weight(s; τ = τ_new) - log_weight(s); rtol = 1.0e-12)
end

@testset "B14: same_interaction distinguishes Chin from non-Chin" begin
    s_chin = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = Chin(), seed = 3)
    s_ti = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 4)
    moves_chin = canonical_moves(s_chin)
    moves_ti = canonical_moves(s_ti)
    thermalise!(s_chin, moves_chin; steps = 50)
    thermalise!(s_ti, moves_ti; steps = 50)
    ta = copy_configuration!(System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = Chin(), seed = 5), s_ti)
    tb = copy_configuration!(System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 6), s_chin)
    exact = log_weight(ta) + log_weight(tb) - log_weight(s_chin) - log_weight(s_ti)
    @test isapprox(log_weight_difference(s_chin, moves_chin, s_ti, moves_ti), exact; rtol = 1.0e-11)
end

@testset "B15, B16, NB-10, NB-14: Accumulator edge cases" begin
    function single_sample_hist(val, stream)
        h = HistogramAccumulator(2; denominators = 1, stream)
        add_numerator!(h, 1, val)
        add_numerator!(h, 2, 2.0 * val)
        add_denominator!(h, 1, 1.0)
        end_sample!(h)
        return h
    end

    # B15: R = 2 chains with 1 sample each -> observations == 1, R < 4 -> ArgumentError
    h2 = single_sample_hist(1.0, 1)
    pool!(h2, single_sample_hist(2.0, 2))
    @test_throws ArgumentError estimate(h2)
    @test_throws ArgumentError covariance(h2; points = 1:2)

    # B15: R = 4 chains with 1 sample each -> observations == 1, R == 4 -> valid chain spread, no NaN
    h4 = single_sample_hist(1.0, 1)
    for (s_id, val) in ((2, 2.0), (3, 3.0), (4, 4.0))
        pool!(h4, single_sample_hist(val, s_id))
    end
    est4 = estimate(h4)
    @test all(isfinite, est4.mean)
    @test all(isfinite, est4.error)
    @test est4.mean ≈ [2.5, 5.0]
    @test est4.error[1] > 0.0
    @test !est4.plateau
    @test_throws ArgumentError covariance(h4; points = 1:2)

    # B16: R = 4 chains with identical nonzero contrast at short level (M2 == 0, floor > 0)
    # and distinct contrasts at long levels -> finite slow_excess (was Inf before applying floor)
    accs = [BinningAccumulator(; stream = i) for i in 1:4]
    signs = (1.0, -1.0, 2.0, -2.0)
    for (i, a) in enumerate(accs)
        si = signs[i]
        for t in 1:128
            x = t <= 2 ? 1.0 : (t <= 64 ? si : (t <= 126 ? -si : 0.0))
            push!(a, x)
        end
    end
    pooled = accs[1]
    for i in 2:4
        pool!(pooled, accs[i])
    end
    eb = estimate(pooled)
    @test isfinite(eb.slow_excess)

    # NB-10: extreme spread / within-variance ratio does not produce NaN in slow_excess
    accs_ext = [BinningAccumulator(; stream = i) for i in 1:4]
    for (i, a) in enumerate(accs_ext)
        base = i * 1.0e150
        for t in 1:64
            push!(a, base + (isodd(t) ? 1.0e-150 : -1.0e-150))
        end
    end
    pooled_ext = accs_ext[1]
    for i in 2:4
        pool!(pooled_ext, accs_ext[i])
    end
    @test !isnan(estimate(pooled_ext).slow_excess)

    # NB-14: jackknife throws ArgumentError when shared denominator lies in a single chain
    hj = HistogramAccumulator(1; denominators = 1, stream = 1)
    for _ in 1:4
        add_numerator!(hj, 1, 1.0)
        add_denominator!(hj, 1, 1.0)
        end_sample!(hj)
    end
    for c in 2:4
        hc = HistogramAccumulator(1; denominators = 1, stream = c)
        for _ in 1:4
            add_numerator!(hc, 1, 0.0)
            add_denominator!(hc, 1, 0.0)
            end_sample!(hc)
        end
        pool!(hj, hc)
    end
    @test_throws ArgumentError jackknife(r -> r[1], hj)
end

@testset "B17, NB-1, NB-2, NB-3: Event-chain wrappers and bounds" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 0.4, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 9)
    # B17: invalid indices throw ArgumentError in all 5 public wrappers
    @test_throws ArgumentError pair_event_distance(HarmonicInteraction(0.5), s, 0, 1, 1, 1.0, 1.0, UInt64(1), 1.0)
    @test_throws ArgumentError pair_event_distance(HarmonicInteraction(0.5), s, 1, 3, 1, 1.0, 1.0, UInt64(1), 1.0)
    @test_throws ArgumentError pair_event_distance(HarmonicInteraction(0.5), s, 1, 2, 3, 1.0, 1.0, UInt64(1), 1.0)
    @test_throws ArgumentError external_event_distance(HarmonicTrap(1.0), s, 0, 1, 1.0, 1.0, UInt64(1))
    @test_throws ArgumentError external_event_distance(HarmonicTrap(1.0), s, 1, 3, 1.0, 1.0, UInt64(1))
    @test_throws ArgumentError force_event_distance(s, 3, 1, 1.0, 1.0, UInt64(1))
    @test_throws ArgumentError force_event_distance(s, 1, 0, 1.0, 1.0, UInt64(1))
    @test_throws ArgumentError force_thinning_step(s, 1, 5, 1, 1.0, 0.0, 1.0)
    @test_throws ArgumentError force_thinning_step(s, 0, 1, 1, 1.0, 0.0, 1.0)
    @test_throws ArgumentError force_thinning_rate(s, 1, 0, 1, 1.0, 0.0)
    @test_throws ArgumentError force_thinning_rate(s, 1, 1, 3, 1.0, 0.0)

    # NB-1: HardRodInteraction scale == 0.0 returns Inf, and receding branch does not fire before s_wrap
    s_rod = System(NoPotential(), HardRodInteraction(0.2); N = 2, M = 4, β = 0.4, cell = Box(Periodic(10.0); dim = 1), seed = 2)
    tmp_rod = deepcopy(s_rod)
    r_rod = parent(positions(tmp_rod))
    for j in 1:4
        r_rod[1, j, 1] = 1.0
        r_rod[1, j, 2] = 0.0
    end
    copy_configuration!(s_rod, tmp_rod)
    @test pair_event_distance(HardRodInteraction(0.2), s_rod, 1, 2, 1, 1.0, 5.0, UInt64(7), 0.0) == Inf
    # Receding from x0 = 1.0 toward s_wrap = L/2 - 1.0 = 4.0: no event may occur before s_wrap = 4.0
    for key in UInt64(1):UInt64(50)
        d = pair_event_distance(HardRodInteraction(0.2), s_rod, 1, 2, 1, 1.0, 3.9, key, 1.0)
        @test d >= 3.9
    end

    # NB-2: PairPotentialPropagator head-on soft-core ray (rperp == 0, small r) has rigorous finite bound >= rate
    r_grid = collect(range(0.0, 3.0; length = 40))
    V_soft = TabulatedPairPotential(r_grid, 5.0 .* exp.(-2.0 .* r_grid .^ 2))
    U_soft = prepare_interaction(PairPotentialInteraction(V_soft; rmax = 2.5, ngrid = 24), 2, 0.1, 0.5, Box(Periodic(12.0); dim = 2))
    for x in (-0.5, -1.0e-5, -1.0e-9, 0.0, 1.0e-7, 0.3)
        x′ = x + 0.15
        dd = 0.15^2 + 0.2^2
        Δs, bound = thinning_step(U_soft, 0.0, 0.2^2, x, x′, dd, 0.5, 1.0)
        @test isfinite(bound) && bound >= 0.0 && Δs > 0.0
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
            t = frac * Δs
            rate = thinning_rate(U_soft, 0.0, 0.2^2, x + t, x′ + t, dd, 1.0)
            @test rate <= bound + 1.0e-12
        end
    end

    # NB-2: hard-core wall bound for xw_min > 35.0 stays >= thinning_rate
    U_hc = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.2); rmax = 2.5, ngrid = 24), 2, 0.05, 0.5, Box(Periodic(12.0); dim = 2))
    Δs_hc, bound_hc = thinning_step(U_hc, 0.0, 0.0, -1.7, -1.7, 0.0, 0.2, 1.0)
    @test isfinite(bound_hc) && Δs_hc > 0.0
    for frac in (0.0, 0.5, 1.0)
        t = frac * Δs_hc
        @test thinning_rate(U_hc, 0.0, 0.0, -1.7 + t, -1.7 + t, 0.0, 1.0) <= bound_hc + 1.0e-15
    end
end

@testset "NB-11, NB-12, NB-16, NH-3: Moves, RNG, and interaction traits" begin
    # NB-11: AdvanceRecede on closed GrandCanonical system returns refused plan
    s_gc = System(HarmonicTrap(1.0); N = 2, M = 4, β = 0.4, cell = Box(Periodic(10.0); dim = 1), ensemble = GrandCanonical(0.0; capacity = 4), seed = 5)
    plan_ar = propose!(AdvanceRecede(2), s_gc, Solo(s_gc))
    @test !is_possible(plan_ar)

    # NB-12: PhiloxStream UnitRange checks empty range and handles full Int span
    rng = PhiloxStream(UInt64(123), UInt64(1), Ref(UInt64(0)))
    @test_throws ArgumentError rand(rng, 1:0)
    @test rand(rng, 5:5) == 5
    x_full = rand(rng, typemin(Int):typemax(Int))
    @test x_full isa Int

    # NB-16: ContactInteraction refuses g0 whose scattering length squared underflows
    @test_throws ArgumentError ContactInteraction(0.01; rmax = 1.0, ngrid = 16)

    # NB-16: pair_value_and_gradient_vec(::InteractionSum) includes non-beaded HarmonicInteraction value
    U_ed = prepare_interaction(EwaldDipolarInteraction(0.5; tol = 1.0e-6), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    U_hi = HarmonicInteraction(0.8)
    S_vec = prepare_interaction(InteractionSum(U_ed, U_hi), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    dx, dy, dz = 0.6, -0.4, 0.5
    rr = dx^2 + dy^2 + dz^2
    v_ed, gx_ed, gy_ed, gz_ed = pair_value_and_gradient_vec(U_ed, dx, dy, dz)
    v_s, gx_s, gy_s, gz_s = pair_value_and_gradient_vec(S_vec, dx, dy, dz)
    @test isapprox(v_s, v_ed + 0.5 * 0.8 * rr; rtol = 1.0e-12)
    @test isapprox(gx_s, gx_ed + 0.8 * dx; rtol = 1.0e-12)
    @test isapprox(gy_s, gy_ed + 0.8 * dy; rtol = 1.0e-12)
    @test isapprox(gz_s, gz_ed + 0.8 * dz; rtol = 1.0e-12)

    # NH-3: EwaldDipolar with rcore > 0 has has_vector_gradient_parameter_derivative == false
    U_ed_core = prepare_interaction(EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-6), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    @test !has_vector_gradient_parameter_derivative(U_ed_core)

    # NH-3: repulsion_order(InteractionSum) is 0.0 when an attractive singularity dominates
    U_ec = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-6), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    S_cd = prepare_interaction(InteractionSum(U_ec, U_ed), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    @test repulsion_order(S_cd) == 0.0
end

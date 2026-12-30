# Continuum τ → 0 extrapolation (`extrapolate_tau`), action convergence order (`trotter_order`),
# and multi-M convergence driver (`converge`) (docs/derivations.md §47, ADR 0172).
# Public API only.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: trotter_order, HostLoop
using Random: Xoshiro

@testset "trotter_order on actions and systems" begin
    @test trotter_order(Primitive()) == 2
    @test trotter_order(TakahashiImada()) == 4
    @test trotter_order(Chin()) == 4
    @test trotter_order(Chin(; α = 0.35)) == 4
    for (action, expected) in ((Primitive(), 2), (TakahashiImada(), 4), (Chin(), 4))
        s = System(HarmonicTrap(1.0); N = 1, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 1), action, seed = 1)
        @test trotter_order(s) == expected
    end
end

@testset "extrapolate_tau: exact Richardson two-point extrapolation" begin
    # Exact O(τ²) curve: y(τ) = c0 + c1 * τ²
    c0_true, c1_true = 1.25, -0.4
    τs = [0.5, 0.25]
    means = [c0_true + c1_true * τ^2 for τ in τs]
    errors = [0.02, 0.01]
    res = extrapolate_tau(τs, means, errors; order = 2)
    @test res isa TauExtrapolation
    @test res.order == 2
    @test res.terms == 1
    @test res.mean ≈ c0_true atol = 1.0e-14
    @test res.coefficients ≈ [c0_true, c1_true] atol = 1.0e-13
    # For τ₂ = τ₁ / 2 and p = 2: c0 = (4 y₂ - y₁) / 3, σ(c0) = sqrt(16 σ₂² + σ₁²) / 3
    expected_err = sqrt(16 * errors[2]^2 + errors[1]^2) / 3
    @test res.error ≈ expected_err rtol = 1.0e-13
    @test res.covariance[1, 1] ≈ expected_err^2 rtol = 1.0e-13
    @test res.covariance ≈ res.covariance' atol = 1.0e-15
    @test res.chi2 == 0.0
    @test res.dof == 0
    @test isnan(res.reduced_chi2)
    @test isnan(res.p_value)
    @test !res.good_fit
    @test res.τ == τs
    @test res.means == means
    @test res.errors == errors

    # Exact O(τ⁴) Richardson with action dispatch: c0 = (16 y₂ - y₁) / 15
    c0_4, c1_4 = 0.75, 0.9
    means4 = [c0_4 + c1_4 * τ^4 for τ in τs]
    res4 = extrapolate_tau(TakahashiImada(), τs, means4, errors)
    @test res4.order == 4
    @test res4.mean ≈ c0_4 atol = 1.0e-14
    @test res4.coefficients ≈ [c0_4, c1_4] atol = 1.0e-12
    @test res4.error ≈ sqrt(256 * errors[2]^2 + errors[1]^2) / 15 rtol = 1.0e-13
    @test res4.dof == 0

    # Order of input points does not affect extrapolated value or error
    res_rev = extrapolate_tau(reverse(τs), reverse(means), reverse(errors); order = 2)
    @test res_rev.mean ≈ res.mean atol = 1.0e-14
    @test res_rev.error ≈ res.error rtol = 1.0e-14
    @test res_rev.coefficients ≈ res.coefficients atol = 1.0e-13
end

@testset "extrapolate_tau: exact WLS 1-term and 2-term fits" begin
    # 1-term O(τ²) fit over 4 points, checked against direct closed-form normal equations
    c0_true, c1_true = 2.3, -1.7
    τs = [0.4, 0.2, 0.1, 0.05]
    errors = [0.03, 0.02, 0.015, 0.01]
    means = [c0_true + c1_true * τ^2 for τ in τs]
    res = extrapolate_tau(τs, means, errors; order = 2, terms = 1)
    @test res.mean ≈ c0_true atol = 1.0e-13
    @test res.coefficients ≈ [c0_true, c1_true] atol = 1.0e-12
    @test res.dof == 2
    @test res.chi2 < 1.0e-22
    @test res.reduced_chi2 < 1.0e-22
    @test res.p_value ≈ 1.0 atol = 1.0e-12
    @test res.good_fit

    # Verify exact WLS covariance against (Xᵀ W X)⁻¹
    X = hcat(ones(length(τs)), τs .^ 2)
    W = [1.0 / e^2 for e in errors]
    XtWX = X' * (W .* X)
    cov_exact = inv(XtWX)
    @test res.covariance ≈ cov_exact rtol = 1.0e-12
    @test res.error ≈ sqrt(cov_exact[1, 1]) rtol = 1.0e-12

    # Non-zero residuals: check WLS solution and χ² against exact matrix formula
    δ = [0.012, -0.015, 0.008, -0.004]
    y_noisy = means .+ δ
    res_n = extrapolate_tau(τs, y_noisy, errors; order = 2, terms = 1)
    c_exact = cov_exact * (X' * (W .* y_noisy))
    chi2_exact = sum(((y_noisy .- X * c_exact) ./ errors) .^ 2)
    @test res_n.coefficients ≈ c_exact rtol = 1.0e-12
    @test res_n.mean ≈ c_exact[1] rtol = 1.0e-12
    @test res_n.error ≈ sqrt(cov_exact[1, 1]) rtol = 1.0e-12
    @test res_n.chi2 ≈ chi2_exact rtol = 1.0e-12
    @test res_n.reduced_chi2 ≈ chi2_exact / 2 rtol = 1.0e-12
    # For dof = 2, the exact chi-squared survival function is exp(-χ² / 2).
    @test res_n.p_value ≈ exp(-chi2_exact / 2) rtol = 1.0e-12
    @test res_n.good_fit

    # Rescaling all errors by k leaves c unchanged, scales σ(c0) by k and χ² by 1/k²
    k_scale = 2.5
    res_scaled = extrapolate_tau(τs, y_noisy, k_scale .* errors; order = 2, terms = 1)
    @test res_scaled.coefficients ≈ res_n.coefficients rtol = 1.0e-12
    @test res_scaled.error ≈ k_scale * res_n.error rtol = 1.0e-12
    @test res_scaled.chi2 ≈ res_n.chi2 / k_scale^2 rtol = 1.0e-12

    # 2-term fit: y(τ) = c0 + c1 τ² + c2 τ⁴ over 4 points (dof = 1) and 3 points (dof = 0)
    c2_true = 3.2
    means_2t = [c0_true + c1_true * τ^2 + c2_true * τ^4 for τ in τs]
    res_2t = extrapolate_tau(τs, means_2t, errors; order = 2, terms = 2)
    @test res_2t.terms == 2
    @test res_2t.dof == 1
    @test res_2t.mean ≈ c0_true atol = 1.0e-12
    @test res_2t.coefficients ≈ [c0_true, c1_true, c2_true] atol = 1.0e-10
    @test res_2t.chi2 < 1.0e-22
    @test res_2t.good_fit

    res_2t_exact3 = extrapolate_tau(τs[1:3], means_2t[1:3], errors[1:3]; order = 2, terms = 2)
    @test res_2t_exact3.dof == 0
    @test res_2t_exact3.chi2 == 0.0
    @test isnan(res_2t_exact3.reduced_chi2)
    @test isnan(res_2t_exact3.p_value)
    @test !res_2t_exact3.good_fit
    @test res_2t_exact3.mean ≈ c0_true atol = 1.0e-12

    # 1-term O(τ⁴) fit with Chin() action dispatch
    means_o4 = [c0_true + c1_true * τ^4 for τ in τs]
    res_o4 = extrapolate_tau(Chin(), τs, means_o4, errors)
    @test res_o4.order == 4
    @test res_o4.mean ≈ c0_true atol = 1.0e-13
    @test res_o4.coefficients ≈ [c0_true, c1_true] atol = 1.0e-10
    @test res_o4.good_fit

    # Goodness-of-fit rejection: fitting a strong O(τ²) curve with O(τ⁴) at tight errors fails χ²
    tight_errors = fill(1.0e-4, length(τs))
    res_bad = extrapolate_tau(τs, means, tight_errors; order = 4, terms = 1)
    @test res_bad.dof == 2
    @test res_bad.reduced_chi2 > 100.0
    @test res_bad.p_value < 1.0e-10
    @test !res_bad.good_fit
end

@testset "extrapolate_tau: 95 % confidence interval coverage calibration" begin
    rng = Xoshiro(2026)
    τs = [0.5, 0.25, 0.125, 0.0625]
    errors = [0.02, 0.015, 0.012, 0.01]
    c0_true, c1_true = 0.6, -0.35
    ntrials = 2_000
    covered = 0
    chi2_sum = 0.0
    z95 = 1.959963984540054
    for _ in 1:ntrials
        ys = [c0_true + c1_true * τs[i]^2 + errors[i] * randn(rng) for i in eachindex(τs)]
        res = extrapolate_tau(τs, ys, errors; order = 2, terms = 1)
        covered += abs(res.mean - c0_true) <= z95 * res.error
        chi2_sum += res.chi2
    end
    coverage = covered / ntrials
    mean_chi2 = chi2_sum / ntrials
    @test 0.93 <= coverage <= 0.97
    @test 1.85 <= mean_chi2 <= 2.15
end

@testset "extrapolate_tau: boundary ArgumentErrors" begin
    τs = [0.5, 0.25, 0.125]
    means = [1.0, 1.1, 1.12]
    errors = [0.01, 0.01, 0.01]

    @test_throws ArgumentError extrapolate_tau(Float64[], Float64[], Float64[])
    @test_throws ArgumentError extrapolate_tau([0.5], [1.0], [0.01])
    @test_throws ArgumentError extrapolate_tau([0.5, 0.25], [1.0, 1.1], [0.01, 0.01]; terms = 2)
    @test_throws ArgumentError extrapolate_tau([0.5, 0.25], [1.0], [0.01, 0.01])
    @test_throws ArgumentError extrapolate_tau([0.5, 0.25], [1.0, 1.1], [0.01])
    @test_throws ArgumentError extrapolate_tau([0.5, 0.5, 0.25], means, errors)
    @test_throws ArgumentError extrapolate_tau([0.0, 0.25, 0.125], means, errors)
    @test_throws ArgumentError extrapolate_tau([-0.5, 0.25, 0.125], means, errors)
    @test_throws ArgumentError extrapolate_tau([NaN, 0.25, 0.125], means, errors)
    @test_throws ArgumentError extrapolate_tau([Inf, 0.25, 0.125], means, errors)
    @test_throws ArgumentError extrapolate_tau(τs, [NaN, 1.1, 1.12], errors)
    @test_throws ArgumentError extrapolate_tau(τs, [Inf, 1.1, 1.12], errors)
    @test_throws ArgumentError extrapolate_tau(τs, means, [0.0, 0.01, 0.01])
    @test_throws ArgumentError extrapolate_tau(τs, means, [-0.01, 0.01, 0.01])
    @test_throws ArgumentError extrapolate_tau(τs, means, [NaN, 0.01, 0.01])
    @test_throws ArgumentError extrapolate_tau(τs, means, [Inf, 0.01, 0.01])
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; order = 0)
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; order = -2)
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; terms = 0)
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; alpha = 0.0)
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; alpha = 1.0)
    @test_throws ArgumentError extrapolate_tau(τs, means, errors; alpha = NaN)

    # Ill-conditioned design matrices (nearly coincident τ values)
    @test_throws ArgumentError extrapolate_tau([1.0, 1.0 - 1.0e-15], [1.0, 1.0], [0.01, 0.01]; order = 2)
    @test_throws ArgumentError extrapolate_tau([1.0, 1.0 - 1.0e-15, 1.0 - 2.0e-15], [1.0, 1.0, 1.0], [0.01, 0.01, 0.01]; order = 2)

    # Integer overflow in powers[j + 1] = order + 2 * (j - 1)
    @test_throws ArgumentError extrapolate_tau([1.0, 0.5, 0.25], [1.0, 1.0, 1.0], [0.01, 0.01, 0.01]; order = typemax(Int), terms = 2)

    # Extreme τ underflow/overflow in τ_max^q or covariance unscaling
    @test_throws ArgumentError extrapolate_tau([1.0e-100, 5.0e-101], [1.0, 1.1], [0.01, 0.01]; order = 4)
    @test_throws ArgumentError extrapolate_tau([1.0e-100, 5.0e-101, 2.5e-101], [1.0, 1.1, 1.12], [0.01, 0.01, 0.01]; order = 4)
    @test_throws ArgumentError extrapolate_tau([1.0e-100, 5.0e-101], [1.0, 1.1], [0.01, 0.01]; order = 2)
    @test_throws ArgumentError extrapolate_tau([1.0e-100, 5.0e-101, 2.5e-101], [1.0, 1.1, 1.12], [0.01, 0.01, 0.01]; order = 2)
    @test_throws ArgumentError extrapolate_tau([1.0e100, 5.0e99], [1.0, 1.1], [0.01, 0.01]; order = 4)
    @test_throws ArgumentError extrapolate_tau([1.0e100, 5.0e99, 2.5e99], [1.0, 1.1, 1.12], [0.01, 0.01, 0.01]; order = 4)
end

@testset "extrapolate_tau: extreme error scales, mixed scales, and Richardson cancellation" begin
    τs_2 = [0.5, 0.25]
    τs_4 = [0.4, 0.2, 0.1, 0.05]
    base_e2 = [2.0, 1.0]
    base_e4 = [3.0, 2.0, 1.5, 1.0]
    ref_r = extrapolate_tau(τs_2, [1.25 - 0.4 * τ^2 for τ in τs_2], base_e2; order = 2)
    ref_w = extrapolate_tau(τs_4, [2.3 - 1.7 * τ^2 for τ in τs_4], base_e4; order = 2, terms = 1)

    for scale in (1.0e-200, 1.0e200)
        res_r = extrapolate_tau(τs_2, [scale * (1.25 - 0.4 * τ^2) for τ in τs_2], scale .* base_e2; order = 2)
        @test isfinite(res_r.mean) && isfinite(res_r.error) && res_r.error > 0.0
        @test !any(isnan, res_r.covariance)
        @test res_r.mean ≈ scale * ref_r.mean rtol = 1.0e-12
        @test res_r.error ≈ scale * ref_r.error rtol = 1.0e-12
        @test res_r.coefficients ≈ scale .* ref_r.coefficients rtol = 1.0e-12

        res_w = extrapolate_tau(τs_4, [scale * (2.3 - 1.7 * τ^2) for τ in τs_4], scale .* base_e4; order = 2, terms = 1)
        @test isfinite(res_w.mean) && isfinite(res_w.error) && res_w.error > 0.0
        @test !any(isnan, res_w.covariance)
        @test res_w.mean ≈ scale * ref_w.mean rtol = 1.0e-12
        @test res_w.error ≈ scale * ref_w.error rtol = 1.0e-12
        @test res_w.coefficients ≈ scale .* ref_w.coefficients rtol = 1.0e-12
        @test res_w.chi2 < 1.0e-22
        @test res_w.good_fit

        # 2-term WLS at extreme scale also produces no NaN entries in covariance
        res_w2 = extrapolate_tau(τs_4, [scale * (2.3 - 1.7 * τ^2 + 3.2 * τ^4) for τ in τs_4], scale .* base_e4; order = 2, terms = 2)
        @test isfinite(res_w2.mean) && isfinite(res_w2.error) && res_w2.error > 0.0
        @test !any(isnan, res_w2.covariance)
    end

    # Mixed extreme error ratios: σ_scale = minimum(e_vec) avoids NaN, zero covariance, and overflow
    res_m1 = extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0e165]; order = 2, terms = 1)
    @test all(isfinite, res_m1.covariance)
    @test res_m1.covariance[1, 1] ≈ res_m1.error^2 rtol = 1.0e-12
    @test res_m1.error ≈ sqrt(16 + 1) / 3 rtol = 1.0e-12

    res_m2 = extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.1, 1.12], [1.0e200, 1.0, 1.0]; order = 2, terms = 1)
    @test all(isfinite, res_m2.covariance)
    @test res_m2.covariance[1, 1] ≈ res_m2.error^2 rtol = 1.0e-12

    res_m3 = extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.0, 1.0], [1.0e-100, 1.0e-100, 1.0e100]; order = 2, terms = 1)
    @test all(isfinite, res_m3.covariance)
    @test res_m3.covariance[1, 1] > 0.0
    @test res_m3.covariance[1, 1] ≈ res_m3.error^2 rtol = 1.0e-12

    res_m4 = extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.0, 1.0], [1.0e-308, 1.0e-308, 1.0]; order = 2, terms = 1)
    @test isfinite(res_m4.mean) && isfinite(res_m4.error) && res_m4.error > 0.0
    @test !any(isnan, res_m4.covariance)

    res_m5 = extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.0e150, 1.0e150], [1.0e200, 1.0, 1.0]; order = 2, terms = 1)
    @test isfinite(res_m5.mean) && isfinite(res_m5.error) && res_m5.error > 0.0
    @test all(isfinite, res_m5.covariance)

    # Anchored Richardson intercept avoids catastrophic cancellation for nearly equal τ and large equal y
    res_cancel = extrapolate_tau([1.0, 1.0 - 1.0e-7], [1.0e12, 1.0e12], [1.0, 1.0]; order = 2)
    @test res_cancel.mean == 1.0e12
    @test all(isfinite, res_cancel.covariance)

    # Richardson extreme ratio with u1^order underflow produces no NaN in covariance
    res_ru = extrapolate_tau([1.0e-25, 1.0e-7], [1.0, 1.1], [1.0e200, 1.0e200]; order = 20)
    @test isfinite(res_ru.mean) && isfinite(res_ru.error)
    @test !any(isnan, res_ru.covariance)
    @test_throws ArgumentError extrapolate_tau([1.0e-25, 1.0e-7], [1.0, 1.1], [1.0e-100, 1.0e200]; order = 20)
end

@testset "converge: 1D harmonic oscillator continuum limit (Primitive vs TakahashiImada vs Chin)" begin
    # 1D harmonic oscillator with ω = 1 (λ = 0.5, V = x² / 2) at β = 2.4.
    # Exact continuum energy: E(β) = (ω / 2) coth(β ω / 2).
    β = 2.4
    E_exact = 0.5 * coth(β / 2)
    M_values = [4, 8, 16]

    build_osc(action) = (M, seed) -> System(
        HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), action, seed, initial_extent = 1.5,
    )
    obs_named(s) = (E = ThermodynamicEnergy(s), Ev = VirialEnergy(s))

    res_prim = converge(
        build_osc(Primitive()), M_values, canonical_moves, obs_named;
        thermalise_steps = 20_000, measure_steps = 300_000, every = 10, seed = 101,
    )
    @test res_prim isa ConvergenceResult
    @test res_prim.M == M_values
    @test res_prim.τ ≈ β ./ M_values
    @test res_prim.order == 2
    @test res_prim.terms == 1

    # At M = 4 (τ = 0.6), Primitive finite-M energy differs significantly from continuum (~0.578 vs 0.600).
    prim_E = res_prim.extrapolation.E
    prim_Ev = res_prim.extrapolation.Ev
    @test abs(prim_Ev.means[1] - E_exact) > 5 * prim_Ev.errors[1]
    @test abs(prim_E.means[1] - E_exact) > 4 * prim_E.errors[1]
    # Extrapolated continuum energies match E_exact within error bars and pass χ² goodness of fit.
    @test abs(prim_E.mean - E_exact) < 4 * prim_E.error
    @test abs(prim_Ev.mean - E_exact) < 4 * prim_Ev.error
    @test prim_E.dof == 1
    @test prim_Ev.dof == 1
    @test prim_E.good_fit
    @test prim_Ev.good_fit

    # TakahashiImada (O(τ⁴)): converges much faster than Primitive at M = 4 and matches continuum.
    res_ti = converge(
        build_osc(TakahashiImada()), M_values, canonical_moves, obs_named;
        thermalise_steps = 20_000, measure_steps = 300_000, every = 10, seed = 202,
    )
    @test res_ti.order == 4
    ti_E = res_ti.extrapolation.E
    ti_Ev = res_ti.extrapolation.Ev
    @test abs(ti_Ev.means[1] - E_exact) < abs(prim_Ev.means[1] - E_exact)
    @test abs(ti_E.means[1] - E_exact) < abs(prim_E.means[1] - E_exact)
    @test abs(ti_E.mean - E_exact) < 4 * ti_E.error
    @test abs(ti_Ev.mean - E_exact) < 4 * ti_Ev.error
    @test ti_E.good_fit
    @test ti_Ev.good_fit

    # Chin (O(τ⁴), even M): matches continuum with inferred order 4.
    res_chin = converge(
        build_osc(Chin()), M_values, canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 20_000, measure_steps = 300_000, every = 10, seed = 303,
    )
    @test res_chin.order == 4
    @test res_chin.extrapolation isa TauExtrapolation
    @test abs(res_chin.extrapolation.mean - E_exact) < 4 * res_chin.extrapolation.error
    @test res_chin.extrapolation.good_fit
end

@testset "converge: observable shapes, τ_values, and executor parity" begin
    β = 1.6
    build_M(M, seed) = System(
        HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5,
    )
    build_τ(τ, seed) = System(
        HarmonicTrap(1.0); N = 1, τ, β, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5,
    )

    # Single observable, Tuple of observables, and τ_values dispatch
    res_single = converge(
        build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, seed = 42,
    )
    @test res_single.extrapolation isa TauExtrapolation

    res_tuple = converge(
        build_M, [4, 8, 16], canonical_moves, s -> (ThermodynamicEnergy(s), VirialEnergy(s));
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, seed = 42,
    )
    @test res_tuple.extrapolation isa NTuple{2, TauExtrapolation}
    @test res_tuple.extrapolation[1].mean == res_single.extrapolation.mean
    @test res_tuple.extrapolation[1].error == res_single.extrapolation.error

    res_tau = converge(
        build_τ, [0.4, 0.2, 0.1], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, seed = 42,
    )
    @test res_tau.M == [4, 8, 16]
    @test res_tau.extrapolation.mean == res_single.extrapolation.mean
    @test res_tau.extrapolation.error == res_single.extrapolation.error

    # SerialEx vs ThreadedEx bit-identical parity (replicas = 1 and replicas = 2)
    res_threaded = converge(
        build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, executor = ThreadedEx(), seed = 42,
    )
    @test res_threaded.extrapolation.mean === res_single.extrapolation.mean
    @test res_threaded.extrapolation.error === res_single.extrapolation.error
    @test res_threaded.extrapolation.means == res_single.extrapolation.means

    res_rep_s = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, replicas = 2, executor = SerialEx(), seed = 55,
    )
    res_rep_t = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, replicas = 2, executor = ThreadedEx(), seed = 55,
    )
    @test res_rep_s.extrapolation.mean === res_rep_t.extrapolation.mean
    @test res_rep_s.extrapolation.error === res_rep_t.extrapolation.error

    # KernelEx(HostLoop()) batch execution (explicit every and default every = 0)
    res_k = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, every = 10, replicas = 2, executor = KernelEx(HostLoop()), seed = 55,
    )
    @test isfinite(res_k.extrapolation.mean)
    @test res_k.extrapolation.error > 0.0

    res_k0 = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, replicas = 2, executor = KernelEx(HostLoop()), seed = 55,
    )
    @test res_k0.extrapolation.mean === res_k.extrapolation.mean
    @test res_k0.extrapolation.error === res_k.extrapolation.error

    # CheckerboardEx(HostLoop()) batch execution (explicit every and default every = 0)
    build_cb(M, seed) = System(NoPotential(), NoInteraction(); N = 2, M, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    ex_cb = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1)
    res_cb = converge(
        build_cb, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 40, measure_steps = 80, every = 10, replicas = 2, executor = ex_cb, seed = 55,
    )
    res_cb0 = converge(
        build_cb, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 40, measure_steps = 80, replicas = 2, executor = ex_cb, seed = 55,
    )
    @test isfinite(res_cb.extrapolation.mean) && res_cb.extrapolation.error > 0.0
    @test res_cb0.extrapolation.mean === res_cb.extrapolation.mean
    @test res_cb0.extrapolation.error === res_cb.extrapolation.error

    # Shared mutable move tuple / observable closures are isolated per rung (no aliasing or data race)
    shared_moves = (Displace(0.5), Reshape(2))
    shared_obs = ThermodynamicEnergy(build_M(4, Int128(1)))
    res_fresh = converge(
        build_M, [4, 8, 16], _ -> (Displace(0.5), Reshape(2)), ThermodynamicEnergy;
        thermalise_steps = 400, measure_steps = 1_000, every = 10, executor = SerialEx(), seed = 77,
    )
    res_shared_s = converge(
        build_M, [4, 8, 16], _ -> shared_moves, _ -> shared_obs;
        thermalise_steps = 400, measure_steps = 1_000, every = 10, executor = SerialEx(), seed = 77,
    )
    res_shared_t = converge(
        build_M, [4, 8, 16], _ -> shared_moves, _ -> shared_obs;
        thermalise_steps = 400, measure_steps = 1_000, every = 10, executor = ThreadedEx(), seed = 77,
    )
    @test res_shared_s.extrapolation.mean === res_fresh.extrapolation.mean
    @test res_shared_s.extrapolation.error === res_fresh.extrapolation.error
    @test res_shared_t.extrapolation.mean === res_fresh.extrapolation.mean
    @test res_shared_t.extrapolation.error === res_fresh.extrapolation.error
    @test attempts(shared_moves[1]) == 0
    @test move_size(shared_moves[1]) == 0.5
    @test sample_count(shared_obs) == 0

    # Default every = 0 on host executors (single system and replicas)
    res_auto_s = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, seed = 66,
    )
    res_auto_t = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, executor = ThreadedEx(), seed = 66,
    )
    @test isfinite(res_auto_s.extrapolation.mean) && res_auto_s.extrapolation.error > 0.0
    @test res_auto_s.extrapolation.mean === res_auto_t.extrapolation.mean
    @test res_auto_s.extrapolation.error === res_auto_t.extrapolation.error

    res_auto_rep = converge(
        build_M, [4, 8], canonical_moves, ThermodynamicEnergy;
        thermalise_steps = 1_000, measure_steps = 4_000, replicas = 2, executor = ThreadedEx(), seed = 66,
    )
    @test isfinite(res_auto_rep.extrapolation.mean) && res_auto_rep.extrapolation.error > 0.0
end

@testset "converge: boundary ArgumentErrors" begin
    build_M(M, seed) = System(
        HarmonicTrap(1.0); N = 1, M, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5,
    )
    build_bad_β(M, seed) = System(
        HarmonicTrap(1.0); N = 1, M, β = 0.25 * M, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5,
    )

    @test_throws ArgumentError converge(build_M, [4], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [4, 4], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [0, 4], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, terms = 2)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = -1, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 0)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, every = -1)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, replicas = 0)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, order = -1)
    @test_throws ArgumentError converge(build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, order = typemax(Int), terms = 2)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, terms = 0)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100, alpha = 1.0)
    @test_throws ArgumentError converge(build_bad_β, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100)
    build_bad_τ(τ, seed) = System(
        HarmonicTrap(1.0); N = 1, τ = 0.5 * τ, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5,
    )
    @test_throws ArgumentError converge(build_bad_τ, [0.4, 0.2], canonical_moves, ThermodynamicEnergy; thermalise_steps = 10, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, s -> Density(s; nbins = 8); thermalise_steps = 10, measure_steps = 100)
    @test_throws ArgumentError converge(build_M, [4, 8], canonical_moves, s -> (); thermalise_steps = 10, measure_steps = 100)
end

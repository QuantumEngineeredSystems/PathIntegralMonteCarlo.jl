# ControlVariateEnergy: boundary checks, optimal weights solver, exact finite-M unbiasedness
# (harmonic trap, ideal bosons, Takahashi-Imada), measurable variance reduction (including
# centroid-mode cancellation in traps), freezing contract, anti-aliasing, pooling, replicas,
# state IO, and zero allocations.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: observe!, pool!, is_energy_estimator, energy_sample, optimal_control_variate_weights, HostLoop
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

# Minimal custom energy estimator sharing the exact finite-M thermodynamic mean (shifted by
# an exact zero-mean term on a symmetric harmonic trap: x_1 + (-x_1) = 0; here we wrap
# ThermodynamicEnergy + 0.5 * (VirialEnergy - ThermodynamicEnergy) to verify the extension
# interface cleanly).
struct MidpointEnergy end
PathIntegralMonteCarlo.is_energy_estimator(::MidpointEnergy) = true
PathIntegralMonteCarlo.energy_sample(::MidpointEnergy, s::System) =
    0.5 * (energy_sample(ThermodynamicEnergy(s), s) + energy_sample(VirialEnergy(s), s))

@testset "ControlVariateEnergy construction and boundary checks" begin
    trap = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 1.5)
    free = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 2)

    # Default one-argument constructor works in both traps and periodic boxes.
    cv_trap = ControlVariateEnergy(trap)
    cv_free = ControlVariateEnergy(free)
    @test control_variate_weights(cv_trap) == (0.5, 0.5)
    @test control_variate_weights(cv_free) == (0.5, 0.5)
    @test sample_count(cv_trap) == 0

    # Explicit 2- and 3-estimator tuples and explicit fixed weights (tuple or vector).
    et, ev, ec = ThermodynamicEnergy(trap), VirialEnergy(trap), CentroidVirialEnergy(trap)
    cv3 = ControlVariateEnergy(trap, (et, ev, ec); weights = (0.1, -0.4, 1.3))
    @test sum(control_variate_weights(cv3)) ≈ 1.0
    @test control_variate_weights(cv3)[2] ≈ -0.4
    cv_vec = ControlVariateEnergy(trap, (et, ec); weights = [0.25, 0.75])
    @test control_variate_weights(cv_vec) == (0.25, 0.75)

    # Windowed CentroidVirialEnergy combinations.
    cv_win = ControlVariateEnergy(free, (ThermodynamicEnergy(free), CentroidVirialEnergy(free), CentroidVirialEnergy(free; window = 4)))
    @test length(control_variate_weights(cv_win)) == 3

    # Refuses fewer than 2 estimators, non-energy estimators, incompatible estimators, and bad weights.
    @test_throws ArgumentError ControlVariateEnergy(trap, ())
    @test_throws ArgumentError ControlVariateEnergy(trap, (et,))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, Density(trap; nbins = 8)))
    @test_throws ArgumentError ControlVariateEnergy(free, (ThermodynamicEnergy(free), VirialEnergy(trap)))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = (0.5, 0.5, 0.0))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = (0.3, 0.3))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = (NaN, 1.0))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = (Inf, -Inf))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = ("a", "b"))
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = 0.5)
    @test_throws ArgumentError ControlVariateEnergy(trap, (et, ec); weights = ["a", "b"])

    # Refuses estimates and variance reduction before two samples.
    @test_throws ArgumentError estimate(cv_trap)
    @test_throws ArgumentError component_estimates(cv_trap)
    @test_throws ArgumentError variance_reduction(cv_trap)

    # Mismatched system passed to measure! is refused.
    other = System(HarmonicTrap(1.0); N = 2, M = 12, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 3, initial_extent = 1.5)
    @test_throws ArgumentError measure!(other, (Displace(0.5),), (cv_trap,); steps = 10)

    # Extension interface: custom equal-mean energy estimator.
    @test is_energy_estimator(et) && is_energy_estimator(ev) && is_energy_estimator(ec)
    @test is_energy_estimator(MidpointEnergy())
    @test !is_energy_estimator(Density(trap; nbins = 8))
    cv_custom = ControlVariateEnergy(trap, (et, MidpointEnergy()); weights = (0.4, 0.6))
    observe!(cv_custom, trap)
    observe!(cv_custom, trap)
    @test sample_count(cv_custom) == 2
    expected_val = 0.4 * energy_sample(et, trap) + 0.6 * energy_sample(MidpointEnergy(), trap)
    @test estimate(cv_custom).mean ≈ expected_val atol = 1.0e-12
end

@testset "optimal_control_variate_weights linear algebra" begin
    # 2x2 positive definite: Σ = [4 1; 1 2] => Σ^-1 1 ∝ [1, 3] => w = [0.25, 0.75].
    w = optimal_control_variate_weights([4.0 1.0; 1.0 2.0])
    @test w ≈ [0.25, 0.75] atol = 1.0e-13
    @test sum(w) ≈ 1.0

    # Strong positive correlation where optimal weight is negative:
    # Σ = [4 2; 2 1.25] => det = 1, Σ^-1 = [1.25 -2; -2 4], Σ^-1 1 = [-0.75, 2.0], sum = 1.25 => [-0.6, 1.6].
    w_neg = optimal_control_variate_weights([4.0 2.0; 2.0 1.25])
    @test w_neg ≈ [-0.6, 1.6] atol = 1.0e-13
    @test w_neg[1] < 0.0 && w_neg[2] > 1.0

    # Exact centroid-cancellation covariance structure:
    # E_vir = c + u, E_cvir = 0.5 c + u with Var(c) = 100, Var(u) = 1, independent.
    # Σ = [101 51; 51 26], exact minimum at w = [-1, 2] with variance 1.
    Σ_trap = [101.0 51.0; 51.0 26.0]
    w_trap = optimal_control_variate_weights(Σ_trap)
    @test w_trap ≈ [-1.0, 2.0] atol = 1.0e-12
    @test w_trap' * Σ_trap * w_trap ≈ 1.0 atol = 1.0e-12

    # Singular rank-1 covariance (identical estimators): returns minimum-norm [0.5, 0.5].
    w_dup = optimal_control_variate_weights([3.0 3.0; 3.0 3.0])
    @test w_dup ≈ [0.5, 0.5] atol = 1.0e-13

    # Exact zero-variance component: puts weight 1 on the constant component.
    w_zero = optimal_control_variate_weights([0.0 0.0; 0.0 5.0])
    @test w_zero ≈ [1.0, 0.0] atol = 1.0e-13

    # All-constant covariance: returns uniform weights.
    w_const = optimal_control_variate_weights(zeros(3, 3))
    @test w_const ≈ fill(1.0 / 3.0, 3) atol = 1.0e-13

    # Tiny subnormal-scale and large-scale PSD matrices do not overflow or lose precision.
    w_tiny = optimal_control_variate_weights(1.0e-315 .* [4.0 1.0; 1.0 2.0])
    @test all(isfinite, w_tiny)
    @test w_tiny ≈ [0.25, 0.75] atol = 1.0e-12
    w_tiny_cond = optimal_control_variate_weights([1.0e-300 0.0; 0.0 1.0e-310])
    @test all(isfinite, w_tiny_cond)
    @test w_tiny_cond ≈ [1.0e-10 / (1.0 + 1.0e-10), 1.0 / (1.0 + 1.0e-10)] atol = 1.0e-15
    w_huge = optimal_control_variate_weights(1.0e305 .* [4.0 1.0; 1.0 2.0])
    @test all(isfinite, w_huge)
    @test w_huge ≈ [0.25, 0.75] atol = 1.0e-12

    # Roundoff-level asymmetry near zero off-diagonals is accepted and symmetrised.
    w_eps1 = optimal_control_variate_weights([1.0 1.0e-16; 0.0 1.0])
    @test w_eps1 ≈ [0.5, 0.5] atol = 1.0e-13
    w_eps2 = optimal_control_variate_weights([1.0 1.0e-17; -1.0e-17 1.0])
    @test w_eps2 ≈ [0.5, 0.5] atol = 1.0e-13
    w_sym = optimal_control_variate_weights([4.0 1.0 + 1.0e-13; 1.0 - 1.0e-13 2.0])
    @test w_sym ≈ [0.25, 0.75] atol = 1.0e-12

    # Invalid, asymmetric, indefinite, and negative-definite matrices refused.
    @test_throws ArgumentError optimal_control_variate_weights(ones(1, 1))
    @test_throws ArgumentError optimal_control_variate_weights(ones(2, 3))
    @test_throws ArgumentError optimal_control_variate_weights([1.0 NaN; NaN 1.0])
    @test_throws ArgumentError optimal_control_variate_weights([4.0 1.0; 2.0 2.0])
    @test_throws ArgumentError optimal_control_variate_weights([1.0 1.0e-6; 0.0 1.0])
    @test_throws ArgumentError optimal_control_variate_weights([1.0 0.0; 0.0 -1.0])
    @test_throws ArgumentError optimal_control_variate_weights([1.0 2.0; 2.0 1.0])
    @test_throws ArgumentError optimal_control_variate_weights([-1.0 0.0; 0.0 -2.0])
    @test_throws ArgumentError optimal_control_variate_weights([0.0 0.0; 0.0 -1.0])
end

@testset "Freezing contract and anti-aliasing" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 11, initial_extent = 1.5)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 5_000)

    et, ev, ec = ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)
    cv = ControlVariateEnergy(s, (et, ev, ec))

    # Calibrate during thermalisation: discards calibration samples and updates weights.
    w_cal = calibrate!(cv, s, moves; steps = 5_000, every = 10)
    @test sample_count(cv) == 0
    @test control_variate_weights(cv) == w_cal
    @test sum(w_cal) ≈ 1.0 atol = 1.0e-12
    @test w_cal != (1 / 3, 1 / 3, 1 / 3)

    # Measure alongside component estimators: weights stay bit-identical and no aliasing occurs.
    measure!(s, moves, (et, ev, ec, cv); steps = 10_000, every = 10)
    @test control_variate_weights(cv) == w_cal
    @test sample_count(cv) == 1_000
    @test sample_count(et) == 1_000
    @test sample_count(ev) == 1_000
    @test sample_count(ec) == 1_000

    # Component estimates inside cv agree bit-for-bit with the standalone observables.
    comps = component_estimates(cv)
    @test comps[1].mean == estimate(et).mean
    @test comps[2].mean == estimate(ev).mean
    @test comps[3].mean == estimate(ec).mean
    # Combined mean equals exact linear combination of component means.
    @test estimate(cv).mean ≈ w_cal[1] * comps[1].mean + w_cal[2] * comps[2].mean + w_cal[3] * comps[3].mean atol = 1.0e-12

    # Recalibrating after measurement samples are recorded is refused, leaving weights untouched.
    @test_throws ArgumentError calibrate!(cv, s, moves; steps = 1_000, every = 10)
    @test control_variate_weights(cv) == w_cal

    # Even a single manual observe! locks out calibrate!.
    cv2 = ControlVariateEnergy(s)
    observe!(cv2, s)
    @test_throws ArgumentError calibrate!(cv2, s, moves; steps = 1_000, every = 10)

    # Fewer than K + 1 block observations is refused (prevents rank-deficient sample covariance),
    # while K + 1 block observations succeeds.
    cv_short = ControlVariateEnergy(s, (et, ev, ec))
    @test_throws ArgumentError calibrate!(cv_short, s, moves; steps = 30, every = 10)
    r_short = Replicas(s, moves; count = 4, executor = SerialEx())
    @test_throws ArgumentError calibrate!(cv_short, r_short; steps = 30, every = 10, executor = SerialEx())
    w_min = calibrate!(cv_short, r_short; steps = 40, every = 10, executor = SerialEx())
    @test sum(w_min) ≈ 1.0 atol = 1.0e-12
end

@testset "Exact finite-M unbiasedness and centroid-cancellation variance reduction in harmonic trap" begin
    # 1 particle in 2D harmonic trap at β = 0.5, M = 8:
    # Thermal centroid fluctuations dominate both VirialEnergy and CentroidVirialEnergy, while
    # ThermodynamicEnergy has large kinetic variance. ControlVariateEnergy automatically learns
    # w ≈ (0, -1, 2), cancelling the centroid mode identically (docs/derivations.md §44.4).
    M, β, d = 8, 0.5, 2
    exact = exact_energy_1(β, M, d)
    s = System(HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(24.0); dim = d), seed = 21, initial_extent = 1.5)
    moves = (Displace(1.0), Reshape(4))
    thermalise!(s, moves; steps = 20_000)

    cv = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))
    w = calibrate!(cv, s, moves; steps = 40_000, every = 10)
    @test sample_count(cv) == 0
    @test w[2] < -0.5 && w[3] > 1.5

    measure!(s, moves, (cv,); steps = 200_000, every = 10)
    @test control_variate_weights(cv) == w
    est = estimate(cv)
    comps = component_estimates(cv)
    vr = variance_reduction(cv)

    @test agrees(est, exact)
    for c in comps
        @test agrees(c, exact)
    end
    # Dramatic variance reduction: beats even the single best individual estimator by > 10x in variance.
    @test est.error < minimum(c -> c.error, comps) / 3.0
    @test vr.best > 10.0
    @test vr.worst > 100.0
end

@testset "Exact finite-M unbiasedness and variance reduction: trapped bosons (Primitive & TakahashiImada)" begin
    # 3 ideal bosons in 2D trap under Primitive action with explicit fixed weights AND calibrated weights.
    N, M, β, d = 3, 12, 1.0, 2
    exact_prim, _ = trapped_bosons(β, M, d, N)
    s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(16.0); dim = d), seed = 31, initial_extent = 1.5)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 20_000)

    cv_fixed = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)); weights = (0.0, -1.0, 2.0))
    cv_cal = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))
    calibrate!(cv_cal, s, moves; steps = 30_000, every = 10)
    measure!(s, moves, (cv_fixed, cv_cal); steps = 200_000, every = 10)

    @test agrees(estimate(cv_fixed), exact_prim)
    @test agrees(estimate(cv_cal), exact_prim)
    @test variance_reduction(cv_cal).best > 2.0
    @test variance_reduction(cv_cal).worst > 10.0

    # TakahashiImada fourth-order action in 2D trap.
    exact_ti, _ = ti_trapped_bosons(β, 8, d, 2)
    s_ti = System(HarmonicTrap(1.0); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = d), action = TakahashiImada(), seed = 32, initial_extent = 1.5)
    moves_ti = canonical_moves(s_ti)
    thermalise!(s_ti, moves_ti; steps = 20_000)
    cv_ti = ControlVariateEnergy(s_ti, (ThermodynamicEnergy(s_ti), VirialEnergy(s_ti), CentroidVirialEnergy(s_ti)))
    calibrate!(cv_ti, s_ti, moves_ti; steps = 30_000, every = 10)
    measure!(s_ti, moves_ti, (cv_ti,); steps = 200_000, every = 10)
    @test agrees(estimate(cv_ti), exact_ti)
    @test variance_reduction(cv_ti).best > 2.0
end

@testset "Exact finite-M unbiasedness and variance reduction: periodic box ideal bosons" begin
    N, M, β, L, λ = 4, 16, 1.0, 4.0, 0.5
    exact, _ = free_bosons(β, L, λ, 2, N)
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = 2), λ, seed = 41)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 15_000)

    cv = ControlVariateEnergy(s)
    w = calibrate!(cv, s, moves; steps = 20_000, every = 10)
    measure!(s, moves, (cv,); steps = 150_000, every = 10)

    @test control_variate_weights(cv) == w
    est = estimate(cv)
    comps = component_estimates(cv)
    @test agrees(est, exact)
    # Must strongly outperform ThermodynamicEnergy and match or beat CentroidVirialEnergy.
    @test est.error < comps[1].error / 2.0
    @test est.error <= 1.15 * comps[2].error
    @test variance_reduction(cv).worst > 4.0
end

@testset "Replicas, pooling, executor consistency, and state IO" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 51, initial_extent = 1.5)
    moves = canonical_moves(s)

    # Calibrate and measure on Replicas with SerialEx, ThreadedEx, and KernelEx(HostLoop()).
    r_serial = Replicas(s, moves; count = 4, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 4, executor = ThreadedEx())
    r_kernel = Replicas(s, moves; count = 4, executor = KernelEx(HostLoop()))
    thermalise!(r_serial; steps = 4_000, executor = SerialEx())
    thermalise!(r_threaded; steps = 4_000, executor = ThreadedEx())
    thermalise!(r_kernel; steps = 4_000, executor = KernelEx(HostLoop()))

    cv_serial = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))
    cv_threaded = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))
    cv_kernel = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))

    w_serial = calibrate!(cv_serial, r_serial; steps = 4_000, every = 10, executor = SerialEx())
    w_threaded = calibrate!(cv_threaded, r_threaded; steps = 4_000, every = 10, executor = ThreadedEx())
    w_kernel = calibrate!(cv_kernel, r_kernel; steps = 4_000, every = 10, executor = KernelEx(HostLoop()))
    @test w_serial == w_threaded
    @test sum(w_kernel) ≈ 1.0 atol = 1.0e-12
    @test sample_count(cv_serial) == 0

    measure!(r_serial, (cv_serial,); steps = 8_000, every = 10, executor = SerialEx())
    measure!(r_threaded, (cv_threaded,); steps = 8_000, every = 10, executor = ThreadedEx())
    measure!(r_kernel, (cv_kernel,); steps = 8_000, every = 10, executor = KernelEx(HostLoop()))

    exact_2, _ = trapped_bosons(1.0, 8, 2, 2)
    @test control_variate_weights(cv_serial) == w_serial
    @test estimate(cv_serial) == estimate(cv_threaded)
    @test replica_error(cv_serial) == replica_error(cv_threaded)
    @test agrees(estimate(cv_serial), exact_2)
    @test agrees(estimate(cv_kernel), exact_2)
    @test estimate(cv_serial).chains == 4
    @test estimate(cv_kernel).chains == 4
    @test variance_reduction(cv_serial).best > 1.5
    @test variance_reduction(cv_kernel).best > 1.5
    @test_throws ArgumentError calibrate!(cv_serial, r_serial; steps = 1_000, every = 10, executor = SerialEx())

    # Manual pool! across independent systems with identical weights vs mismatched weights/windows.
    s1 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 61, initial_extent = 1.5)
    s2 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 62, initial_extent = 1.5)
    m1, m2 = canonical_moves(s1), canonical_moves(s2)
    thermalise!(s1, m1; steps = 2_000)
    thermalise!(s2, m2; steps = 2_000)
    w_shared = (0.1, -0.8, 1.7)
    e1 = ControlVariateEnergy(s1, (ThermodynamicEnergy(s1), VirialEnergy(s1), CentroidVirialEnergy(s1)); weights = w_shared)
    e2 = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2)); weights = w_shared)
    e_diff_w = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2)); weights = (0.2, -0.8, 1.6))
    e_diff_win = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2; window = 4)); weights = w_shared)
    measure!(s1, m1, (e1,); steps = 2_000, every = 10)
    measure!(s2, m2, (e2, e_diff_w, e_diff_win); steps = 2_000, every = 10)

    @test_throws ArgumentError pool!(e1, e_diff_w)
    @test_throws ArgumentError pool!(e1, e_diff_win)
    @test sample_count(e1) == 200
    pool!(e1, e2)
    @test sample_count(e1) == 400
    @test isfinite(replica_error(e1))

    # Checkpoint write_state / read_state! / pool_state! round-trip preserves calibrated weights.
    buf = IOBuffer()
    write_state(buf, s1, m1, (e1,))
    seekstart(buf)
    e_restored = ControlVariateEnergy(s1, (ThermodynamicEnergy(s1), VirialEnergy(s1), CentroidVirialEnergy(s1)))
    @test control_variate_weights(e_restored) != w_shared
    read_observables!(buf, (e_restored,))
    @test control_variate_weights(e_restored) == control_variate_weights(e1)
    @test estimate(e_restored) == estimate(e1)
    @test component_estimates(e_restored) == component_estimates(e1)

    # pool_state! refuses weight mismatch and succeeds on matching weights.
    seekstart(buf)
    e_wrong = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2)); weights = (0.2, -0.8, 1.6))
    @test_throws ArgumentError pool_state!((e_wrong,), buf)
    seekstart(buf)
    e_fresh = ControlVariateEnergy(s1, (ThermodynamicEnergy(s1), VirialEnergy(s1), CentroidVirialEnergy(s1)); weights = w_shared)
    pool_state!((e_fresh,), buf)
    @test estimate(e_fresh) == estimate(e1)

    # Idempotence of weight normalisation: calibrated and Float64-borderline weights round-trip
    # bit-for-bit when passed into a new ControlVariateEnergy for offline pooling.
    w_border = (0.1, -0.7, 1.6)
    eb1 = ControlVariateEnergy(s1, (ThermodynamicEnergy(s1), VirialEnergy(s1), CentroidVirialEnergy(s1)); weights = w_border)
    eb2 = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2)); weights = control_variate_weights(eb1))
    @test control_variate_weights(eb1) == control_variate_weights(eb2)
    measure!(s1, m1, (eb1,); steps = 200, every = 10)
    measure!(s2, m2, (eb2,); steps = 200, every = 10)
    pool!(eb1, eb2)
    @test sample_count(eb1) == 40

    ec1 = ControlVariateEnergy(s1, (ThermodynamicEnergy(s1), VirialEnergy(s1), CentroidVirialEnergy(s1)))
    w_cal_pool = calibrate!(ec1, s1, m1; steps = 2_000, every = 10)
    ec2 = ControlVariateEnergy(s2, (ThermodynamicEnergy(s2), VirialEnergy(s2), CentroidVirialEnergy(s2)); weights = w_cal_pool)
    @test control_variate_weights(ec1) == control_variate_weights(ec2)
    measure!(s1, m1, (ec1,); steps = 200, every = 10)
    measure!(s2, m2, (ec2,); steps = 200, every = 10)
    pool!(ec1, ec2)
    @test sample_count(ec1) == 40
end

@testset "Zero allocations in observe!" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 71, initial_extent = 1.5)
    cv2 = ControlVariateEnergy(s)
    cv3 = ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)))
    observe!(cv2, s)
    observe!(cv3, s)
    @test (@allocated observe!(cv2, s)) == 0
    @test (@allocated observe!(cv3, s)) == 0
    @test (@allocated sample_count(cv3)) == 0
end

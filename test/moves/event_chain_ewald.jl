# EventChainDisplace for 3D periodic Ewald interactions (EwaldCoulombInteraction,
# EwaldDipolarInteraction, and InteractionSum{EwaldCoulomb, Harmonic}):
#   (i) bit-for-bit horizon independence of `pair_event_distance`;
#   (ii) first-event survival against exact positive variation along rays (reciprocal-only
#        regime for Coulomb and dipolar, plus dipolar real-space thinning and hard-core
#        collisions);
#   (iii) exact finite-M stationarity with EventChainDisplace dominating the chain vs Displace.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: prepare_interaction, pair_event_distance,
    bead_term_vec, check_invariants, copy_configuration!

# ---- (i) Horizon independence ---------------------------------------------------------------

function check_ewald_horizon(U, L; N = 2, M = 4, β = 1.0, λ = 0.5, smax = 0.45 * L, nkeys = 24, seed = 1)
    Up = prepare_interaction(U, 3, β / M, λ, Box(Periodic(L); dim = 3))
    s = System(NoPotential(), Up; N, M, β, cell = Box(Periodic(L); dim = 3), λ, seed, cache_pairs = false, initial_extent = 1.0)
    rng = Xoshiro(seed + 7)
    found = same = 0
    for p in 1:N, q in 1:N, α in 1:3, dir in (-1.0, 1.0)
        p == q && continue
        for _ in 1:(nkeys ÷ (N * (N - 1)) + 1)
            key = rand(rng, UInt64)
            d = pair_event_distance(Up, s, p, q, α, dir, smax, key, 1.0)
            d < smax || continue
            found += 1
            same += all(h -> pair_event_distance(Up, s, p, q, α, dir, h, key, 1.0) === d, (d + 1.0e-5, d + 1.0e-3, 0.5 * (d + smax)))
        end
    end
    return found, same
end

@testset "EventChainDisplace: Ewald horizon independence" begin
    ewald_cases = (
        ("EwaldCoulomb", EwaldCoulombInteraction(1.0; tol = 1.0e-3), 6.0),
        ("EwaldDipolar", EwaldDipolarInteraction(1.5; rcore = 0.35, tol = 1.0e-3), 6.0),
        ("InteractionSum (Ewald + harmonic)", InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-3), HarmonicInteraction(0.4)), 6.0),
    )
    for (name, U, L) in ewald_cases
        @testset "$name" begin
            found, same = check_ewald_horizon(U, L)
            @test found > 8
            @test same == found
        end
    end
end

# ---- (ii) First-event survival and hard-core collisions -------------------------------------

function exact_ray_survival(E_fn, M, svals; npts = 400, jump_tol = 0.005)
    V = zeros(length(svals))
    unresolved = falses(length(svals))
    grid = range(0.0, svals[end]; length = npts + 1)
    for j in 1:M
        prev, acc, k = E_fn(j, 0.0), 0.0, 1
        for i in 1:npts
            e = E_fn(j, grid[i + 1])
            step = e - prev
            prev = e
            while k <= length(svals) && svals[k] <= grid[i + 1] + 1.0e-12
                V[k] += acc
                step > jump_tol && (unresolved[k] = true)
                k += 1
            end
            acc += isfinite(step) ? max(step, 0.0) : Inf
        end
        while k <= length(svals)
            V[k] += acc
            k += 1
        end
    end
    return exp.(-V), unresolved
end

survives(z; minimum_count = 12) = length(z) >= minimum_count && sqrt(sum(abs2, z) / length(z)) < 1.35 && maximum(abs, z) < 5.5

function fixed_ray_survival_scores(U, s, X, E_fn, α, dir, svals; ndraw = 1000, seed = 91)
    smax = svals[end]
    surv, unres = exact_ray_survival(E_fn, size(X, 2), svals; npts = 2000, jump_tol = 0.05)
    rng = Xoshiro(seed)
    alive = zeros(Int, length(svals))
    n_zero = 0
    for _ in 1:ndraw
        d = pair_event_distance(U, s, 1, 2, α, dir, smax, rand(rng, UInt64), 1.0)
        d == 0.0 && (n_zero += 1)
        alive .+= d .>= svals
    end
    z = Float64[]
    for k in eachindex(svals)
        p = surv[k]
        (unres[k] || p < 1.0e-3 || p > 1 - 1.0e-3) && continue
        push!(z, (alive[k] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
    end
    return z, n_zero
end

@testset "EventChainDisplace: Ewald first-event survival and hard-core collisions" begin
    vec_energy(U, τ) = (a, b, L) -> begin
        ring(x) = x - L * round(x / L)
        return τ * bead_term_vec(U, ring(a[1] - b[1]), ring(a[2] - b[2]), ring(a[3] - b[3]))
    end

    # Reciprocal-only regime (all r_perp >= 2.50 > rcut ≈ 2.30, real space identically 0)
    ew_configs = ((1.8, 2.0, 1.5), (1.3, 1.8, 1.9), (2.2, 2.2, 1.4))
    for U_spec in (
            EwaldCoulombInteraction(3.0; α = 1.15, tol = 1.0e-2),
            EwaldDipolarInteraction(12.0; axis = (1.0, 0.0, 0.0), rcore = 0.25, α = 1.15, tol = 1.0e-2),
        )
        L_ew = 6.0
        U_rec = prepare_interaction(U_spec, 3, 0.25, 0.5, Box(Periodic(L_ew); dim = 3))
        s = System(NoPotential(), U_rec; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L_ew); dim = 3), seed = 41, cache_pairs = false)
        smax_ew = 0.42 * L_ew
        svals = smax_ew .* [0.15, 0.35, 0.55, 0.75, 1.0]
        energy = vec_energy(U_rec, 0.25)
        rng = Xoshiro(42)
        z = Float64[]
        for (x_sep, y_sep, z_sep) in ew_configs
            X = zeros(3, 4, 2)
            X[1, :, 2] .= x_sep
            X[2, :, 2] .= y_sep
            X[3, :, 2] .= z_sep
            copy_configuration!(s, X, [1, 2])
            for dir in (-1.0, 1.0)
                a, b = zeros(3), zeros(3)
                E_fn = (j, t) -> begin
                    for d in 1:3
                        a[d] = X[d, j, 1] + (d == 1 ? dir * t : 0.0)
                        b[d] = X[d, j, 2]
                    end
                    return energy(a, b, L_ew)
                end
                surv, unres = exact_ray_survival(E_fn, 4, svals)
                alive = zeros(Int, length(svals))
                ndraw = 1000
                for _ in 1:ndraw
                    d = pair_event_distance(U_rec, s, 1, 2, 1, dir, smax_ew, rand(rng, UInt64), 1.0)
                    alive .+= d .>= svals
                end
                for k in eachindex(svals)
                    p = surv[k]
                    (unres[k] || p < 1.0e-3 || p > 1 - 1.0e-3) && continue
                    push!(z, (alive[k] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
                end
            end
        end
        @test survives(z; minimum_count = 12)
    end

    # EwaldDipolar real-space hard-core collision + sharp-bound real-space survival
    let L_ew = 8.0, rcore = 0.4, τ = 0.25
        U_dip = prepare_interaction(EwaldDipolarInteraction(1.5; axis = (1.0, 0.0, 0.0), rcore, α = 0.45, tol = 1.0e-2), 3, τ, 0.5, Box(Periodic(L_ew); dim = 3))
        s = System(NoPotential(), U_dip; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L_ew); dim = 3), seed = 61, cache_pairs = false)
        rng = Xoshiro(62)

        # (a) Head-to-tail attractive approach: smooth real-space rate is 0, so every draw stops at sc = prevfloat(0.85 - rcore).
        X_hit = zeros(3, 4, 2)
        X_hit[1, :, 1] .= -0.85
        copy_configuration!(s, X_hit, [1, 2])
        sc_expected = prevfloat(0.85 - rcore)
        for _ in 1:64
            d = pair_event_distance(U_dip, s, 1, 2, 1, 1.0, 2.0, rand(rng, UInt64), 1.0)
            @test d <= sc_expected
            @test abs(-0.85 + d) >= rcore
        end
        # Oblique approach with tiny D: every draw hits the exact hard-core distance prevfloat(0.6 - sqrt(rcore^2 - 0.2^2)).
        U_tiny = prepare_interaction(EwaldDipolarInteraction(1.0e-6; axis = (1.0, 0.0, 0.0), rcore, α = 0.45, tol = 1.0e-2), 3, τ, 0.5, Box(Periodic(L_ew); dim = 3))
        s_tiny = System(NoPotential(), U_tiny; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L_ew); dim = 3), seed = 63, cache_pairs = false)
        X_obl = zeros(3, 4, 2)
        X_obl[1, :, 1] .= -0.6
        X_obl[2, :, 1] .= 0.2
        copy_configuration!(s_tiny, X_obl, [1, 2])
        sc_obl = prevfloat(0.6 - sqrt(rcore^2 - 0.2^2))
        @test all(pair_event_distance(U_tiny, s_tiny, 1, 2, 1, 1.0, 2.0, rand(rng, UInt64), 1.0) === sc_obl for _ in 1:32)
        @test hypot(-0.6 + sc_obl, 0.2) >= rcore

        # (b) Head-to-tail receding ray where ∂_1 v_real attains the sharp bound D (P - 3 Q)
        X_rec = zeros(3, 4, 2)
        X_rec[1, :, 1] .= 0.55
        copy_configuration!(s, X_rec, [1, 2])
        energy = vec_energy(U_dip, τ)
        a, b = zeros(3), zeros(3)
        E_fn = (j, t) -> begin
            a[1] = X_rec[1, j, 1] + t
            a[2] = X_rec[2, j, 1]
            a[3] = X_rec[3, j, 1]
            b[1] = X_rec[1, j, 2]
            b[2] = X_rec[2, j, 2]
            b[3] = X_rec[3, j, 2]
            return energy(a, b, L_ew)
        end
        z_sr, n_zero = fixed_ray_survival_scores(U_dip, s, X_rec, E_fn, 1, 1.0, [0.004, 0.01, 0.02, 0.035, 0.055]; ndraw = 1000, seed = 64)
        @test n_zero == 0
        @test survives(z_sr; minimum_count = 4)

        # (c) Tilted-axis real-space receding ray (axis = (1, 1, 1), rperp ≈ 0.5)
        U_tilt = prepare_interaction(EwaldDipolarInteraction(2.0; axis = (1.0, 1.0, 1.0), rcore = 0.25, α = 0.45, tol = 1.0e-2), 3, τ, 0.5, Box(Periodic(L_ew); dim = 3))
        s_tilt = System(NoPotential(), U_tilt; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L_ew); dim = 3), seed = 65, cache_pairs = false)
        X_tilt = zeros(3, 4, 2)
        X_tilt[1, :, 1] .= 0.55
        X_tilt[2, :, 1] .= 0.35
        X_tilt[3, :, 1] .= 0.35
        copy_configuration!(s_tilt, X_tilt, [1, 2])
        energy_t = vec_energy(U_tilt, τ)
        E_fn_t = (j, t) -> begin
            a[1] = X_tilt[1, j, 1] + t
            a[2] = X_tilt[2, j, 1]
            a[3] = X_tilt[3, j, 1]
            b[1] = X_tilt[1, j, 2]
            b[2] = X_tilt[2, j, 2]
            b[3] = X_tilt[3, j, 2]
            return energy_t(a, b, L_ew)
        end
        z_tilt, n_zero_t = fixed_ray_survival_scores(U_tilt, s_tilt, X_tilt, E_fn_t, 1, 1.0, [0.015, 0.04, 0.08, 0.14, 0.22]; ndraw = 1000, seed = 66)
        @test n_zero_t == 0
        @test survives(z_tilt; minimum_count = 4)
    end
end

# ---- (iii) Exact finite-M stationarity (EventChainDisplace dominating) ----------------------

function compare_with_displace(make_sys, chain_length; steps = 6_000, therm = 1_000, every = 10)
    s_ref = make_sys(501)
    m_ref = (Displace(0.8; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    thermalise!(s_ref, m_ref; steps = therm)
    o_ref = (E = ThermodynamicEnergy(s_ref), R = PairDistance(s_ref))
    measure!(s_ref, m_ref, o_ref; steps, every)

    s_ec = make_sys(602)
    m_ec = (EventChainDisplace(chain_length; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    thermalise!(s_ec, m_ec; steps = therm)
    o_ec = (E = ThermodynamicEnergy(s_ec), R = PairDistance(s_ec))
    measure!(s_ec, m_ec, o_ec; steps, every)

    @test check_invariants(s_ec)
    @test acceptance_rate(m_ec[1]) == 1.0
    for k in keys(o_ref)
        er, ee = estimate(o_ref[k]), estimate(o_ec[k])
        @test abs(er.mean - ee.mean) / hypot(er.error, ee.error) < 4.0
    end
    return nothing
end

@testset "EventChainDisplace: exact finite-M stationarity (Ewald)" begin
    # 1. EwaldCoulombInteraction (bulk & trapped) vs Displace
    U_coulomb = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 0.25, 0.5, Box(Periodic(6.0); dim = 3))
    compare_with_displace(
        seed -> System(NoPotential(), U_coulomb; N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = seed + 830),
        2.5
    )
    U_coulomb_trap = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 0.25, 0.5, Box(Periodic(10.0); dim = 3))
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_coulomb_trap; N = 2, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 3), seed = seed + 840, initial_extent = 1.5),
        2.5
    )

    # 2. EwaldDipolarInteraction (rcore > 0, tilted axis) vs Displace
    U_dip = prepare_interaction(EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), rcore = 0.35, tol = 1.0e-3), 3, 0.25, 0.5, Box(Periodic(6.0); dim = 3))
    compare_with_displace(
        seed -> System(NoPotential(), U_dip; N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = seed + 850),
        2.0; steps = 5_000, therm = 1_000,
    )

    # 3. InteractionSum: Ewald Coulomb + harmonic in trap
    U_sum = prepare_interaction(
        InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-3), HarmonicInteraction(0.4)),
        3, 0.25, 0.5, Box(Periodic(8.0); dim = 3),
    )
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_sum; N = 2, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 3), seed = seed + 870, initial_extent = 1.2),
        2.0
    )
end

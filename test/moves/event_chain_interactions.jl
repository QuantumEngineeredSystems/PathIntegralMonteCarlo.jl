# EventChainDisplace for short-range and exact-propagator Primitive interactions
# (LiebLinigerInteraction, InverseSquareInteraction, PrimitivePairInteraction{TabulatedPairPotential},
# and InteractionSum{ContactInteraction, Tabulated}):
#   (i) bit-for-bit horizon independence of `pair_event_distance`;
#   (ii) first-event survival against exact positive variation along rays, including pure
#        Region II 2D/3D InverseSquarePropagator (routine small τ = 0.05 and β = 2.0);
#   (iii) exact finite-M stationarity with EventChainDisplace dominating the chain against
#         exact finite-M pair_reference and Displace.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: prepare_interaction, pair_event_distance,
    pair_action, bead_term, link_geometry, check_invariants, copy_configuration!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

# Non-monotone tabulated potential with repulsive core, attractive well, and soft barrier.
function make_well_tabulated(; rmax_tab = 3.0, n = 45)
    r = collect(range(0.3, rmax_tab; length = n))
    u = [3.0 * exp(-2.5 * x) - 1.8 * exp(-1.2 * (x - 1.2)^2) + 0.6 * exp(-2.0 * (x - 2.0)^2) for x in r]
    return TabulatedPairPotential(r, u)
end

# ---- (i) Horizon independence ---------------------------------------------------------------

function check_pair_horizon(U, dim, L, λ; N = 2, M = 4, β = 1.0, smax = 0.45 * L, nkeys = 24, seed = 1)
    Up = prepare_interaction(U, dim, β / M, λ, Box(Periodic(L); dim))
    s = System(NoPotential(), Up; N, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false, initial_extent = 1.0)
    rng = Xoshiro(seed + 7)
    found = same = 0
    for p in 1:N, q in 1:N, α in 1:dim, dir in (-1.0, 1.0)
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

@testset "EventChainDisplace: short-range and propagator horizon independence" begin
    tab = make_well_tabulated()
    pair_cases = (
        ("LiebLinigerInteraction", LiebLinigerInteraction(2.5), 1, 6.0, 0.5),
        ("InverseSquareInteraction 1D", InverseSquareInteraction(1.5), 1, 6.0, 0.5),
        ("InverseSquareInteraction 2D", InverseSquareInteraction(1.5), 2, 6.0, 0.5),
        ("InverseSquareInteraction 3D", InverseSquareInteraction(1.5), 3, 6.0, 0.5),
        ("Tabulated (Hard)", PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.Hard), 3, 6.0, 0.5),
        ("Tabulated (ShiftedForce)", PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce), 3, 6.0, 0.5),
        ("InteractionSum (contact + tabulated)", InteractionSum(ContactInteraction(1.0; rmax = 1.5, ngrid = 16), PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)), 2, 10.0, 0.5),
    )
    for (name, U, dim, L, λ) in pair_cases
        @testset "$name" begin
            found, same = check_pair_horizon(U, dim, L, λ; N = 2)
            @test found > 8
            @test same == found
        end
    end
end

# ---- (ii) First-event survival against exact positive variation -----------------------------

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

function pair_survival_scores(spec, energy_of; dim, L, β = 1.0, M = 4, λ = 0.5, smax = 2.0, crit = 0.5 * L, nsnap = 3, ndraw = 500, seed = 31)
    τ = β / M
    U = prepare_interaction(spec, dim, τ, λ, Box(Periodic(L); dim))
    s = System(NoPotential(), U; N = 2, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false, initial_extent = min(1.5, 0.4 * L))
    moves = (Displace(0.8; weight = 8), Reshape(2))
    thermalise!(s, moves; steps = 150)
    rng = Xoshiro(seed + 1)
    energy = energy_of(U, τ, λ)
    ring(x) = x - L * round(x / L)
    svals = smax .* [0.1, 0.25, 0.5, 0.75, 1.0]
    z = Float64[]
    snaps = 0
    while snaps < nsnap
        measure!(s, moves, (); steps = 25, every = 25)
        X = copy(positions(s))
        closest = minimum(sqrt(sum(d -> ring(X[d, j, 1] - X[d, j, 2])^2, 1:dim)) for j in 1:M)
        closest < crit || continue
        snaps += 1
        for α in 1:dim, dir in (-1.0, 1.0)
            a, a′, b, b′, δ = zeros(dim), zeros(dim), zeros(dim), zeros(dim), zeros(dim)
            E_fn = (j, t) -> begin
                j′ = j == M ? 1 : j + 1
                for d in 1:dim
                    a[d] = X[d, j, 1] + (d == α ? dir * t : 0.0)
                    a′[d] = X[d, j′, 1] + (d == α ? dir * t : 0.0)
                    b[d] = X[d, j, 2]
                    b′[d] = X[d, j′, 2]
                end
                return energy(a, a′, b, b′, δ, L)
            end
            surv, unres = exact_ray_survival(E_fn, M, svals)
            alive = zeros(Int, length(svals))
            for _ in 1:ndraw
                d = pair_event_distance(U, s, 1, 2, α, dir, smax, rand(rng, UInt64), 1.0)
                alive .+= d .>= svals
            end
            for k in eachindex(svals)
                p = surv[k]
                (unres[k] || p < 1.0e-3 || p > 1 - 1.0e-3) && continue
                push!(z, (alive[k] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
            end
        end
    end
    return z
end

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

@testset "EventChainDisplace: short-range and propagator first-event survival" begin
    prop_energy(U, τ, λ) = (a, a′, b, b′, δ, L) -> -pair_action(U, link_geometry(U, a, a′, b, b′, δ, L)..., τ, λ)
    prim_energy(U, τ, λ) = (a, a′, b, b′, δ, L) -> τ * bead_term(U, first(link_geometry(U, a, a′, b, b′, δ, L)))

    @test survives(pair_survival_scores(LiebLinigerInteraction(3.0), prop_energy; dim = 1, L = 6.0, smax = 2.8, nsnap = 4))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 1, L = 6.0, smax = 2.8, nsnap = 4))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 2, L = 6.0, smax = 2.5, nsnap = 2, ndraw = 350))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 3, L = 6.0, smax = 2.5, nsnap = 2, ndraw = 300))

    # Pure 2D and 3D InverseSquarePropagator Region II (x < 0, x' > 0 on every link throughout the ray)
    for dim in (2, 3)
        M, β, L, λ, g = 4, 2.0, 8.0, 0.5, 2.0
        τ = β / M
        U = prepare_interaction(InverseSquareInteraction(g), dim, τ, λ, Box(Periodic(L); dim))
        s = System(NoPotential(), U; N = 2, M, β, cell = Box(Periodic(L); dim), λ, seed = 43 + dim, cache_pairs = false)
        X = zeros(dim, M, 2)
        for j in 1:M
            if isodd(j)
                X[1, j, 1] = -0.8
                X[2, j, 1] = 0.15
            else
                X[1, j, 1] = 0.4
                X[2, j, 1] = 1.2
            end
        end
        copy_configuration!(s, X, [1, 2])
        energy = prop_energy(U, τ, λ)
        a, a′, b, b′, δ = zeros(dim), zeros(dim), zeros(dim), zeros(dim), zeros(dim)
        E_fn = (j, t) -> begin
            j′ = j == M ? 1 : j + 1
            for d in 1:dim
                a[d] = X[d, j, 1] + (d == 1 ? t : 0.0)
                a′[d] = X[d, j′, 1] + (d == 1 ? t : 0.0)
                b[d] = X[d, j, 2]
                b′[d] = X[d, j′, 2]
            end
            return energy(a, a′, b, b′, δ, L)
        end
        svals = 0.78 .* [0.15, 0.35, 0.55, 0.75, 1.0]
        z, n_zero = fixed_ray_survival_scores(U, s, X, E_fn, 1, 1.0, svals; ndraw = 1000, seed = 50 + dim)
        @test n_zero == 0
        @test survives(z; minimum_count = 4)
    end

    # Small-τ (τ = 0.05) 3D InverseSquarePropagator Region II:
    # (a) well-conditioned τ = 0.05 Region II survival match (2 Region II links + 1 Region III link);
    # (b) extreme spread ≈ 35.5 point verifying zero fake d == 0 events and finite completion.
    let dim = 3, M = 3, β = 0.15, L = 8.0, λ = 0.5, g = 1.5
        τ = β / M
        U = prepare_interaction(InverseSquareInteraction(g), dim, τ, λ, Box(Periodic(L); dim))
        s = System(NoPotential(), U; N = 2, M, β, cell = Box(Periodic(L); dim), λ, seed = 55, cache_pairs = false)
        X = zeros(dim, M, 2)
        X[1, 1, 1] = -0.5
        X[2, 1, 1] = 0.12
        X[1, 2, 1] = 0.3
        X[2, 2, 1] = 0.3
        X[1, 3, 1] = 0.3
        X[2, 3, 1] = 0.3
        copy_configuration!(s, X, [1, 2])
        energy = prop_energy(U, τ, λ)
        a, a′, b, b′, δ = zeros(dim), zeros(dim), zeros(dim), zeros(dim), zeros(dim)
        E_fn = (j, t) -> begin
            j′ = j == M ? 1 : j + 1
            for d in 1:dim
                a[d] = X[d, j, 1] + (d == 1 ? t : 0.0)
                a′[d] = X[d, j′, 1] + (d == 1 ? t : 0.0)
                b[d] = X[d, j, 2]
                b′[d] = X[d, j′, 2]
            end
            return energy(a, a′, b, b′, δ, L)
        end
        svals = [0.04, 0.1, 0.18, 0.28, 0.4]
        z, n_zero = fixed_ray_survival_scores(U, s, X, E_fn, 1, 1.0, svals; ndraw = 600, seed = 56)
        @test n_zero == 0
        @test survives(z; minimum_count = 4)

        X[1, 1, 1] = -1.588
        X[2, 1, 1] = 0.008
        X[1, 2, 1] = 1.062
        X[2, 2, 1] = 0.504
        X[1, 3, 1] = 1.062
        X[2, 3, 1] = 0.504
        copy_configuration!(s, X, [1, 2])
        rng = Xoshiro(57)
        ds = [pair_event_distance(U, s, 1, 2, 1, 1.0, 0.5, rand(rng, UInt64), 1.0) for _ in 1:32]
        @test all(d -> d > 0.0, ds)
        @test any(d -> d < 0.5, ds)
    end

    tab = make_well_tabulated()
    @test survives(pair_survival_scores(PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.Hard), prim_energy; dim = 2, L = 7.0, smax = 2.8, crit = 2.8, nsnap = 4))
    @test survives(pair_survival_scores(PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce), prim_energy; dim = 2, L = 7.0, smax = 2.8, crit = 2.8, nsnap = 4))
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

@testset "EventChainDisplace: exact finite-M stationarity (short-range and propagators)" begin
    # 1. LiebLinigerInteraction in 1D HarmonicTrap vs exact pair_reference
    let β = 1.0, M = 4, U = LiebLinigerInteraction(2.5)
        ref = pair_reference(τ -> prepare_interaction(U, 1, τ, 0.5, Box(Periodic(16.0); dim = 1)), Primitive(), β, M; dim = 1, k = 1.0, λ = 0.5, n = 81, X = 8.0)
        s = System(HarmonicTrap(1.0), U; N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), seed = 801, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 1_000)
        E, C = ThermodynamicEnergy(s), PermutationCycles(s)
        measure!(s, moves, (E, C); steps = 8_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.E[3]; nσ = 4.5)
        @test agrees(estimate(C), ref.exchange; nσ = 4.5)
    end

    # 2. InverseSquareInteraction (1D & 2D) in HarmonicTrap vs exact pair_reference
    for (dim, ref_kw, seed) in (
            (1, (; n = 81, X = 8.0), 802),
            (2, (; n = 24, ny = 18, lmax = 5), 803),
        )
        U = InverseSquareInteraction(1.2)
        β, M = 1.0, 4
        ref = pair_reference(τ -> prepare_interaction(U, dim, τ, 0.5, Box(Periodic(16.0); dim)), Primitive(), β, M; dim, k = 1.0, λ = 0.5, ref_kw...)
        s = System(HarmonicTrap(1.0), U; N = 2, M, β, cell = Box(Periodic(16.0); dim), seed, initial_extent = 1.0)
        moves = (EventChainDisplace(1.5; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 800)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = dim == 1 ? 8_000 : 4_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy_distinguishable; nσ = 4.5)
    end

    # 3. PrimitivePairInteraction{TabulatedPairPotential} (Hard & ShiftedForce) vs Displace
    tab = make_well_tabulated()
    for (cut, seed_base) in ((CutoffMode.Hard, 810), (CutoffMode.ShiftedForce, 820))
        U = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = cut)
        compare_with_displace(
            seed -> System(HarmonicTrap(0.5), U; N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 3), seed = seed + seed_base, initial_extent = 1.5),
            2.5
        )
    end

    # 4. InteractionSum: contact + tabulated in trap
    U_sum1 = prepare_interaction(
        InteractionSum(ContactInteraction(1.0; rmax = 2.0, ngrid = 24), PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        2, 0.25, 0.5, Box(Periodic(16.0); dim = 2),
    )
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_sum1; N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = seed + 860, initial_extent = 1.5),
        2.0
    )
end

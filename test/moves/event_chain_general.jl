# EventChainDisplace for external potentials (HarmonicTrap, OpticalLattice, StandingWaves)
# and general Primitive-action interactions (LiebLinigerInteraction, InverseSquareInteraction,
# PrimitivePairInteraction{TabulatedPairPotential}, EwaldCoulombInteraction,
# EwaldDipolarInteraction, and InteractionSum):
#   (i) bit-for-bit horizon independence of `external_event_distance` and `pair_event_distance`;
#   (ii) first-event survival against exact positive variation of the action along rays;
#   (iii) exact finite-M stationarity with EventChainDisplace dominating the chain against
#         exact finite-M references (analytic / transfer matrix / pair_reference) and Displace.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: prepare_interaction, pair_event_distance, external_event_distance,
    potential, pair_action, bead_term, bead_term_vec, link_geometry, check_invariants, copy_configuration!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

# Non-monotone tabulated potential with repulsive core, attractive well, and soft barrier.
function make_well_tabulated(; rmax_tab = 3.0, n = 45)
    r = collect(range(0.3, rmax_tab; length = n))
    u = [3.0 * exp(-2.5 * x) - 1.8 * exp(-1.2 * (x - 1.2)^2) + 0.6 * exp(-2.0 * (x - 2.0)^2) for x in r]
    return TabulatedPairPotential(r, u)
end

# ---- (i) Horizon independence ---------------------------------------------------------------

function check_pair_horizon(U, dim, L, λ; N = 2, M = 4, β = 1.0, smax = 0.45 * L, nsnap = 1, nkeys = 24, seed = 1)
    Up = prepare_interaction(U, dim, β / M, λ, L)
    s = System(NoPotential(), Up; N, M, β, L, λ, dim, seed, cache_pairs = false, initial_extent = 1.0)
    moves = (Displace(0.5; weight = 4), Reshape(2))
    thermalise!(s, moves; steps = 50)
    rng = Xoshiro(seed + 7)
    found = same = 0
    for _ in 1:nsnap
        measure!(s, moves, (); steps = 10, every = 10)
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
    end
    return found, same
end

function check_external_horizon(V, dim, L; N = 2, M = 4, β = 1.0, λ = 0.5, smax = 0.45 * L, nsnap = 1, nkeys = 24, seed = 1)
    s = System(V, NoInteraction(); N, M, β, L, λ, dim, seed, cache_pairs = false, initial_extent = 1.0)
    moves = (Displace(0.5; weight = 4), Reshape(2))
    thermalise!(s, moves; steps = 50)
    rng = Xoshiro(seed + 13)
    found = same = 0
    for _ in 1:nsnap
        measure!(s, moves, (); steps = 10, every = 10)
        for p in 1:N, α in 1:dim, dir in (-1.0, 1.0)
            for _ in 1:(nkeys ÷ N + 1)
                key = rand(rng, UInt64)
                d = external_event_distance(V, s, p, α, dir, smax, key)
                d < smax || continue
                found += 1
                same += all(h -> external_event_distance(V, s, p, α, dir, h, key) === d, (d + 1.0e-5, d + 1.0e-3, 0.5 * (d + smax)))
            end
        end
    end
    return found, same
end

@testset "EventChainDisplace: horizon independence of new potentials and interactions" begin
    tab = make_well_tabulated()
    ext_cases = (
        ("HarmonicTrap", HarmonicTrap(1.5), 2, 16.0),
        ("OpticalLattice (paired)", OpticalLattice(3.0, lattice_angles(1)), 2, 6.0),
        ("OpticalLattice (unpaired)", OpticalLattice(3.0, [2π, -2π, 0.0], [0.0, 2π, -2π]), 2, 6.0),
        ("StandingWaves", StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5), 2, 6.0),
    )
    for (name, V, dim, L) in ext_cases
        @testset "external: $name" begin
            found, same = check_external_horizon(V, dim, L)
            @test found > 10
            @test same == found
        end
    end

    pair_cases = (
        ("LiebLinigerInteraction", LiebLinigerInteraction(2.5), 1, 6.0, 0.5),
        ("InverseSquareInteraction 1D", InverseSquareInteraction(1.5), 1, 6.0, 0.5),
        ("InverseSquareInteraction 2D", InverseSquareInteraction(1.5), 2, 6.0, 0.5),
        ("InverseSquareInteraction 3D", InverseSquareInteraction(1.5), 3, 6.0, 0.5),
        ("Tabulated (Hard)", PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.Hard), 3, 6.0, 0.5),
        ("Tabulated (ShiftedForce)", PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce), 3, 6.0, 0.5),
        ("EwaldCoulomb", EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 6.0, 0.5),
        ("EwaldDipolar", EwaldDipolarInteraction(0.5; rcore = 0.35, tol = 1.0e-3), 3, 6.0, 0.5),
        ("InteractionSum (contact + tabulated)", InteractionSum(ContactInteraction(1.0; rmax = 1.5, ngrid = 16), PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)), 2, 10.0, 0.5),
        ("InteractionSum (Ewald + harmonic)", InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-3), HarmonicInteraction(0.4)), 3, 6.0, 0.5),
    )
    for (name, U, dim, L, λ) in pair_cases
        @testset "pair: $name" begin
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

function external_survival_scores(V; dim, L, β = 1.0, M = 4, λ = 0.5, smax = 2.0, nsnap = 4, ndraw = 800, seed = 21)
    τ = β / M
    s = System(V, NoInteraction(); N = 1, M, β, L, λ, dim, seed, cache_pairs = false, initial_extent = min(1.5, 0.4 * L))
    moves = (Displace(0.8; weight = 8), Reshape(2))
    thermalise!(s, moves; steps = 500)
    rng = Xoshiro(seed + 1)
    svals = smax .* [0.1, 0.25, 0.5, 0.75, 1.0]
    wrap_x(x) = x - L * floor((x + 0.5 * L) / L)
    z = Float64[]
    for _ in 1:nsnap
        measure!(s, moves, (); steps = 25, every = 25)
        X = copy(positions(s))
        for α in 1:dim, dir in (-1.0, 1.0)
            pt = zeros(dim)
            E_fn = (j, t) -> begin
                for d in 1:dim
                    pt[d] = d == α ? wrap_x(X[d, j, 1] + dir * t) : X[d, j, 1]
                end
                return τ * potential(V, pt)
            end
            surv, unres = exact_ray_survival(E_fn, M, svals)
            alive = zeros(Int, length(svals))
            for _ in 1:ndraw
                d = external_event_distance(V, s, 1, α, dir, smax, rand(rng, UInt64))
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

function pair_survival_scores(spec, energy_of; dim, L, β = 1.0, M = 4, λ = 0.5, smax = 2.0, crit = 0.5 * L, nsnap = 4, ndraw = 800, seed = 31)
    τ = β / M
    U = prepare_interaction(spec, dim, τ, λ, L)
    s = System(NoPotential(), U; N = 2, M, β, L, λ, dim, seed, cache_pairs = false, initial_extent = min(1.5, 0.4 * L))
    moves = (Displace(0.8; weight = 8), Reshape(2))
    thermalise!(s, moves; steps = 600)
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

@testset "EventChainDisplace: first-event survival of new potentials and interactions" begin
    # External potentials
    @test survives(external_survival_scores(HarmonicTrap(1.2); dim = 2, L = 12.0, smax = 3.0))
    @test survives(external_survival_scores(HarmonicTrap(-0.2); dim = 1, L = 6.0, smax = 2.9))
    @test survives(external_survival_scores(OpticalLattice(2.5, lattice_angles(1)); dim = 2, L = 4.0, smax = 1.8))
    @test survives(external_survival_scores(OpticalLattice(2.5, [2π, -2π, 0.0], [0.0, 2π, -2π]); dim = 2, L = 4.0, smax = 1.8))
    @test survives(external_survival_scores(StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5); dim = 2, L = 6.0, smax = 2.5))

    # Pair interactions
    prop_energy(U, τ, λ) = (a, a′, b, b′, δ, L) -> -pair_action(U, link_geometry(U, a, a′, b, b′, δ, L)..., τ, λ)
    prim_energy(U, τ, λ) = (a, a′, b, b′, δ, L) -> τ * bead_term(U, first(link_geometry(U, a, a′, b, b′, δ, L)))
    vec_energy(U, τ, λ) = (a, a′, b, b′, δ, L) -> begin
        ring(x) = x - L * round(x / L)
        return τ * bead_term_vec(U, ring(a[1] - b[1]), ring(a[2] - b[2]), ring(a[3] - b[3]))
    end

    @test survives(pair_survival_scores(LiebLinigerInteraction(3.0), prop_energy; dim = 1, L = 6.0, smax = 2.8, nsnap = 6))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 1, L = 6.0, smax = 2.8, nsnap = 6))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 2, L = 6.0, smax = 2.5, nsnap = 3, ndraw = 500))
    @test survives(pair_survival_scores(InverseSquareInteraction(1.5), prop_energy; dim = 3, L = 6.0, smax = 2.5, nsnap = 3, ndraw = 400))

    tab = make_well_tabulated()
    @test survives(pair_survival_scores(PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.Hard), prim_energy; dim = 2, L = 7.0, smax = 2.8, crit = 2.8, nsnap = 4))
    @test survives(pair_survival_scores(PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce), prim_energy; dim = 2, L = 7.0, smax = 2.8, crit = 2.8, nsnap = 4))

    # EwaldCoulomb & EwaldDipolar: reciprocal-only regime (all r_perp >= 2.50 > rcut ≈ 2.30, real space identically 0)
    ew_configs = ((1.8, 2.0, 1.5), (1.3, 1.8, 1.9), (2.2, 2.2, 1.4))
    for U_spec in (
            EwaldCoulombInteraction(3.0; α = 1.15, tol = 1.0e-2),
            EwaldDipolarInteraction(12.0; axis = (1.0, 0.0, 0.0), rcore = 0.25, α = 1.15, tol = 1.0e-2),
        )
        L_ew = 6.0
        U_rec = prepare_interaction(U_spec, 3, 0.25, 0.5, L_ew)
        s = System(NoPotential(), U_rec; dim = 3, N = 2, M = 4, β = 1.0, L = L_ew, seed = 41, cache_pairs = false)
        smax_ew = 0.42 * L_ew
        svals = smax_ew .* [0.15, 0.35, 0.55, 0.75, 1.0]
        energy = vec_energy(U_rec, 0.25, 0.5)
        rng = Xoshiro(42)
        z = Float64[]
        for (x_sep, y_sep, z_sep) in ew_configs
            X = zeros(3, 4, 2)
            X[1, :, 2] .= x_sep
            X[2, :, 2] .= y_sep
            X[3, :, 2] .= z_sep
            copy_configuration!(s, X, [1, 2])
            for dir in (-1.0, 1.0)
                a, b, z0 = zeros(3), zeros(3), zeros(3)
                E_fn = (j, t) -> begin
                    for d in 1:3
                        a[d] = X[d, j, 1] + (d == 1 ? dir * t : 0.0)
                        b[d] = X[d, j, 2]
                    end
                    return energy(a, a, b, b, z0, L_ew)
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
end

# ---- (iii) Exact finite-M stationarity (EventChainDisplace dominating) ----------------------

function compare_with_displace(make_sys, chain_length; steps = 15_000, therm = 2_000, every = 10, with_permute = true)
    s_ref = make_sys(501)
    m_ref = with_permute ?
        (Displace(0.8; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1)) :
        (Displace(0.8; weight = 8), Reshape(2; weight = 2))
    thermalise!(s_ref, m_ref; steps = therm)
    o_ref = (E = ThermodynamicEnergy(s_ref), R = PairDistance(s_ref))
    measure!(s_ref, m_ref, o_ref; steps, every)

    s_ec = make_sys(602)
    m_ec = with_permute ?
        (EventChainDisplace(chain_length; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1)) :
        (EventChainDisplace(chain_length; weight = 8), Reshape(2; weight = 2))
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

@testset "EventChainDisplace: exact finite-M stationarity (external potentials)" begin
    # 1. Single particle in 1D HarmonicTrap (N = 1: velocity reflection alone) vs exact_energy_1
    let β = 1.0, M = 4
        s = System(HarmonicTrap(1.0), NoInteraction(); dim = 1, N = 1, M, β, L = 16.0, seed = 701, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E, V = ThermodynamicEnergy(s), VirialEnergy(s)
        measure!(s, moves, (E, V); steps = 15_000, every = 10)
        @test check_invariants(s)
        exact_E = exact_energy_1(β, M, 1)
        @test agrees(estimate(E), exact_E; nσ = 4.5)
        @test agrees(estimate(V), exact_E; nσ = 4.5)
    end

    # 2. Two interacting bosons in 2D HarmonicTrap vs exact_energy_2, exact_pair_r2, exchange_probability
    let β = 1.0, M = 4, κ = 0.8
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); dim = 2, N = 2, M, β, L = 16.0, seed = 702, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, R, C = ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)
        measure!(s, moves, (E, R, C); steps = 15_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), exact_energy_2(β, M, 2; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(R), exact_pair_r2(β, M, 2; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(C), exchange_probability(β, M, 2, κ); nσ = 4.5)
    end

    # 3. Single particle in 1D StandingWaves vs exact finite-M transfer matrix
    let V = StandingWaves([2.5 => [π]]), β = 1.0, M = 4, L = 4.0, λ = 0.5
        ref = transfer_matrix(V, L, λ, β / M, M; n = 48, dim = 1)
        s = System(V, NoInteraction(); dim = 1, N = 1, M, β, L, λ, seed = 703)
        moves = (EventChainDisplace(1.5; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = 15_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy; nσ = 4.5)
    end

    # 4. Single particle in 2D OpticalLattice (paired) vs exact 2D transfer matrix
    let V = OpticalLattice(2.0, lattice_angles(1)), β = 1.0, M = 4, L = 2.0, λ = 0.5
        ref = transfer_matrix(V, L, λ, β / M, M; n = 12, dim = 2)
        s = System(V, NoInteraction(); dim = 2, N = 1, M, β, L, λ, seed = 704)
        moves = (EventChainDisplace(1.0; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = 12_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy; nσ = 4.5)
    end

    # 5. Interacting bosons in 2D OpticalLattice (unpaired) and multi-wave StandingWaves vs Displace
    V_unp = OpticalLattice(2.0, [2π, -2π, 0.0], [0.0, 2π, -2π])
    compare_with_displace(
        seed -> System(V_unp, HarmonicInteraction(0.4); dim = 2, N = 2, M = 4, β = 1.0, L = 4.0, seed),
        1.5; steps = 8_000, therm = 1_500,
    )
    V_sw = StandingWaves([1.5 => [π, 0.0], 1.5 => [0.0, π], 1.0 => [π, π]])
    compare_with_displace(
        seed -> System(V_sw, HarmonicInteraction(0.4); dim = 2, N = 2, M = 4, β = 1.0, L = 4.0, seed),
        1.5; steps = 8_000, therm = 1_500,
    )
end

@testset "EventChainDisplace: exact finite-M stationarity (general interactions)" begin
    # 1. LiebLinigerInteraction in 1D HarmonicTrap vs exact pair_reference
    let β = 1.0, M = 4, U = LiebLinigerInteraction(2.5)
        ref = pair_reference(τ -> prepare_interaction(U, 1, τ, 0.5, 16.0), Primitive(), β, M; dim = 1, k = 1.0, λ = 0.5, n = 81, X = 8.0)
        s = System(HarmonicTrap(1.0), U; dim = 1, N = 2, M, β, L = 16.0, seed = 801, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, C = ThermodynamicEnergy(s), PermutationCycles(s)
        measure!(s, moves, (E, C); steps = 15_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.E[3]; nσ = 4.5)
        @test agrees(estimate(C), ref.exchange; nσ = 4.5)
    end

    # 2. InverseSquareInteraction (1D & 2D) in HarmonicTrap vs exact pair_reference
    for (dim, ref_kw, seed) in (
            (1, (; n = 81, X = 8.0), 802),
            (2, (; n = 30, ny = 24, lmax = 6), 803),
        )
        U = InverseSquareInteraction(1.2)
        β, M = 1.0, 4
        ref = pair_reference(τ -> prepare_interaction(U, dim, τ, 0.5, 16.0), Primitive(), β, M; dim, k = 1.0, λ = 0.5, ref_kw...)
        s = System(HarmonicTrap(1.0), U; dim, N = 2, M, β, L = 16.0, seed, initial_extent = 1.0)
        moves = (EventChainDisplace(1.5; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 1_500)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = dim == 1 ? 15_000 : 8_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy_distinguishable; nσ = 4.5)
    end

    # 3. PrimitivePairInteraction{TabulatedPairPotential} (Hard & ShiftedForce) vs Displace
    tab = make_well_tabulated()
    for (cut, seed_base) in ((CutoffMode.Hard, 810), (CutoffMode.ShiftedForce, 820))
        U = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = cut)
        compare_with_displace(
            seed -> System(HarmonicTrap(0.5), U; dim = 3, N = 2, M = 4, β = 1.0, L = 16.0, seed = seed + seed_base, initial_extent = 1.5),
            2.5; steps = 8_000, therm = 1_500,
        )
    end

    # 4. EwaldCoulombInteraction (bulk & trapped) vs Displace
    U_coulomb = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 0.25, 0.5, 6.0)
    compare_with_displace(
        seed -> System(NoPotential(), U_coulomb; dim = 3, N = 2, M = 4, β = 1.0, L = 6.0, seed = seed + 830),
        2.5; steps = 6_000, therm = 1_000,
    )
    U_coulomb_trap = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 0.25, 0.5, 10.0)
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_coulomb_trap; dim = 3, N = 2, M = 4, β = 1.0, L = 10.0, seed = seed + 840, initial_extent = 1.5),
        2.5; steps = 6_000, therm = 1_000,
    )

    # 5. EwaldDipolarInteraction (rcore > 0, tilted axis) vs Displace
    U_dip = prepare_interaction(EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), rcore = 0.35, tol = 1.0e-3), 3, 0.25, 0.5, 6.0)
    compare_with_displace(
        seed -> System(NoPotential(), U_dip; dim = 3, N = 2, M = 4, β = 1.0, L = 6.0, seed = seed + 850),
        2.0; steps = 5_000, therm = 1_000,
    )

    # 6. InteractionSum: contact + tabulated in trap, and Ewald Coulomb + harmonic in trap
    U_sum1 = prepare_interaction(
        InteractionSum(ContactInteraction(1.0; rmax = 2.0, ngrid = 24), PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        2, 0.25, 0.5, 16.0,
    )
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_sum1; dim = 2, N = 2, M = 4, β = 1.0, L = 16.0, seed = seed + 860, initial_extent = 1.5),
        2.0; steps = 8_000, therm = 1_500,
    )
    U_sum2 = prepare_interaction(
        InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-3), HarmonicInteraction(0.4)),
        3, 0.25, 0.5, 8.0,
    )
    compare_with_displace(
        seed -> System(HarmonicTrap(1.0), U_sum2; dim = 3, N = 2, M = 4, β = 1.0, L = 8.0, seed = seed + 870, initial_extent = 1.2),
        2.0; steps = 6_000, therm = 1_000,
    )
end

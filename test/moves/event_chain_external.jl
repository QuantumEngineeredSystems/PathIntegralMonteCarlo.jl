# EventChainDisplace in external potentials (HarmonicTrap, OpticalLattice, StandingWaves):
#   (i) bit-for-bit horizon independence of `external_event_distance`;
#   (ii) first-event survival against exact positive variation of the action along rays;
#   (iii) exact finite-M stationarity with EventChainDisplace dominating the chain, including
#         N = 1 velocity reflection, high-exchange multi-particle cycles (c >= 2), and
#         exact finite-M transfer-matrix / analytic / Displace references.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: external_event_distance, potential, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))

# ---- (i) Horizon independence ---------------------------------------------------------------

function check_external_horizon(V, dim, L; N = 2, M = 4, β = 1.0, λ = 0.5, smax = 0.45 * L, nkeys = 24, seed = 1)
    s = System(V, NoInteraction(); N, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false, initial_extent = 1.0)
    rng = Xoshiro(seed + 13)
    found = same = 0
    for p in 1:N, α in 1:dim, dir in (-1.0, 1.0)
        for _ in 1:(nkeys ÷ N + 1)
            key = rand(rng, UInt64)
            d = external_event_distance(V, s, p, α, dir, smax, key)
            d < smax || continue
            found += 1
            same += all(h -> external_event_distance(V, s, p, α, dir, h, key) === d, (d + 1.0e-5, d + 1.0e-3, 0.5 * (d + smax)))
        end
    end
    return found, same
end

@testset "EventChainDisplace: external-potential horizon independence" begin
    ext_cases = (
        ("HarmonicTrap", HarmonicTrap(1.5), 2, 16.0),
        ("OpticalLattice (paired)", OpticalLattice(3.0, lattice_angles(1)), 2, 6.0),
        ("OpticalLattice (unpaired)", OpticalLattice(3.0, [2π, -2π, 0.0], [0.0, 2π, -2π]), 2, 6.0),
        ("PotentialSum", PotentialSum(HarmonicTrap(0.5, 1.5), StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5)), 2, 6.0),
        ("StandingWaves", StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5), 2, 6.0),
    )
    for (name, V, dim, L) in ext_cases
        @testset "$name" begin
            found, same = check_external_horizon(V, dim, L)
            @test found > 10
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

# `factors` are the potentials with an event rate of their own, whose survivals multiply: the terms of a sum.
function external_survival_scores(V; factors = (V,), dim, L, β = 1.0, M = 4, λ = 0.5, smax = 2.0, nsnap = 4, ndraw = 800, seed = 21)
    τ = β / M
    s = System(V, NoInteraction(); N = 1, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false, initial_extent = min(1.5, 0.4 * L))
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
            E_fn = (U, j, t) -> begin
                for d in 1:dim
                    pt[d] = d == α ? wrap_x(X[d, j, 1] + dir * t) : X[d, j, 1]
                end
                return τ * potential(U, pt)
            end
            each = [exact_ray_survival((j, t) -> E_fn(U, j, t), M, svals) for U in factors]
            surv, unres = reduce((a, b) -> a .* b, first.(each)), reduce((a, b) -> a .| b, last.(each))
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

@testset "EventChainDisplace: external-potential first-event survival" begin
    @test survives(external_survival_scores(HarmonicTrap(1.2); dim = 2, L = 12.0, smax = 3.0))
    terms = (HarmonicTrap(0.3, 1.2), OpticalLattice(2.0, lattice_angles(1); scale = 0.5))
    @test survives(external_survival_scores(PotentialSum(terms...); factors = terms, dim = 2, L = 8.0, smax = 2.9))
    @test survives(external_survival_scores(HarmonicTrap(-0.2); dim = 1, L = 6.0, smax = 2.9))
    @test survives(external_survival_scores(OpticalLattice(2.5, lattice_angles(1)); dim = 2, L = 4.0, smax = 1.8))
    @test survives(external_survival_scores(OpticalLattice(2.5, [2π, -2π, 0.0], [0.0, 2π, -2π]); dim = 2, L = 4.0, smax = 1.8))
    @test survives(external_survival_scores(StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5); dim = 2, L = 6.0, smax = 2.5))
end

# ---- (iii) Exact finite-M stationarity (EventChainDisplace dominating) ----------------------

function compare_with_displace(make_sys, chain_length; steps = 8_000, therm = 1_500, every = 10)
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

@testset "EventChainDisplace: exact finite-M stationarity (external potentials)" begin
    # 1. Single particle in 1D HarmonicTrap (N = 1: velocity reflection alone) vs exact_energy_1
    let β = 1.0, M = 4
        s = System(HarmonicTrap(1.0), NoInteraction(); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), seed = 701, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E, V = ThermodynamicEnergy(s), VirialEnergy(s)
        measure!(s, moves, (E, V); steps = 15_000, every = 10)
        @test check_invariants(s)
        exact_E = exact_energy_1(β, M, 1)
        @test agrees(estimate(E), exact_E; nσ = 4.5)
        @test agrees(estimate(V), exact_E; nσ = 4.5)
    end

    # 2. Two non-interacting bosons in 1D HarmonicTrap at high exchange (β = 2.5): exercises
    #    external events on every member c >= 2 of a multi-particle permutation cycle.
    let β = 2.5, M = 4
        s = System(HarmonicTrap(1.0), NoInteraction(); N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), seed = 705, initial_extent = 1.0)
        moves = (EventChainDisplace(2.5; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, V, C = ThermodynamicEnergy(s), VirialEnergy(s), PermutationCycles(s)
        measure!(s, moves, (E, V, C); steps = 15_000, every = 10)
        @test check_invariants(s)
        exact_E = exact_energy_2(β, M, 1; κ = 0.0, bosons = true)
        @test agrees(estimate(E), exact_E; nσ = 4.5)
        @test agrees(estimate(V), exact_E; nσ = 4.5)
        @test agrees(estimate(C), exchange_probability(β, M, 1, 0.0); nσ = 4.5)
    end

    # 3. Two interacting bosons in 2D HarmonicTrap vs exact_energy_2, exact_pair_r2, exchange_probability
    let β = 1.0, M = 4, κ = 0.8
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = 2), seed = 702, initial_extent = 1.0)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, R, C = ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)
        measure!(s, moves, (E, R, C); steps = 15_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), exact_energy_2(β, M, 2; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(R), exact_pair_r2(β, M, 2; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(C), exchange_probability(β, M, 2, κ); nσ = 4.5)
    end

    # 4. Single particle in 1D StandingWaves, alone and in a trap, vs exact finite-M transfer matrix
    for V in (StandingWaves([2.5 => [π]]), PotentialSum(HarmonicTrap(1.5), StandingWaves([2.5 => [π]])))
        β, M, L, λ = 1.0, 4, 4.0, 0.5
        ref = transfer_matrix(V, L, λ, β / M, M; n = 48, dim = 1)
        s = System(V, NoInteraction(); N = 1, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 703)
        moves = (EventChainDisplace(1.5; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = 15_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy; nσ = 4.5)
    end

    # 5. Single particle in 2D OpticalLattice (paired) vs exact 2D transfer matrix
    let V = OpticalLattice(2.0, lattice_angles(1)), β = 1.0, M = 4, L = 2.0, λ = 0.5
        ref = transfer_matrix(V, L, λ, β / M, M; n = 12, dim = 2)
        s = System(V, NoInteraction(); N = 1, M, β, cell = Box(Periodic(L); dim = 2), λ, seed = 704)
        moves = (EventChainDisplace(1.0; weight = 9), Reshape(2))
        thermalise!(s, moves; steps = 2_000)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = 12_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), ref.energy; nσ = 4.5)
    end

    # 6. Interacting bosons in 2D OpticalLattice (unpaired) and multi-wave StandingWaves vs Displace
    V_unp = OpticalLattice(2.0, [2π, -2π, 0.0], [0.0, 2π, -2π])
    compare_with_displace(
        seed -> System(V_unp, HarmonicInteraction(0.4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed),
        1.5; steps = 8_000, therm = 1_500,
    )
    V_sw = StandingWaves([1.5 => [π, 0.0], 1.5 => [0.0, π], 1.0 => [π, π]])
    compare_with_displace(
        seed -> System(V_sw, HarmonicInteraction(0.4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed),
        1.5; steps = 8_000, therm = 1_500,
    )
end

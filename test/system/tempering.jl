# compile-bound
# Non-reversible parallel tempering (DEO schedule): boundary checks, bit-identity of
# SerialEx and ThreadedEx, invariants across actions and ensembles, swap rates, round trips,
# and exact finite-M stationarity on grand-canonical μ, canonical β, and coupling κ ladders.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, check_invariants, pair_action, prepare_interaction, log_weight, log_weight_ratio, log_weight_difference, copy_configuration!, CellPath
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "Boundary checks" begin
    s1 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1)
    s2 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed = 2)
    m = canonical_moves(s1)

    @test_throws ArgumentError Tempering([s1], m)
    @test_throws ArgumentError Tempering([s1, s2], [m])
    @test_throws ArgumentError Tempering([s1, s1], m)
    @test_throws ArgumentError Tempering([s1, s2], ())

    s_dim = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 3)
    s_M = System(HarmonicTrap(1.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 4)
    s_L = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 5)
    s_λ = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), λ = 1.0, seed = 6)
    s_N = System(HarmonicTrap(1.0); N = 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 7)
    @test_throws ArgumentError Tempering([s1, s_dim], m)
    @test_throws ArgumentError Tempering([s1, s_M], m)
    @test_throws ArgumentError Tempering([s1, s_L], m)
    @test_throws ArgumentError Tempering([s1, s_λ], m)
    @test_throws ArgumentError Tempering([s1, s_N], m)

    g1 = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.5; capacity = 8), seed = 8)
    g2 = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(1.0; capacity = 10), seed = 9)
    @test_throws ArgumentError Tempering([g1, g2], worm_moves(g1))

    t = Tempering([s1, s2], m)
    @test length(t) == 2
    @test t[1] === s1
    @test t[2] === s2
    @test swap_rates(t) == [0.0]
    @test round_trips(t) == 0

    @test_throws ArgumentError thermalise!(t; steps = -1)
    @test_throws ArgumentError thermalise!(t; steps = 10, swap_every = 0)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    @test_throws ArgumentError measure!(t, obs; steps = -1)
    @test_throws ArgumentError measure!(t, obs; steps = 10, swap_every = 0)
    @test_throws ArgumentError measure!(t, obs; steps = 10, every = 0)
    @test_throws ArgumentError measure!(t, [obs[1]]; steps = 10)
    @test_throws ArgumentError thermalise!(t; steps = 10, executor = DistributedEx())
    @test_throws "does not support" thermalise!(t; steps = 10, executor = DistributedEx())
    @test_throws ArgumentError measure!(t, obs; steps = 10, executor = DistributedEx())
    @test_throws "does not support" measure!(t, obs; steps = 10, executor = DistributedEx())
    multi_ex = KernelEx(HostLoop(), identity, [1, 2])
    @test_throws ArgumentError thermalise!(t; steps = 10, executor = multi_ex)
    @test_throws ArgumentError measure!(t, obs; steps = 10, executor = multi_ex)
    # CheckerboardEx rejects infinite-range interactions, non-Primitive actions, and mismatched Permute
    @test_throws ArgumentError thermalise!(t; steps = 10, executor = CheckerboardEx())
    @test_throws ArgumentError measure!(t, obs; steps = 10, executor = CheckerboardEx())
end

@testset "SerialEx and ThreadedEx agree to the bit" begin
    function run_beta_ladder(executor)
        βs = [0.6, 0.9, 1.3, 1.8]
        systems = [
            System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), seed = 10 + i, initial_extent = 2.0)
                for (i, β) in enumerate(βs)
        ]
        moves = [canonical_moves(s) for s in systems]
        t = Tempering(systems, moves)
        thermalise!(t; steps = 2_000, swap_every = 50, executor)
        obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
        measure!(t, obs; steps = 4_000, swap_every = 50, every = 10, executor)
        return (
            means = [estimate(o.E) for o in obs],
            rates = swap_rates(t),
            trips = round_trips(t),
            pos = [copy(positions(t[i])) for i in eachindex(t)],
        )
    end

    a = run_beta_ladder(SerialEx())
    b = run_beta_ladder(ThreadedEx())
    @test isequal(a.means, b.means)
    @test isequal(a.rates, b.rates)
    @test a.trips == b.trips
    @test isequal(a.pos, b.pos)

    function run_mu_ladder(executor)
        μs = [0.2, 0.8, 1.4, 2.0]
        systems = [
            System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 12), seed = 20 + i)
                for (i, μ) in enumerate(μs)
        ]
        moves = [worm_moves(s) for s in systems]
        t = Tempering(systems, moves)
        thermalise!(t; steps = 3_000, swap_every = 50, executor)
        obs = [(ThermodynamicEnergy(s), ParticleNumber(s)) for s in systems]
        measure!(t, obs; steps = 4_000, swap_every = 50, every = 10, executor)
        return (
            E = [estimate(o[1]) for o in obs],
            N = [estimate(o[2]) for o in obs],
            rates = swap_rates(t),
            trips = round_trips(t),
        )
    end

    ga = run_mu_ladder(SerialEx())
    gb = run_mu_ladder(ThreadedEx())
    @test isequal(ga.E, gb.E)
    @test isequal(ga.N, gb.N)
    @test isequal(ga.rates, gb.rates)
    @test ga.trips == gb.trips
end

# A swap between an open and a closed worm is the one where the worm constants of the two rungs do not cancel (their
# sector weights, largest gaps and time steps differ here): the log ratio against the four weights of `log_weight`.
@testset "Swap of an open and a closed worm against log_weight" begin
    rung(μ, β, seed) = System(HarmonicTrap(1.0); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 8), seed)
    worm(slices, w) = (Displace(1.0), Reshape(4), OpenClose(slices; sector_weight = w), AdvanceRecede(3), Swap(4))
    sa, sb = rung(0.5, 1.0, 1), rung(1.2, 1.3, 2)
    ma, mb = worm(6, 0.3), worm(5, 0.7)
    to_sector!(sb, mb, Sector.G)
    @test sector(sa) == Sector.Z && sector(sb) == Sector.G
    ta = copy_configuration!(rung(0.5, 1.0, 3), sb)   # X_b under the Hamiltonian of a
    tb = copy_configuration!(rung(1.2, 1.3, 4), sa)   # X_a under the Hamiltonian of b
    lw(s, w, g) = log_weight(s; sector_weight = w, largest_gap = g)
    exact = lw(ta, 0.3, 6) + lw(tb, 0.7, 5) - lw(sa, 0.3, 6) - lw(sb, 0.7, 5)
    @test log_weight_difference(sa, ma, sb, mb) ≈ exact rtol = 1.0e-10
    @test log_weight_difference(sb, mb, sa, ma) ≈ exact rtol = 1.0e-10
end

@testset "Invariants hold after tempering across actions and ensembles" begin
    # Takahashi-Imada with coupled forces (pair potential) across β ladder.
    systems_ti = [
        System(
            HarmonicTrap(1.0), HarmonicInteraction(1.0);
            N = 2, M = 6, β, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 30 + i, initial_extent = 2.0,
        )
            for (i, β) in enumerate([0.6, 1.0, 1.5])
    ]
    t_ti = Tempering(systems_ti, [canonical_moves(s) for s in systems_ti])
    thermalise!(t_ti; steps = 1_000, swap_every = 25, executor = ThreadedEx())
    obs_ti = [(ThermodynamicEnergy(s),) for s in systems_ti]
    measure!(t_ti, obs_ti; steps = 2_000, swap_every = 25, every = 10, executor = ThreadedEx())
    for i in eachindex(t_ti)
        @test check_invariants(t_ti[i])
    end
    @test all(>(0.0), swap_rates(t_ti))

    # Grand-canonical Takahashi-Imada (uncoupled forces) across μ ladder with worm moves.
    systems_gc = [
        System(
            HarmonicTrap(1.0);
            N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(),
            ensemble = GrandCanonical(μ; capacity = 10), seed = 40 + i,
        )
            for (i, μ) in enumerate([0.3, 0.9, 1.5])
    ]
    t_gc = Tempering(systems_gc, [worm_moves(s) for s in systems_gc])
    thermalise!(t_gc; steps = 2_000, swap_every = 25, executor = ThreadedEx())
    obs_gc = [(ThermodynamicEnergy(s), ParticleNumber(s)) for s in systems_gc]
    measure!(t_gc, obs_gc; steps = 2_000, swap_every = 25, every = 10, executor = ThreadedEx())
    for i in eachindex(t_gc)
        @test check_invariants(t_gc[i])
    end
    @test all(>(0.0), swap_rates(t_gc))

    # Varying trap stiffness k with Takahashi-Imada.
    systems_k = [
        System(HarmonicTrap(k); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 50 + i)
            for (i, k) in enumerate([0.5, 1.0, 2.0])
    ]
    t_k = Tempering(systems_k, [canonical_moves(s) for s in systems_k])
    thermalise!(t_k; steps = 1_000, swap_every = 25, executor = SerialEx())
    for i in eachindex(t_k)
        @test check_invariants(t_k[i])
    end
    @test all(>(0.0), swap_rates(t_k))
end

# A swap carries the force-cache tolerance of a slice with its forces: the chain at seed 33 falls to one particle at
# step 23 and keeps, in its slices, the rounding of the pair forces of the particles that left, which only the terms
# that passed through the slices bound. With one particle on both rungs of a μ ladder, every swap is accepted.
@testset "A swap moves the force-cache tolerance with the forces" begin
    gc(μ, N, seed) = System(NoPotential(), HarmonicInteraction(1.0); N, M = 8, β = 1.0, cell = Box(Periodic(10.0); dim = 2), λ = 0.5, action = TakahashiImada(), ensemble = GrandCanonical(μ; capacity = 4), seed)
    a, b = gc(0.0, 2, 33), gc(0.5, 1, 34)
    thermalise!(a, (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.8), AdvanceRecede(2), Swap(3)); steps = 23)
    @test nparticles(a) == nparticles(b) == 1
    # a worm that never opens keeps one particle on each rung and leaves the forces as they are
    closed() = (OpenClose(3; sector_weight = 1.0e-12),)
    t = Tempering([a, b], [closed(), closed()])
    thermalise!(t; steps = 2, swap_every = 1)
    @test nparticles(t[1]) == nparticles(t[2]) == 1
    @test swap_rates(t) == [1.0]
    @test all(check_invariants(t[i]) for i in eachindex(t))
end

@testset "Grand-canonical μ ladder stationarity against exact finite-M" begin
    β, M, dim, cap = 1.0, 8, 2, 14
    μs = [0.2, 0.8, 1.4, 2.0]
    systems = [
        System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(16.0); dim), ensemble = GrandCanonical(μ; capacity = cap), seed = 100 + i)
            for (i, μ) in enumerate(μs)
    ]
    moves = [worm_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 10_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s), N = ParticleNumber(s)) for s in systems]
    measure!(t, obs; steps = 60_000, swap_every = 50, every = 10, executor = ThreadedEx())

    τ = β / M
    z(k) = exp(dim * mode_lnz(periodic(k * M), τ, 1.0))
    ε(k) = dim * k * mode_energy(periodic(k * M), τ, 1.0, k * M)
    Z, E_canon = ideal_boson_ladder(z, ε, cap)

    for (i, μ) in enumerate(μs)
        @test check_invariants(t[i])
        exact = grand_canonical_moments(Z, E_canon, β, μ; V = 16.0^dim)
        @test agrees(estimate(obs[i].E), exact.energy)
        @test agrees(estimate(obs[i].N), exact.N)
    end
    # The guard is that every pair of the ladder exchanges: a swap ratio of the wrong sign or size collapses
    # a rate to zero. The pair with the smallest rate, μ = 0.8 and 1.4, swaps at 0.142 ± 0.003 (mean over 100 chains of
    # this length and ladder, sd 0.027, smallest 0.089; 0.132 ± 0.005 at the former acceptance window of Displace). A rate
    # is a sum over slowly varying states, so it scatters far more than its 1200 attempts: the tail below 0.02 is
    # 4.6 sd of a normal fit, 3·10⁻⁶, and the distribution is skewed to larger rates.
    @test all(>(0.02), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Canonical β ladder stationarity against exact finite-M" begin
    M, dim, κ = 8, 2, 1.0
    βs = [0.5, 0.8, 1.2, 1.8]
    systems = [
        System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed = 200 + i, initial_extent = 2.0)
            for (i, β) in enumerate(βs)
    ]
    moves = [canonical_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 8_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 50_000, swap_every = 50, every = 10, executor = ThreadedEx())

    for (i, β) in enumerate(βs)
        @test check_invariants(t[i])
        exact = exact_energy_2(β, M, dim; κ, bosons = true)
        @test agrees(estimate(obs[i].E), exact)
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Canonical interaction coupling κ ladder stationarity against exact finite-M" begin
    β, M, dim = 1.0, 8, 2
    κs = [0.0, 1.0, 2.5]
    systems = [
        System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed = 300 + i, initial_extent = 2.0)
            for (i, κ) in enumerate(κs)
    ]
    moves = [canonical_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 8_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 50_000, swap_every = 50, every = 10, executor = ThreadedEx())

    for (i, κ) in enumerate(κs)
        @test check_invariants(t[i])
        exact = exact_energy_2(β, M, dim; κ, bosons = true)
        @test agrees(estimate(obs[i].E), exact)
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "ScaledInteraction boundary and zero-scale semantics" begin
    @test_throws ArgumentError ScaledInteraction(HarmonicInteraction(1.0), -0.1)
    @test_throws ArgumentError ScaledInteraction(HarmonicInteraction(1.0), Inf)
    @test_throws ArgumentError ScaledInteraction(HarmonicInteraction(1.0), NaN)

    U0 = ScaledInteraction(HardRodInteraction(0.3), 0.0)
    U1 = ScaledInteraction(HardRodInteraction(0.3), 1.0)
    @test pair_action(U0, 0.01, 0.01, 0.0, 0.1, 0.5) === 0.0
    @test pair_action(U1, 0.01, 0.01, 0.0, 0.1, 0.5) == -Inf
    @test prepare_interaction(U0, 1, 0.1, 0.5) === U0
end

@testset "2D ScaledInteraction ladder stationarity against exact finite-M" begin
    β, M, dim, κ_max = 1.0, 8, 2, 2.0
    scales = [0.0, 0.25, 0.5, 0.75, 1.0]
    base = HarmonicInteraction(κ_max)
    systems = [
        System(HarmonicTrap(1.0), ScaledInteraction(base, α); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed = 400 + i, initial_extent = 2.0)
            for (i, α) in enumerate(scales)
    ]
    moves = [canonical_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 8_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s), r2 = PairDistance(s; rmax = 6.0)) for s in systems]
    measure!(t, obs; steps = 60_000, swap_every = 50, every = 10, executor = ThreadedEx())

    for (i, α) in enumerate(scales)
        @test check_invariants(t[i])
        κ = α * κ_max
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ, bosons = true))
        @test agrees(estimate(obs[i].r2), exact_pair_r2(β, M, dim; κ, bosons = true))
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Coupled TakahashiImada ScaledInteraction ladder and SerialEx/ThreadedEx bit-identity" begin
    function run_ti_scaled(executor)
        β, M, dim = 1.0, 6, 2
        scales = [0.0, 0.5, 1.0]
        base = HarmonicInteraction(1.5)
        systems = [
            System(
                HarmonicTrap(1.0), ScaledInteraction(base, α);
                N = 2, M, β, cell = Box(Periodic(16.0); dim), action = TakahashiImada(), seed = 500 + i, initial_extent = 2.0,
            )
                for (i, α) in enumerate(scales)
        ]
        t = Tempering(systems, [canonical_moves(s) for s in systems])
        thermalise!(t; steps = 2_000, swap_every = 25, executor)
        obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
        measure!(t, obs; steps = 4_000, swap_every = 25, every = 10, executor)
        for i in eachindex(t)
            @test check_invariants(t[i])
        end
        return (means = [estimate(o.E) for o in obs], rates = swap_rates(t), trips = round_trips(t))
    end

    a = run_ti_scaled(SerialEx())
    b = run_ti_scaled(ThreadedEx())
    @test isequal(a.means, b.means)
    @test isequal(a.rates, b.rates)
    @test a.trips == b.trips
    @test all(>(0.1), a.rates)
    @test a.trips > 0
end

@testset "Shared-table ContactPropagator ScaledInteraction ladder from ideal gas" begin
    β, M, dim, λ = 1.0, 8, 2, 0.5
    τ = β / M
    U_prep = prepare_interaction(ContactInteraction(1.0; rmax = 3.0, ngrid = 32), dim, τ, λ)
    scales = [0.0, 0.5, 1.0]
    systems = [
        System(HarmonicTrap(1.0), ScaledInteraction(U_prep, α); N = 2, M, β, cell = Box(Periodic(16.0); dim), λ, seed = 600 + i, initial_extent = 2.0)
            for (i, α) in enumerate(scales)
    ]
    t = Tempering(systems, [canonical_moves(s) for s in systems])
    thermalise!(t; steps = 5_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 40_000, swap_every = 50, every = 10, executor = ThreadedEx())

    for i in eachindex(t)
        @test check_invariants(t[i])
    end
    # Rung 1 (scale = 0.0) samples the exact non-interacting ideal Bose gas.
    @test agrees(estimate(obs[1].E), exact_energy_2bosons(β, M, dim))
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "External potential depth ladder preserves pair cache invariants" begin
    β, M, dim = 1.0, 6, 2
    angles = lattice_angles(1)
    depths = [0.0, 2.0, 4.0]
    systems = [
        System(OpticalLattice(depth, angles; scale = 0.5), HarmonicInteraction(0.5); N = 2, M, β, cell = Box(Periodic(8.0); dim), seed = 700 + i)
            for (i, depth) in enumerate(depths)
    ]
    t = Tempering(systems, [canonical_moves(s) for s in systems])
    thermalise!(t; steps = 1_500, swap_every = 25, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 3_000, swap_every = 25, every = 10, executor = ThreadedEx())
    for i in eachindex(t)
        @test check_invariants(t[i])
    end
    @test all(>(0.05), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Chin action β ladder stationarity against exact finite-M" begin
    M, dim, κ, α = 6, 2, 1.0, 0.3
    βs = [0.6, 1.0, 1.5]
    systems = [
        System(
            HarmonicTrap(1.0), HarmonicInteraction(κ);
            N = 2, M, β, cell = Box(Periodic(16.0); dim), action = Chin(; α), seed = 810 + i, initial_extent = 2.0,
        )
            for (i, β) in enumerate(βs)
    ]
    moves = [canonical_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 5_000, swap_every = 50, executor = ThreadedEx())
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 40_000, swap_every = 50, every = 10, executor = ThreadedEx())

    for (i, β) in enumerate(βs)
        @test check_invariants(t[i])
        exact = chin_energy_2(β, M, dim, α; κ, bosons = true)
        @test agrees(estimate(obs[i].E), exact)
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Grand-canonical ScaledInteraction(EwaldCoulomb) self-energy stationarity" begin
    β, M, dim, L, λ, g, μ = 1.0, 4, 3, 6.0, 0.5, 4.0, -1.5
    base = prepare_interaction(EwaldCoulombInteraction(g), dim, β / M, λ, Box(Periodic(L); dim))
    scales = [0.0, 0.5, 1.0]
    systems = [
        System(
            NoPotential(), ScaledInteraction(base, α);
            N = 0, M, β, cell = Box(Periodic(L); dim), λ, ensemble = GrandCanonical(μ; capacity = 1), seed = 900 + i,
        )
            for (i, α) in enumerate(scales)
    ]
    moves = [worm_moves(s) for s in systems]
    t = Tempering(systems, moves)
    thermalise!(t; steps = 8_000, swap_every = 20, executor = ThreadedEx())
    obs = [(; N = ParticleNumber(s)) for s in systems]
    measure!(t, obs; steps = 60_000, swap_every = 20, every = 5, executor = ThreadedEx())

    v_self = PathIntegralMonteCarlo.interaction_self_energy(base)
    z_free = (L / sqrt(4 * π * λ * β))^dim
    for (i, α) in enumerate(scales)
        @test check_invariants(t[i])
        z1 = z_free * exp(β * (μ - α * v_self))
        exact_N = z1 / (1 + z1)
        @test agrees(estimate(obs[i].N), exact_N)
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0
end

@testset "Tempering and adaptive Tempering on KernelEx(HostLoop()): exact finite-M" begin
    ex = KernelEx(HostLoop())
    # Adaptive canonical β ladder
    M, dim, κ = 8, 2, 1.0
    build_β(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed, initial_extent = 2.0)
    moves = canonical_moves(build_β(1.0, Int128(1)))
    t = Tempering(build_β, moves, [0.6, 0.75, 1.3]; seed = 950)
    thermalise!(t; steps = 2_000, swap_every = 20, executor = ex, adapt = 2)
    pts = ladder_points(t)
    @test pts[1] == 0.6 && pts[end] == 1.3 && issorted(pts) && pts[2] != 0.75
    obs = [(; E = ThermodynamicEnergy(t[i])) for i in eachindex(t)]
    measure!(t, obs; steps = 16_000, swap_every = 20, every = 10, executor = ex)
    for (i, β) in enumerate(pts)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ, bosons = true))
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0

    # Grand-canonical μ ladder on KernelEx(HostLoop())
    β, cap = 1.0, 12
    μs = [0.2, 0.9, 1.6]
    systems_gc = [
        System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(16.0); dim), ensemble = GrandCanonical(μ; capacity = cap), seed = 960 + i)
            for (i, μ) in enumerate(μs)
    ]
    t_gc = Tempering(systems_gc, [worm_moves(s) for s in systems_gc])
    thermalise!(t_gc; steps = 4_000, swap_every = 25, executor = ex)
    obs_gc = [(; E = ThermodynamicEnergy(s), N = ParticleNumber(s)) for s in systems_gc]
    measure!(t_gc, obs_gc; steps = 20_000, swap_every = 25, every = 10, executor = ex)
    τ = β / M
    z(k) = exp(dim * mode_lnz(periodic(k * M), τ, 1.0))
    ε(k) = dim * k * mode_energy(periodic(k * M), τ, 1.0, k * M)
    Z, E_canon = ideal_boson_ladder(z, ε, cap)
    for (i, μ) in enumerate(μs)
        @test check_invariants(t_gc[i])
        exact = grand_canonical_moments(Z, E_canon, β, μ; V = 16.0^dim)
        @test agrees(estimate(obs_gc[i].E), exact.energy)
        @test agrees(estimate(obs_gc[i].N), exact.N)
    end
    @test all(>(0.02), swap_rates(t_gc))
    @test round_trips(t_gc) > 0

    # `Wind` move on `KernelEx(HostLoop())` tempering ladder
    s_w = [System(NoPotential(), LiebLinigerInteraction(10.0); N = 3, M = 8, β, cell = Box(Periodic(4.0); dim = 1), seed = 965 + i) for (i, β) in enumerate((0.8, 1.2))]
    t_w = Tempering(s_w, (Displace(0.5), Reshape(3), Wind()))
    thermalise!(t_w; steps = 200, swap_every = 10, executor = ex)
    @test all(i -> check_invariants(t_w[i]), eachindex(t_w))
    @test all(>(0.1), swap_rates(t_w))
end

@testset "Tempering and adaptive Tempering on CheckerboardEx(HostLoop()): exact finite-M" begin
    M, dim = 8, 2
    ex = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 3)
    build_cb(β, seed) = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(20.0); dim), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    t = Tempering(build_cb, moves, [0.6, 0.75, 1.3]; seed = 970)
    thermalise!(t; steps = 160, swap_every = 4, executor = ex, adapt = 2)
    pts = ladder_points(t)
    @test pts[1] == 0.6 && pts[end] == 1.3 && issorted(pts) && pts[2] != 0.75
    obs = [(; E = ThermodynamicEnergy(t[i])) for i in eachindex(t)]
    measure!(t, obs; steps = 1_000, swap_every = 4, every = 2, executor = ex)
    for (i, β) in enumerate(pts)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2bosons(β, M, dim))
    end
    @test all(>(0.1), swap_rates(t))
    @test round_trips(t) > 0

    # Per-τ ContactInteraction β ladder on CheckerboardEx(HostLoop()) matches SerialEx().
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 8)
    βs = [0.6, 1.0, 1.5]
    make_c() = begin
        ss = [
            System(HarmonicTrap(1.0), U_c; N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed = 980 + i, initial_extent = 1.5)
                for (i, β) in enumerate(βs)
        ]
        Tempering(ss, (Displace(0.5), Reshape(3)))
    end
    ex_cb = CheckerboardEx(HostLoop())
    t_cb = make_c()
    thermalise!(t_cb; steps = 80, swap_every = 5, executor = ex_cb)
    obs_cb = [(; E = ThermodynamicEnergy(t_cb[i])) for i in eachindex(t_cb)]
    measure!(t_cb, obs_cb; steps = 800, swap_every = 5, every = 2, executor = ex_cb)

    t_serial = make_c()
    thermalise!(t_serial; steps = 1_500, swap_every = 20, executor = SerialEx())
    obs_serial = [(; E = ThermodynamicEnergy(t_serial[i])) for i in eachindex(t_serial)]
    measure!(t_serial, obs_serial; steps = 10_000, swap_every = 20, every = 10, executor = SerialEx())
    for i in eachindex(βs)
        @test check_invariants(t_cb[i])
        e_cb, e_serial = estimate(obs_cb[i].E), estimate(obs_serial[i].E)
        @test abs(e_cb.mean - e_serial.mean) < 4 * hypot(e_cb.error, e_serial.error)
    end
    @test all(>(0.05), swap_rates(t_cb))
    @test round_trips(t_cb) > 0

    # Fixed-β ScaledInteraction coupling ladder on CheckerboardEx(HostLoop()) with cells_active:
    # rung 1 starts tightly clumped (large initial pair action) while rung 2 starts spread out,
    # exercising fast pair_action_scale swaps and proving stale `s.pairs` / `s.cells` are not read.
    rs = collect(0.0:0.1:1.6)
    U_gauss = PrimitivePairInteraction(TabulatedPairPotential(rs, 12.0 .* exp.(-2.0 .* rs .^ 2)); rmax = 1.5, cutoff = CutoffMode.ShiftedForce)
    make_sc() = Tempering(
        [
            System(HarmonicTrap(0.5), ScaledInteraction(U_gauss, 0.1); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.2); dim = 2), seed = 985, initial_extent = 0.05),
            System(HarmonicTrap(0.5), ScaledInteraction(U_gauss, 1.0); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.2); dim = 2), seed = 986, initial_extent = 2.5),
        ],
        (Displace(0.5), Reshape(3)),
    )
    t_sc = make_sc()
    thermalise!(t_sc; steps = 80, swap_every = 4, executor = ex_cb)
    obs_sc = [(; E = ThermodynamicEnergy(t_sc[i])) for i in eachindex(t_sc)]
    measure!(t_sc, obs_sc; steps = 500, swap_every = 4, every = 2, executor = ex_cb)

    t_sc_serial = make_sc()
    thermalise!(t_sc_serial; steps = 1_500, swap_every = 20, executor = SerialEx())
    obs_sc_serial = [(; E = ThermodynamicEnergy(t_sc_serial[i])) for i in eachindex(t_sc_serial)]
    measure!(t_sc_serial, obs_sc_serial; steps = 10_000, swap_every = 20, every = 10, executor = SerialEx())
    for i in eachindex(t_sc)
        @test check_invariants(t_sc[i])
        e_cb, e_serial = estimate(obs_sc[i].E), estimate(obs_sc_serial[i].E)
        @test abs(e_cb.mean - e_serial.mean) < 4 * hypot(e_cb.error, e_serial.error)
    end
    @test swap_rates(t_sc)[1] > 0.15
    @test round_trips(t_sc) > 0
end

# Exact deterministic checks of all fast swap evaluation paths (cached-sum scaling, potential-depth
# scaling, cell-list restricted cross sums, bead-term single-pass sums, InteractionSum decomposition,
# delayed long-range evaluation on hard cores, and coupled-force reuse) against `log_weight` to 1e-12.
@testset "Exact log_weight_ratio and log_weight_difference across families and fast paths" begin
    function check_pair_exact(sa, ma, sb, mb; rtol = 1.0e-12)
        ta = copy_configuration!(deepcopy(sa), sb)
        tb = copy_configuration!(deepcopy(sb), sa)
        wa = any(m -> m isa OpenClose, ma) ? sector_weight(only(filter(m -> m isa OpenClose, ma))) : NaN
        wb = any(m -> m isa OpenClose, mb) ? sector_weight(only(filter(m -> m isa OpenClose, mb))) : NaN
        lwa_a = log_weight(sa; sector_weight = wa)
        lwb_b = log_weight(sb; sector_weight = wb)
        lwa_b = log_weight(ta; sector_weight = wa)
        lwb_a = log_weight(tb; sector_weight = wb)
        r_fwd = log_weight_ratio(sa, ma, sb, mb)
        r_rev = log_weight_ratio(sb, mb, sa, ma)
        exact_fwd = lwb_a - lwa_a
        exact_rev = lwa_b - lwb_b
        if isfinite(exact_fwd)
            @test isapprox(r_fwd, exact_fwd; rtol, atol = rtol * max(1.0, abs(lwa_a), abs(lwb_a)))
        else
            @test r_fwd == exact_fwd
        end
        if isfinite(exact_rev)
            @test isapprox(r_rev, exact_rev; rtol, atol = rtol * max(1.0, abs(lwb_b), abs(lwa_b)))
        else
            @test r_rev == exact_rev
        end
        diff_val = log_weight_difference(sa, ma, sb, mb)
        exact_diff = exact_fwd + exact_rev
        if isfinite(exact_diff)
            @test isapprox(diff_val, exact_diff; rtol, atol = rtol * max(1.0, abs(lwa_a), abs(lwb_b)))
        else
            @test diff_val == -Inf
        end
        return nothing
    end

    # 1. PrimitivePairInteraction (Aziz): β ladder (linear-in-τ), cached and uncached, closed and open worm.
    for cache_pairs in (true, false)
        U_aziz = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
        sa = System(NoPotential(), U_aziz; N = 4, M = 6, β = 0.4, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, seed = 1001, cache_pairs)
        sb = System(NoPotential(), U_aziz; N = 4, M = 6, β = 0.6, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, seed = 1002, cache_pairs)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        check_pair_exact(sa, ma, sb, mb)
        @test isapprox(log_weight_ratio(sa, 0.6 / 6), log_weight(sa; τ = 0.6 / 6) - log_weight(sa); rtol = 1.0e-12)
    end
    let
        U_aziz = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
        sa = System(NoPotential(), U_aziz; N = 3, M = 6, β = 0.4, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, ensemble = GrandCanonical(0.2; capacity = 6), seed = 1003, cache_pairs = false)
        sb = System(NoPotential(), U_aziz; N = 3, M = 6, β = 0.6, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, ensemble = GrandCanonical(0.5; capacity = 6), seed = 1004, cache_pairs = false)
        ma = (Displace(0.5), OpenClose(3; sector_weight = 0.4))
        mb = (Displace(0.5), OpenClose(3; sector_weight = 0.6))
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        to_sector!(sa, ma, Sector.G)
        to_sector!(sb, mb, Sector.Z)
        check_pair_exact(sa, ma, sb, mb)
    end

    # 2. ContactPropagator per-τ β ladder: cell-list restricted cross sum (auto, pinned Cells, pinned Scan, spilled cells).
    for (cache_pairs, cell_slots, cell_path) in (
            (false, 0, CellPath.Auto),
            (false, 0, CellPath.Cells),
            (false, 0, CellPath.Scan),
            (true, 0, CellPath.Cells),
            (false, 1, CellPath.Auto),
        )
        U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
        sa = System(NoPotential(), U_c; N = 24, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), seed = 1011, cache_pairs, cell_slots, cell_path)
        sb = System(NoPotential(), U_c; N = 24, M = 6, β = 1.2, cell = Box(Periodic(16.0); dim = 2), seed = 1012, cache_pairs, cell_slots, cell_path)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 30)
        thermalise!(sb, mb; steps = 30)
        check_pair_exact(sa, ma, sb, mb)
    end

    # 3. Potential-depth ladders: PotentialSum and HarmonicTrap (Primitive, TakahashiImada, Chin).
    angles = lattice_angles(1)
    for act in (Primitive(), TakahashiImada(), Chin(; α = 0.3))
        sa = System(PotentialSum(HarmonicTrap(0.5, 1.5), OpticalLattice(2.0, angles; scale = 0.5)), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = act, seed = 1021)
        sb = System(PotentialSum(HarmonicTrap(1.25, 3.75), OpticalLattice(5.0, angles; scale = 0.5)), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = act, seed = 1022)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        check_pair_exact(sa, ma, sb, mb)
    end
    let
        # TakahashiImada with NoPotential + ScaledInteraction (O(M) force scaling).
        base = HarmonicInteraction(1.0)
        sa = System(NoPotential(), ScaledInteraction(base, 0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed = 1025)
        sb = System(NoPotential(), ScaledInteraction(base, 1.0); N = 3, M = 6, β = 1.4, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed = 1026)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        check_pair_exact(sa, ma, sb, mb)
    end
    let
        # Chin(α = 0.0) vs Chin(α = 0.5) on a β + depth ladder (exercises force_weight == 0 on odd slices of sa).
        sa = System(HarmonicTrap(1.0), HarmonicInteraction(0.6); N = 3, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.0), seed = 1027, initial_extent = 2.0)
        sb = System(HarmonicTrap(2.0), HarmonicInteraction(0.6); N = 3, M = 6, β = 1.2, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.5), seed = 1028, initial_extent = 2.0)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        check_pair_exact(sa, ma, sb, mb)
    end

    # 4. EwaldCoulomb: β + coupling ladder (cached & uncached) and Chin open worm.
    for cache_pairs in (true, false)
        sa = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 4, M = 6, β = 0.8, cell = Box(Periodic(6.0); dim = 3), seed = 1031, cache_pairs)
        sb = System(NoPotential(), EwaldCoulombInteraction(1.5; tol = 1.0e-5); N = 4, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 3), seed = 1032, cache_pairs)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 30)
        thermalise!(sb, mb; steps = 30)
        check_pair_exact(sa, ma, sb, mb)
    end
    let
        sa = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 3, M = 6, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.3), ensemble = GrandCanonical(0.2; capacity = 6), seed = 1033, cache_pairs = false)
        sb = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 3, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.3), ensemble = GrandCanonical(0.5; capacity = 6), seed = 1034, cache_pairs = false)
        ma = (Displace(0.5), OpenClose(3; sector_weight = 0.4))
        mb = (Displace(0.5), OpenClose(3; sector_weight = 0.7))
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        to_sector!(sa, ma, Sector.G)
        to_sector!(sb, mb, Sector.Z)
        check_pair_exact(sa, ma, sb, mb)
    end
    let
        # EwaldDipolar with mismatched rcore (0.2 vs 0.4) and a pair placed inside (0.2, 0.4):
        # must reject with -Inf rather than falsely scaling across different hard-core radii.
        sa = System(NoPotential(), EwaldDipolarInteraction(0.4; rcore = 0.2, tol = 1.0e-5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1035, initial_extent = 0.115)
        sb = System(NoPotential(), EwaldDipolarInteraction(0.4; rcore = 0.4, tol = 1.0e-5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1036, initial_extent = 1.0)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        @test log_weight_ratio(sa, ma, sb, mb) == -Inf
        @test log_weight_difference(sa, ma, sb, mb) == -Inf
        check_pair_exact(sa, ma, sb, mb)
    end

    # 5. InteractionSum decomposition: unchanged Ewald + varied Harmonic, and hard-core overlap short-circuit.
    let
        U_a = InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-5), HarmonicInteraction(0.2))
        U_b = InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-5), HarmonicInteraction(0.8))
        sa = System(NoPotential(), U_a; N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1041, cache_pairs = false)
        sb = System(NoPotential(), U_b; N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1042, cache_pairs = false)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 30)
        thermalise!(sb, mb; steps = 30)
        check_pair_exact(sa, ma, sb, mb)
    end
    let
        U_free = InteractionSum(ScaledInteraction(HardRodInteraction(0.8), 0.0), HarmonicInteraction(0.2))
        U_core = InteractionSum(ScaledInteraction(HardRodInteraction(0.8), 1.0), HarmonicInteraction(0.5))
        sa = System(NoPotential(), U_free; N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 1045)
        sb = System(NoPotential(), U_core; N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 1046)
        ma, mb = (Displace(0.5),), (Displace(0.5),)
        thermalise!(sa, ma; steps = 40)
        thermalise!(sb, mb; steps = 40)
        check_pair_exact(sa, ma, sb, mb)
    end
end

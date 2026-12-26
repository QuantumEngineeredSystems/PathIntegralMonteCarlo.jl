# The frozen adapted ladder samples every rung exactly: adapt the interior points of a ladder in β, in an interaction
# strength and in μ, then measure and compare each rung with the exact finite-M result (docs/derivations.md §21).
# A rung rebuilt during the adaptation that kept stale caches, or a schedule that moved during the measurement,
# would bias the rungs the adaptation touched.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "β ladder with adapted interior points, exact energy at every rung" begin
    M, dim, κ = 8, 2, 1.0
    build(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, L = 16.0, dim, seed, initial_extent = 2.0)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.3, 0.45, 0.7, 1.0, 1.4, 2.0]; seed = 41)
    thermalise!(t; steps = 30_000, swap_every = 25, executor = ThreadedEx(), adapt = 4)
    βs = ladder_points(t)
    @test issorted(βs) && βs[1] == 0.3 && βs[end] == 2.0
    obs = [(; E = ThermodynamicEnergy(t[i])) for i in eachindex(t)]
    measure!(t, obs; steps = 60_000, swap_every = 25, every = 10, executor = ThreadedEx())
    @test ladder_points(t) == βs
    for (i, β) in enumerate(βs)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ, bosons = true); nσ = 5)
    end
    @test round_trips(t) > 0
end

@testset "interaction-strength ladder, ideal gas to interacting, exact energy and pair distance at every rung" begin
    β, M, dim, κ_max = 1.0, 8, 2, 3.0
    base = HarmonicInteraction(κ_max)
    build(α, seed) = System(HarmonicTrap(1.0), ScaledInteraction(base, α); N = 2, M, β, L = 16.0, dim, seed, initial_extent = 2.0)
    t = Tempering(build, canonical_moves(build(0.5, Int128(1))), [0.0, 0.1, 0.3, 0.6, 1.0]; seed = 42)
    thermalise!(t; steps = 30_000, swap_every = 25, executor = ThreadedEx(), adapt = 4)
    αs = ladder_points(t)
    @test αs[1] == 0.0 && αs[end] == 1.0 && issorted(αs)
    obs = [(; E = ThermodynamicEnergy(t[i]), r2 = PairDistance(t[i]; rmax = 6.0)) for i in eachindex(t)]
    measure!(t, obs; steps = 60_000, swap_every = 25, every = 10, executor = ThreadedEx())
    for (i, α) in enumerate(αs)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ = α * κ_max, bosons = true); nσ = 5)
        @test agrees(estimate(obs[i].r2), exact_pair_r2(β, M, dim; κ = α * κ_max, bosons = true); nσ = 5)
    end
    @test round_trips(t) > 0
end

@testset "grand-canonical μ ladder with worm moves, exact ⟨N⟩ and energy at every rung" begin
    β, M, dim, cap = 1.0, 8, 2, 14
    build(μ, seed) = System(HarmonicTrap(1.0); N = 2, M, β, L = 16.0, dim, ensemble = GrandCanonical(μ; capacity = cap), seed)
    s0 = build(1.0, Int128(1))
    t = Tempering(build, worm_moves(s0), [0.2, 0.7, 1.2, 1.6, 2.0]; seed = 43)
    thermalise!(t; steps = 40_000, swap_every = 50, executor = ThreadedEx(), adapt = 3)
    μs = ladder_points(t)
    @test μs[1] == 0.2 && μs[end] == 2.0 && issorted(μs)
    obs = [(; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i])) for i in eachindex(t)]
    measure!(t, obs; steps = 80_000, swap_every = 50, every = 10, executor = ThreadedEx())
    τ = β / M
    z(k) = exp(dim * mode_lnz(periodic(k * M), τ, 1.0))
    ε(k) = dim * k * mode_energy(periodic(k * M), τ, 1.0, k * M)
    Z, E_canon = ideal_boson_ladder(z, ε, cap)
    for (i, μ) in enumerate(μs)
        @test check_invariants(t[i])
        exact = grand_canonical_moments(Z, E_canon, β, μ; V = 16.0^dim)
        @test agrees(estimate(obs[i].E), exact.energy; nσ = 5)
        @test agrees(estimate(obs[i].N), exact.N; nσ = 5)
    end
end

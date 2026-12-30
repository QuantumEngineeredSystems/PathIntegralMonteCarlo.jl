# GPU workgroup-per-chain worm: exact finite-M energy and particle number on a GrandCanonical 1D trap, and
# exact energy and CondensateFraction of 2 ideal bosons on a torus.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "Workgroup-per-chain worm: exact finite-M energy, N, and CondensateFraction" begin
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # GrandCanonical 1D harmonic trap: exact finite-M energy and particle number
    β, M, L, d, μ, cap = 1.0, 8, 12.0, 1, 0.8, 5
    s = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), ensemble = GrandCanonical(μ; capacity = cap), seed = 104, cache_pairs = false)
    moves = worm_moves(s)
    r = Replicas(s, moves; count = 16, executor = ex)
    thermalise!(r; steps = 10_000, executor = ex)
    obs = (energy = ThermodynamicEnergy(s), n = ParticleNumber(s))
    measure!(r, obs; steps = 20_000, every = 10, executor = ex)
    τ = β / M
    Z, E_ladder = ideal_boson_ladder(
        k -> exp(d * mode_lnz(periodic(k * M), τ, 1.0)),
        k -> d * k * mode_energy(periodic(k * M), τ, 1.0, k * M),
        cap,
    )
    exact = grand_canonical_moments(Z, E_ladder, β, μ; V = L^d)
    @test agrees(estimate(obs.energy), exact.energy)
    @test agrees(estimate(obs.n), exact.N)
    @test check_invariants(r)

    # Canonical 2 ideal bosons on a torus: exact energy and CondensateFraction
    β2, M2, L2, λ2, d2, N2 = 2.0, 8, 4.0, 0.5, 2, 2
    s2 = System(NoPotential(); N = N2, M = M2, β = β2, cell = Box(Periodic(L2); dim = d2), λ = λ2, seed = 105, cache_pairs = false)
    moves2 = worm_moves(s2)
    r2 = Replicas(s2, moves2; count = 16, executor = ex)
    thermalise!(r2; steps = 10_000, executor = ex)
    obs2 = (energy = ThermodynamicEnergy(s2), cf = CondensateFraction(s2, moves2))
    measure!(r2, obs2; steps = 20_000, every = 10, executor = ex)
    exact_E, _ = free_bosons(β2, L2, λ2, d2, N2)
    Zc = canonical_partition_functions(k -> free_cycle(k, β2, L2, λ2).z^d2, N2)
    exact_cf = sum(Zc[N2 - k + 1] for k in 1:N2) / (N2 * Zc[N2 + 1])
    @test agrees(estimate(obs2.energy), exact_E)
    @test agrees(estimate(obs2.cf), exact_cf)
    @test check_invariants(r2)
end

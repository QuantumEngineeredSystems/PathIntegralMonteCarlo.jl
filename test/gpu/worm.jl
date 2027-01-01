# Worm moves, GrandCanonical, and G-sector observables on KernelEx: HostLoop vs KernelAbstractions.CPU
# agreement and invariant checks after write-back. The exact finite-M statistics on HostLoop are in
# test/moves/chains_worm.jl.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, check_invariants

@testset "Canonical worm: HostLoop matches KernelAbstractions.CPU" begin
    s = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), seed = 33)
    moves = worm_moves(s)
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())
    r_host = Replicas(s, moves; count = 4, executor = host_ex)
    r_ka = Replicas(s, moves; count = 4, executor = ka_ex)
    thermalise!(r_host; steps = 10_000, executor = host_ex)
    thermalise!(r_ka; steps = 10_000, executor = ka_ex)
    obs_host = (
        energy = ThermodynamicEnergy(s),
        cf = CondensateFraction(s, moves),
        obdm = OneBodyDensityMatrix(s, moves; nbins = 8, rmax = 2.0, regrowths = 2),
        gf = GreensFunction(s, moves; nmax = 1, regrowths = 2),
    )
    obs_ka = (
        energy = ThermodynamicEnergy(s),
        cf = CondensateFraction(s, moves),
        obdm = OneBodyDensityMatrix(s, moves; nbins = 8, rmax = 2.0, regrowths = 2),
        gf = GreensFunction(s, moves; nmax = 1, regrowths = 2),
    )
    measure!(r_host, obs_host; steps = 2_000, every = 10, executor = host_ex)
    measure!(r_ka, obs_ka; steps = 2_000, every = 10, executor = ka_ex)
    @test isapprox(estimate(obs_host.energy).mean, estimate(obs_ka.energy).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.cf).mean, estimate(obs_ka.cf).mean; rtol = 1.0e-10)
    @test isapprox(distribution(obs_host.obdm).mean, distribution(obs_ka.obdm).mean; rtol = 1.0e-10, atol = 1.0e-12)
    @test isapprox(distribution(obs_host.gf).mean, distribution(obs_ka.gf).mean; rtol = 1.0e-10, atol = 1.0e-12)
    @test check_invariants(r_ka)
end

@testset "GrandCanonical: HostLoop matches KernelAbstractions.CPU, $(nameof(typeof(tail)))" for tail in (AnalyticTail(), AdaptiveTail(1; nbins = 16))
    β, M, L, d, μ, cap = 1.0, 8, 12.0, 1, 0.8, 5
    s = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), ensemble = GrandCanonical(μ; capacity = cap), seed = 35)
    moves = worm_moves(s; tail)
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())
    r_host = Replicas(s, moves; count = 4, executor = host_ex)
    r_ka = Replicas(s, moves; count = 4, executor = ka_ex)
    thermalise!(r_host; steps = 10_000, executor = host_ex)
    thermalise!(r_ka; steps = 10_000, executor = ka_ex)
    obs_host = (
        energy = ThermodynamicEnergy(s),
        n = ParticleNumber(s),
        kappa = Compressibility(s),
        obdm = OneBodyDensityMatrix(s, moves; nbins = 8, rmax = 4.0, regrowths = 2),
    )
    obs_ka = (
        energy = ThermodynamicEnergy(s),
        n = ParticleNumber(s),
        kappa = Compressibility(s),
        obdm = OneBodyDensityMatrix(s, moves; nbins = 8, rmax = 4.0, regrowths = 2),
    )
    measure!(r_host, obs_host; steps = 2_000, every = 10, executor = host_ex)
    measure!(r_ka, obs_ka; steps = 2_000, every = 10, executor = ka_ex)
    @test isapprox(estimate(obs_host.energy).mean, estimate(obs_ka.energy).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.n).mean, estimate(obs_ka.n).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.kappa).mean, estimate(obs_ka.kappa).mean; rtol = 1.0e-10)
    @test isapprox(distribution(obs_host.obdm).mean, distribution(obs_ka.obdm).mean; rtol = 1.0e-10, atol = 1.0e-12)
    @test check_invariants(r_ka)
end

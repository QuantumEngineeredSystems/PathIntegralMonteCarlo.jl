# Exhaustive KernelAbstractions extension checks across observables:
# verifies HostLoop vs KernelAbstractions.CPU() agreement on HarmonicTrap/HarmonicInteraction
# with every observable of the batch, and the RegionDensityMatrix regions in two orders
# (the lattice and hard-core models are in chains_lattice.jl and chains_hard_core.jl).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, replica_moves

@testset "KernelAbstractions extension matches HostLoop across observables" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, L = 16.0, seed = 11, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())
    r_host = Replicas(s, moves; count = 4, executor = host_ex)
    r_ka = Replicas(s, moves; count = 4, executor = ka_ex)
    thermalise!(r_host; steps = 200, executor = host_ex)
    thermalise!(r_ka; steps = 200, executor = ka_ex)
    obs_host = (
        energy = ThermodynamicEnergy(s),
        virial = VirialEnergy(s),
        density = Density(s; nbins = 4),
        pair = PairDistance(s; nbins = 8),
        cycles = PermutationCycles(s),
        rot = RotationalSuperfluidFraction(s; nbins = 4),
        n = ParticleNumber(s),
    )
    obs_ka = (
        energy = ThermodynamicEnergy(s),
        virial = VirialEnergy(s),
        density = Density(s; nbins = 4),
        pair = PairDistance(s; nbins = 8),
        cycles = PermutationCycles(s),
        rot = RotationalSuperfluidFraction(s; nbins = 4),
        n = ParticleNumber(s),
    )
    measure!(r_host, obs_host; steps = 400, every = 10, executor = host_ex)
    measure!(r_ka, obs_ka; steps = 400, every = 10, executor = ka_ex)
    @test isapprox(estimate(obs_host.energy).mean, estimate(obs_ka.energy).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.virial).mean, estimate(obs_ka.virial).mean; rtol = 1.0e-10)
    @test isapprox(distribution(obs_host.density).mean, distribution(obs_ka.density).mean; rtol = 1.0e-10, atol = 1.0e-12)
    @test isapprox(estimate(obs_host.pair).mean, estimate(obs_ka.pair).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.cycles).mean, estimate(obs_ka.cycles).mean; rtol = 1.0e-10)
    @test isapprox(estimate(obs_host.rot).mean, estimate(obs_ka.rot).mean; rtol = 1.0e-10, atol = 1.0e-12)
    @test isapprox(estimate(obs_host.n).mean, estimate(obs_ka.n).mean; rtol = 1.0e-10)
end

@testset "RegionDensityMatrix regions on KernelAbstractions.CPU() match HostLoop in any order of the observables" begin
    # the shells and the oscillator basis are observed on the host from streams of their own, the cells in a kernel from
    # the stream of the chain: the estimates are the same on both backends for either order, and the chains and the
    # cells do not depend on the order. The replicas are thermalised by SerialEx, which leaves their sector weights apart.
    g = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, L = 12.0, dim = 3, seed = 5, initial_extent = 1.0)
    wm = worm_moves(g)
    regions = (
        shells = () -> RegionDensityMatrix(g, wm, [Shell(zeros(3); rmax = 1.0), Shell(zeros(3); rmin = 1.0, rmax = 2.0)]),
        oscillator = () -> RegionDensityMatrix(g, wm, OscillatorBasis(; length = 1.0, nmax = 1)),
        cells = () -> RegionDensityMatrix(g, wm, Cells(2)),
    )
    function run(ex, order)
        r = Replicas(g, wm; count = 2, executor = ex)
        thermalise!(r; steps = 1000, executor = SerialEx())
        obs = NamedTuple{order}(map(k -> regions[k](), order))
        measure!(r, obs; steps = 400, every = 4, executor = ex)
        return map(o -> distribution(o).mean, obs), positions(r[2]), map(i -> sector_weight(replica_moves(r, i)[3]), (1, 2))
    end
    results = map(((:shells, :oscillator, :cells), (:cells, :oscillator, :shells))) do order
        host, pos_host, weights = run(KernelEx(HostLoop()), order)
        ka, pos_ka, _ = run(KernelEx(KernelAbstractions.CPU()), order)
        @test weights[1] != weights[2]
        @test all(k -> any(!iszero, host[k]), keys(host))
        @test pos_ka == pos_host
        for k in keys(host)
            @test isapprox(ka[k], host[k]; rtol = 1.0e-10, atol = 1.0e-12)
        end
        (host, pos_host)
    end
    @test results[1][2] == results[2][2]
    @test results[1][1].cells == results[2][1].cells
end

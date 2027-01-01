# GPU-resident batched non-reversible parallel tempering (DEO, ADR 0092): KernelAbstractions CPU
# (PoCL/SPIR-V) agreement with HostLoop. The exact energies, invariants and boundary checks on
# HostLoop are in test/moves/tempering_batch.jl.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, chain, nchains, check_invariants, pool!, BinningAccumulator

# The chain of ladder l at temperature k goes on with chain l of the observables of that temperature.
@testset "calls of measure! on a tempering batch go on with the same chains" begin
    betas, L = [0.6, 1.0, 1.6], 8
    at(β) = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β, cell = Box(Periodic(16.0); dim = 2), seed = 43, initial_extent = 2.0)
    s = at(1.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    tb = TemperingBatch(s, moves, betas; ladders = L)
    thermalise!(tb; steps = 3_000, swap_every = 20, executor = ex)
    obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
    measure!(tb, obs; steps = 4_000, every = 10, swap_every = 20, executor = ex)
    measure!(tb, obs; steps = 2_000, every = 10, swap_every = 20, executor = ex)
    # the chain of ladder l at temperature k, of the stream of batch chain c = (l - 1) K + k, starts with 10 l samples:
    # a ladder that starts from, or stores into, another chain changes the total
    pre_obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
    for l in 1:L, k in eachindex(betas)
        pre = (ThermodynamicEnergy(s),)
        offset = (l - 1) * length(betas) + k - 1
        measure!(Replicas(at(betas[k]), moves; count = 1, offset, executor = SerialEx()), pre; steps = 100l, every = 10, executor = SerialEx())
        pool!(pre_obs[k], pre)
    end
    measure!(tb, pre_obs; steps = 2_000, every = 10, swap_every = 20, executor = ex)
    for k in eachindex(betas)
        @test sample_count(pre_obs[k][1]) == L * 200 + 10 * sum(1:L)
    end
    for (k, β) in enumerate(betas)
        @test sample_count(obs[k][1]) == L * 600
        @test replica_error(obs[k][1]) > 0
    end
end

@testset "KernelAbstractions CPU matches HostLoop and NamedTuple observables" begin
    betas = [0.7, 1.0, 1.4, 1.9]
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 42, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    tb_host = TemperingBatch(s, moves, betas; ladders = 4)
    tb_ka = TemperingBatch(s, moves, betas; ladders = 4)
    thermalise!(tb_host; steps = 300, swap_every = 15, executor = host_ex)
    thermalise!(tb_ka; steps = 300, swap_every = 15, executor = ka_ex)

    obs_host = [(energy = ThermodynamicEnergy(s), virial = VirialEnergy(s)) for _ in eachindex(betas)]
    obs_ka = [(energy = ThermodynamicEnergy(s), virial = VirialEnergy(s)) for _ in eachindex(betas)]
    measure!(tb_host, obs_host; steps = 600, every = 10, swap_every = 15, executor = host_ex)
    measure!(tb_ka, obs_ka; steps = 600, every = 10, swap_every = 15, executor = ka_ex)

    @test swap_rates(tb_host) == swap_rates(tb_ka)
    @test round_trips(tb_host) == round_trips(tb_ka)
    for k in eachindex(betas)
        @test isapprox(estimate(obs_host[k].energy).mean, estimate(obs_ka[k].energy).mean; rtol = 1.0e-10)
        @test isapprox(estimate(obs_host[k].virial).mean, estimate(obs_ka[k].virial).mean; rtol = 1.0e-10)
    end
    for c in 1:nchains(tb_ka)
        @test check_invariants(chain(tb_ka, c))
    end
end

# An observable of the user's own that holds the inverse temperature it is made for, measured on the host.
struct BetaOffset{A}
    β::Float64
    acc::A
end
PathIntegralMonteCarlo.observe!(o::BetaOffset, s::System) = (push!(o.acc, o.β - nslices(s) * timestep(s)); nothing)
PathIntegralMonteCarlo.estimate(o::BetaOffset) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::BetaOffset) = length(o.acc)

@testset "observables at each temperature on KernelAbstractions.CPU() match HostLoop" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    function run(ex)
        tb = TemperingBatch(s, canonical_moves(s), [1.0, 2.0]; ladders = 2)
        thermalise!(tb; steps = 100, executor = ex)
        obs = [(BetaOffset(β, BinningAccumulator()), SpecificHeat(chain(tb, k)), ThermodynamicEnergy(chain(tb, k)), DensityITCF(chain(tb, k); nmax = 1)) for (k, β) in enumerate((1.0, 2.0))]
        measure!(tb, obs; steps = 200, every = 5, executor = ex)
        return obs
    end
    host = run(KernelEx(HostLoop()))
    ka = run(KernelEx(KernelAbstractions.CPU()))
    for k in 1:2
        @test sample_count(ka[k][1]) == 2 * 40 && estimate(ka[k][1]).mean == 0
        @test isapprox(estimate(ka[k][2]).mean, estimate(host[k][2]).mean; rtol = 1.0e-10)
        @test isapprox(estimate(ka[k][3]).mean, estimate(host[k][3]).mean; rtol = 1.0e-10)
        @test isapprox(distribution(ka[k][4]).mean, distribution(host[k][4]).mean; rtol = 1.0e-10)
        @test distribution(ka[k][4]).axis[2] == range(0.0; step = k / 8, length = 5)
    end
end

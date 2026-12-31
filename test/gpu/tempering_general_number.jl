# Grand canonical μ ladders and population annealing on KernelAbstractions.CPU() against HostLoop, on one system type.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

build_mu(μ, seed) = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 6), seed)
wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))

@testset "μ ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # Grand-canonical μ ladder with worm moves and G-sector CondensateFraction
    test_kernel_ladder(
        build_mu, wm, [-1.2, -0.5, -0.15],
        s -> (ThermodynamicEnergy(s), ParticleNumber(s), CondensateFraction(s, wm));
        seed = 104, therm_steps = 400, meas_steps = 400,
    )
end

@testset "Tempering in μ and population annealing on KernelEx(CPU) match HostLoop" begin
    host_k = KernelEx(HostLoop(); layout = ChainFirst())
    ka_k = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    # Grand-canonical μ Tempering on KernelEx(CPU) vs HostLoop
    t_h = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    t_d = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    thermalise!(t_h; steps = 300, swap_every = 10, executor = host_k)
    thermalise!(t_d; steps = 300, swap_every = 10, executor = ka_k)
    obs_h = [(ThermodynamicEnergy(t_h[i]), ParticleNumber(t_h[i])) for i in eachindex(t_h)]
    obs_d = [(ThermodynamicEnergy(t_d[i]), ParticleNumber(t_d[i])) for i in eachindex(t_d)]
    measure!(t_h, obs_h; steps = 300, every = 10, swap_every = 10, executor = host_k)
    measure!(t_d, obs_d; steps = 300, every = 10, swap_every = 10, executor = ka_k)
    @test swap_rates(t_d) == swap_rates(t_h)
    @test round_trips(t_d) == round_trips(t_h)
    @test all(i -> check_invariants(t_d[i]), eachindex(t_d))
    for i in eachindex(t_h), (oh, od) in zip(obs_h[i], obs_d[i])
        @test sample_count(od) == sample_count(oh)
        @test isapprox(estimate(od).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
    end

    # Population annealing
    sg = build_mu(-0.5, Int128(203))
    rg_h = Replicas(sg, wm; count = 8, executor = host_k)
    rg_d = Replicas(sg, wm; count = 8, executor = ka_k)
    res_gh = anneal!(rg_h, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = host_k)
    res_gd = anneal!(rg_d, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = ka_k)
    @test isapprox(res_gd.log_Z_ratio, res_gh.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rg_d)
end

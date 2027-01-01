# Shared by the gpu/tempering_general_* files: a `TemperingBatch` over the points of one general coordinate takes the
# same decisions on the KernelAbstractions CPU backend (PoCL/SPIR-V) as on HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop, chain, nchains, check_invariants

function test_kernel_ladder(build, moves, points, make_obs; seed, therm_steps = 200, meas_steps = 200)
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())
    tb_host = TemperingBatch(build, moves, points; ladders = 2, seed)
    tb_ka = TemperingBatch(build, moves, points; ladders = 2, seed)
    thermalise!(tb_host; steps = therm_steps, swap_every = 10, executor = host_ex)
    thermalise!(tb_ka; steps = therm_steps, swap_every = 10, executor = ka_ex)
    obs_host = [make_obs(chain(tb_host, k)) for k in eachindex(points)]
    obs_ka = [make_obs(chain(tb_ka, k)) for k in eachindex(points)]
    measure!(tb_host, obs_host; steps = meas_steps, every = 10, swap_every = 10, executor = host_ex)
    measure!(tb_ka, obs_ka; steps = meas_steps, every = 10, swap_every = 10, executor = ka_ex)
    @test swap_rates(tb_ka) == swap_rates(tb_host)
    @test round_trips(tb_ka) == round_trips(tb_host)
    @test all(>(0.0), swap_rates(tb_ka))
    for k in eachindex(points)
        for (oh, ok) in zip(obs_host[k], obs_ka[k])
            @test sample_count(ok) == sample_count(oh)
            @test isapprox(estimate(ok).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
        end
    end
    @test all(c -> check_invariants(chain(tb_ka, c)), 1:nchains(tb_ka))
    return nothing
end

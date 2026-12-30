# Workgroup/warp-per-chain execution (`KernelEx(...; lanes_per_chain = W)`): exact numerical agreement
# against `HostLoop` on a hard core (-Inf rejection) and under TakahashiImada forces, and the exact
# finite-M energy.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "workgroup-per-chain hard-core (-Inf rejection) and TakahashiImada" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    kaW_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    U_hc = PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 16)
    s_h = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 73, cache_pairs = false)
    s_w = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 73, cache_pairs = false)
    r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
    r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = kaW_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = kaW_ex)
    o_h = (ThermodynamicEnergy(s_h),)
    o_w = (ThermodynamicEnergy(s_w),)
    measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 200, every = 10, executor = kaW_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)

    # TakahashiImada with Permute dominating (exercises multi-particle cycles in Displace too)
    s_ti_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 74, initial_extent = 2.0, cache_pairs = false)
    s_ti_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 74, initial_extent = 2.0, cache_pairs = false)
    moves_ti = (Displace(1.0), Reshape(4), Permute(4; weight = 6))
    r_ti_h = Replicas(s_ti_h, moves_ti; count = 4, executor = host_ex)
    r_ti_w = Replicas(s_ti_w, moves_ti; count = 4, executor = kaW_ex)
    thermalise!(r_ti_h; steps = 100, executor = host_ex)
    thermalise!(r_ti_w; steps = 100, executor = kaW_ex)
    o_ti_h = (ThermodynamicEnergy(s_ti_h), VirialEnergy(s_ti_h))
    o_ti_w = (ThermodynamicEnergy(s_ti_w), VirialEnergy(s_ti_w))
    measure!(r_ti_h, o_ti_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_ti_w, o_ti_w; steps = 200, every = 10, executor = kaW_ex)
    @test isapprox(estimate(o_ti_h[1]).mean, estimate(o_ti_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_ti_h[2]).mean, estimate(o_ti_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ti_w)
end

@testset "workgroup-per-chain exact finite-M energy" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 75, initial_extent = 2.0, cache_pairs = false)
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    r = Replicas(s, (Displace(1.0), Reshape(5), Permute(5)); count = 16, executor = ex)
    thermalise!(r; steps = 2_000, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 6_000, every = 10, executor = ex)
    exact = exact_energy_2(1.0, 10, 2; κ = 2.0, bosons = true)
    e = estimate(o[1])
    @test abs(e.mean - exact) < 4 * max(e.error, replica_error(o[1]))
    @test check_invariants(r)
end

# KernelAbstractions extension checks across models: HostLoop vs KernelAbstractions.CPU() agreement on
# PairPotentialInteraction (HardCore).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop

@testset "KernelAbstractions extension matches HostLoop on a hard core" begin
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    # PairPotentialPropagator (HardCorePotential) on KA backend
    sp = System(NoPotential(), PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 12); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 13)
    mp = canonical_moves(sp)
    rp_host = Replicas(sp, mp; count = 4, executor = host_ex)
    rp_ka = Replicas(sp, mp; count = 4, executor = ka_ex)
    op_host = (ThermodynamicEnergy(sp),)
    op_ka = (ThermodynamicEnergy(sp),)
    measure!(rp_host, op_host; steps = 200, every = 10, executor = host_ex)
    measure!(rp_ka, op_ka; steps = 200, every = 10, executor = ka_ex)
    @test isapprox(estimate(op_host[1]).mean, estimate(op_ka[1]).mean; rtol = 1.0e-10)
end

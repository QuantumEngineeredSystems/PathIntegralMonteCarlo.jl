# KernelAbstractions extension checks across models: HostLoop vs KernelAbstractions.CPU() agreement on
# OpticalLattice + ContactInteraction with the winding observables.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, HostLoop

@testset "KernelAbstractions extension matches HostLoop on a periodic lattice" begin
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    # Periodic lattice + ContactPropagator + winding observables on KA backend
    sl = System(OpticalLattice(2.0, lattice_angles(1)), ContactInteraction(0.5; rmax = 1.0, ngrid = 16); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 12)
    ml = canonical_moves(sl)
    rl_host = Replicas(sl, ml; count = 4, executor = host_ex)
    rl_ka = Replicas(sl, ml; count = 4, executor = ka_ex)
    ol_host = (
        ThermodynamicEnergy(sl),
        WindingNumber(sl; wmax = 2),
        WindingSuperfluidFraction(sl),
        WindingSuperfluidFraction(sl, Cells(2)),
    )
    ol_ka = (
        ThermodynamicEnergy(sl),
        WindingNumber(sl; wmax = 2),
        WindingSuperfluidFraction(sl),
        WindingSuperfluidFraction(sl, Cells(2)),
    )
    measure!(rl_host, ol_host; steps = 200, every = 10, executor = host_ex)
    measure!(rl_ka, ol_ka; steps = 200, every = 10, executor = ka_ex)
    @test all(o -> sample_count(o) == 4 * 20, ol_ka)
    @test isapprox(estimate(ol_host[1]).mean, estimate(ol_ka[1]).mean; rtol = 1.0e-10)
    @test isapprox(estimate(ol_host[3]).mean, estimate(ol_ka[3]).mean; rtol = 1.0e-10, atol = 1.0e-12)
end

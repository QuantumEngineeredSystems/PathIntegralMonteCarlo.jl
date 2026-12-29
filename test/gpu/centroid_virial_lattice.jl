# GPU CentroidVirialEnergy on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) on a periodic
# 2D OpticalLattice under Primitive, TakahashiImada and Chin, in a large box and in a box of eight link widths.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "CentroidVirialEnergy on KernelEx, periodic OpticalLattice: HostLoop vs 1t vs W-lane" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # Periodic 2D OpticalLattice (Primitive, TakahashiImada and Chin), in a large box and in a box of eight link widths,
    # where the images of the links weigh and the estimator takes the mean over them, full cycle and window 2. Chin
    # takes an even bead count: the small box of M = 4 and β = 1 has the same link width as M = 3 and β = 0.75.
    for (V_lat, M, β, L, action) in (
            (OpticalLattice(2.0, lattice_angles(1)), 8, 1.0, 8.0, Primitive()),
            (OpticalLattice(2.0, lattice_angles(1)), 8, 1.0, 8.0, TakahashiImada()),
            (OpticalLattice(2.0, lattice_angles(1)), 8, 1.0, 8.0, Chin()),
            (OpticalLattice(4.0, lattice_angles(1); scale = 0.5), 3, 0.75, 4.0, Primitive()),
            (OpticalLattice(4.0, lattice_angles(1); scale = 0.5), 3, 0.75, 4.0, TakahashiImada()),
            (OpticalLattice(4.0, lattice_angles(1); scale = 0.5), 4, 1.0, 4.0, Chin()),
        )
        s_h = System(V_lat; N = 4, M, β, cell = Box(Periodic(L); dim = 2), action, seed = 201, cache_pairs = false)
        s_1 = System(V_lat; N = 4, M, β, cell = Box(Periodic(L); dim = 2), action, seed = 201, cache_pairs = false)
        s_w = System(V_lat; N = 4, M, β, cell = Box(Periodic(L); dim = 2), action, seed = 201, cache_pairs = false)
        m_lat() = (Displace(0.8), Reshape(4), Permute(4))
        r_h = Replicas(s_h, m_lat(); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, m_lat(); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, m_lat(); count = 4, executor = ka4_ex)
        thermalise!(r_h; steps = 200, executor = host_ex)
        thermalise!(r_1; steps = 200, executor = ka1_ex)
        thermalise!(r_w; steps = 200, executor = ka4_ex)
        o_h = (ThermodynamicEnergy(s_h), CentroidVirialEnergy(s_h), CentroidVirialEnergy(s_h; window = 2))
        o_1 = (ThermodynamicEnergy(s_1), CentroidVirialEnergy(s_1), CentroidVirialEnergy(s_1; window = 2))
        o_w = (ThermodynamicEnergy(s_w), CentroidVirialEnergy(s_w), CentroidVirialEnergy(s_w; window = 2))
        measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 200, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 200, every = 10, executor = ka4_ex)
        for k in (2, 3)
            @test isapprox(estimate(o_h[k]).mean, estimate(o_1[k]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(o_h[k]).mean, estimate(o_w[k]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(o_1[k]).mean, estimate(o_w[k]).mean; rtol = 1.0e-12)
        end
        action isa Primitive && @test check_invariants(r_w)
    end
end

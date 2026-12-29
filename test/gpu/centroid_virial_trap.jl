# GPU CentroidVirialEnergy on KernelEx: exact numerical agreement (HostLoop vs 1t vs W-lane) on a 2D
# harmonic trap with HarmonicInteraction (Canonical and GrandCanonical worm), and exact finite-M agreement
# of the workgroup CentroidVirialEnergy on 2D interacting bosons.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "CentroidVirialEnergy on KernelEx, harmonic trap: HostLoop vs 1t vs W-lane and exact finite-M" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    # 2D HarmonicTrap + HarmonicInteraction (Canonical and GrandCanonical worm)
    for (ens, make_moves) in (
            (Canonical(), s -> (Displace(0.8), Reshape(4), Permute(4))),
            (GrandCanonical(1.2; capacity = 8), s -> worm_moves(s)),
        )
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(0.8); N = 4, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 202, initial_extent = 1.5, cache_pairs = false)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.8); N = 4, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 202, initial_extent = 1.5, cache_pairs = false)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(0.8); N = 4, M = 8, β = 1.0, cell = Box(Periodic(14.0); dim = 2), ensemble = ens, seed = 202, initial_extent = 1.5, cache_pairs = false)
        r_h = Replicas(s_h, make_moves(s_h); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, make_moves(s_1); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, make_moves(s_w); count = 4, executor = ka4_ex)
        thermalise!(r_h; steps = 300, executor = host_ex)
        thermalise!(r_1; steps = 300, executor = ka1_ex)
        thermalise!(r_w; steps = 300, executor = ka4_ex)
        o_h = (ThermodynamicEnergy(s_h), CentroidVirialEnergy(s_h))
        o_1 = (ThermodynamicEnergy(s_1), CentroidVirialEnergy(s_1))
        o_w = (ThermodynamicEnergy(s_w), CentroidVirialEnergy(s_w))
        measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 200, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 200, every = 10, executor = ka4_ex)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_1[2]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end

    # Exact finite-M agreement on 2D interacting bosons via workgroup CentroidVirialEnergy
    β, M, d, κ = 1.0, 10, 2, 1.5
    s_ex = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), seed = 204, initial_extent = 2.0, cache_pairs = false)
    r_ex = Replicas(s_ex, (Displace(1.0), Reshape(5), Permute(5)); count = 16, executor = ka4_ex)
    thermalise!(r_ex; steps = 2_000, executor = ka4_ex)
    o_ex = (ThermodynamicEnergy(s_ex), CentroidVirialEnergy(s_ex))
    measure!(r_ex, o_ex; steps = 6_000, every = 10, executor = ka4_ex)
    exact = exact_energy_2(β, M, d; κ, bosons = true)
    ecv = estimate(o_ex[2])
    @test abs(ecv.mean - exact) < 4 * max(ecv.error, replica_error(o_ex[2]))
end

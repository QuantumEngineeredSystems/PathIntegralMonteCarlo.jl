# `TemperingBatch` over the depth of the external potential on KernelAbstractions.CPU() against HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

@testset "Potential-depth ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # External-potential-depth ladder with OpticalLattice
    angles = lattice_angles(1)
    build_lat(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    test_kernel_ladder(build_lat, canonical_moves(build_lat(2.0, Int128(1))), [0.0, 2.0, 4.0], s -> (ThermodynamicEnergy(s),); seed = 103)
end

# A β ladder with a ContactPropagator table per time step on KernelAbstractions.CPU() against HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

@testset "β ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # β ladder with per-τ ContactPropagator tables (including SpecificHeat and Pressure)
    build_contact(β, seed) = System(
        NoPotential(), ContactInteraction(1.0; rmax = 3.0, ngrid = 16);
        N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed,
    )
    test_kernel_ladder(
        build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.6, 1.0, 1.5],
        s -> (ThermodynamicEnergy(s), SpecificHeat(s), Pressure(s));
        seed = 101,
    )
end

# `TemperingBatch` over the strength of the interaction on KernelAbstractions.CPU() against HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: prepare_interaction
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

@testset "Interaction-strength ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # Interaction-strength ladder with ScaledInteraction over an InteractionSum with a shared ContactPropagator
    U_prep = prepare_interaction(ContactInteraction(1.0; rmax = 2.4, ngrid = 16), 2, 1.0 / 6, 0.5)
    U_sum = InteractionSum(HarmonicInteraction(0.5), U_prep)
    build_scaled(α, seed) = System(HarmonicTrap(1.0), ScaledInteraction(U_sum, α); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    test_kernel_ladder(build_scaled, canonical_moves(build_scaled(0.5, Int128(1))), [0.0, 0.5, 1.0], s -> (ThermodynamicEnergy(s),); seed = 102)
end

# `TemperingBatch` over the strength of the interaction on KernelAbstractions.CPU() against HostLoop. The table the rungs
# share is that of a tabulated pair potential: PoCL takes ten minutes for the swap of two chains with a contact table,
# which gpu/tempering_general_time_step compiles for the tables per time step.
using PathIntegralMonteCarlo, Test, KernelAbstractions
include(joinpath(@__DIR__, "..", "helpers", "tempering_parity.jl"))

@testset "Interaction-strength ladder: KernelAbstractions.CPU() matches HostLoop" begin
    # Interaction-strength ladder with ScaledInteraction over an InteractionSum with a shared table
    r = collect(range(0.1, 2.4; length = 32))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r, 2.5 .* exp.(-2.5 .* r)); rmax = 2.4, cutoff = CutoffMode.ShiftedForce)
    U_sum = InteractionSum(HarmonicInteraction(0.5), U_tab)
    build_scaled(α, seed) = System(HarmonicTrap(1.0), ScaledInteraction(U_sum, α); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    test_kernel_ladder(build_scaled, canonical_moves(build_scaled(0.5, Int128(1))), [0.0, 0.5, 1.0], s -> (ThermodynamicEnergy(s),); seed = 102)
end

# Stationarity of the covering design of the coverage matrix for the two- and three-dimensional pair interactions against exact finite-M values, or
# its stated exclusion (test/helpers/coverage_cells.jl; #146 N6).
using Test
include(joinpath(@__DIR__, "..", "helpers", "coverage_cells.jl"))

@testset "Coverage matrix stationarity: contact, pair potentials, Ewald" begin
    test_coverage_stationarity(
        (
            "ContactInteraction", "PrimitivePairInteraction (Aziz)", "PairPotentialInteraction (Aziz)",
            "PairPotentialInteraction (Aziz, tail)", "PairPotentialInteraction (HardCore)",
            "AnisotropicPairInteraction (2D)", "AnisotropicPairInteraction (3D)",
            "InteractionSum (contact + tabulated)", "EwaldCoulombInteraction", "EwaldDipolarInteraction",
            "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)",
        )
    )
end

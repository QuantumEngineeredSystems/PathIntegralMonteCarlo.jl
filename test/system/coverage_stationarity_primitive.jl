# Stationarity of the covering design of the coverage matrix for the interactions with a primitive or scaled pair term in one dimension against exact finite-M values, or
# its stated exclusion (test/helpers/coverage_cells.jl; #146 N6).
using Test
include(joinpath(@__DIR__, "..", "helpers", "coverage_cells.jl"))

@testset "Coverage matrix stationarity: primitive pair terms" begin
    test_coverage_stationarity(("NoInteraction", "HarmonicInteraction", "ScaledInteraction", "InteractionSum (harmonic + harmonic)"))
end

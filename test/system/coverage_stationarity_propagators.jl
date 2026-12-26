# Stationarity of the covering design of the coverage matrix for the exact one-dimensional pair propagators against exact finite-M values, or
# its stated exclusion (test/helpers/coverage_cells.jl; #146 N6).
using Test
include(joinpath(@__DIR__, "..", "helpers", "coverage_cells.jl"))

@testset "Coverage matrix stationarity: one-dimensional propagators" begin
    test_coverage_stationarity(("LiebLinigerInteraction", "HardRodInteraction", "InverseSquareInteraction", "InteractionSum (Lieb-Liniger + harmonic)"))
end

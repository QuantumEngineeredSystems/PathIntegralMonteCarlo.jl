# Level (i) and (ii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md), group a of `MATRIX_GROUPS`
# (NoInteraction, HarmonicInteraction, ContactInteraction, LiebLinigerInteraction, HardRodInteraction): the cells of `move_cells()` of these interactions (a pairwise cover of
# interaction × potential × action × ensemble × move, and the witnesses of the rows of `DECLARED_MOVES`) build and pass the
# boundary checks of `thermalise!`, or are refused as declared; the cells of the live design take a step and the move acts.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix moves (a)" begin
    test_move_cells(group_of_file(@__FILE__))
end

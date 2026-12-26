# Level (i) and (ii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): every cell
# interaction × potential × action × ensemble × move of the interactions below builds and passes the boundary
# checks of `thermalise!`, or is refused as `DECLARED_MOVES` says (a refusal that no row declares fails, and so does a
# row whose cell now works); the cells of the covering design take a step and the move acts.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix moves (c): PairPotentialInteraction (Aziz) ..." begin
    test_move_cells(("PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)", "EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)",))
end

# Level (i) and (ii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): the cells
# observable × potential × action × ensemble of the covering design for the interaction named by this file are built
# and sampled, or refused as `DECLARED_OBSERVABLES` says; every row of the table has a witness cell.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix observables: PrimitivePairInteraction (Tabulated)" begin
    test_observable_cells((interaction_of_file(@__FILE__),))
end

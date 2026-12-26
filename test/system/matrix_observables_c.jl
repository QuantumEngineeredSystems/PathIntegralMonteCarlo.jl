# Level (i) and (ii) of the composition matrix (docs/architecture/decisions/0140-composition-matrix.md): the cells
# observable × interaction × potential × action × ensemble of the covering design, for the interactions below, are
# built and sampled, or refused as `DECLARED_OBSERVABLES` says; every row of the table has a witness cell.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix observables (c): PairPotentialInteraction (Aziz) ..." begin
    test_observable_cells(("PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)", "EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)",))
end

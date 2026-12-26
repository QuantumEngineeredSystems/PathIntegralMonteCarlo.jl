# Level (i) and (ii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md), group a of `MATRIX_GROUPS`
# (NoInteraction, HarmonicInteraction, ContactInteraction, LiebLinigerInteraction, HardRodInteraction): the cells of `observable_cells()` of these interactions (a pairwise cover of observable ×
# interaction class × potential × action × ensemble, and the witnesses of the rows of `DECLARED_OBSERVABLES`) are built and sampled, or
# refused as declared.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix observables (a)" begin
    test_observable_cells(group_of_file(@__FILE__))
end

# compile-bound
# Levels (ii) and (iii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) for the
# interactions of group a of `MATRIX_GROUPS`. The moves take steps on the cells of the live pairwise design, with the
# target of every accepted log ratio checked against `log_weight`; the observables sample on the cells of their cover.
# Level (i), the outcome at the boundary, is read on the whole product in system/matrix_axes.jl.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix cells (a)" begin
    group = group_of_file(@__FILE__)
    @testset "moves" begin
        @test test_move_steps(group) > 0
    end
    @testset "observables" begin
        @test test_observable_cells(group) > 0
    end
end

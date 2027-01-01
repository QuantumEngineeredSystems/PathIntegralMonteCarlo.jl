# compile-bound
# Level (i) and (ii) of the run-level machinery of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md):
# `Tempering`, `TemperingBatch` and `anneal!` on the executors that the package offers them on, with the systems of
# `RUNLEVEL_SYSTEMS`: each cell runs and keeps the invariants of every replica, or is refused as `DECLARED_RUNLEVEL` says.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix run-level machinery" begin
    used = test_runlevel_cells()
    @test used == Set(eachindex(DECLARED_RUNLEVEL))
end

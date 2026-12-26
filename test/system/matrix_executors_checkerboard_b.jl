# Level (i) and (ii) of CheckerboardEx, without and with the permute sweeps, in the composition matrix
# (docs/architecture/decisions/0142-composition-matrix.md): the cells `EXECUTOR_CELL_GROUPS.b` (systems and sets of moves) run, or are
# refused as `DECLARED_EXECUTORS` says. The counters of the moves stay at zero under this executor (#380).
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (CheckerboardEx) b" begin
    test_executor_cells(("CheckerboardEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)"); cells = EXECUTOR_CELL_GROUPS.b)
end

# Level (i) and (ii) of KernelEx on the host loop and of CheckerboardEx, without and with the permute sweeps, in the composition matrix
# (docs/architecture/decisions/0142-composition-matrix.md): the cells of `executor_cells()` on these executors run with the moves attempted, or are
# refused as `DECLARED_EXECUTORS` says. KernelEx on the host loop is the reference of the device file. The counters of the
# moves stay at zero under the checkerboard (#380).
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (KernelEx host, CheckerboardEx)" begin
    test_executor_cells(filter(c -> !(c[1] in ("SerialEx", "ThreadedEx")), executor_cells()))
end

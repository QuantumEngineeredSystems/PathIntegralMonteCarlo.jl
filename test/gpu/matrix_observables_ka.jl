# The observable axis of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on KernelEx on the
# KernelAbstractions CPU backend, with 1 and with 4 lanes per chain: every observable is refused as
# `DECLARED_OBSERVABLE_EXECUTORS` says, or its estimate equals the host's on the same fixed configuration. The systems,
# observables and rows are those of the registry that the host executors read in `system/`. Each system compiles its
# observe kernels, which is the cost of the file; the kernels need the PoCL build without forced bounds checks, which
# the line below asks the runner for, since the backend enters through the helper.
# pocl-kernels
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "observables on KernelEx (CPU)" begin
    @test test_observable_executors(KERNEL_CPU) == observable_executor_rows(KERNEL_CPU)
end

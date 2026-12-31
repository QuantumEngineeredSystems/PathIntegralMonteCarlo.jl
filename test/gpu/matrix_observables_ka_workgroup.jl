# The observable axis of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on KernelEx on the
# KernelAbstractions CPU backend with four lanes per chain: every observable is refused as
# `DECLARED_OBSERVABLE_EXECUTORS` says, or its estimate equals the host's on the same fixed configuration. The systems,
# observables and rows are those of the registry that the host executors read in `system/`. Each system compiles its
# kernels, which is the cost of the file.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "observables on $(KERNEL_CPU[2])" begin
    @test test_observable_executors(KERNEL_CPU[2:2]) == observable_executor_rows(KERNEL_CPU[2:2])
end

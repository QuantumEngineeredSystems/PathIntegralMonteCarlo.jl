# The observable axis of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on KernelEx on the
# KernelAbstractions CPU backend, with 1 and with 4 lanes per chain, on the other systems of the axis, the pair potential in a free box and the grand canonical gas:
# every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says, or its estimate equals the host's
# on the same fixed configuration. Each system compiles its kernels and its host `observe!`, which is the cost of the
# file and the reason to split the axis by system.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "observables on KernelEx (CPU)" begin
    @test test_observable_executors(KERNEL_CPU; systems = OBSERVABLE_EXECUTOR_SYSTEMS[2:end]) == observable_executor_rows(KERNEL_CPU)
end

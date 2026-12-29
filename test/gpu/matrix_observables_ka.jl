# The observable axis of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on KernelEx on the
# KernelAbstractions CPU backend, with 1 and with 4 lanes per chain: every observable is refused as
# `DECLARED_OBSERVABLE_EXECUTORS` says, or its estimate equals the host's on the same fixed configuration. The systems,
# observables and rows are those of the registry that the host executors read in `system/`. Then the centroid virial of
# a sum in the workgroup kernel on fixed configurations. Each system compiles its kernels, which is the cost of the
# file; the kernels need the PoCL build without forced bounds checks, which the line below asks the runner for, since
# the backend enters through the helper.
# pocl-kernels
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "observables on KernelEx (CPU)" begin
    @test test_observable_executors(KERNEL_CPU) == observable_executor_rows(KERNEL_CPU)
end

# The centroid virial of a sum in the workgroup kernel reads every term in its own form, under the primitive action and
# under Chin, whose slice weight multiplies the pair-potential term alone: against the host on the configurations of
# the checkerboard cell.
@testset "KernelEx (CPU) centroid virial of a sum" begin
    ex = KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 4)
    for action in ("Primitive", "Chin"), (k, host) in sum_link_values(ex, CentroidVirialEnergy; action)
        @test k ≈ host rtol = 1.0e-12
    end
end

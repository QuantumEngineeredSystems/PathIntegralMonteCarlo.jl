# Level (i) and (ii) of KernelEx on the host loop in the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): the systems and sets of
# moves of `EXECUTOR_SYSTEMS` and `MOVESETS` run with the moves attempted, or are refused as `DECLARED_EXECUTORS`
# says. This executor is the reference of the device files.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (KernelEx, HostLoop)" begin
    test_executor_cells(("KernelEx (HostLoop)",))
end

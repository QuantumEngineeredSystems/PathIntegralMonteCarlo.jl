# compile-bound
# The observable axis of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on the host
# executors: every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says, or its estimate equals the host's on
# the same fixed configuration. The checkerboard with the permute sweeps stands for both checkerboards. The executors
# share one file because the host `observe!` of every observable, which each comparison calls, then compiles once;
# KernelEx on the CPU backend runs the axis in `gpu/matrix_observables_ka_trap.jl` and `gpu/matrix_observables_ka_free.jl`.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "observables on the host executors" begin
    names = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)")
    @test test_observable_executors(names) == observable_executor_rows(names)
end

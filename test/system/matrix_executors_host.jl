# Level (i), (ii) and (iii) of the host executors of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md):
# SerialEx, ThreadedEx, KernelEx on the host loop and the two CheckerboardEx on the systems and sets of moves of
# `EXECUTOR_SYSTEMS` and `MOVESETS`, refused as `DECLARED_EXECUTORS` says or run with the moves attempted; SerialEx and
# ThreadedEx give the same chain to the bit, and KernelEx on the host loop is the reference of the device files.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (host)" begin
    r = test_executor_cells(("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)"))
    @testset "SerialEx and ThreadedEx are one chain" begin
        for ((exname, key, ms), (energy, x)) in r.energies
            exname == "SerialEx" || continue
            e2, x2 = r.energies[("ThreadedEx", key, ms)]
            @test isequal(energy, e2)
            @test x == x2
        end
    end
end

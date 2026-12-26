# Level (i), (ii) and (iii) of SerialEx and ThreadedEx in the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): the systems
# and sets of moves of `EXECUTOR_SYSTEMS` and `MOVESETS` run with the moves attempted, or are refused as
# `DECLARED_EXECUTORS` says; the two executors give the same chain to the bit.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (SerialEx, ThreadedEx)" begin
    r = test_executor_cells(("SerialEx", "ThreadedEx"))
    @testset "SerialEx and ThreadedEx are one chain" begin
        for ((exname, key, ms), (energy, x)) in r.energies
            exname == "SerialEx" || continue
            e2, x2 = r.energies[("ThreadedEx", key, ms)]
            @test isequal(energy, e2)
            @test x == x2
        end
    end
end

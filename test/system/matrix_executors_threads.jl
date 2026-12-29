# Level (i), (ii) and (iii) of SerialEx and ThreadedEx in the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): the
# cells of `executor_cells()` on these executors run with the moves attempted, or are refused as `DECLARED_EXECUTORS` says; the two
# executors give the same chain to the bit.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (SerialEx, ThreadedEx)" begin
    r = test_executor_cells(filter(c -> c[1] in ("SerialEx", "ThreadedEx"), executor_cells()))
    @testset "SerialEx and ThreadedEx are one chain" begin
        for ((exname, key, ms), (energy, x)) in r.energies
            exname == "SerialEx" || continue
            e2, x2 = r.energies[("ThreadedEx", key, ms)]
            @test isequal(energy, e2)
            @test x == x2
        end
    end
end

# The observable axis on these executors: every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says, or its
# estimate equals the host's on the same fixed configuration.
@testset "observables on SerialEx and ThreadedEx" begin
    names = ("SerialEx", "ThreadedEx")
    @test test_observable_executors(names) == observable_executor_rows(names)
end

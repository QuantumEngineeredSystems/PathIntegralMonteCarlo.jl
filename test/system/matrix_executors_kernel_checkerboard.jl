# Level (i) and (ii) of KernelEx on the host loop and of CheckerboardEx, without and with the permute sweeps, in the composition matrix
# (docs/architecture/decisions/0142-composition-matrix.md): the cells of `executor_cells()` on these executors run with the moves attempted, or are
# refused as `DECLARED_EXECUTORS` says. KernelEx on the host loop is the reference of the device file. The counters of the
# moves stay at zero under the checkerboard (#380).
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (KernelEx host, CheckerboardEx)" begin
    test_executor_cells(filter(c -> !(c[1] in ("SerialEx", "ThreadedEx")), executor_cells()))
end

# The checkerboard energy and centroid virial of a sum read each term in its own convention (#396): against the host on the
# same configurations, a link of the relative coordinate round the box and a pair that leaves the cutoff for a slice.
@testset "CheckerboardEx energy and centroid virial of a sum, link through the antipode" begin
    for O in (ThermodynamicEnergy, CentroidVirialEnergy), (cb, host) in sum_link_values(checkerboard_beads(), O)
        @test cb ≈ host rtol = 1.0e-12
    end
end

# The observable axis on these executors: every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says, or its
# estimate equals the host's on the same fixed configuration. The checkerboard with the permute sweeps stands for both.
@testset "observables on KernelEx (HostLoop) and CheckerboardEx" begin
    names = ("KernelEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)")
    @test test_observable_executors(names) == observable_executor_rows(names)
end

# Level (i), (ii) and (iii) of KernelEx on the KernelAbstractions CPU backend, with 1 and with 4 lanes per chain, in the composition matrix
# (docs/architecture/decisions/0142-composition-matrix.md): the cells of `KERNEL_CELLS` run with their moves attempted, and the energy equals the energy of the
# same chain on KernelEx(HostLoop) (the package promises one chain on every backend and at every lane count). Each system and set of
# moves compiles its kernels, which is the cost of the file; the kernels need the PoCL build without forced bounds checks,
# which the line below asks the runner for, since the backend enters through the helper.
# pocl-kernels
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (KernelEx, CPU backend)" begin
    names = ("KernelEx (HostLoop)", "KernelEx (CPU, 1 lane)", "KernelEx (CPU, 4 lanes)")
    r = test_executor_cells([(n, key..., ms) for n in names for (key, ms) in KERNEL_CELLS])
    @test !isempty(r.energies)
    for ((exname, key, ms), (energy, _)) in r.energies
        exname == "KernelEx (HostLoop)" && continue
        e_host, _ = r.energies[("KernelEx (HostLoop)", key, ms)]
        @test isequal(energy, e_host) || isapprox(energy, e_host; rtol = 1.0e-10)
    end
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

# The observable axis on these executors: every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says, or its
# estimate equals the host's on the same fixed configuration.
@testset "observables on KernelEx (CPU)" begin
    names = KERNEL_CPU
    @test test_observable_executors(names) == observable_executor_rows(names)
end

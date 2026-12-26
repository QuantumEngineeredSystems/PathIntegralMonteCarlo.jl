# Level (i), (ii) and (iii) of KernelEx on the KernelAbstractions CPU backend with 4 lanes per chain, in the composition
# matrix (docs/architecture/decisions/0142-composition-matrix.md): the cells of `KERNEL_CELLS` run with their moves attempted,
# and the energy equals the energy of the same chain on KernelEx(HostLoop) (the package promises one chain on every backend
# and at every lane count). Each distinct system and set of moves compiles its kernels, which is the cost of the file.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

@testset "matrix executors (KernelEx (CPU, 4 lanes))" begin
    r = test_executor_cells(("KernelEx (CPU, 4 lanes)",); cells = KERNEL_CELLS)
    host = test_executor_cells(("KernelEx (HostLoop)",); cells = KERNEL_CELLS)
    @test !isempty(r.energies)
    for ((_, key, ms), (energy, _)) in r.energies
        e_host, _ = host.energies[("KernelEx (HostLoop)", key, ms)]
        @test isequal(energy, e_host) || isapprox(energy, e_host; rtol = 1.0e-10)
    end
end

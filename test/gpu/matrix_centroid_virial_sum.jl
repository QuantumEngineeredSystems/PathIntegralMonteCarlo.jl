# The workgroup kernel of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md) on the
# KernelAbstractions CPU backend: the centroid virial of a sum on fixed configurations. The kernels need the PoCL
# build without forced bounds checks, which the line below asks the runner for, since the backend enters through the
# helper.
# pocl-kernels
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))

# The centroid virial of a sum in the workgroup kernel reads every term in its own form, under the primitive action and
# under Chin, whose slice weight multiplies the pair-potential term alone: against the host on the configurations of
# the checkerboard cell.
@testset "KernelEx (CPU) centroid virial of a sum" begin
    ex = KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 4)
    for action in ("Primitive", "Chin"), (k, host) in sum_link_values(ex, CentroidVirialEnergy; action)
        @test k ≈ host rtol = 1.0e-12
    end
end

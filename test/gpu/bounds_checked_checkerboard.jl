# bounds-checked
# Checkerboard kernels: the `@inbounds` regions of ext/PIMCKernelAbstractionsExt/checkerboard.jl.
# The Kernels workflow runs the other files of this directory without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md) and runs the
# files named `bounds_checked_*` with them: each compiles one kernel for the smallest system that
# reaches its `@inbounds` regions and compares a few steps with HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: HostLoop, check_invariants

@testset "checkerboard kernels with bounds checks" begin
    host_ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    ka_ex = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    U_c = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
    make() = System(NoPotential(), U_c; N = 12, M = 6, β = 0.5, cell = Box(Periodic(16.0); dim = 2), seed = 101, cache_pairs = false)
    s_h, s_k = make(), make()
    r_h = Replicas(s_h, (Displace(0.4), Reshape(2), Permute(2)); count = 2, executor = host_ex)
    r_k = Replicas(s_k, (Displace(0.4), Reshape(2), Permute(2)); count = 2, executor = ka_ex)
    thermalise!(r_h; steps = 4, executor = host_ex)
    thermalise!(r_k; steps = 4, executor = ka_ex)
    o_h = (ThermodynamicEnergy(s_h), DensityITCF(s_h; nmax = 1))
    o_k = (ThermodynamicEnergy(s_k), DensityITCF(s_k; nmax = 1))
    measure!(r_h, o_h; steps = 4, every = 2, executor = host_ex)
    measure!(r_k, o_k; steps = 4, every = 2, executor = ka_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_k[1]).mean; rtol = 1.0e-12)
    @test isapprox(distribution(o_h[2]).mean, distribution(o_k[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_k)
end

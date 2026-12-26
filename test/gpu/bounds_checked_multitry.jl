# bounds-checked
# Workgroup kernel with the warp-parallel multi-try move.
# The Kernels workflow runs the other files of this directory without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md) and runs the
# files named `bounds_checked_*` with them: each compiles one kernel for the smallest system that
# reaches its `@inbounds` regions and compares a few steps with HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "workgroup_agreement.jl"))

@testset "workgroup kernel with bounds checks: $name" for (name, make_system, moves, exact) in (
        ("MultiTryDisplace", canonical(), s -> (MultiTryDisplace(1.0; trials = 4),), true),
    )
    @test agrees_with_host(make_system, moves; lanes_per_chain = 4, exact)
end

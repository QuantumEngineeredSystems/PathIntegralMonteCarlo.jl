# bounds-checked
# Workgroup kernel (`lanes_per_chain = 4`), one move set per kernel: the `@inbounds` regions of ext/PIMCKernelAbstractionsExt/workgroup.jl.
# The Kernels workflow runs the other files of this directory without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md) and runs the
# files named `bounds_checked_*` with them: each compiles one kernel for the smallest system that
# reaches its `@inbounds` regions and compares a few steps with HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "workgroup_agreement.jl"))

@testset "workgroup kernel with bounds checks: $name" for (name, make_system, moves, exact) in (
        ("Displace", canonical(), s -> (Displace(1.0),), true),
        ("Reshape", canonical(), s -> (Reshape(2),), true),
        ("Permute", canonical(), s -> (Permute(2),), true),
        ("EventChainDisplace", bulk(), s -> (EventChainDisplace(1.0),), false),
        ("OpenClose", worm(), s -> (OpenClose(2), Reshape(2)), true),
        ("AdvanceRecede", worm(), s -> (AdvanceRecede(2), OpenClose(2)), true),
        ("Swap", worm(), s -> (Swap(2), OpenClose(2), AdvanceRecede(2)), true),
    )
    @test agrees_with_host(make_system, moves; lanes_per_chain = 4, exact)
end

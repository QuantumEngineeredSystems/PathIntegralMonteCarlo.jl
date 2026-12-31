# bounds-checked
# Workgroup kernel (`lanes_per_chain = 4`), one move set per kernel: the `@inbounds` regions of ext/PIMCKernelAbstractionsExt/workgroup.jl
# that the canonical moves reach (the worm moves are in bounds_checked_worm_moves.jl).
# The Kernels workflow runs the other files of this directory without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md) and runs the
# files named `bounds_checked_*` with them: each compiles one kernel for the smallest system that
# reaches its `@inbounds` regions and compares a few steps with HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "workgroup_agreement.jl"))

@testset "workgroup kernel with bounds checks: $name" for (name, make_system, moves) in (
        ("Displace", canonical(), s -> (Displace(1.0),)),
        ("ForceBiasedDisplace", canonical(), s -> (ForceBiasedDisplace(1.0),)),
        ("Reshape", canonical(), s -> (Reshape(2),)),
        ("Permute", canonical(), s -> (Permute(2),)),
        ("Wind", bulk(), s -> (Wind(),)),
        ("EventChainDisplace", bulk(), s -> (EventChainDisplace(1.0),)),
    )
    @test agrees_with_host(make_system, moves; lanes_per_chain = 4)
end

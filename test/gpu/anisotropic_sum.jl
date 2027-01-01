# A sum of an anisotropic term and a term without bead terms (docs/derivations.md §36): the kernel reads the link of the
# sum with the separation vectors of its ends through the same `pair_link` as the host loop, so the two take the same
# decisions under TakahashiImada, whose force term sums the gradients of the two terms, their energies agree to rounding
# and the invariants of every chain hold. One kernel, without the cache of pair actions: the first compilation of a
# kernel with the Ewald interaction takes minutes, most of them for `Displace`, which reads the link through the same
# function and runs on the Ewald interaction alone in anisotropic_fourth_order.jl, and so does the workgroup kernel
# (the slice weights of Chin on the same link are checked on the host, scenarios/interaction_sum.jl).
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "TakahashiImada, Coulomb + harmonic: a sum with the separation vectors in its links, host against kernels" begin
    U = InteractionSum(EwaldCoulombInteraction(1.5; tol = 1.0e-4), HarmonicInteraction(0.3))
    moves = (Reshape(4), Permute(4; weight = 4))
    build() = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 2.0, cell = Box(Periodic(8.0); dim = 3), action = TakahashiImada(), seed = 91, initial_extent = 1.5, cache_pairs = false)
    executors = (
        KernelEx(HostLoop(); layout = ChainLast()),
        KernelEx(KernelAbstractions.CPU(); layout = ChainLast()),
    )
    energies = map(executors) do ex
        s = build()
        r = Replicas(s, moves; count = 4, executor = ex)
        thermalise!(r; steps = 20, executor = ex)
        o = (ThermodynamicEnergy(s),)
        measure!(r, o; steps = 40, every = 10, executor = ex)
        @test check_invariants(r)
        estimate(o[1]).mean
    end
    @test energies[1] ≈ energies[2] rtol = 1.0e-12
end

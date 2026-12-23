# The fourth-order actions with an anisotropic interaction (docs/derivations.md §17, ADR 0129):
# the host loop and the kernels, with one lane and with a workgroup per chain, take the same
# decisions, so their energies agree, and the invariants of every chain hold.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop

@testset "$name: anisotropic interaction, host against kernels" for (name, action, spec, moves) in (
        (
            "TakahashiImada, tilted dipolar", TakahashiImada(), EwaldDipolarInteraction(0.3; axis = (1.0, 2.0, 2.0), tol = 1.0e-6),
            (Displace(0.5), MultiTryDisplace(0.5; trials = 3), Reshape(4), Permute(4; weight = 4)),
        ),
        (
            "Chin, Coulomb", Chin(; α = 0.3), EwaldCoulombInteraction(1.0; tol = 1.0e-6),
            (Displace(0.5), Reshape(4), Permute(4; weight = 4)),
        ),
    )
    build() = System(HarmonicTrap(1.0), spec; N = 3, M = 8, β = 2.0, L = 8.0, dim = 3, action, seed = 91, initial_extent = 1.5, cache_pairs = false)
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast())
    kaW_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    energies = map((host_ex, ka1_ex, kaW_ex)) do ex
        s = build()
        r = Replicas(s, moves; count = 4, executor = ex)
        thermalise!(r; steps = 100, executor = ex)
        o = (ThermodynamicEnergy(s),)
        measure!(r, o; steps = 200, every = 10, executor = ex)
        @test check_invariants(r)
        estimate(o[1]).mean
    end
    @test isapprox(energies[1], energies[2]; rtol = 1.0e-10)
    @test isapprox(energies[1], energies[3]; rtol = 1.0e-10)
end

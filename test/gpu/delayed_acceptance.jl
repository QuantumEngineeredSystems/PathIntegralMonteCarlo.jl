# GPU / KernelAbstractions parity for `DelayedAcceptance`:
# exercises `Adapt.adapt_structure` on `DelayedAcceptance` and `CoarseInteractionScreen`
# (including non-isbits `EwaldCoulomb` tables) and both `lanes_per_chain = 1` and
# `lanes_per_chain = 4` (`attempt_wg!(::DelayedAcceptance, ...)`) against `HostLoop`.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants

@testset "DelayedAcceptance: KernelAbstractions CPU parity and Adapt" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast())
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    function check_ka_parity(build_sys, make_moves; steps::Int, rtol::Float64)
        s_h = build_sys()
        r_h = Replicas(s_h, make_moves(s_h); count = 2, executor = host_ex)
        thermalise!(r_h; steps, executor = host_ex)
        E_h = ThermodynamicEnergy(s_h)
        measure!(r_h, (E_h,); steps, every = 5, executor = host_ex)
        @test check_invariants(r_h)

        for ex in (ka1_ex, ka4_ex)
            s_k = build_sys()
            r_k = Replicas(s_k, make_moves(s_k); count = 2, executor = ex)
            thermalise!(r_k; steps, executor = ex)
            E_k = ThermodynamicEnergy(s_k)
            measure!(r_k, (E_k,); steps, every = 5, executor = ex)
            @test check_invariants(r_k)
            @test isapprox(estimate(E_h).mean, estimate(E_k).mean; rtol)
        end
        return nothing
    end

    build_harmonic() = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5);
        N = 3, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 4, initial_extent = 1.5,
    )
    make_moves(s) = (
        DelayedAcceptance(Displace(0.8), CoarseSliceScreen(2)),
        DelayedAcceptance(Reshape(4), ShortRangeScreen(3.0)),
        DelayedAcceptance(Permute(4), CoarseInteractionScreen(s, HarmonicInteraction(0.5); stride = 2)),
    )
    check_ka_parity(build_harmonic, make_moves; steps = 80, rtol = 1.0e-12)

    # Non-isbits EwaldCoulomb table inside CoarseInteractionScreen across Adapt and lanes_per_chain = 4
    # (`cache_pairs = false` matches anisotropic_fourth_order.jl / anisotropic_sum.jl because Ewald
    # cancellation near zero can differ by ~1e-18 between -O1 kernel and -O2 host link_action).
    build_ewald() = System(
        NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5);
        N = 3, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 5, cache_pairs = false,
    )
    make_ewald_moves(s) = (
        DelayedAcceptance(Displace(0.6), CoarseInteractionScreen(s, EwaldCoulombInteraction(1.0; tol = 1.0e-2); stride = 2)),
        DelayedAcceptance(Reshape(4), ShortRangeScreen()),
    )
    check_ka_parity(build_ewald, make_ewald_moves; steps = 30, rtol = 1.0e-11)
end

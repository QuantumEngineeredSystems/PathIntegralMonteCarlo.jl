# Shared by the bounds-checked kernel tests of test/gpu: one kernel compiled per call, a few steps
# of the workgroup kernel (or of a checkerboard executor) compared with HostLoop.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, check_invariants, sector

# The lanes make the chain of the host loop: sectors, beads and energies agree to 1e-10 over a short horizon (an open
# worldline gives no sample of the energy, and the chains may stay open for all of it; the lane sums round
# differently from the host loop, and the kernel evaluates `exp` and `log` with the library of the device, so a
# chain parts from the host chain over tens of steps).
function agrees_with_host(make_system, moves; lanes_per_chain, thermalisation = 6, steps = 6)
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain)
    s_h, s_k = make_system(), make_system()
    r_h = Replicas(s_h, moves(s_h); count = 2, executor = host_ex)
    r_k = Replicas(s_k, moves(s_k); count = 2, executor = ka_ex)
    thermalise!(r_h; steps = thermalisation, executor = host_ex)
    thermalise!(r_k; steps = thermalisation, executor = ka_ex)
    o_h, o_k = ThermodynamicEnergy(s_h), ThermodynamicEnergy(s_k)
    measure!(r_h, (o_h,); steps, every = 2, executor = host_ex)
    measure!(r_k, (o_k,); steps, every = 2, executor = ka_ex)
    same_state = all(1:length(r_h)) do c
        h, k = r_h[c], r_k[c]
        sector(h) == sector(k) && nparticles(h) == nparticles(k) && isapprox(positions(h), positions(k); rtol = 1.0e-10)
    end
    same_energy = sample_count(o_h) == sample_count(o_k) &&
        (sample_count(o_h) < 2 || isapprox(estimate(o_h).mean, estimate(o_k).mean; rtol = 1.0e-10))
    return check_invariants(r_k) && same_state && same_energy
end

canonical(; kwargs...) = () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 11, initial_extent = 1.0, kwargs...)
bulk(; kwargs...) = () -> System(NoPotential(), HarmonicInteraction(0.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 12, kwargs...)
worm(; kwargs...) = () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), ensemble = GrandCanonical(1.0; capacity = 6), seed = 15, initial_extent = 1.0, kwargs...)

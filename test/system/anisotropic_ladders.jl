# Tempering and population annealing of the fourth-order actions with an anisotropic pair potential,
# against the exact finite-M results of helpers/anisotropic_pair.jl (docs/derivations.md §17, §21, §25).
# The swap and the resampling weigh a configuration under the force term of another rung, which has
# its own pair gradient: a wrong cross force sum biases the energy of every rung.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "anisotropic_pair.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

const β, M, κ = 4.0, 4, 1.5
const curvatures = κ .* (1.0, 2.0, 3.0)
const ACTIONS = (
    "TakahashiImada" => (TakahashiImada(), takahashi_imada_weights),
    "Chin" => (Chin(; α = 0.3), chin_weights(0.3)),
)

# Two rungs of one Hamiltonian: the swap changes nothing, so its log ratio is zero when the force sum of a slice under
# the other rung equals the cached one, and every swap is accepted. A wrong pair gradient in the cross force sum shows.
@testset "$name, two equal rungs swap with certainty" for (a, (name, (action, _))) in enumerate(ACTIONS)
    systems = [
        System(HarmonicTrap(1.0), AnisotropicPair(κ); N = 3, M, β, cell = Box(Periodic(40.0); dim = 3), action, seed = 50a + i, initial_extent = 2.0)
            for i in 1:2
    ]
    t = Tempering(systems, [(Displace(1.0), Reshape(3), Permute(3)) for _ in systems])
    thermalise!(t; steps = 2_000, swap_every = 10)
    @test all(>(0.999), swap_rates(t))
end

@testset "$name, coupling ladder of an anisotropic pair potential" for (a, (name, (action, weights))) in enumerate(ACTIONS)
    scales = [0.5, 1.0]
    systems = [
        System(HarmonicTrap(1.0), ScaledInteraction(AnisotropicPair(κ), c); N = 2, M, β, cell = Box(Periodic(40.0); dim = 3), action, seed = 10a + i, initial_extent = 2.0)
            for (i, c) in enumerate(scales)
    ]
    t = Tempering(systems, [(Displace(1.0), Reshape(3), Permute(3)) for _ in systems])
    thermalise!(t; steps = 5_000, swap_every = 20)
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 60_000, swap_every = 20, every = 10)
    for (i, c) in enumerate(scales)
        @test check_invariants(t[i])
        exact = quadratic_pair_reference(weights, β, M, c .* curvatures; bosons = true).energy
        @info "anisotropic ladder, $name, scale $c" exact energy = estimate(obs[i].E)
        @test agrees(estimate(obs[i].E), exact)
    end
    @test all(>(0.05), swap_rates(t))
end

@testset "$name, annealing in β with an anisotropic pair potential" for (a, (name, (action, weights))) in enumerate(ACTIONS)
    β0, βf = 2.0, 4.0
    schedule = collect(range(β0, βf; length = 8))
    exact = quadratic_pair_reference(weights, βf, M, curvatures; bosons = true)
    exact_dβF = -(exact.lnz - quadratic_pair_reference(weights, β0, M, curvatures; bosons = true).lnz)
    dβFs = map(1:4) do run
        s = System(HarmonicTrap(1.0), AnisotropicPair(κ); N = 2, M, β = β0, cell = Box(Periodic(40.0); dim = 3), action, seed = 100a + run, initial_extent = 2.0)
        r = Replicas(s, (Displace(1.0), Reshape(3), Permute(3)); count = 64, executor = KernelEx(PathIntegralMonteCarlo.HostLoop()))
        res = anneal!(r, schedule; steps_per_stage = 100, thermalise_initial = 300)
        @test check_invariants(r)
        res.free_energy_diff
    end
    m = sum(dβFs) / length(dβFs)
    se = sqrt(sum(x -> (x - m)^2, dβFs) / (length(dβFs) * (length(dβFs) - 1)))
    @info "anisotropic annealing, $name" exact_dβF m se
    @test abs(m - exact_dβF) < 4 * max(se, 1.0e-3)
end

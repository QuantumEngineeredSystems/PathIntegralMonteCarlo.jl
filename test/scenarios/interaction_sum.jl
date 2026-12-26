# A sum of interactions is one interaction: its link weight is ρ₀ exp(Σₖ uₖ) with the exact propagators as
# factors and the pair potentials adding to the action, and under the fourth-order actions the force term is
# built from the summed gradient of the pair potentials (docs/derivations.md §36).
# (i) A sum of two terms gives the weight of the single interaction with the summed potential.
# (ii) Two bosons in a one-dimensional trap with the Lieb-Liniger propagator and two harmonic pair potentials, in each
#      action, against the exact finite-M transfer matrix of the relative coordinate, which reads the sum term by term.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, prepare_interaction, copy_configuration!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

const ACTIONS = (Primitive(), TakahashiImada(), Chin(; α = 0.3))

# The single interaction samples a chain and the sum takes each configuration over: the weights agree to rounding.
# (The two chains themselves part after some hundred steps, as rounding of the last digit flips an acceptance.)
function same_weight(single, sum; dim, N = 3, M = 6, L = 6.0, action, trap = HarmonicTrap(1.0), samples = 6)
    ss = System(trap, single; N, M, β = 1.0, L, dim, action, seed = 5, initial_extent = 1.5)
    st = System(trap, sum; N, M, β = 1.0, L, dim, action, seed = 6, initial_extent = 1.5)
    moves = (Displace(0.5), Reshape(3), Permute(3))
    return map(1:samples) do _
        thermalise!(ss, moves; steps = 40)
        copy_configuration!(st, ss)
        (log_weight(ss), log_weight(st))
    end
end

@testset "A sum equals the single interaction, $(nameof(typeof(action)))" for action in ACTIONS
    @testset "$name" for (name, single, S, dim) in (
            ("Harmonic κ₁ + Harmonic κ₂", HarmonicInteraction(1.5), InteractionSum(HarmonicInteraction(1.0), HarmonicInteraction(0.5)), 2),
            ("a scaled interaction split in two", ScaledInteraction(HarmonicInteraction(0.8), 0.9), InteractionSum(ScaledInteraction(HarmonicInteraction(0.8), 0.4), ScaledInteraction(HarmonicInteraction(0.8), 0.5)), 2),
        )
        for (lw, lw_sum) in same_weight(single, S; dim, action)
            @test lw_sum ≈ lw rtol = 1.0e-12
        end
    end
end

@testset "EwaldDipolar D₁ + D₂ equals EwaldDipolar D₁ + D₂, $(nameof(typeof(action)))" for action in (Primitive(), TakahashiImada())
    rcore = action isa Primitive ? 0.3 : 0.0        # the force term needs a force without a jump
    single = EwaldDipolarInteraction(0.5; rcore, tol = 1.0e-6)
    S = InteractionSum(EwaldDipolarInteraction(0.2; rcore, tol = 1.0e-6), EwaldDipolarInteraction(0.3; rcore, tol = 1.0e-6))
    for (lw, lw_sum) in same_weight(single, S; dim = 3, M = 4, action)
        @test lw_sum ≈ lw rtol = 1.0e-10
    end
end

@testset "A sum refuses what its terms cannot do together" begin
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0))
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0), NoInteraction())
    S = InteractionSum(EwaldDipolarInteraction(0.5; tol = 1.0e-4), HarmonicInteraction(1.0))
    @test_throws ArgumentError prepare_interaction(S, 3, 0.1, 0.5, 6.0)
    # a nested sum is one flat sum
    @test interaction_terms(InteractionSum(InteractionSum(HarmonicInteraction(1.0), HarmonicInteraction(2.0)), HarmonicInteraction(3.0))) ==
        (HarmonicInteraction(1.0), HarmonicInteraction(2.0), HarmonicInteraction(3.0))
end

# Two harmonic terms and the propagator: the squared force of the pair potentials has the cross term of the two
const β, M, λ, g, κ = 2.0, 4, 0.5, 2.0, 2.0
const S1D = InteractionSum(LiebLinigerInteraction(g), HarmonicInteraction(κ), HarmonicInteraction(κ))
# the time step is large enough for the fourth-order actions to part from the primitive one by many error bars
const REFERENCE = Dict(
    name => pair_reference(τ -> prepare_interaction(S1D, 1, τ, λ), action, β, M; dim = 1, n = 101, X = 9.0) for (name, action) in
        (("Primitive", Primitive()), ("TakahashiImada", TakahashiImada()), ("Chin", Chin(; α = 0.3)))
)

@testset "Lieb-Liniger + 2 Harmonic pair in a trap, bosons, $name" for (name, action, seed) in (
        ("Primitive", Primitive(), 61), ("TakahashiImada", TakahashiImada(), 62), ("Chin", Chin(; α = 0.3), 63),
    )
    ref = REFERENCE[name]
    s = System(HarmonicTrap(1.0), S1D; N = 2, M, β, L = 16.0, λ, dim = 1, action, seed, initial_extent = 2.0)
    E, C = sample!(s, canonical_moves(s), (ThermodynamicEnergy(s), PermutationCycles(s)); steps = 800_000)
    @info "Lieb-Liniger + 2 Harmonic, $name" ref = (ref.E[3], ref.exchange) E = estimate(E) C = estimate(C)
    @test agrees(estimate(E), ref.E[3])
    @test agrees(estimate(C), ref.exchange)
    name == "Primitive" || @test !agrees(estimate(E), REFERENCE["Primitive"].E[3])
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# A ladder of strengths α of the sum, exchanged by replica exchange: the swap takes the cross pair action of the
# terms, and every rung is the two-boson system with the pair potential κ r²/2, κ = 1.5 α.
@testset "Tempering over the strength of a sum, against exact finite-M" begin
    β, M, dim = 1.0, 8, 2
    scales = [0.0, 0.5, 1.0, 1.5]
    S = InteractionSum(HarmonicInteraction(1.0), HarmonicInteraction(0.5))
    systems = [
        System(HarmonicTrap(1.0), ScaledInteraction(S, α); N = 2, M, β, L = 16.0, dim, seed = 700 + i, initial_extent = 2.0)
            for (i, α) in enumerate(scales)
    ]
    t = Tempering(systems, [canonical_moves(s) for s in systems])
    thermalise!(t; steps = 8_000, swap_every = 50)
    obs = [(; E = ThermodynamicEnergy(s)) for s in systems]
    measure!(t, obs; steps = 60_000, swap_every = 50, every = 10)
    for (i, α) in enumerate(scales)
        @test PathIntegralMonteCarlo.check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ = 1.5α, bosons = true))
    end
    @test all(>(0.1), swap_rates(t))
end

# The event chain draws one budget per term: with the rate of one term left out, the pair is bound by a weaker
# spring and the energy lies many error bars off the exact value of the ring.
@testset "EventChainDisplace of a sum on a ring, against exact finite-M" begin
    β, M, L, λ = 1.0, 4, 5.0, 0.5
    S = InteractionSum(HarmonicInteraction(3.0), HarmonicInteraction(3.0))
    ref = pair_ring_reference(τ -> prepare_interaction(S, 1, τ, λ), Primitive(), β, M; L, λ, n = 24)
    weak = pair_ring_reference(τ -> prepare_interaction(HarmonicInteraction(3.0), 1, τ, λ), Primitive(), β, M; L, λ, n = 24)
    s = System(NoPotential(), S; N = 2, M, β, L, dim = 1, λ, seed = 81, initial_extent = 1.0)
    moves = (EventChainDisplace(1.0; weight = 9), Reshape(2))
    (E,) = sample!(s, moves, (ThermodynamicEnergy(s),); steps = 200_000)
    @info "event chain of a sum on a ring" exact = ref.energy_distinguishable one_term = weak.energy_distinguishable E = estimate(E)
    @test agrees(estimate(E), ref.energy_distinguishable)
    @test !agrees(estimate(E), weak.energy_distinguishable)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

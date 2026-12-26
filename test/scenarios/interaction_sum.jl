# A sum of interactions is one interaction (docs/derivations.md §36): its link weight is ρ₀ exp(Σₖ uₖ), the pair
# potentials of the fourth-order actions enter the force term through the summed gradient, and each term reads a
# link of a periodic cell with the image convention it has on its own.
# (a) every function of the interface of a sum is the composition of the functions of its terms, on random
#     arguments, without a system;
# (b) the squared force of the summed gradient, with the cross terms of two potentials, against the oracle;
# (c) one exact finite-M two-boson case, which proves the wiring of the sum into `System` and the moves;
# (d) the factorised event rate of the event chain, against the exact finite-M energy of a ring;
# (e) each term read with its own image convention on a ring that a pair potential spans, against exact finite-M;
# (f) the refusals.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, log_weight_ratio, prepare_interaction, interaction_range, pair_cutoff, core_radius, pair_action, pair_action_derivative,
    pair_gradient, pair_hessian, pair_virial, has_gradient, has_hessian, has_virial, has_bead_terms, is_anisotropic, is_exact_propagator, potential_range,
    bead_term_vec, pair_value_and_gradient_vec, interaction_self_energy, pair_action_virial, has_pair_action_virial, pair_action_parameter_derivative,
    bead_term, pair_action_gradients, has_pair_action_gradients
using Random: Xoshiro
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

const τ, λ = 0.1, 0.5
const R_TAB = collect(range(0.4, 3.0; length = 40))
tabulated(A; rmax = 1.5) = PrimitivePairInteraction(TabulatedPairPotential(R_TAB, A .* exp.(-3.0 .* R_TAB)); rmax, cutoff = CutoffMode.ShiftedForce)

# (a) The composition of every function of the interface, at random links inside the range of the terms.
@testset "A sum composes the functions of its terms" begin
    rng = Xoshiro(7)
    link() = (r = 0.5 .+ rand(rng, 2); r′ = 0.5 .+ rand(rng, 2); (sum(abs2, r), sum(abs2, r′), sum(abs2, r .- r′)))
    cases = (
        ("exact + potential", 2, (ContactInteraction(1.0; rmax = 1.5, ngrid = 16), tabulated(2.0))),
        ("two potentials", 2, (tabulated(2.0), HarmonicInteraction(0.7), ScaledInteraction(HarmonicInteraction(0.3), 2.0))),
        ("two potentials with bead terms", 2, (tabulated(2.0), tabulated(1.0; rmax = 2.0))),
        ("two potentials with virials", 2, (HarmonicInteraction(0.7), ScaledInteraction(HarmonicInteraction(0.3), 2.0))),
    )
    @testset "$name" for (name, dim, specified) in cases
        S = prepare_interaction(InteractionSum(specified...), dim, τ, λ, 20.0)
        terms = interaction_terms(S)
        @test length(terms) == length(specified)
        @test is_exact_propagator(S) == any(is_exact_propagator, terms)
        @test has_bead_terms(S) == all(has_bead_terms, terms)
        @test interaction_range(S) == maximum(interaction_range, terms)
        @test pair_cutoff(S) == maximum(pair_cutoff, terms)
        @test core_radius(S) == maximum(core_radius, terms)
        @test potential_range(S) == maximum(potential_range, terms)
        potentials = filter(!is_exact_propagator, collect(terms))
        for _ in 1:4
            rr, rr′, dd = link()
            @test pair_action(S, rr, rr′, dd, τ, λ) ≈ sum(t -> pair_action(t, rr, rr′, dd, τ, λ), terms)
            @test pair_action_derivative(S, rr, rr′, dd, τ, λ) ≈ sum(t -> pair_action_derivative(t, rr, rr′, dd, τ, λ), terms)
            @test pair_action_parameter_derivative(S, rr, rr′, dd, τ, λ) ≈ pair_action(S, rr, rr′, dd, τ, λ)
            has_gradient(S) && @test pair_gradient(S, rr) ≈ sum(t -> pair_gradient(t, rr), potentials)
            has_hessian(S) && @test pair_hessian(S, rr) ≈ sum(t -> pair_hessian(t, rr), potentials)
            has_virial(S) && !has_pair_action_virial(S) && @test pair_virial(S, rr) ≈ sum(t -> pair_virial(t, rr), potentials)
            has_bead_terms(S) && @test bead_term(S, rr) ≈ sum(t -> bead_term(t, rr), terms)
            # a potential takes half of its bead virial and gradient at each end of a link
            has_pair_action_virial(S) && @test pair_action_virial(S, rr, rr′, dd, τ, λ) ≈ sum(terms) do t
                is_exact_propagator(t) ? pair_action_virial(t, rr, rr′, dd, τ, λ) : (pair_virial(t, rr) + pair_virial(t, rr′)) / 2
            end
            has_pair_action_gradients(S) && @test collect(pair_action_gradients(S, rr, rr′, dd, τ, λ)) ≈ sum(terms) do t
                collect(is_exact_propagator(t) ? pair_action_gradients(t, rr, rr′, dd, τ, λ) : (-τ / 2 * pair_gradient(t, rr), -τ / 2 * pair_gradient(t, rr′), 0.0))
            end
            # a scale of a sum multiplies every term
            @test pair_action(ScaledInteraction(S, 0.4), rr, rr′, dd, τ, λ) ≈ 0.4 * pair_action(S, rr, rr′, dd, τ, λ)
        end
    end
    @testset "two anisotropic terms" begin
        # the Coulomb term carries the self-energy, the dipolar one has none
        specified = (EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-6), EwaldCoulombInteraction(1.0; tol = 1.0e-6))
        S = prepare_interaction(InteractionSum(specified...), 3, τ, λ, 6.0)
        terms = interaction_terms(S)
        @test is_anisotropic(S) && has_bead_terms(S)
        @test interaction_self_energy(S) ≈ sum(interaction_self_energy, terms) && interaction_self_energy(S) != 0
        for (dx, dy, dz) in ((0.7, -0.5, 0.9), (1.3, 0.4, -0.8))
            @test bead_term_vec(S, dx, dy, dz) ≈ sum(t -> bead_term_vec(t, dx, dy, dz), terms)
        end
    end
end

# (b) and (c): two bosons in a one-dimensional trap with the Lieb-Liniger propagator and two pair potentials, under
# the Takahashi-Imada action at a time step where the force term weighs. The force of the potentials is the sum of
# their gradients, so |F|² has the cross term of the two potentials.
const β, M = 2.0, 4
const S1D = InteractionSum(LiebLinigerInteraction(2.0), tabulated(20.0; rmax = 2.0), tabulated(10.0; rmax = 2.0))
const REFERENCE = pair_reference(t -> prepare_interaction(S1D, 1, t, λ, 20.0), TakahashiImada(), β, M; dim = 1, n = 101, X = 9.0)

@testset "Lieb-Liniger + two pair potentials in a trap, TakahashiImada, against exact finite-M" begin
    s = System(HarmonicTrap(1.0), S1D; N = 2, M, β, L = 20.0, λ, dim = 1, action = TakahashiImada(), seed = 63, initial_extent = 2.0)
    moves = canonical_moves(s)
    # (b) the incremental ratio of the weight at another τ takes the force of the sum from the caches
    thermalise!(s, moves; steps = 200)
    for _ in 1:3
        thermalise!(s, moves; steps = 50)
        τ′ = 1.1 * PathIntegralMonteCarlo.timestep(s)
        @test log_weight_ratio(s, τ′) ≈ log_weight(s; τ = τ′) - log_weight(s) rtol = 1.0e-9
    end
    # (c)
    E, C = sample!(s, moves, (ThermodynamicEnergy(s), PermutationCycles(s)); steps = 400_000)
    @info "Lieb-Liniger + two pair potentials, TakahashiImada" exact = (REFERENCE.E[3], REFERENCE.exchange) E = estimate(E) C = estimate(C)
    @test agrees(estimate(E), REFERENCE.E[3])
    @test agrees(estimate(C), REFERENCE.exchange)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# (d) The event chain draws one budget per term: with the rate of one term left out, the pair is bound by a weaker
# spring and the energy lies many error bars off the exact value of the ring.
@testset "EventChainDisplace of a sum on a ring, against exact finite-M" begin
    β, M, L = 1.0, 4, 5.0
    S = InteractionSum(HarmonicInteraction(3.0), HarmonicInteraction(3.0))
    ref = pair_ring_reference(t -> prepare_interaction(S, 1, t, λ), Primitive(), β, M; L, λ, n = 24)
    weak = pair_ring_reference(t -> prepare_interaction(HarmonicInteraction(3.0), 1, t, λ), Primitive(), β, M; L, λ, n = 24)
    s = System(NoPotential(), S; N = 2, M, β, L, dim = 1, λ, seed = 81, initial_extent = 1.0)
    (E,) = sample!(s, (EventChainDisplace(1.0; weight = 9), Reshape(2)), (ThermodynamicEnergy(s),); steps = 200_000)
    @test agrees(estimate(E), ref.energy_distinguishable)
    @test !agrees(estimate(E), weak.energy_distinguishable)
end

# (e) Lieb-Liniger and a harmonic pair potential on a ring of side 10√(2λτ): the propagator reads a link through the antipode
# jointly and the potential at the minimum image of each bead. Read jointly, the potential would put the energy at 1.4700,
# five error bars above the exact 1.4497.
@testset "Lieb-Liniger + harmonic on a ring, each term in its own image convention, against exact finite-M" begin
    β, M, L = 1.0, 4, 5.0
    S = InteractionSum(LiebLinigerInteraction(2.0), HarmonicInteraction(0.3))
    ref = pair_ring_reference(t -> prepare_interaction(S, 1, t, λ, L), Primitive(), β, M; L, λ, n = 24)
    s = System(NoPotential(), S; N = 2, M, β, L, dim = 1, λ, seed = 5, initial_extent = 1.0)
    (E,) = sample!(s, canonical_moves(s), (ThermodynamicEnergy(s),); steps = 4_000_000)
    @info "Lieb-Liniger + harmonic on a ring" exact = ref.E[3] E = estimate(E)
    @test agrees(estimate(E), ref.E[3])
end

# (f) The refusals of the boundary.
@testset "A sum refuses what it cannot weigh exactly" begin
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0))
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0), NoInteraction())
    # an anisotropic link action does not separate into the pair action of a term without bead terms
    @test_throws ArgumentError prepare_interaction(InteractionSum(EwaldDipolarInteraction(0.5; tol = 1.0e-4), HarmonicInteraction(1.0)), 3, τ, λ, 6.0)
    @test interaction_terms(InteractionSum(InteractionSum(HarmonicInteraction(1.0), HarmonicInteraction(2.0)), HarmonicInteraction(3.0))) ==
        (HarmonicInteraction(1.0), HarmonicInteraction(2.0), HarmonicInteraction(3.0))
end

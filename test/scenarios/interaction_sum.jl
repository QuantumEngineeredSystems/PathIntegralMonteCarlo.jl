# A sum of interactions is one interaction (docs/derivations.md §36): its link weight is ρ₀ exp(Σₖ uₖ), the pair
# potentials of the fourth-order actions enter the force term through the summed gradient, and each term reads a
# link of a periodic cell with the image convention it has on its own.
# (a) every function of the interface of a sum is the composition of the functions of its terms, on random
#     arguments, without a system;
# (b) the squared force of the summed gradient, with the cross terms of two potentials, against the oracle;
# (c) one exact finite-M two-boson case, which proves the wiring of the sum into `System` and the moves;
# (d) the factorised event rate of the event chain, against the exact finite-M energy of a ring;
# (e) each term read with its own image convention on a ring that a pair potential spans, against exact finite-M;
# (g) the same reading without statistics: one link through the antipode in closed form, and the ratios of the moves,
#     the τ ratio and the energy estimators on configurations with such links against the `log_weight` oracle, on the
#     ring and in the trap of (c) under the Chin action;
# (h) the derivative of `Parameter.Interaction` of a scaled sum, with respect to the scale, against the oracle, in a
#     trap and on the ring;
# (j) an anisotropic term next to a term without bead terms, against the oracle, the separate terms and the host loop;
# (f) the refusals.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, log_weight_ratio, prepare_interaction, interaction_range, pair_cutoff, core_radius, pair_action, pair_action_derivative,
    pair_gradient, pair_hessian, pair_virial, has_gradient, has_hessian, has_virial, has_bead_terms, is_anisotropic, is_exact_propagator, potential_range,
    bead_term_vec, pair_value_and_gradient_vec, interaction_self_energy, pair_action_virial, has_pair_action_virial, pair_action_parameter_derivative,
    bead_term, pair_action_gradients, has_pair_action_gradients, copy_configuration!, propose!, accept!, log_ratios, is_possible, Solo, log_weight_difference,
    action_parameter_derivative, observable_sample_and_derivative, reject!, check_invariants, HostLoop
using Random: Xoshiro, randn
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))
include(joinpath(@__DIR__, "..", "helpers", "derivative_check.jl"))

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
            has_virial(S) && !is_exact_propagator(S) && @test pair_virial(S, rr) ≈ sum(t -> pair_virial(t, rr), potentials)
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
# the Chin action at a time step where the force term weighs. The force of the potentials is the sum of their gradients,
# so |F|² has the cross term of the two potentials, and the slice weights apply to the potentials, not to the propagator.
const β, M = 2.0, 4
const S1D = InteractionSum(LiebLinigerInteraction(2.0), tabulated(20.0; rmax = 2.0), tabulated(10.0; rmax = 2.0))
const REFERENCE = pair_reference(t -> prepare_interaction(S1D, 1, t, λ, 20.0), Chin(), β, M; dim = 1, n = 101, X = 9.0)
trap_system(; seed = 63) = System(HarmonicTrap(1.0), S1D; N = 2, M, β, L = 20.0, λ, dim = 1, action = Chin(), seed, initial_extent = 2.0)

@testset "Lieb-Liniger + two pair potentials in a trap, Chin, against exact finite-M" begin
    s = trap_system()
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
    @info "Lieb-Liniger + two pair potentials, Chin" exact = (REFERENCE.E[3], REFERENCE.exchange) E = estimate(E) C = estimate(C)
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
# jointly and the potential at the minimum image of each bead. The chain is the end-to-end check of the ring; the reading of
# each term is guarded by the deterministic checks of (g), which a joint reading of the potential (energy 1.4700 against the
# exact 1.4497) fails at once.
const RING = (β = 1.0, M = 4, L = 5.0)
const S_RING = InteractionSum(LiebLinigerInteraction(2.0), HarmonicInteraction(0.3))
ring_system(U; N = 2, seed = 5, kw...) = System(NoPotential(), U; N, RING.M, RING.β, RING.L, dim = 1, λ, seed, initial_extent = 1.0, kw...)

@testset "Lieb-Liniger + harmonic on a ring, each term in its own image convention, against exact finite-M" begin
    ref = pair_ring_reference(t -> prepare_interaction(S_RING, 1, t, λ, RING.L), Primitive(), RING.β, RING.M; RING.L, λ, n = 24)
    s = ring_system(S_RING)
    (E,) = sample!(s, canonical_moves(s), (ThermodynamicEnergy(s),); steps = 400_000)
    @info "Lieb-Liniger + harmonic on a ring" exact = ref.E[3] E = estimate(E)
    @test agrees(estimate(E), ref.E[3])
end

# (g) The link reading without statistics. Worldlines near -L/4 and near +L/4 put their pairs at the antipode, so that the
# separation crosses L/2 on some links: there the joint reading of the propagator and the minimum images of the potential
# differ, and every evaluation of a link that reads a term in the convention of the other fails the comparison.
mi(x, L) = x - L * round(x / L)

# The joint reading of a link of the relative coordinate on the ring: from the end nearer to contact along the relative
# displacement, when the minimum images of the two ends are not joined by it.
function joint_reading(a, a′, b, b′, L)
    r, r′ = mi(a - b, L), mi(a′ - b′, L)
    D = mi(a′ - a, L) - mi(b′ - b, L)
    abs(D - (r′ - r)) > L / 2 || return (r, r′, D)
    return abs(r) <= abs(r′) ? (r, r + D, D) : (r′ - D, r′, D)
end

# the first half of the worldlines near -L/4, the others near +L/4, with a link of the first two through the antipode
function antipodal_configuration(rng, M, L; N = 2)
    while true
        x = zeros(1, M, N)
        for p in 1:N
            x[1, :, p] .= (p <= N ÷ 2 ? -L / 4 : L / 4) .+ 0.3 .* randn(rng, M)
        end
        sep = x[1, :, N ÷ 2 + 1] .- x[1, :, 1]
        any(j -> (sep[j] - L / 2) * (sep[mod1(j + 1, M)] - L / 2) < 0, 1:M) && return x
    end
    return
end

# A move's target ratio against the change of the oracle, from configurations that `configure!` sets.
function check_move_ratios(s, moves, configure!; trials = 12)
    for move in moves
        checked = 0
        for _ in 1:(10 * trials)
            checked == trials && break
            configure!(s)
            plan = propose!(move, s, Solo())
            is_possible(plan) || continue
            ratios = log_ratios(move, s, plan)
            # a proposal into a hard core has weight zero and is rejected
            isfinite(ratios.target) || (reject!(move, s, plan); continue)
            lw0 = log_weight(s)
            accept!(move, s, plan)
            lw1 = log_weight(s)
            isfinite(lw1 - lw0) || continue
            @test ratios.target ≈ lw1 - lw0 atol = 1.0e-9 rtol = 1.0e-9
            checked += 1
        end
        @testset "$(nameof(typeof(move)))" begin
            @test checked == trials
        end
    end
    return nothing
end

# The energy estimators against the oracle and its derivatives (test/helpers/derivative_check.jl), the virial one in a trap
# alone, which it needs, and the τ ratio of an interaction without a table, which holds one τ.
function check_reading(s, set, V, U, key; confined = false, tabulated = false)
    τ0 = timestep(s)
    tabulated || @test log_weight_ratio(s, 1.1 * τ0) ≈ log_weight(s; τ = 1.1 * τ0, U) - log_weight(s) rtol = 1.0e-10
    D = Derivatives(s, set, V, U, key, Dict{Any, Any}())
    for e in ESTIMATORS
        confined || e.name != "VirialEnergy" || continue
        value, scale = e.reference(D, s)
        @testset "$(e.name)" begin
            @test sample(e.make(s), s) ≈ value atol = DERIVATIVE_RTOL * scale
        end
    end
    return nothing
end

@testset "A sum reads each term in its own convention: deterministic checks against the oracle" begin
    L, M, τ0 = RING.L, RING.M, RING.β / RING.M
    @testset "one link through the antipode, in closed form" begin
        # a: 0.1 → 1.6, b: 0 → -1.5 is a link through the antipode, the propagator reads it jointly (u = -0.0385) and
        # not at the minimum images (u = -0.2068); the other three links close the two worldlines
        s = ring_system(S_RING)
        x = reshape([0.1, 1.6, 1.0, 0.5, 0.0, -1.5, -1.0, -0.5], 1, M, 2)
        copy_configuration!(s, x, [1, 2])
        LL, H = interaction_terms(S_RING)
        links = [joint_reading(x[1, j, 1], x[1, mod1(j + 1, M), 1], x[1, j, 2], x[1, mod1(j + 1, M), 2], L) for j in 1:M]
        u_joint = sum(((r, r′, D),) -> pair_action(LL, r^2, r′^2, D^2, τ0, λ), links)
        @test pair_action(LL, 0.1^2, 3.1^2, 3.0^2, τ0, λ) ≈ -0.0385 atol = 1.0e-4
        @test pair_action(LL, 0.1^2, 1.9^2, 3.0^2, τ0, λ) ≈ -0.2068 atol = 1.0e-4
        @test log_weight(s) - log_weight(s; U = H) ≈ u_joint rtol = 1.0e-12
        u_potential = sum(j -> -τ0 / 2 * 0.15 * (mi(x[1, j, 1] - x[1, j, 2], L)^2 + mi(x[1, mod1(j + 1, M), 1] - x[1, mod1(j + 1, M), 2], L)^2), 1:M)
        @test log_weight(s) - log_weight(s; U = LL) ≈ u_potential rtol = 1.0e-12
        check_reading(s, Setting(1, L, λ, false), NoPotential(), S_RING, :ring)
    end
    @testset "Lieb-Liniger + harmonic on the ring" begin
        # six worldlines, so that the moves take the pair loops over a list of neighbours as well, with the cache of the
        # pair actions and without it, where the old links are evaluated anew
        s = ring_system(S_RING; N = 6, seed = 11)
        rng = Xoshiro(29)
        configure!(t) = copy_configuration!(t, antipodal_configuration(rng, M, L; N = 6), collect(1:6))
        check_move_ratios(s, (Displace(1.0), Reshape(2), Permute(2)), configure!)
        check_move_ratios(ring_system(S_RING; N = 6, seed = 13, cache_pairs = false), (Reshape(2), Permute(2)), configure!)
        for _ in 1:2
            configure!(s)
            check_reading(s, Setting(1, L, λ, false), NoPotential(), S_RING, :ring)
        end
        # The weight and the estimators linear in it are those of the terms evaluated separately, each system reading its
        # one term in its own convention: X_sum = X_LL + X_H - X_free, on links through the antipode, where the harmonic
        # potential spans the ring and a joint reading of it would differ by κ/2 (|r + D|² - |r′|²) (`antipodal_configuration`
        # puts such a link between worldlines 1 and 4).
        LL, H = interaction_terms(S_RING)
        parts = map(U -> ring_system(U; N = 6, seed = 11), (LL, H, NoInteraction()))
        for _ in 1:3
            configure!(s)
            for t in parts
                copy_configuration!(t, positions(s), collect(1:6))
            end
            @test log_weight(s) ≈ log_weight(parts[1]) + log_weight(parts[2]) - log_weight(parts[3]) rtol = 1.0e-12
            for make in (ThermodynamicEnergy, CentroidVirialEnergy)
                @test sample(make(s), s) ≈ sample(make(parts[1]), parts[1]) + sample(make(parts[2]), parts[2]) - sample(make(parts[3]), parts[3]) rtol = 1.0e-12
            end
        end
    end
    @testset "Lieb-Liniger + two pair potentials in a trap, Chin" begin
        # the slice weights of the Chin action belong to the pair potentials and not to the exact propagator
        s = trap_system(; seed = 17)
        rng = Xoshiro(31)
        configure!(t) = copy_configuration!(t, 0.8 .* randn(rng, 1, M, 2), [1, 2])
        check_move_ratios(s, (Displace(1.0), Reshape(2), Permute(2)), configure!)
        configure!(s)
        check_reading(s, Setting(1, 20.0, λ, false), HarmonicTrap(1.0), S1D, :trap; confined = true)
    end
end

# (h) The weight of ScaledInteraction(S, α) is α Σₖ uₖ under the Primitive action, linear in α, so the derivative of its
# parameter α is ln W at α = 1 less ln W at α = 0, and the explicit derivative of an energy estimator is its sample at
# α = 1 less that at α = 0, at every α, including α = 0. The sum has no bead terms, so the derivative is taken link by
# link; the trap lets the virial estimator in.
@testset "Parameter.Interaction of a scaled sum is the derivative with respect to the scale" begin
    x = reshape(0.6 .* randn(Xoshiro(37), 2 * RING.M), 1, RING.M, 2)
    systems = map((0.5, 0.0, 1.0)) do α
        s = System(HarmonicTrap(1.0), ScaledInteraction(S_RING, α); N = 2, RING.M, RING.β, L = 16.0, dim = 1, λ, seed = 5, initial_extent = 1.0)
        copy_configuration!(s, x, [1, 2])
        s
    end
    s1, s0 = systems[3], systems[2]
    linear = log_weight(s1) - log_weight(s0)
    for s in systems[1:2]
        @test action_parameter_derivative(s, Parameter.Interaction) ≈ -linear rtol = 1.0e-10
        for make in (ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy)
            derivative = observable_sample_and_derivative(make(s), s, Parameter.Interaction)[3]
            @test derivative ≈ sample(make(s1), s1) - sample(make(s0), s0) rtol = 1.0e-9 atol = 1.0e-12
        end
    end
    # on the ring the scale lets each term read the links through the antipode in its own convention
    ring = ring_system(ScaledInteraction(S_RING, 0.5); N = 6, seed = 19)
    rng = Xoshiro(41)
    configure!(t) = copy_configuration!(t, antipodal_configuration(rng, RING.M, RING.L; N = 6), collect(1:6))
    configure!(ring)
    @test action_parameter_derivative(ring, Parameter.Interaction) ≈ -(log_weight(ring; U = S_RING) - log_weight(ring; U = NoInteraction())) rtol = 1.0e-10
    check_move_ratios(ring, (Reshape(2),), configure!)
    # at α = 0 the derivative is undefined behind the hard core of a term, as for a single interaction
    rods = ring_system(ScaledInteraction(InteractionSum(HardRodInteraction(0.2), HarmonicInteraction(0.3)), 0.0))
    @test_throws ArgumentError FreeEnergyDerivative(rods; parameter = Parameter.Interaction)
end

# (i) The parameter of one term, `Parameter.InteractionTerm(k)`: the parameter of `Parameter.Interaction` of the term k
# of `interaction_terms` alone. A term of `ScaledInteraction(S, α)` of a sum is `ScaledInteraction(Sₖ, α)`, whose weight
# is linear in its own scale, so the derivative is ln W at that scale 1 less ln W at 0, the other terms held at α; a term
# of a nested sum is a term of the flattened sum. The values of every estimator of the derivative under every action are
# checked against the oracle in system/derivative_matrix_b.jl. The swap of a tempering ladder whose rungs differ in one
# term, and of a ladder in the scale of a shared sum, against the four weights of the oracle.
@testset "Parameter.InteractionTerm differentiates one term" begin
    x = reshape(0.6 .* randn(Xoshiro(43), 2 * RING.M), 1, RING.M, 2)
    trap(U; action = Primitive()) = copy_configuration!(System(HarmonicTrap(1.0), U; N = 2, RING.M, RING.β, L = 16.0, dim = 1, λ, seed = 5, initial_extent = 1.0, action), x, [1, 2])
    LL, H = interaction_terms(S_RING)
    s = trap(ScaledInteraction(S_RING, 0.5))
    @test interaction_terms(ScaledInteraction(S_RING, 0.5)) == (ScaledInteraction(LL, 0.5), ScaledInteraction(H, 0.5))
    linear = log_weight(trap(InteractionSum(ScaledInteraction(LL, 0.5), ScaledInteraction(H, 1.0)))) -
        log_weight(trap(InteractionSum(ScaledInteraction(LL, 0.5), ScaledInteraction(H, 0.0))))
    @test action_parameter_derivative(s, Parameter.InteractionTerm(2)) ≈ -linear rtol = 1.0e-10
    # the terms of the scaled sum add up to the derivative with respect to the common scale
    @test action_parameter_derivative(s, Parameter.InteractionTerm(1)) + action_parameter_derivative(s, Parameter.InteractionTerm(2)) ≈
        action_parameter_derivative(s, Parameter.Interaction) rtol = 1.0e-10
    # a term of a nested sum, under the Chin action, whose slice weights belong to the pair potentials
    nested = InteractionSum(InteractionSum(LL, HarmonicInteraction(0.2)), H)
    flat = InteractionSum(LL, HarmonicInteraction(0.2), H)
    for k in 1:3
        @test action_parameter_derivative(trap(nested; action = Chin()), Parameter.InteractionTerm(k)) ==
            action_parameter_derivative(trap(flat; action = Chin()), Parameter.InteractionTerm(k))
    end
    # an interaction that is not a sum is its one term
    single = trap(HarmonicInteraction(0.3); action = TakahashiImada())
    @test action_parameter_derivative(single, Parameter.InteractionTerm(1)) == action_parameter_derivative(single, Parameter.Interaction)
    @test_throws "has 2 term(s)" FreeEnergyDerivative(s; parameter = Parameter.InteractionTerm(3))
    @test_throws "has 1 term(s)" ParameterDerivative(single, ThermodynamicEnergy(single); parameter = Parameter.InteractionTerm(2))
    @test_throws ArgumentError Parameter.InteractionTerm(0)

    # Tempering: rungs that differ in the scale of one term take the generic swap, rungs of a ladder in the scale of one
    # prepared sum the cached pair sums; both against the oracle.
    S = prepare_interaction(S_RING, 1, RING.β / RING.M, λ, RING.L)
    rungs = (
        (InteractionSum(LL, ScaledInteraction(H, 0.4)), InteractionSum(LL, ScaledInteraction(H, 1.0))),
        (ScaledInteraction(S, 0.4), ScaledInteraction(S, 1.0)),
    )
    rng = Xoshiro(47)
    for (Ua, Ub) in rungs
        a, b = ring_system(Ua; N = 6, seed = 3), ring_system(Ub; N = 6, seed = 4)
        xa, xb = antipodal_configuration(rng, RING.M, RING.L; N = 6), antipodal_configuration(rng, RING.M, RING.L; N = 6)
        copy_configuration!(a, xa, collect(1:6))
        copy_configuration!(b, xb, collect(1:6))
        cross(U, y) = log_weight(copy_configuration!(ring_system(U; N = 6), y, collect(1:6)))
        exact = cross(Ua, xb) + cross(Ub, xa) - log_weight(a) - log_weight(b)
        @test log_weight_difference(a, canonical_moves(a), b, canonical_moves(b)) ≈ exact rtol = 1.0e-10
    end
end

# (f) The refusals of the boundary.
# A pair potential with a gradient and no Hessian, through the public extension interface.
struct GradientOnlyPotential <: PathIntegralMonteCarlo.AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::GradientOnlyPotential, r::Float64) = exp(-r^2)
PathIntegralMonteCarlo.pair_potential_derivative(::GradientOnlyPotential, r::Float64) = -2r * exp(-r^2)
PathIntegralMonteCarlo.has_gradient(::GradientOnlyPotential) = true

# (j) An anisotropic term next to a term without bead terms: the link of the sum carries the separation vectors of its two
# ends, from which the anisotropic term takes its bead terms, while the other term reads its pair action from the
# distances (docs/derivations.md §36). The moves, the τ ratio and the energy estimators against the oracle under the
# three actions, the weight and the linear estimators against the terms evaluated separately, and the batch of
# `KernelEx(HostLoop())` against the host loop.
hybrid_system(U = HYBRID; action = Primitive(), seed = 5, kwargs...) =
    System(HarmonicTrap(6.0), U; N = 3, M = 6, β = 1.0, L = 6.0, dim = 3, λ, seed, action, initial_extent = 1.0, kwargs...)
const HYBRID = InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-4), HarmonicInteraction(0.3))
const HYBRID_CORE = InteractionSum(
    EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4),
    PairPotentialInteraction(HardCorePotential(0.2); rmax = 1.5, ngrid = 8, nangle = 4, cutoff = CutoffMode.Hard),
)

@testset "An anisotropic term next to a term without bead terms" begin
    rng = Xoshiro(41)
    # configurations of beads at least 0.45 apart on every slice, outside the hard core of the second sum
    function configure!(t; width = 0.4)
        while true
            x = width .* randn(rng, 3, 6, 3)
            all(sum(abs2, x[:, j, p] .- x[:, j, q]) > 0.45^2 for j in 1:6, p in 1:3, q in 1:3 if p < q) &&
                return copy_configuration!(t, x, [1, 2, 3])
        end
    end
    @testset "$(nameof(typeof(action)))" for action in (Primitive(), TakahashiImada(), Chin())
        s = hybrid_system(; action)
        check_move_ratios(s, (Displace(1.0), Reshape(3), Permute(3), MultiTryDisplace(1.0; trials = 3)), configure!; trials = 6)
        check_move_ratios(hybrid_system(; action, seed = 6, cache_pairs = false), (Reshape(3), Permute(3)), configure!; trials = 6)
        configure!(s)
        @test log_weight_ratio(s, 1.1 * timestep(s)) ≈ log_weight(s; τ = 1.1 * timestep(s)) - log_weight(s) rtol = 1.0e-10
        D = Derivatives(s, Setting(3, 6.0, λ, false), HarmonicTrap(6.0), HYBRID, (:hybrid, action), Dict{Any, Any}())
        @test sample(ThermodynamicEnergy(s), s) ≈ -D(TimeStep) / nslices(s) atol = DERIVATIVE_RTOL * abs(D(TimeStep)) / nslices(s)
        if action isa Primitive
            check_reading(s, Setting(3, 6.0, λ, false), HarmonicTrap(6.0), HYBRID, :hybrid; confined = true)
            # X_sum = X_A + X_B - X_free for the weight and the estimators linear in it; the force term of the
            # fourth-order actions is quadratic in the summed gradient and has cross terms
            A, B = interaction_terms(HYBRID)
            parts = map(U -> hybrid_system(U), (A, B, NoInteraction()))
            for _ in 1:3
                configure!(s)
                foreach(t -> copy_configuration!(t, positions(s), [1, 2, 3]), parts)
                @test log_weight(s) ≈ log_weight(parts[1]) + log_weight(parts[2]) - log_weight(parts[3]) rtol = 1.0e-12
                for make in (ThermodynamicEnergy, CentroidVirialEnergy)
                    @test sample(make(s), s) ≈ sample(make(parts[1]), parts[1]) + sample(make(parts[2]), parts[2]) - sample(make(parts[3]), parts[3]) rtol = 1.0e-12
                end
            end
        end
    end
    @testset "a dipolar term with a core next to a hard-core table" begin
        s = hybrid_system(HYBRID_CORE)
        wide!(t) = configure!(t; width = 1.2)
        check_move_ratios(s, (Displace(1.0), Reshape(3), Permute(3)), wide!; trials = 6)
        wide!(s)
        D = Derivatives(s, Setting(3, 6.0, λ, false), HarmonicTrap(6.0), HYBRID_CORE, :core, Dict{Any, Any}())
        @test sample(ThermodynamicEnergy(s), s) ≈ -D(TimeStep) / nslices(s) atol = DERIVATIVE_RTOL * abs(D(TimeStep)) / nslices(s)
    end
    @testset "KernelEx(HostLoop()) against the host loop" begin
        # on a fixed configuration (a step of 1e-300 moves no bead) the batch and the host take the same samples
        ex = KernelEx(HostLoop())
        s = hybrid_system()
        r = Replicas(s, (Displace(1.0e-300),); count = 1, executor = ex)
        configure!(r[1])
        E, C = ThermodynamicEnergy(s), CentroidVirialEnergy(s)
        measure!(r, (E, C); steps = 4, every = 1, executor = ex)
        @test estimate(E).mean ≈ sample(ThermodynamicEnergy(s), r[1]) rtol = 1.0e-12
        @test estimate(C).mean ≈ sample(CentroidVirialEnergy(s), r[1]) rtol = 1.0e-12
        # the moves of the batch keep the cached pair actions those of the configuration they reach
        moves = (Displace(1.0), Reshape(3), Permute(3))
        r = Replicas(s, moves; count = 2, executor = ex)
        thermalise!(r; steps = 200, executor = ex)
        @test all(i -> check_invariants(r[i]), 1:2)
    end
end

@testset "A sum refuses what it cannot weigh exactly" begin
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0))
    @test_throws ArgumentError InteractionSum(HarmonicInteraction(1.0), NoInteraction())
    @test interaction_terms(InteractionSum(InteractionSum(HarmonicInteraction(1.0), HarmonicInteraction(2.0)), HarmonicInteraction(3.0))) ==
        (HarmonicInteraction(1.0), HarmonicInteraction(2.0), HarmonicInteraction(3.0))
    # a term that is an exact propagator, or one that is anisotropic, refuses the estimator for the whole sum
    contact = ContactInteraction(1.0; rmax = 2.0, ngrid = 40)
    box = System(NoPotential(), InteractionSum(contact, HarmonicInteraction(0.3)); N = 2, M = 8, β = 1.0, L = 16.0, dim = 2, seed = 1)
    @test_throws "pressure estimator is not supported for exact pair propagators" Pressure(box)
    @test_throws "specific heat is not supported for exact pair propagators" SpecificHeat(box)
    ewald = System(NoPotential(), InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-4), PrimitivePairInteraction(AzizPotential(); rmax = 2.5)); N = 2, M = 4, β = 1.0, L = 6.0, dim = 3, seed = 1)
    @test_throws "specific heat is not supported for anisotropic interactions" SpecificHeat(ewald)
    # the jump of the sum at its outer cutoff is that of its worst term, here the first
    cut = System(HarmonicTrap(1.0), InteractionSum(ContactInteraction(1.0; rmax = 0.6, ngrid = 12), HarmonicInteraction(0.3)); N = 2, M = 8, β = 1.0, L = 16.0, dim = 2, seed = 1, initial_extent = 2.0)
    @test_throws "discontinuity" VirialEnergy(cut)
    # the force term of a fourth-order action holds the pair-potential terms of a sum that also has an exact propagator
    mixed = InteractionSum(contact, PrimitivePairInteraction(GradientOnlyPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce))
    ti = System(HarmonicTrap(1.0), mixed; N = 2, M = 8, β = 1.0, L = 16.0, dim = 2, action = TakahashiImada(), seed = 1, initial_extent = 2.0)
    @test_throws "with a pair potential needs its Hessian" VirialEnergy(ti)
end

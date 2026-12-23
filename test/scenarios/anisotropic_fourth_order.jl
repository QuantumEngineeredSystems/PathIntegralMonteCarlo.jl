# The fourth-order actions with an anisotropic pair interaction, against exact finite-M results
# (docs/derivations.md §17). The pair potential κ (dx² + 2dy² + 3dz²)/2 of two particles in the
# harmonic trap has a gradient (κ dx, 2κ dy, 3κ dz) that does not lie along the separation, so
# a force built from the distance alone is wrong in every move. The weight is a product of
# one-dimensional chains, one per axis for the centre of mass and one for the relative
# coordinate (helpers/anisotropic_pair.jl), exact at any time step. The time step is as large
# as the period of the stiffest mode allows, so that the force term is of the order of the
# potential term and a move that left it out would show.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "anisotropic_pair.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

struct AnisotropicPair <: PathIntegralMonteCarlo.AbstractInteraction
    κ::Float64
end
PathIntegralMonteCarlo.is_anisotropic(::AnisotropicPair) = true
PathIntegralMonteCarlo.has_bead_terms(::AnisotropicPair) = true
PathIntegralMonteCarlo.has_vector_gradient(::AnisotropicPair) = true
PathIntegralMonteCarlo.bead_term_vec(U::AnisotropicPair, dx::Float64, dy::Float64, dz::Float64) = U.κ * (dx^2 + 2dy^2 + 3dz^2) / 2
PathIntegralMonteCarlo.pair_value_and_gradient_vec(U::AnisotropicPair, dx::Float64, dy::Float64, dz::Float64) =
    (U.κ * (dx^2 + 2dy^2 + 3dz^2) / 2, U.κ * dx, 2U.κ * dy, 3U.κ * dz)
PathIntegralMonteCarlo.bead_pair_action(::AnisotropicPair, g, g′, τ) = -τ / 2 * (g + g′)
PathIntegralMonteCarlo.bead_pair_action_derivative(::AnisotropicPair, g, g′, τ) = -(g + g′) / 2

const β, M, κ = 2.0, 4, 1.5
const curvatures = κ .* (1.0, 2.0, 3.0)
const α = 0.3

# the action, its exact weights and the exact primitive control
const ACTIONS = (
    "TakahashiImada" => (TakahashiImada(), takahashi_imada_weights),
    "Chin" => (Chin(; α), chin_weights(α)),
)

build(U, action, seed; kwargs...) = System(HarmonicTrap(1.0), U; N = 2, M, β, L = 40.0, dim = 3, action, seed, initial_extent = 2.0, kwargs...)

@testset "The exact references reduce to the isotropic ones" begin
    # no pair potential: two independent trapped particles and the exact modes of the package
    @test quadratic_pair_reference(takahashi_imada_weights, β, M, (0.0, 0.0, 0.0); bosons = false).energy ≈ ti_pair_energy(β, M, 3, 2; κ = 0.0) rtol = 1.0e-7
    @test quadratic_pair_reference(chin_weights(α), β, M, (0.0, 0.0, 0.0); bosons = true).energy ≈ chin_energy_2bosons(β, M, 3, α) rtol = 1.0e-7
    # the isotropic harmonic pair potential κ r²/2 is the same curvature on every axis
    @test quadratic_pair_reference(takahashi_imada_weights, β, M, (κ, κ, κ); bosons = true).energy ≈ ti_pair_bosons(β, M, 3, 2; κ)[1] rtol = 1.0e-7
end

@testset "$name, two distinguishable particles" for (i, (name, (action, weights))) in enumerate(ACTIONS)
    s = build(AnisotropicPair(κ), action, 10 + i)
    moves = (Displace(1.0), Reshape(3))
    (E,) = sample!(s, moves, (ThermodynamicEnergy(s),); steps = 600_000)
    exact = quadratic_pair_reference(weights, β, M, curvatures; bosons = false).energy
    @info "anisotropic pair, $name, distinguishable" exact energy = estimate(E)
    @test agrees(estimate(E), exact)
    # the primitive action and the force term without the pair gradient lie far off
    @test !agrees(estimate(E), quadratic_pair_reference(primitive_weights, β, M, curvatures; bosons = false).energy)
    @test !agrees(estimate(E), quadratic_pair_reference(weights, β, M, curvatures; bosons = false, pair_force = false).energy)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# Every move in turn carries most of the selection weight.
const SETS = (
    "Displace" => () -> (Displace(1.0; weight = 8), Reshape(3), Permute(3)),
    "MultiTryDisplace" => () -> (MultiTryDisplace(1.0; trials = 3, weight = 8), Reshape(3), Permute(3)),
    "Reshape" => () -> (Displace(1.0), Reshape(3; weight = 8), Permute(3)),
    "Permute" => () -> (Displace(1.0), Reshape(3), Permute(3; weight = 8)),
    "OpenClose" => () -> (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3, weight = 8), AdvanceRecede(2), Swap(2)),
    "AdvanceRecede" => () -> (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2; weight = 8), Swap(2)),
    "Swap" => () -> (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(2; weight = 8)),
)

@testset "$aname, two bosons, $name carries the weight" for (a, (aname, (action, weights))) in enumerate(ACTIONS), (i, (name, moves)) in enumerate(SETS)
    s = build(AnisotropicPair(κ), action, 100 * a + i)
    mv = moves()
    E, C = sample!(s, mv, (ThermodynamicEnergy(s), PermutationCycles(s)); thermalisation = 50_000, steps = 800_000)
    exact = quadratic_pair_reference(weights, β, M, curvatures; bosons = true)
    @info "anisotropic pair, $aname, bosons, $name" exact = exact.energy energy = estimate(E) exchange = exact.exchange sampled = estimate(C)
    @test agrees(estimate(E), exact.energy)
    @test agrees(estimate(C), exact.exchange)
    @test !agrees(estimate(E), quadratic_pair_reference(primitive_weights, β, M, curvatures; bosons = true).energy)
    @test !agrees(estimate(E), quadratic_pair_reference(weights, β, M, curvatures; bosons = true, pair_force = false).energy)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# One or two particles: the grand-canonical ensemble restricted to N ≤ 2 has P(N) ∝ e^{βμN} Z_N.
@testset "$aname, grand canonical, capacity two" for (a, (aname, (action, weights))) in enumerate(ACTIONS)
    μ = 1.2
    s = System(
        HarmonicTrap(1.0), AnisotropicPair(κ); N = 1, M, β, L = 40.0, dim = 3, action, seed = 300 + a, initial_extent = 2.0,
        ensemble = GrandCanonical(μ; capacity = 2),
    )
    moves = (Displace(1.0), Reshape(3), OpenClose(2; weight = 6), AdvanceRecede(2), Swap(3))
    one = trapped_particle_reference(weights, β, M, 3)
    two = quadratic_pair_reference(weights, β, M, curvatures; bosons = true)
    w = [1.0, exp(β * μ) * exp(one.lnz), exp(2β * μ) * exp(two.lnz)]
    P = w ./ sum(w)
    exact_N, exact_E = sum((0:2) .* P), P[2] * one.energy + P[3] * two.energy
    N, E = ParticleNumber(s), ThermodynamicEnergy(s)
    sample!(s, moves, (N, E); thermalisation = 50_000, steps = 2_000_000)
    @info "anisotropic pair, $aname, grand canonical" exact_N N = estimate(N) exact_E E = estimate(E)
    @test agrees(estimate(N), exact_N)
    @test agrees(estimate(E), exact_E)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# The derivatives of the free energy F = -ln Z/β with respect to the strength of the pair potential
# and the stiffness of the trap, from the action of the chain, against differences of the exact ln Z.
@testset "$aname, derivatives of the free energy" for (a, (aname, (action, weights))) in enumerate(ACTIONS)
    s = build(ScaledInteraction(AnisotropicPair(κ), 1.0), action, 400 + a)
    moves = (Displace(1.0), Reshape(3), Permute(3))
    dU = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
    dV = FreeEnergyDerivative(s; parameter = Parameter.Potential)
    dE = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)
    sample!(s, moves, (dU, dV, dE); thermalisation = 30_000, steps = 800_000)
    h = 1.0e-3
    lnz(θ, k) = quadratic_pair_reference(weights, β, M, θ .* curvatures; k, bosons = true).lnz
    energy(θ) = quadratic_pair_reference(weights, β, M, θ .* curvatures; bosons = true).energy
    exact_dU = -(lnz(1 + h, 1.0) - lnz(1 - h, 1.0)) / 2h / β
    exact_dV = -(lnz(1.0, 1 + h) - lnz(1.0, 1 - h)) / 2h / β
    exact_dE = (energy(1 + h) - energy(1 - h)) / 2h
    @info "anisotropic pair, $aname, derivatives" exact_dU dU = estimate(dU) exact_dV dV = estimate(dV) exact_dE dE = estimate(dE)
    @test agrees(estimate(dU), exact_dU)
    @test agrees(estimate(dV), exact_dV)
    @test agrees(estimate(dE), exact_dE)
    @test PathIntegralMonteCarlo.check_invariants(s)
end

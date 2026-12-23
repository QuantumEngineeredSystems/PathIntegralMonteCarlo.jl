# The fourth-order actions with the Ewald interactions (docs/derivations.md §17 and §30, ADR 0135).
# Public API only. Three checks:
#   1. the energy of one configuration, from the public pair gradient and the trap alone, against
#      the estimator of the action, for three particles so that a force has two pair terms;
#   2. two bosons in a trap against the exact finite-M energy from a transfer matrix on a grid of
#      the relative coordinate (helpers/anisotropic_pair.jl), for the Coulomb interaction;
#   3. every move and the dipolar interaction with a tilted axis, whose gradient is not along the
#      separation and which has an attractive channel that only the force term of the action tames:
#      the chains with different moves in charge agree and keep their invariants.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: prepare_interaction, check_invariants, interaction_self_energy, pair_value_and_gradient_vec, observe!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "anisotropic_pair.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

const ACTIONS = (
    "TakahashiImada" => (TakahashiImada(), takahashi_imada_weights),
    "Chin" => (Chin(; α = 0.5), chin_weights(0.5)),
)

# The energy that a configuration of the action carries beyond the primitive one: the force term
# of every slice, and for Chin the weights c_j of the potential. With the trap k|x|²/2, the
# gradient F_p = k x_p + Σ_{q≠p} ∇U(x_p - x_q) of the pair potential U at the minimum image, and
# the weights (c_j, d_j) of the action,
#     E_action - E_primitive = (1/M) Σ_j [(c_j - 1) P_j + 3 d_j τ²λ Σ_p |F_p|²],
# with P_j the potential energy of slice j, the self-energies included (docs/derivations.md §17, §23).
function action_excess(s, U, weights, k, L)
    x, τ, λ, M, N = positions(s), timestep(s), 0.5, nslices(s), nparticles(s)
    wrap(r) = r - L * round(r / L)
    excess = 0.0
    for j in 1:M
        c, d = weights(j)
        P, F2 = N * interaction_self_energy(U), 0.0
        F = [k * x[a, j, p] for a in 1:3, p in 1:N]
        for p in 1:N
            P += k * sum(abs2, view(x, :, j, p)) / 2
            for q in (p + 1):N
                v, gx, gy, gz = pair_value_and_gradient_vec(U, (wrap(x[a, j, p] - x[a, j, q]) for a in 1:3)...)
                P += v
                F[:, p] .+= (gx, gy, gz)
                F[:, q] .-= (gx, gy, gz)
            end
        end
        F2 = sum(abs2, F)
        excess += (c - 1) * P + 3d * τ^2 * λ * F2
    end
    return excess / M
end

@testset "$name, $iname: the energy of a configuration from the public pair gradient" for (name, (action, weights)) in ACTIONS,
        (iname, spec) in (
            "Coulomb" => EwaldCoulombInteraction(2.0; tol = 1.0e-8),
            "tilted dipolar" => EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-8),
        )
    L, M, β, k = 8.0, 6, 3.0, 1.0
    U = prepare_interaction(spec, 3, β / M, 0.5, L)
    build(a) = System(HarmonicTrap(k), U; N = 3, M, β, L, dim = 3, action = a, seed = 5, initial_extent = 1.5)
    s, p = build(action), build(Primitive())
    @test positions(s) == positions(p)
    E, Ep = ThermodynamicEnergy(s), ThermodynamicEnergy(p)
    # the same configuration twice, for the two samples an estimate needs
    foreach(_ -> (observe!(E, s); observe!(Ep, p)), 1:2)
    @test estimate(E).mean - estimate(Ep).mean ≈ action_excess(s, U, weights, k, L) rtol = 1.0e-9
    @test check_invariants(s)
end

@testset "$name, two bosons with the Coulomb interaction against the exact finite-M energy" for (a, (name, (action, weights))) in enumerate(ACTIONS)
    β, M, L, g = 4.0, 4, 10.0, 2.0
    spec = EwaldCoulombInteraction(g; tol = 1.0e-6)
    U = prepare_interaction(spec, 3, β / M, 0.5, L)
    s = System(HarmonicTrap(1.0), spec; N = 2, M, β, L, dim = 3, action, seed = 20 + a, initial_extent = 1.5)
    moves = (Displace(1.0), Reshape(3), Permute(3))
    (E,) = sample!(s, moves, (ThermodynamicEnergy(s),); thermalisation = 20_000, steps = 400_000)
    exact = pair_potential_reference(weights, U, β, M, L; n = 16, X = 4.0, bosons = true)
    @info "Ewald Coulomb, $name" exact = exact.energy energy = estimate(E)
    @test agrees(estimate(E), exact.energy)
    # the primitive action and the force term without the pair gradient lie far off
    @test !agrees(estimate(E), pair_potential_reference(primitive_weights, U, β, M, L; n = 12, X = 4.0, bosons = true).energy)
    @test !agrees(estimate(E), pair_potential_reference(weights, U, β, M, L; n = 12, X = 4.0, bosons = true, pair_force = false).energy)
    @test check_invariants(s)
end

const MOVES = (
    "Displace" => () -> (Displace(0.5; weight = 8), Reshape(3), Permute(3)),
    "MultiTryDisplace" => () -> (MultiTryDisplace(0.5; trials = 3, weight = 8), Reshape(3), Permute(3)),
    "Reshape" => () -> (Displace(0.5), Reshape(3; weight = 8), Permute(3)),
    "Permute" => () -> (Displace(0.5), Reshape(3), Permute(3; weight = 8)),
    "OpenClose" => () -> (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.3, weight = 8), AdvanceRecede(2), Swap(2)),
    "AdvanceRecede" => () -> (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2; weight = 8), Swap(2)),
    "Swap" => () -> (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(2; weight = 8)),
)

# The attractive channel of the dipolar potential along its axis has no floor in the primitive
# action; the force term of the fourth-order actions bounds the weight.
@testset "$name, tilted dipolar bosons: every move gives the same energy" for (a, (name, (action, _))) in enumerate(ACTIONS)
    β, M, L = 2.0, 4, 8.0
    spec = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-6)
    energies = map(enumerate(MOVES)) do (i, (move, moves))
        s = System(HarmonicTrap(1.0), spec; N = 2, M, β, L, dim = 3, action, seed = 500 + 10a + i, initial_extent = 1.5)
        (E,) = sample!(s, moves(), (ThermodynamicEnergy(s),); thermalisation = 20_000, steps = 300_000)
        @test check_invariants(s)
        estimate(E)
    end
    @info "tilted dipolar, $name" energies
    reference = energies[1]
    for (i, e) in enumerate(energies)
        @test abs(e.mean - reference.mean) < 4 * hypot(e.error, reference.error)
    end
end

@testset "A cubic cell has no preferred axis: the energies of the three axes agree" begin
    # the dipoles along x, y and z of a cubic box are equivalent by symmetry
    β, M, L = 2.0, 4, 8.0
    energies = map(enumerate(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))) do (i, axis)
        s = System(HarmonicTrap(1.0), EwaldDipolarInteraction(0.4; axis, tol = 1.0e-6); N = 2, M, β, L, dim = 3, action = TakahashiImada(), seed = 700 + i, initial_extent = 1.5)
        (E,) = sample!(s, (Displace(0.5), Reshape(3), Permute(3)), (ThermodynamicEnergy(s),); thermalisation = 20_000, steps = 300_000)
        estimate(E)
    end
    for e in energies
        @test abs(e.mean - energies[1].mean) < 4 * hypot(e.error, energies[1].error)
    end
end

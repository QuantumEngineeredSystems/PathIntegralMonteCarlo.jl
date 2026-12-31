# The fourth-order actions with the Ewald interactions (docs/derivations.md §17 and §30, ADR 0135).
# Public API only. Three checks:
#   1. the energy of one configuration, from the public pair gradient and the trap alone, against
#      the estimator of the action, for three particles so that a force has two pair terms, and the
#      ratio of a move against the `log_weight` oracle;
#   2. two bosons in a trap against the exact finite-M energy from a transfer matrix on a grid of
#      the relative coordinate (helpers/anisotropic_pair.jl), for the Coulomb interaction;
#   3. a mixed chain of every move with the tilted dipolar interaction, whose gradient is not along
#      the separation, under both actions.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: prepare_interaction, check_invariants, interaction_self_energy, pair_value_and_gradient_vec, observe!,
    log_weight, propose!, accept!, log_ratios, is_possible, Solo
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "anisotropic_pair.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

const α = 0.3    # an asymmetric α, so that the two kinds of slice of Chin differ
const ACTIONS = (
    "TakahashiImada" => (TakahashiImada(), takahashi_imada_weights),
    "Chin" => (Chin(; α), chin_weights(α)),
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
        P = N * interaction_self_energy(U)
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
        excess += (c - 1) * P + 3d * τ^2 * λ * sum(abs2, F)
    end
    return excess / M
end

@testset "$name, $iname: the energy of a configuration from the public pair gradient" for (name, (action, weights)) in ACTIONS,
        (iname, (spec, control)) in (
            "Coulomb" => (EwaldCoulombInteraction(2.0; tol = 1.0e-8), EwaldCoulombInteraction(2.0; tol = 1.0e-8)),
            # the primitive action refuses the coreless dipoles (no force term bounds their attraction), so the primitive
            # control holds a core of 10⁻³, far inside every separation of the configuration, where the pair potential is the same
            "tilted dipolar" => (EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-8), EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), rcore = 1.0e-3, tol = 1.0e-8)),
        )
    L, M, β, k = 8.0, 6, 3.0, 1.0
    U = prepare_interaction(spec, 3, β / M, 0.5, Box(Periodic(L); dim = 3))
    build(a, V = spec) = System(HarmonicTrap(k), V; N = 3, M, β, cell = Box(Periodic(L); dim = 3), action = a, seed = 5, initial_extent = 1.5)
    s, p = build(action), build(Primitive(), control)
    @test positions(s) == positions(p)
    E, Ep = ThermodynamicEnergy(s), ThermodynamicEnergy(p)
    # the same configuration twice, for the two samples an estimate needs
    foreach(_ -> (observe!(E, s); observe!(Ep, p)), 1:2)
    @test estimate(E).mean - estimate(Ep).mean ≈ action_excess(s, U, weights, k, L) rtol = 1.0e-9
    # the oracle takes the force of the vector gradient and, for Chin, the slice weights of the bead terms of the pair,
    # which a worldline that is not straight tells apart
    moves = (Displace(0.3), Reshape(3))
    thermalise!(s, moves; steps = 20)
    for move in moves, _ in 1:3
        plan = propose!(move, s, Solo(s))
        is_possible(plan) || continue
        target = log_ratios(move, s, plan).target
        lw0 = log_weight(s)
        accept!(move, s, plan)
        @test target ≈ log_weight(s) - lw0 rtol = 1.0e-8 atol = 1.0e-8
    end
    @test check_invariants(s)
end

# β = 4, M = 4, N = 2 bosons, g = 2 in a box L = 10, trap k = 1. The relative coordinate is a three-dimensional
# transfer matrix on a grid of [-X, X)³ with spacing h = 2X/n (helpers/anisotropic_pair.jl), computed by
#     pair_potential_reference(weights, U, 4.0, 4, 10.0; n, X, bosons = true)
# with the energies below (TakahashiImada, Chin α = 0.3):
#     X = 4: n = 12 3.27097 3.30771, n = 16 3.29396 3.32431, n = 20 3.29035 3.32143, n = 24 3.28896 3.32090
#     X = 5: n = 20 3.29480 3.32514;  X = 6: n = 24 (h = 0.5) 3.29481
# The box truncation is the change from (16, 4) to (20, 5), which have the same h = 0.5: +8.4e-4 (+8.3e-4 for Chin),
# and X = 6 adds 8e-6. The spacing error falls as exp(-c/h²) (Gaussian links, a potential smooth on the scale
# of h): fitted over n = 16, 20, 24 the residual of n = 24 is 5.5e-4 (7e-5 for Chin). The stated error, 5e-4, covers the
# spread of that fit.
const COULOMB_REFERENCE = (
    "TakahashiImada" => (energy = 3.2893, error = 5.0e-4),
    "Chin" => (energy = 3.3217, error = 5.0e-4),
)

# The primitive control does not depend on the action, so it is computed once.
const COULOMB_β, COULOMB_M, COULOMB_L = 4.0, 4, 10.0
const COULOMB_SPEC = EwaldCoulombInteraction(2.0; tol = 1.0e-6)
const COULOMB_U = prepare_interaction(COULOMB_SPEC, 3, COULOMB_β / COULOMB_M, 0.5, Box(Periodic(COULOMB_L); dim = 3))
const COULOMB_PRIMITIVE = pair_potential_reference(primitive_weights, COULOMB_U, COULOMB_β, COULOMB_M, COULOMB_L; n = 12, X = 4.0, bosons = true).energy

@testset "$name, two bosons with the Coulomb interaction against the exact finite-M energy" for (a, (name, (action, weights))) in enumerate(ACTIONS)
    β, M, L, spec, U = COULOMB_β, COULOMB_M, COULOMB_L, COULOMB_SPEC, COULOMB_U
    s = System(HarmonicTrap(1.0), spec; N = 2, M, β, cell = Box(Periodic(L); dim = 3), action, seed = 20 + a, initial_extent = 1.5)
    moves = (Displace(1.0), Reshape(3), Permute(3))
    (E,) = sample!(s, moves, (ThermodynamicEnergy(s),); thermalisation = 8_000, steps = 50_000)
    ref = last(COULOMB_REFERENCE[a])
    e = estimate(E)
    @info "Ewald Coulomb, $name" reference = ref energy = e
    @test agrees((e.mean, hypot(e.error, ref.error)), ref.energy)
    # the same grid at a coarse spacing moves the value by under 0.03, and the controls lie 0.1 or more away: the
    # primitive action, and the force term without the pair gradient
    coarse(w; kw...) = pair_potential_reference(w, U, β, M, L; n = 12, X = 4.0, bosons = true, kw...).energy
    @test abs(coarse(weights) - ref.energy) < 0.03
    # 50 000 steps give an error of 0.016, so that the force-term control (0.097 away for TakahashiImada, 0.135 for Chin)
    # lies 6 and 8 errors off and the primitive control (0.29) 18
    @test !agrees(e, COULOMB_PRIMITIVE)
    @test !agrees(e, coarse(weights; pair_force = false))
    @test check_invariants(s)
end

# The attractive channel -2D/r³ of aligned dipoles is bounded by the force term of every slice only: Chin with 0 < α < 1
# and TakahashiImada sample a normalisable weight, and the chain keeps its invariants through every move.
@testset "$name, tilted dipolar bosons through every move" for (a, (name, (action, _))) in enumerate(ACTIONS)
    β, M, L = 2.0, 4, 8.0
    spec = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-6)
    s = System(HarmonicTrap(1.0), spec; N = 2, M, β, cell = Box(Periodic(L); dim = 3), action, seed = 500 + a, initial_extent = 1.5)
    moves = (
        Displace(0.5; weight = 4), MultiTryDisplace(0.5; trials = 3, weight = 2), Reshape(3), Permute(3),
        OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(2),
    )
    (E,) = sample!(s, moves, (ThermodynamicEnergy(s),); thermalisation = 4_000, steps = 20_000)
    e = estimate(E)
    @info "tilted dipolar, $name" energy = e
    @test isfinite(e.mean) && 0 < e.mean < 10
    @test check_invariants(s)
end

# Chin with α = 1/2 and the dipolar interaction along z at D = 0.3: the grid of the relative coordinate is not converged for
# this attraction (3.755 to 3.867 over n = 12 to 20 at X = 3, 3.800 at n = 20), so the reference only excludes the collapse
# of a weight that is not normalisable, which gives energies of -1e11 within 300 000 steps without the force term.
@testset "Chin α = 1/2, dipolar bosons: the pair does not collapse" begin
    β, M, L = 2.0, 4, 8.0
    spec = EwaldDipolarInteraction(0.3; tol = 1.0e-6)
    s = System(HarmonicTrap(1.0), spec; N = 2, M, β, cell = Box(Periodic(L); dim = 3), action = Chin(; α = 0.5), seed = 41, initial_extent = 1.5)
    (E,) = sample!(s, (Displace(0.5), Reshape(3), Permute(3)), (ThermodynamicEnergy(s),); thermalisation = 20_000, steps = 200_000)
    e = estimate(E)
    @info "dipolar Chin" energy = e
    @test abs(e.mean - 3.8) < 0.15
    @test check_invariants(s)
end

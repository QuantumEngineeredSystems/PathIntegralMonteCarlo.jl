# Every estimator that is a derivative of the finite-M weight, against a finite difference of the
# brute-force weight `log_weight`, on the product action × interaction × ensemble × external
# potential (docs/derivations.md §34, docs/architecture/decisions/0130-log-weight-oracle.md).
# No Monte Carlo statistics: each cell takes one configuration, made typical by a few hundred
# steps of the worm moves, and compares per-configuration samples with Richardson-extrapolated
# central differences (helpers/derivative_check.jl states the tolerance).
#
# The axes mirror test/system/coverage_matrix.jl (`ACTIONS`, `ENSEMBLES`, `MATRIX_INTERACTIONS`),
# each interaction here carrying also the constructor of its parameter θ. A cell either passes,
# or is refused by the package at an `ArgumentError` whose message is listed in `REFUSALS` with the
# reason, or fails. A cell that fails is a defect; it is listed in `DEFECTS` and tested with
# `@test_broken` until it is fixed.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: log_weight, log_weight_ratio, log_weight_difference, Centre, copy_configuration!, prepare_interaction, cloud_size,
    observable_sample_and_derivative, action_parameter_derivative
include(joinpath(@__DIR__, "..", "helpers", "derivative_check.jl"))

const ACTIONS = (
    ("Primitive", Primitive()),
    ("TakahashiImada", TakahashiImada()),
    ("Chin", Chin()),
)

const ENSEMBLES = (
    ("Canonical", Canonical()),
    ("GrandCanonical", GrandCanonical(0.5; capacity = 6)),
)

# One representative per prepared interaction type, as in the coverage matrix (the box of the two helium
# interactions is 12 and not 9: at L = 8√(2λτ) the images of a link that the centroid virial leaves out weigh
# e⁻⁸ of it, and the check compares at 10⁻⁶); `make` builds it
# from the parameter θ of `Parameter.Interaction` (`θ0` its value here), `nothing` where the type
# has none.
const MATRIX_INTERACTIONS = (
    (name = "NoInteraction", U = NoInteraction(), dim = 2, L = 6.0, β = 1.0, λ = 0.5, make = nothing, θ0 = NaN),
    (name = "HarmonicInteraction", U = HarmonicInteraction(0.5), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = HarmonicInteraction, θ0 = 0.5),
    (name = "ContactInteraction", U = ContactInteraction(1.0; rmax = 1.5, ngrid = 8), dim = 2, L = 6.0, β = 1.0, λ = 0.5, make = θ -> ContactInteraction(-2π / θ; rmax = 1.5, ngrid = 8), θ0 = -2π),
    (name = "LiebLinigerInteraction", U = LiebLinigerInteraction(2.0), dim = 1, L = 6.0, β = 1.0, λ = 0.5, make = LiebLinigerInteraction, θ0 = 2.0),
    (name = "HardRodInteraction", U = HardRodInteraction(0.3), dim = 1, L = 6.0, β = 1.0, λ = 0.5, make = HardRodInteraction, θ0 = 0.3),
    (name = "InverseSquareInteraction", U = InverseSquareInteraction(1.0), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = InverseSquareInteraction, θ0 = 1.0),
    (name = "ScaledInteraction", U = ScaledInteraction(HarmonicInteraction(0.5), 0.5), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(HarmonicInteraction(0.5), θ), θ0 = 0.5),
    (name = "PrimitivePairInteraction", U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce), dim = 3, L = 12.0, β = 0.5, λ = 6.0596, make = θ -> ScaledInteraction(PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0),
    (name = "PairPotentialInteraction", U = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce), dim = 3, L = 12.0, β = 0.5, λ = 6.0596, make = θ -> ScaledInteraction(PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0),
    (name = "EwaldCoulombInteraction", U = EwaldCoulombInteraction(1.0; tol = 1.0e-4), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> EwaldCoulombInteraction(θ; tol = 1.0e-4), θ0 = 1.0),
    (name = "EwaldDipolarInteraction", U = EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> EwaldDipolarInteraction(θ; rcore = 0.3, tol = 1.0e-4), θ0 = 0.5),
)

# The external potentials: none, a harmonic trap and a lattice, with the constructor of their
# parameter. The trap takes a box of 14 cloud sizes at least, so that the virial estimators apply.
const POTENTIALS = (
    (name = "NoPotential", V = NoPotential(), make = nothing, θ0 = NaN, trap = false),
    (name = "HarmonicTrap", V = HarmonicTrap(1.0), make = HarmonicTrap, θ0 = 1.0, trap = true),
    (name = "OpticalLattice", V = OpticalLattice(2.0, lattice_angles(1)), make = θ -> OpticalLattice(θ, lattice_angles(1)), θ0 = 2.0, trap = false),
)

const N_CELL, M_CELL = 3, 6

# The refusals of the package that the matrix meets, by the start of the message, each with its
# reason: `physical` where the quantity is not defined for the cell, `debt` where it is and the
# package does not provide it yet. A refusal that is not listed here is a failure.
const REFUSALS = (
    ("the system has no interaction, so Parameter.Interaction has no parameter", "physical: NoInteraction has no parameter to differentiate"),
    ("the virial estimator needs a confining potential", "physical: VirialEnergy rests on a density that vanishes at the box faces"),
    ("the area estimator needs a confining potential", "physical: the rotational superfluid fraction is defined about the centre of a trap"),
    ("the winding estimator needs paths free to go round the box", "physical: no winding in a confining trap"),
    ("a rotation needs at least two dimensions", "physical: the rotational superfluid fraction needs two axes"),
    ("OpticalLattice is two-dimensional", "physical: the lattice is defined in two dimensions"),
    ("ContactPropagator has a discontinuity", "physical: the table cut at rmax = 1.5 of the matrix jumps, which adds the surface term of docs/derivations.md §18.1 that no configuration carries; a larger rmax removes it"),
    ("the centroid virial estimator is not supported for the Chin action", "debt: no centroid flow under Chin (#323 item 2)"),
    ("the centroid virial estimator needs a smooth primitive pair potential", "LiebLinigerInteraction: debt, its gradients are on b7-lieb-liniger-reference; EwaldDipolarInteraction with rcore > 0: physical, the weight jumps at the core (surface term of docs/derivations.md §18.1)"),
    ("ParameterDerivative of CentroidVirialEnergy with Parameter.Interaction is not supported", "debt: HardRodInteraction and InverseSquarePropagator have no derivative of their pair gradients with respect to the parameter (#323 item 2)"),
    ("the interaction has no pair virial", "physical: EwaldDipolarInteraction with rcore > 0, the weight jumps at the core (surface term of docs/derivations.md §18.1)"),
    ("ParameterDerivative of RotationalSuperfluidFraction under Chin", "debt: the area estimator under Chin has no parameter derivative"),
    ("TakahashiImada takes the pair forces", "debt: fourth-order actions for anisotropic interactions (#324 item 1)"),
    ("Chin takes the pair forces", "debt: fourth-order actions for anisotropic interactions (#324 item 1)"),
)

# Comparisons that are not made, by interaction and quantity, with the reason. The pair propagators that
# the package tabulates hold one τ, so that the incremental ratio at another τ does not apply to them:
# `anneal!` and `Tempering` refuse them at `prepare_interaction`.
const EXCLUSIONS = (
    ("ContactInteraction", "log_weight_ratio", "the table is built for one τ (prepare_interaction refuses another)"),
    ("PairPotentialInteraction", "log_weight_ratio", "the table is built for one τ (prepare_interaction refuses another)"),
)

# The derivative of the 2D contact action with respect to ln a differentiates the exact pair propagator, whereas
# the sampled weight is its table, whose radial nodes start at the core radius a = e^(ln a): rebuilding the
# table at ln a ± h shifts the nodes, and the difference of the interpolants differs from the interpolant of the
# derivative table by O(Δr²) (test/observables/parameter_derivatives.jl states 2·10⁻⁴ at ngrid = 200). At the
# ngrid = 8 of this matrix the discrepancy reaches 2·10⁻³ of the largest term. This is a finding about the
# estimator against the sampled weight, not a tolerance choice: see the report of the pull request.
const TABLE_RTOL = 5.0e-3

const PREPARED = Dict{Any, Any}()
const OUTCOMES = Dict{Tuple{String, String, String, String, String}, String}()   # (cell..., quantity) => "pass", a refusal or a failure

box_side(spec, pot) = pot.trap ? max(spec.L, 14 * cloud_size(pot.V, spec.λ, spec.β)) : spec.L

function record!(cell, quantity, outcome)
    OUTCOMES[(cell..., quantity)] = outcome
    return outcome
end

# the check of one comparison: `a` against `b` at the tolerance of the largest term `magnitude`
function compare!(cell, quantity, a, b, magnitude; rtol = DERIVATIVE_RTOL)
    ok = a == b || abs(a - b) <= rtol * max(magnitude, abs(a), abs(b), 1.0e-3)
    record!(cell, quantity, ok ? "pass" : "fail: $a vs $b (largest term $magnitude)")
    return ok
end

# a refusal is recorded with its message and checked against `REFUSALS` after the matrix
function refusal!(cell, quantity, err)
    err isa ArgumentError || rethrow(err)
    return record!(cell, quantity, "refused: " * first(split(err.msg, '\n')))
end

# The system of a cell, at the interaction `Ufun` (named `key` in the cache of prepared tables) and the
# external potential `Vobj`.
function build(spec, pot, action, ensemble, L; β = spec.β, Ufun = spec.U, Vobj = pot.V, key = (spec.name, nothing), seed = 17)
    τ = β / M_CELL
    U = get!(() -> prepare_interaction(Ufun, spec.dim, τ, spec.λ, L), PREPARED, (key, τ, L))
    return System(Vobj, U; N = N_CELL, M = M_CELL, β, L, dim = spec.dim, λ = spec.λ, action, ensemble, seed)
end

# One configuration of the cell, typical of its distribution, in the Z sector.
function typical_system(spec, pot, action, ensemble, L)
    s = build(spec, pot, action, ensemble, L)
    moves = worm_moves(s)
    thermalise!(s, moves; steps = 400)
    to_sector!(s, moves, Sector.Z)
    # A pair with a coordinate difference within the step of the scaling of the check (DERIVATIVE_STEP of L/2) from the
    # face of the box changes its minimum image inside the stencil, and the weight of an interaction without range has a
    # kink there: the finite difference then differentiates the kink, not the estimator. Draw on until none is near.
    for _ in 1:200
        near_face(s, L) || break
        thermalise!(s, moves; steps = 20)
        to_sector!(s, moves, Sector.Z)
    end
    return s, moves
end

function near_face(s, L)
    r = positions(s)
    for p in 1:nparticles(s), q in (p + 1):nparticles(s), j in 1:nslices(s), a in axes(r, 1)
        d = abs(r[a, j, p] - r[a, j, q])
        d -= L * round(d / L)
        abs(L / 2 - abs(d)) < 4 * DERIVATIVE_STEP * L / 2 && return true
    end
    return false
end

# The system with its parameter θ of `direction` replaced, holding the configuration of `s`.
function system_at(s, spec, pot, action, ensemble, L, direction, θ)
    Vobj = direction == Parameter.Potential ? pot.make(θ) : pot.V
    Ufun = direction == Parameter.Interaction ? spec.make(θ) : spec.U
    key = direction == Parameter.Interaction ? (spec.name, θ) : (spec.name, nothing)
    return copy_configuration!(build(spec, pot, action, ensemble, L; Ufun, Vobj, key), s)
end

const OBSERVABLES = (
    ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy, ParticleNumber, PairDistance,
    PermutationCycles, WindingNumber, WindingSuperfluidFraction, RotationalSuperfluidFraction,
)

function check_estimators!(cell, s, set, spec, pot)
    D = Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED)
    for e in ESTIMATORS
        try
            obs = e.make(s)
            value, magnitude = e.reference(D, s)
            compare!(cell, e.name, sample(obs, s), value, magnitude)
        catch err
            refusal!(cell, e.name, err)
        end
    end
    return nothing
end

function check_parameters!(cell, s, set, spec, pot, action, ensemble)
    directions = Parameter.T[]
    if spec.make === nothing
        # an interaction without a parameter must say so at construction
        try
            FreeEnergyDerivative(s; parameter = Parameter.Interaction)
            record!(cell, "FreeEnergyDerivative/Interaction", "fail: no parameter, yet the derivative was accepted")
        catch err
            refusal!(cell, "FreeEnergyDerivative/Interaction", err)
        end
    else
        push!(directions, Parameter.Interaction)
    end
    pot.make === nothing || push!(directions, Parameter.Potential)
    ensemble isa GrandCanonical && push!(directions, Parameter.ChemicalPotential)
    for direction in directions
        θ0 = direction == Parameter.Interaction ? spec.θ0 : direction == Parameter.Potential ? pot.θ0 : 0.5
        h = DERIVATIVE_STEP * abs(θ0)
        name = string(direction)
        rtol = spec.name == "ContactInteraction" && direction == Parameter.Interaction ? TABLE_RTOL : DERIVATIVE_RTOL
        # ∂_θ S = -∂_θ ln W
        function lnw(θ)
            direction == Parameter.ChemicalPotential &&
                return weight(Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED); μ = θ)
            V = direction == Parameter.Potential ? pot.make(θ) : pot.V
            Ufun = direction == Parameter.Interaction ? spec.make(θ) : spec.U
            key = direction == Parameter.Interaction ? (spec.name, θ) : (spec.name, nothing)
            return weight(Derivatives(s, set, V, Ufun, key, PREPARED))
        end
        try
            FreeEnergyDerivative(s; parameter = direction)
            fd = -richardson(lnw, θ0, h)
            compare!(cell, "FreeEnergyDerivative/$name", action_parameter_derivative(s, direction), fd, abs(fd); rtol)
        catch err
            refusal!(cell, "FreeEnergyDerivative/$name", err)
        end
        direction == Parameter.ChemicalPotential && continue
        # the samples (A, B, ∂_θ A, ∂_θ B) of ParameterDerivative against the θ derivatives of A and B
        systems = [system_at(s, spec, pot, action, ensemble, set.L, direction, θ0 + k * h) for k in (-1, -1 / 2, 1 / 2, 1)]
        for make in OBSERVABLES
            quantity = "ParameterDerivative/$name/$(nameof(make))"
            try
                ParameterDerivative(s, make(s); parameter = direction)
                A, B, dA, dB = observable_sample_and_derivative(make(s), s, direction)
                samples = [observable_sample_and_derivative(make(t), t, direction) for t in systems]
                for (k, (what, analytic)) in enumerate((("A", dA), ("B", dB)))
                    v = [x[k] for x in samples]
                    fd = (4 * (v[3] - v[2]) / h - (v[4] - v[1]) / (2h)) / 3
                    compare!(cell, quantity * "/∂" * what, analytic, fd, max(abs(analytic), abs(A), abs(B)); rtol)
                end
            catch err
                refusal!(cell, quantity, err)
            end
        end
    end
    return nothing
end

# ln W(τ′) - ln W(τ) of the oracle against the incremental ratio of the caches. The ratio leaves the
# τ dependence of the worm constant out, (d/2) ln(τ′/τ) in the open sector.
function check_weight_ratio!(cell, s, set, spec, pot, sector)
    τ′ = 1.1 * timestep(s)
    D = Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED)
    exact = weight(D; τ = τ′) - weight(D)
    sector == "G" && (exact += 0.5 * set.dim * log(τ′ / timestep(s)))
    compare!(cell, "log_weight_ratio/$sector", log_weight_ratio(s, τ′), exact, abs(exact))
    return nothing
end

# The swap of two replicas that differ in β, the parameter of the interaction and of the potential and
# the chemical potential, against the weights of the two configurations under both Hamiltonians.
function check_swap!(cell, s, spec, pot, action, ensemble, L)
    grand = ensemble isa GrandCanonical
    Ub = spec.make === nothing ? spec.U : spec.make(1.1 * spec.θ0)
    Vb = pot.make === nothing ? pot.V : pot.make(1.1 * pot.θ0)
    key_b = (spec.name, spec.make === nothing ? nothing : 1.1 * spec.θ0)
    ensemble_b = grand ? GrandCanonical(0.8; capacity = 6) : Canonical()
    kwargs = (; β = 1.2 * spec.β, Ufun = Ub, Vobj = Vb, key = key_b)
    sb = build(spec, pot, action, ensemble_b, L; kwargs..., seed = 23)
    moves_b = grand ? worm_moves(sb) : canonical_moves(sb)
    thermalise!(sb, moves_b; steps = 200)
    grand && to_sector!(sb, moves_b, Sector.Z)
    moves_a = grand ? worm_moves(s) : canonical_moves(s)
    ta = copy_configuration!(build(spec, pot, action, ensemble, L), sb)
    tb = copy_configuration!(build(spec, pot, action, ensemble_b, L; kwargs...), s)
    exact = log_weight(ta) + log_weight(tb) - log_weight(s) - log_weight(sb)
    compare!(cell, "Tempering swap", log_weight_difference(s, moves_a, sb, moves_b), exact, abs(exact))
    return nothing
end

# Decorrelated Z configuration: the estimators, the derivatives of the parameters and the swap. Then
# the open worm: the weight ratio of a change of τ against the incremental `log_weight_ratio`.
function check_cell!(cell, spec, pot, action, ensemble)
    L = box_side(spec, pot)
    set = Setting(spec.dim, L, spec.λ, ensemble isa GrandCanonical)
    s, moves = try
        typical_system(spec, pot, action, ensemble, L)
    catch err
        return refusal!(cell, "System", err)
    end
    record!(cell, "System", "pass")
    check_estimators!(cell, s, set, spec, pot)
    check_parameters!(cell, s, set, spec, pot, action, ensemble)
    any(x -> x[1] == spec.name && x[2] == "log_weight_ratio", EXCLUSIONS) || check_weight_ratio!(cell, s, set, spec, pot, "Z")
    check_swap!(cell, s, spec, pot, action, ensemble, L)
    to_sector!(s, moves, Sector.G)
    any(x -> x[1] == spec.name && x[2] == "log_weight_ratio", EXCLUSIONS) || check_weight_ratio!(cell, s, set, spec, pot, "G")
    return nothing
end

@testset "log_weight of free particles covaries with the scale" begin
    # ln W(sX; sL, τ) = ln W(X; L, τ/s²) - d N M ln s without potential and interaction
    s = System(NoPotential(); N = 3, M = 6, β = 1.0, L = 6.0, dim = 2, seed = 3)
    thermalise!(s, canonical_moves(s); steps = 200)
    for scale in (0.9, 1.3)
        lhs = log_weight(s; scale, scale_cell = true)
        rhs = log_weight(s; τ = timestep(s) / scale^2) - 2 * nparticles(s) * nslices(s) * log(scale)
        @test lhs ≈ rhs rtol = 1.0e-12
    end
    @test log_weight(s; scale = 1.0) == log_weight(s)
    @test_throws ArgumentError log_weight(s; μ = 1.0)
    @test_throws ArgumentError log_weight(s; τ = -1.0)
end

# The cells of the matrix. The full product (action × interaction × ensemble × external potential, 198
# cells of which the package refuses some) takes ten minutes, mostly in compilation, since every cell is a new
# system type. `PIMC_FULL_MATRIX=1` runs it. The default runs two cells per interaction, shifted along the three
# other axes so that every interaction meets every action, both ensembles and every potential its dimension allows.
function matrix_cells()
    if get(ENV, "PIMC_FULL_MATRIX", "0") == "1"
        return [(spec, pot, a, e) for spec in MATRIX_INTERACTIONS for pot in POTENTIALS for a in ACTIONS for e in ENSEMBLES]
    end
    cells = Tuple[]
    for (i, spec) in enumerate(MATRIX_INTERACTIONS)
        pots = filter(p -> p.name != "OpticalLattice" || spec.dim == 2, collect(POTENTIALS))
        for shift in (0, 1)
            push!(cells, (spec, pots[mod1(i + shift, length(pots))], ACTIONS[mod1(i + shift, 3)], ENSEMBLES[mod1(i + shift, 2)]))
        end
    end
    return cells
end

refusal_reason(outcome) = for (prefix, reason) in REFUSALS
    startswith(outcome, "refused: " * prefix) && return reason
end

@testset "derivative matrix" begin
    for (spec, pot, (aname, action), (ename, ensemble)) in matrix_cells()
        check_cell!((spec.name, pot.name, aname, ename), spec, pot, action, ensemble)
    end
    refusals = Dict{String, Int}()
    for (cell, outcome) in sort!(collect(OUTCOMES); by = first)
        if outcome == "pass"
            @test true
        elseif startswith(outcome, "refused: ")
            refusals[outcome] = get(refusals, outcome, 0) + 1
            @test refusal_reason(outcome) !== nothing
        else
            @test outcome == "pass"
            @info "FAIL" cell outcome
        end
    end
    @info "derivative matrix" cells = length(unique(k[1:4] for k in keys(OUTCOMES))) passes = count(==("pass"), values(OUTCOMES)) refused = sum(values(refusals); init = 0) failed = count(startswith("fail"), values(OUTCOMES))
    for (outcome, n) in sort!(collect(refusals); by = last, rev = true)
        @info "refusal ×$n: $outcome => $(refusal_reason(outcome))"
    end
end

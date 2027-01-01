# Every estimator that is a derivative of the finite-M weight, against a finite difference of the
# brute-force weight `log_weight`, on the product action × interaction × ensemble × external
# potential (docs/derivations.md §34, docs/architecture/decisions/0130-log-weight-oracle.md).
# No Monte Carlo statistics: each cell takes one configuration and compares per-configuration
# samples with Richardson-extrapolated central differences (helpers/derivative_check.jl states the
# tolerance).
#
# The configuration of a cell is arranged, not drawn: a Brownian worldline with an exchange cycle of two particles
# (`brownian_start!`), and then the worldlines are laid side by side at the distance `offset` of the interaction, so
# that every pair is inside its range (and a hard core is nearly in contact). The test asserts these properties of
# every cell.
#
# A cell either passes, or is refused by the package at an `ArgumentError` whose message is listed in
# `REFUSALS` with the reason, or fails. A refusal is `physical` where the quantity is not defined for the
# cell and `debt` where it is and the package does not provide it yet.
#
# The default run is a pairwise covering design of interaction × potential × action × ensemble
# (`pairwise_cover` of helpers/matrix.jl, deterministic): every two members of two axes that a live cell holds meet in
# a cell, so every action meets every interaction class (all of them, the free particle included), both ensembles and each
# external potential, and every interaction has a live cell with pairs inside its range. The checks of images, of the
# worm constant and of the swap have their own cells. `PIMC_FULL_MATRIX=1` runs the whole product. The interactions are
# those of the composition matrix (helpers/matrix.jl): one without a row here is named in `NOT_IN_ORACLE` with its issue.
# The compile of the cells is the cost, so the cells are split by interaction over the files `system/derivative_matrix_<group>.jl`
# (`DERIVATIVE_GROUPS`; each file sets `DERIVATIVE_GROUP` from its name and includes this one), and a cell of the smallest
# boxes runs in the file of its interaction, where its types of system are compiled already. The file of `NoInteraction`
# also holds what belongs to no interaction: the images, of a free particle, the unit checks and the completeness of the groups.
# Limits, stated and not hidden:
# - The estimators are compared in the Z sector. The package measures observables of closed configurations
#   there, and in the G sector the weight derivatives are not estimators. The G sector is checked by
#   `log_weight_ratio` (a change of τ, which includes the τ dependence -(d/2) ln τ of the worm constant), by the
#   swap of two open configurations (their present links and beads under both Hamiltonians) and by the dependence
#   of the oracle's constant on w and m̄ at one configuration.
# - NAMED GAP: the factor 1/(n M m̄) of the worm constant C(w, m̄, n) of docs/derivations.md §12, and its
#   absolute form, are not checked. C is a product of a factor of the configuration's n and of factors of
#   (w, m̄, τ), so it cancels in a swap (every configuration appears under both Hamiltonians) and in a
#   change of τ; only the acceptance of the insert and remove moves sees it, which is the move protocol of ADR 0130.
# - A move's log ratio is not checked: the moves fuse proposal, ratio and decision in `attempt!`
#   (ADR 0130 states what the move protocol would have to expose).
using PathIntegralMonteCarlo, Test
using Random: Random
# The cost of this file is compilation, once per type of system of a cell. The code of the file itself does not
# need optimising.
Base.Experimental.@optlevel 0
using PathIntegralMonteCarlo: log_weight, log_weight_ratio, log_weight_difference, Centre, copy_configuration!, prepare_interaction, cloud_size,
    observable_sample_and_derivative, action_parameter_derivative, torus_log_propagator
include(joinpath(@__DIR__, "derivative_check.jl"))
# The registry of the composition matrix, in a module of its own since its axes have the names of the tables below.
module CompositionMatrix
    include(joinpath(@__DIR__, "matrix.jl"))
end
using .CompositionMatrix: pairwise_cover

# The contact table: the range and the nodes at which the virial of its pair action is admitted
# (the edge of the table leaves no step of the size of the virial tolerance), and the tolerance of its quadrature.
const CONTACT_RMAX, CONTACT_NGRID, CONTACT_RTOL = 2.5, 8, 1.0e-8
# A derivative of a tabulated propagator in its parameter agrees with the difference of tables rebuilt at θ ± h to the
# quadrature tolerance of the table, not to rounding: up to 9 rtol in the last cell of the contact table at 8 nodes
# (docs/derivations.md §33). Its cells are compared at this multiple of the table's rtol.
const TABLE_RTOL_FACTOR = 100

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
# interactions is 12 and not 9, where the images of a link weigh e⁻⁸ of it: the cells at the smallest boxes are
# `SMALLEST_BOX_CELLS`). `make` builds the interaction from the
# parameter θ of `Parameter.Interaction` (`θ0` its value here), `nothing` where the type has none. `offset` is the
# distance at which the arranged worldlines lie side by side, `reach` the distance within which a pair
# acts and `contact` the distance that counts as near contact of a hard core (`Inf` without one). Impenetrable
# rods on a ring have no exchange cycle that the moves reach (`exchange = false`): their cells carry no cycle
# longer than one, a named gap of the check.
# An interaction of the user's own: an exact pair propagator written with the public interface alone, by forwarding to
# `LiebLinigerInteraction`, so that every cell of it checks that interface, its parameter derivatives included.
struct ForwardedLiebLiniger <: PathIntegralMonteCarlo.AbstractInteraction
    U::LiebLinigerInteraction
end
ForwardedLiebLiniger(g::Real) = ForwardedLiebLiniger(LiebLinigerInteraction(g))
for f in (
        :pair_action, :pair_action_derivative, :pair_action_second_derivative, :pair_action_virial, :pair_action_gradients,
        :pair_action_parameter_derivative, :pair_action_mixed_derivative, :pair_action_virial_parameter_derivative,
        :pair_action_derivative_and_gradients_parameter_derivative,
    )
    @eval PathIntegralMonteCarlo.$f(W::ForwardedLiebLiniger, rr, rr′, dd, τ, λ) = PathIntegralMonteCarlo.$f(W.U, rr, rr′, dd, τ, λ)
end
for f in (
        :is_exact_propagator, :has_pair_action_second_derivative, :has_virial, :has_pair_action_virial,
        :has_pair_action_gradients, :has_parameter_derivative, :has_pair_action_mixed_derivative,
        :has_pair_virial_parameter_derivative, :has_pair_action_gradients_parameter_derivative, :interaction_range,
    )
    @eval PathIntegralMonteCarlo.$f(W::ForwardedLiebLiniger) = PathIntegralMonteCarlo.$f(W.U)
end

# the sum of the composition matrix, with the contact table of the contact cells
contact_tabulated_sum() = InteractionSum(ContactInteraction(1.0; rmax = CONTACT_RMAX, ngrid = CONTACT_NGRID), PrimitivePairInteraction(CompositionMatrix.TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce))
# an anisotropic term with a term without bead terms, whose links carry the separation vectors of their ends
# (a charge g ≠ 1, so that the factor 1/g of the derivative of the Coulomb term enters the cells)
coulomb_harmonic_sum() = InteractionSum(EwaldCoulombInteraction(1.5; tol = 1.0e-4), HarmonicInteraction(0.3))
const MATRIX_INTERACTIONS = (
    (name = "NoInteraction", U = NoInteraction(), dim = 2, L = 6.0, β = 1.0, λ = 0.5, make = nothing, θ0 = NaN, offset = 1.0, reach = Inf, contact = Inf),
    (name = "HarmonicInteraction", U = HarmonicInteraction(0.5), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = HarmonicInteraction, θ0 = 0.5, offset = 1.0, reach = Inf, contact = Inf),
    (name = "ContactInteraction", U = ContactInteraction(1.0; rmax = CONTACT_RMAX, ngrid = CONTACT_NGRID, rtol = CONTACT_RTOL), dim = 2, L = 6.0, β = 1.0, λ = 0.5, make = θ -> ContactInteraction(-2π / θ; rmax = CONTACT_RMAX, ngrid = CONTACT_NGRID, rtol = CONTACT_RTOL), θ0 = -2π, offset = 0.6, reach = CONTACT_RMAX, contact = Inf, table_rtol = CONTACT_RTOL),
    (name = "LiebLinigerInteraction", U = LiebLinigerInteraction(2.0), dim = 1, L = 6.0, β = 1.0, λ = 0.5, make = LiebLinigerInteraction, θ0 = 2.0, offset = 0.5, reach = Inf, contact = Inf),
    (name = "LiebLinigerInteraction (user type)", U = ForwardedLiebLiniger(2.0), dim = 1, L = 6.0, β = 1.0, λ = 0.5, make = ForwardedLiebLiniger, θ0 = 2.0, offset = 0.5, reach = Inf, contact = Inf),
    (name = "HardRodInteraction", U = HardRodInteraction(0.3), dim = 1, L = 6.0, β = 1.0, λ = 0.5, make = HardRodInteraction, θ0 = 0.3, offset = 0.65, reach = Inf, contact = 0.66, exchange = false, core = 0.6),
    (name = "InverseSquareInteraction", U = InverseSquareInteraction(1.0), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = InverseSquareInteraction, θ0 = 1.0, offset = 1.0, reach = Inf, contact = Inf),
    (name = "InverseSquareInteraction (3D)", U = InverseSquareInteraction(1.0), dim = 3, L = 10.0, β = 1.0, λ = 0.5, make = InverseSquareInteraction, θ0 = 1.0, offset = 1.0, reach = Inf, contact = Inf),
    (name = "ScaledInteraction", U = ScaledInteraction(HarmonicInteraction(0.5), 0.5), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(HarmonicInteraction(0.5), θ), θ0 = 0.5, offset = 1.0, reach = Inf, contact = Inf),
    (name = "PrimitivePairInteraction (Aziz)", U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce), dim = 3, L = 12.0, β = 0.5, λ = 6.0596, make = θ -> ScaledInteraction(PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0, offset = 2.8, reach = 3.0, contact = Inf, mu_trap = 9.0),
    (name = "PrimitivePairInteraction (Tabulated)", U = PrimitivePairInteraction(CompositionMatrix.TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(PrimitivePairInteraction(CompositionMatrix.TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0, offset = 0.6, reach = 2.5, contact = Inf),
    (name = "InteractionSum (contact + tabulated)", U = contact_tabulated_sum(), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(contact_tabulated_sum(), θ), θ0 = 1.0, offset = 0.6, reach = 2.5, contact = Inf),
    (name = "PairPotentialInteraction (Aziz)", U = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce), dim = 3, L = 12.0, β = 0.5, λ = 6.0596, make = θ -> ScaledInteraction(PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0, offset = 2.8, reach = 3.0, contact = Inf, mu_trap = 9.0),
    (
        name = "PairPotentialInteraction (Aziz, tail)", U = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 12, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected), dim = 3, L = 12.0, β = 0.5, λ = 6.0596,
        make = θ -> ScaledInteraction(PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 12, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected), θ), θ0 = 1.0, offset = 2.8, reach = 3.0, contact = Inf, mu_trap = 9.0,
        tail_at = (x, L) -> PathIntegralMonteCarlo.interaction_tail_energy(prepare_interaction(PrimitivePairInteraction(AzizPotential(); rmax = 3.0 * x, cutoff = CutoffMode.TailCorrected), 3, 0.5 / 6, 6.0596, Box(Periodic(L); dim = 3))),
    ),
    (name = "PairPotentialInteraction (HardCore)", U = PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.6, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.Hard), dim = 3, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.6, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.Hard), θ), θ0 = 1.0, offset = 0.65, reach = 2.6, contact = 0.68, core = 0.5),
    (name = "AnisotropicPairInteraction (2D)", U = AnisotropicPairInteraction(CompositionMatrix.MatrixAnisotropic2D(); rmax = 2.5, ngrid = 9, cutoff = CutoffMode.ShiftedForce), dim = 2, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(AnisotropicPairInteraction(CompositionMatrix.MatrixAnisotropic2D(); rmax = 2.5, ngrid = 9, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0, offset = 0.8, reach = 2.5, contact = Inf),
    (name = "AnisotropicPairInteraction (3D)", U = AnisotropicPairInteraction(CompositionMatrix.MatrixAnisotropic3D(); rmax = 2.5, ngrid = 8, nangle = 4, cutoff = CutoffMode.ShiftedForce), dim = 3, L = 10.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(AnisotropicPairInteraction(CompositionMatrix.MatrixAnisotropic3D(); rmax = 2.5, ngrid = 8, nangle = 4, cutoff = CutoffMode.ShiftedForce), θ), θ0 = 1.0, offset = 0.8, reach = 2.5, contact = Inf),
    (name = "EwaldCoulombInteraction", U = EwaldCoulombInteraction(1.0; tol = 1.0e-4), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> EwaldCoulombInteraction(θ; tol = 1.0e-4), θ0 = 1.0, offset = 1.0, reach = Inf, contact = Inf),
    (name = "EwaldDipolarInteraction", U = EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> EwaldDipolarInteraction(θ; rcore = 0.3, tol = 1.0e-4), θ0 = 0.5, offset = 0.8, reach = Inf, contact = Inf),
    (name = "EwaldDipolarInteraction (rcore 0)", U = EwaldDipolarInteraction(0.5; tol = 1.0e-4), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> EwaldDipolarInteraction(θ; tol = 1.0e-4), θ0 = 0.5, offset = 0.8, reach = Inf, contact = Inf),
    (
        name = "InteractionSum (Ewald Coulomb + harmonic)", U = coulomb_harmonic_sum(), dim = 3, L = 6.0, β = 1.0, λ = 0.5, make = θ -> ScaledInteraction(coulomb_harmonic_sum(), θ), θ0 = 1.0, offset = 1.0, reach = Inf, contact = Inf,
        # the parameter of its first term alone (`Parameter.InteractionTerm(k)`), the charge of the Coulomb term
        terms = (
            (k = 1, make = θ -> InteractionSum(EwaldCoulombInteraction(θ; tol = 1.0e-4), HarmonicInteraction(0.3)), θ0 = 1.5),
        ),
    ),
)

# The external potentials: none, a harmonic trap and a lattice, with the constructor of their
# parameter. The trap takes a box of 14 cloud sizes at least, so that the virial estimators apply.
const POTENTIALS = (
    (name = "NoPotential", V = NoPotential(), make = nothing, θ0 = NaN, trap = false),
    (name = "HarmonicTrap", V = HarmonicTrap(1.0), make = HarmonicTrap, θ0 = 1.0, trap = true),
    (name = "OpticalLattice", V = OpticalLattice(2.0, lattice_angles(1)), make = θ -> OpticalLattice(θ, lattice_angles(1)), θ0 = 2.0, trap = false),
)

const N_CELL, M_CELL = 3, 6

# The worm of the cells: the largest gap m̄ and the sector weights w of the two replicas of a swap, explicit and
# different, so that the oracle's constant is compared at two values of each.
const WORM_GAP, WORM_WEIGHTS = 3, (1.3, 0.7)
with_worm(moves, w) = (moves[1], moves[2], OpenClose(WORM_GAP; sector_weight = w), moves[4], moves[5])

# The refusals of the package that the matrix meets, by the start of the message, each with its
# reason (an entry with a third field applies to the interactions whose name starts with it). A refusal that is not
# listed here is a failure, and one whose reason starts with `physical` is counted as physical, any other as debt.
const REFUSALS = (
    ("the system has no interaction, so Parameter.Interaction has no parameter", "physical: NoInteraction has no parameter to differentiate"),
    ("the virial estimator needs a confining potential", "physical: VirialEnergy rests on a density that vanishes at the box faces"),
    ("the area estimator needs a confining potential", "physical: the rotational superfluid fraction is defined about the centre of a trap"),
    ("the winding estimator needs paths free along periodic axis", "physical: no winding in a confining trap"),
    ("a rotation needs at least two dimensions", "physical: the rotational superfluid fraction needs two axes"),
    ("no arrangement", "limit of the check: the cell (a trap at the helium λ fills a box of a hundred lengths) holds no two to four particles at any of 200 seeds"),
    ("the box side L", "physical: a pair propagator needs a box of 8√(2λτ), where the images of its pair links weigh below e⁻⁸"),
    ("the centroid virial estimator under", "physical: the squared force jumps where a pair separation crosses L/2 for an interaction that does not vanish before it, and the boundary term is negligible only from 8√(2λτ)"),
    ("OpticalLattice is two-dimensional", "physical: the lattice is defined in two dimensions"),
    ("ContactPropagator was tabulated for", "physical: log_weight_ratio at another τ needs the pair propagator at that τ, which the table of the system does not hold (log_weight prepares it)"),
    ("PairPotentialPropagator was tabulated for", "physical: log_weight_ratio at another τ needs the pair propagator at that τ, which the table of the system does not hold (log_weight prepares it)"),
    ("AnisotropicPairPropagator was tabulated for", "physical: log_weight_ratio at another τ needs the pair propagator at that τ, which the table of the system does not hold (log_weight prepares it)"),
    ("PairPotentialPropagator has a discontinuity of", "PairPotentialInteraction (Aziz, tail)", "physical: CutoffMode.TailCorrected leaves a cutoff jump at rmax whose surface term enters Pressure via ΔP_tail, not VirialEnergy or CentroidVirialEnergy"),
    ("ParameterDerivative of VirialEnergy with Parameter.Interaction is not supported for PathIntegralMonteCarlo.ContactPropagator", "debt: the weight of the contact table jumps on the hard core, which moves with ln a, so the virial derivative carries a surface term (docs/derivations.md §18.1, §33; #416)"),
    ("ParameterDerivative of CentroidVirialEnergy with Parameter.Interaction is not supported for PathIntegralMonteCarlo.ContactPropagator", "debt: the weight of the contact table jumps on the hard core, which moves with ln a, so the virial derivative carries a surface term (docs/derivations.md §18.1, §33; #416)"),
    ("the pressure estimator needs the canonical ensemble", "physical: N fluctuates in the grand-canonical ensemble, where the derivative at fixed N is not defined"),
    ("the specific heat needs the canonical ensemble", "physical: N fluctuates in the grand-canonical ensemble, where the fixed-N heat capacity is not defined"),
    ("the pressure estimator needs a box without an external potential", "physical: the volume derivative at fixed external potential is not the pressure"),
    ("the pressure estimator is not supported for anisotropic interaction", "EwaldDipolarInteraction", "physical: with rcore > 0 the weight jumps at the core, a surface term of docs/derivations.md §18.1 that no configuration carries"),
    ("the centroid virial estimator needs a smooth primitive pair potential", "EwaldDipolarInteraction", "physical: with rcore > 0 the weight jumps at the core, a surface term of docs/derivations.md §18.1 that no configuration carries"),
    ("the interaction has no pair virial", "physical: EwaldDipolarInteraction with rcore > 0, the weight jumps at the core (surface term of docs/derivations.md §18.1)"),
    ("Primitive has no force term", "physical: the attraction of coreless dipoles is not integrable at coincidence without the force term (docs/derivations.md §17)"),
    ("Chin with α = 0.0 has slices without the force term", "physical: the attraction of coreless dipoles is not integrable at coincidence on the slices without the force term (docs/derivations.md §17)"),
    ("TakahashiImada needs the force of the pair potential, which jumps at the hard core", "debt: the fourth-order force terms of an anisotropic interaction with a core (#324 item 1)"),
    ("Chin needs the force of the pair potential, which jumps at the hard core", "debt: the fourth-order force terms of an anisotropic interaction with a core (#324 item 1)"),
)

# The interactions of each file. Every interaction of `MATRIX_INTERACTIONS` is in exactly one group (asserted in the
# file of `NoInteraction`).
const DERIVATIVE_GROUPS = (
    a = ("NoInteraction", "ContactInteraction"),
    b = ("HardRodInteraction", "InverseSquareInteraction", "InverseSquareInteraction (3D)", "ScaledInteraction", "InteractionSum (contact + tabulated)"),
    c = ("PrimitivePairInteraction (Aziz)", "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (Aziz, tail)", "PairPotentialInteraction (HardCore)"),
    d = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "LiebLinigerInteraction", "LiebLinigerInteraction (user type)", "InteractionSum (Ewald Coulomb + harmonic)"),
    e = ("HarmonicInteraction", "PrimitivePairInteraction (Tabulated)", "AnisotropicPairInteraction (2D)", "AnisotropicPairInteraction (3D)"),
)
in_group(name) = name in getfield(DERIVATIVE_GROUPS, DERIVATIVE_GROUP)

const PREPARED = Dict{Any, Any}()
const OUTCOMES = Dict{Tuple{String, String, String, String, String}, String}()   # (cell..., quantity) => "pass", a refusal or a failure
const LAYOUTS = Dict{Tuple{String, String, String, String}, NamedTuple}()         # the arrangement of each cell, asserted after the run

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

# the tolerance of a derivative in `direction`: that of a tabulated propagator's own parameter follows from its quadrature
parameter_rtol(spec, direction) = direction == Parameter.Interaction && haskey(spec, :table_rtol) ? TABLE_RTOL_FACTOR * spec.table_rtol : DERIVATIVE_RTOL

# a refusal is recorded with its message and checked against `REFUSALS` after the matrix
function refusal!(cell, quantity, err)
    err isa ArgumentError || rethrow(err)
    return record!(cell, quantity, "refused: " * first(split(err.msg, '\n')))
end

# The system of a cell, at the interaction `Ufun` (named `key` in the cache of prepared tables) and the
# external potential `Vobj`.
function build(spec, pot, action, ensemble, L; β = spec.β, Ufun = spec.U, Vobj = pot.V, key = (spec.name, nothing), seed = 17, N = N_CELL)
    τ = β / M_CELL
    U = get!(() -> prepare_interaction(Ufun, spec.dim, τ, spec.λ, Box(Periodic(L); dim = spec.dim)), PREPARED, (key, τ, L))
    return System(Vobj, U; N, M = M_CELL, β, cell = Box(Periodic(L); dim = spec.dim), λ = spec.λ, action, ensemble, seed)
end

# the smallest separation of two particles at one slice, and the winding of every cycle in boxes of L
function smallest_separation(s, L)
    x, best = positions(s), Inf
    for p in 1:nparticles(s), q in (p + 1):nparticles(s), j in 1:nslices(s)
        Δ = x[:, j, p] .- x[:, j, q]
        best = min(best, sqrt(sum(abs2, Δ .- L .* round.(Δ ./ L))))
    end
    return best
end

# the total winding number of the cycles, in units of the box
function winding(s, L)
    x, next = positions(s), permutation(s)
    total = zeros(size(x, 1))
    for p in 1:nparticles(s), j in 1:nslices(s)
        q, k = j < nslices(s) ? (p, j + 1) : (next[p], 1)
        Δ = x[:, k, q] .- x[:, j, p]
        total .+= Δ .- L .* round.(Δ ./ L)
    end
    return total ./ L
end

# the longest link, in boxes
function longest_link(s, L)
    x, next, best = positions(s), permutation(s), 0.0
    for p in 1:nparticles(s), j in 1:nslices(s)
        q, k = j < nslices(s) ? (p, j + 1) : (next[p], 1)
        Δ = x[:, k, q] .- x[:, j, p]
        best = max(best, sqrt(sum(abs2, Δ .- L .* round.(Δ ./ L))) / L)
    end
    return best
end

# The cycles of the permutation, each as the list of its particles in the order of the links.
function cycles_of(s)
    next, seen, cycles = permutation(s), falses(nparticles(s)), Vector{Int}[]
    for p in 1:nparticles(s)
        seen[p] && continue
        cycle, q = Int[], p
        while !seen[q]
            seen[q] = true
            push!(cycle, q)
            q = next[q]
        end
        push!(cycles, cycle)
    end
    return cycles
end

# The first worldline as a bridge that returns to its start: its beads unwrapped along the minimum-image links,
# then the net displacement removed linearly. The worldlines are copies of it, and a copy's link from the last
# slice to the first slice of the next particle of a cycle is the difference of the two end beads of the bridge
# plus the distance of the particles. Without the closure the end beads of a thermalised worldline are a few
# link lengths apart, and that link is longer than any thermal one (up to 0.54 L in the helium cells), so that its
# periodic images weigh in and the pair terms of its links differ by the convention of the relative displacement
# (docs/derivations.md §9.1) more than by the interaction. The cells at the smallest boxes (`SMALLEST_BOX_CELLS`) take
# the images as they come.
function closed_bridge(w, L)
    d, M = size(w)
    b = copy(w)
    for j in 2:M, a in 1:d
        Δ = w[a, j] - w[a, j - 1]
        b[a, j] = b[a, j - 1] + Δ - L * round(Δ / L)
    end
    for j in 1:M, a in 1:d
        b[a, j] -= (j - 1) / (M - 1) * (b[a, M] - b[a, 1])
    end
    return b
end

# Worldline p is that of the first worldline displaced to a point of the layout. The particles of a cycle sit
# on the corners of a regular polygon of side `offset` in the plane of the first two axes (on a line in one
# dimension), in the order of the links, so that the link from the last to the first does not pass through
# another worldline (the partial-wave sum of the inverse-square propagator loses its accuracy on a link
# through contact, at a weight of e⁻⁶⁷). The cycles follow each other along the first axis, `offset` apart. The
# worldlines are then displaced by a smooth amount of 5% of the room that `offset` leaves beyond the `core` of a hard core.
function lay_side_by_side!(s, offset, core, L)
    x = parent(positions(s))
    amplitude = 0.05 * (offset - core)
    d = size(x, 1)
    anchor = closed_bridge(x[:, :, 1], L)
    cursor = -offset
    for cycle in cycles_of(s)
        ℓ = length(cycle)
        points = [zeros(d) for _ in cycle]
        for k in eachindex(cycle)
            if d == 1 || ℓ <= 2
                points[k][1] = (k - 1) * offset
            else
                R = offset / (2 * sin(π / ℓ))
                points[k][1] = R * cos(2π * (k - 1) / ℓ)
                points[k][2] = R * sin(2π * (k - 1) / ℓ)
            end
        end
        shift = cursor + offset - minimum(q[1] for q in points)
        for (k, p) in enumerate(cycle)
            points[k][1] += shift
            x[:, :, p] .= anchor .+ points[k]
            # a smooth displacement that differs from slice to slice and from particle to particle, so that the
            # separation of a pair changes along the worldline: with rigid copies it is the same at every
            # slice and the slice weights of the action multiply a constant (their sum is M)
            for j in 1:size(x, 2), a in 1:d
                x[a, j, p] += amplitude * sin(2π * (j - 1) / size(x, 2) + 1.7 * p + 2.3 * a)
            end
        end
        cursor = maximum(q[1] for q in points)
    end
    return s
end

# The configuration of `t` before the layout: worldline 1 is a Brownian path with the steps √(2λτ) of a free link, the
# others are placeholders that `lay_side_by_side!` overwrites, and the permutation is one exchange cycle of particles 1
# and 2 (none for impenetrable rods, which have no exchange cycle that the moves reach). Nothing of the cell is
# thermalised: the layout fixes the separations, the permutation and the shape of the worldlines, so that the
# compiled moves of the cell are not needed for it (the configuration of a cell is a point of the check, not a sample).
function brownian_start!(t, spec, seed)
    rng, n = Random.Xoshiro(seed), nparticles(t)
    x = zeros(spec.dim, M_CELL, n)
    σ = sqrt(2 * spec.λ * timestep(t))
    for j in 2:M_CELL, a in 1:spec.dim
        x[a, j, 1] = x[a, j - 1, 1] + σ * randn(rng)
    end
    next = collect(1:n)
    get(spec, :exchange, true) && n >= 2 && ((next[1], next[2]) = (2, 1))
    return copy_configuration!(t, x, next)
end

# One configuration of the cell in the Z sector, with a cycle longer than one, its worldlines laid side by side at the
# `offset` of the interaction, so that every pair is inside its range. The caches are refreshed by copying the
# configuration into a fresh system. The moves of the cell are returned with it.
function arranged_system(spec, pot, action, ensemble, L; seed = 17)
    s = brownian_start!(build(spec, pot, action, ensemble, L; seed), spec, seed)
    lay_side_by_side!(s, spec.offset, get(spec, :core, 0.0), L)
    t = copy_configuration!(build(spec, pot, action, ensemble, L; seed), s)
    return t, ensemble isa GrandCanonical ? worm_moves(t) : canonical_moves(t)
end

# One typical configuration of the cell, in the Z sector, as the thermalisation leaves it.
function typical_system(spec, pot, action, ensemble, L; N = N_CELL)
    s = build(spec, pot, action, ensemble, L; N)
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

# The interaction of a cell at the parameter θ of `direction`, the key of its prepared table and the value θ0 of the cell:
# the interaction itself for a parameter that is not of the interaction, and for `Parameter.InteractionTerm(k)` that of
# the entry of the `terms` of the interaction whose term is k.
function interaction_at(spec, direction, θ)
    direction == Parameter.Interaction && return spec.make(θ), (spec.name, θ)
    for t in get(spec, :terms, ())
        direction == Parameter.InteractionTerm(t.k) && return t.make(θ), (spec.name, t.k, θ)
    end
    return spec.U, (spec.name, nothing)
end
function interaction_value(spec, direction)
    direction == Parameter.Interaction && return spec.θ0
    for t in get(spec, :terms, ())
        direction == Parameter.InteractionTerm(t.k) && return t.θ0
    end
    return NaN
end
# the name of a direction in the rows: "Interaction", "InteractionTerm(2)", "Potential", "ChemicalPotential"
direction_name(direction) = replace(string(direction), "Parameter." => "")

# The system with its parameter θ of `direction` replaced, holding the configuration of `s`.
function system_at(s, spec, pot, action, ensemble, L, direction, θ; N = N_CELL)
    Vobj = direction == Parameter.Potential ? pot.make(θ) : pot.V
    Ufun, key = interaction_at(spec, direction, θ)
    return copy_configuration!(build(spec, pot, action, ensemble, L; Ufun, Vobj, key, N), s)
end

const OBSERVABLES = (
    ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy, ParticleNumber, PairDistance,
    PermutationCycles, WindingNumber, WindingSuperfluidFraction, RotationalSuperfluidFraction,
)

function check_estimators!(cell, s, set, spec, pot; centroid_only = false)
    D = Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED; tail_at = get(spec, :tail_at, nothing))
    for e in ESTIMATORS
        centroid_only && e.name != "CentroidVirialEnergy" && continue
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

function check_parameters!(cell, s, set, spec, pot, action, ensemble; N = N_CELL)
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
        append!(directions, [Parameter.InteractionTerm(t.k) for t in get(spec, :terms, ())])
    end
    pot.make === nothing || push!(directions, Parameter.Potential)
    ensemble isa GrandCanonical && push!(directions, Parameter.ChemicalPotential)
    for direction in directions
        θ0 = direction == Parameter.Potential ? pot.θ0 : direction == Parameter.ChemicalPotential ? 0.5 : interaction_value(spec, direction)
        h = DERIVATIVE_STEP * abs(θ0)
        name = direction_name(direction)
        # ∂_θ S = -∂_θ ln W
        function lnw(θ)
            direction == Parameter.ChemicalPotential &&
                return weight(Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED); μ = θ)
            V = direction == Parameter.Potential ? pot.make(θ) : pot.V
            Ufun, key = interaction_at(spec, direction, θ)
            return weight(Derivatives(s, set, V, Ufun, key, PREPARED))
        end
        try
            FreeEnergyDerivative(s; parameter = direction)
            fd = -richardson(lnw, θ0, h)
            row = "FreeEnergyDerivative/$name"
            compare!(cell, row, action_parameter_derivative(s, direction), fd, abs(fd); rtol = parameter_rtol(spec, direction))
        catch err
            refusal!(cell, "FreeEnergyDerivative/$name", err)
        end
        direction == Parameter.ChemicalPotential && continue
        # the samples (A, B, ∂_θ A, ∂_θ B) of ParameterDerivative against the θ derivatives of A and B
        systems = [system_at(s, spec, pot, action, ensemble, set.L, direction, θ0 + k * h; N) for k in (-1, -1 / 2, 1 / 2, 1)]
        for make in OBSERVABLES
            quantity = "ParameterDerivative/$name/$(nameof(make))"
            try
                ParameterDerivative(s, make(s); parameter = direction)
                A, B, dA, dB = observable_sample_and_derivative(make(s), s, direction)
                samples = [observable_sample_and_derivative(make(t), t, direction) for t in systems]
                for (k, (what, analytic)) in enumerate((("A", dA), ("B", dB)))
                    v = [x[k] for x in samples]
                    fd = (4 * (v[3] - v[2]) / h - (v[4] - v[1]) / (2h)) / 3
                    row = quantity * "/∂" * what
                    compare!(cell, row, analytic, fd, max(abs(analytic), abs(A), abs(B)); rtol = parameter_rtol(spec, direction))
                end
            catch err
                refusal!(cell, quantity, err)
            end
        end
    end
    return nothing
end

# ln W(τ′) - ln W(τ) of the oracle against the incremental ratio of the caches. The ratio leaves the
# τ dependence of the worm constant out, (d/2) ln(τ′/τ) in the open sector. The oracle takes the sector weight
# of the worm from the caller, the system does not hold it.
function check_weight_ratio!(cell, s, set, spec, pot, sector; w = NaN)
    τ′ = 1.1 * timestep(s)
    D = Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED)
    exact = weight(D; τ = τ′, sector_weight = w) - weight(D; sector_weight = w)
    sector == "G" && (exact += 0.5 * set.dim * log(τ′ / timestep(s)))
    try
        compare!(cell, "log_weight_ratio/$sector", log_weight_ratio(s, τ′), exact, abs(exact))
    catch err
        refusal!(cell, "log_weight_ratio/$sector", err)
    end
    return nothing
end

# The swap of two replicas that differ in β, the parameter of the interaction and of the potential and
# the chemical potential, against the weights of the two configurations under both Hamiltonians. `s` holds its
# configuration in the sector `sector`; in G both replicas hold an open worm, with different numbers of
# particles and different sector weights. The worm constant cancels in the difference (see the named gap above).
function check_swap!(cell, s, moves_a, spec, pot, action, ensemble, L, sector)
    grand = ensemble isa GrandCanonical
    grand || (moves_a = canonical_moves(s))
    Ub = spec.make === nothing ? spec.U : spec.make(1.1 * spec.θ0)
    Vb = pot.make === nothing ? pot.V : pot.make(1.1 * pot.θ0)
    key_b = (spec.name, spec.make === nothing ? nothing : 1.1 * spec.θ0)
    ensemble_b = grand ? GrandCanonical(0.8; capacity = 6) : Canonical()
    kwargs = (; β = 1.2 * spec.β, Ufun = Ub, Vobj = Vb, key = key_b)
    local sb, moves_b
    for seed in 23:60
        sb = brownian_start!(build(spec, pot, action, ensemble_b, L; kwargs..., seed), spec, seed)
        lay_side_by_side!(sb, spec.offset, get(spec, :core, 0.0), L)
        sb = copy_configuration!(build(spec, pot, action, ensemble_b, L; kwargs..., seed), sb)
        moves_b = grand ? with_worm(worm_moves(sb), WORM_WEIGHTS[2]) : canonical_moves(sb)
        sector == "G" || break
        to_sector!(sb, moves_b, Sector.G)
        nparticles(sb) != nparticles(s) && break
    end
    ta = copy_configuration!(build(spec, pot, action, ensemble, L), sb)
    tb = copy_configuration!(build(spec, pot, action, ensemble_b, L; kwargs...), s)
    wa = sector == "G" ? sector_weight(moves_a[3]) : NaN
    wb = sector == "G" ? sector_weight(moves_b[3]) : NaN
    exact = log_weight(ta; sector_weight = wa) + log_weight(tb; sector_weight = wb) -
        log_weight(s; sector_weight = wa) - log_weight(sb; sector_weight = wb)
    record!(cell, "swap sector $sector holds distinct n", sector == "G" && nparticles(sb) == nparticles(s) ? "fail: n = $(nparticles(s)) in both" : "pass")
    compare!(cell, "Tempering swap/$sector", log_weight_difference(s, moves_a, sb, moves_b), exact, abs(exact))
    return nothing
end

# The worm constant of the oracle, ln C = ln w - (d/2) ln(4πλm̄τ) - ln(n M m̄) (docs/derivations.md §12): its
# dependence on w and on m̄ at fixed configuration, against the formula; τ is varied by `log_weight_ratio` and n not at all.
function check_worm_constant!(cell, s, set, spec, pot, w)
    D = Derivatives(s, set, pot.V, spec.U, (spec.name, nothing), PREPARED)
    lw(w, m) = weight(D; sector_weight = w, largest_gap = m)
    compare!(cell, "worm constant w", lw(2 * w, 3) - lw(w, 3), log(2), 1.0)
    compare!(cell, "worm constant m̄", lw(w, 4) - lw(w, 2), -(set.dim / 2 + 1) * log(2), 1.0)
    return nothing
end

# One configuration of the cell in the Z sector, then in G. `arrange` gives the configuration.
# The chemical potential of a grand canonical cell in a trap, where the helium interactions at their λ need a larger μ than
# the common one to hold two to four particles (`mu_trap`).
cell_ensemble(spec, pot, ensemble) = ensemble isa GrandCanonical && pot.trap && haskey(spec, :mu_trap) ? GrandCanonical(spec.mu_trap; capacity = 6) : ensemble

function check_cell!(cell, spec, pot, action, ensemble; arrange = arranged_system, N = N_CELL, swap = true, L = box_side(spec, pot), centroid_only = false)
    ensemble = cell_ensemble(spec, pot, ensemble)
    set = Setting(spec.dim, L, spec.λ, ensemble isa GrandCanonical, action)
    s, moves = try
        arrange(spec, pot, action, ensemble, L)
    catch err
        return refusal!(cell, "System", err)
    end
    record!(cell, "System", "pass")
    LAYOUTS[cell] = (
        n = nparticles(s), cycles = cycle_count(s), separation = smallest_separation(s, L), longest = longest_link(s, L),
        winding = maximum(abs, winding(s, L)), spec = spec, L = L,
    )
    check_estimators!(cell, s, set, spec, pot; centroid_only)
    centroid_only && return nothing
    check_parameters!(cell, s, set, spec, pot, action, ensemble; N)
    check_weight_ratio!(cell, s, set, spec, pot, "Z")
    try
        swap && check_swap!(cell, s, moves, spec, pot, action, ensemble, L, "Z")
        ensemble isa GrandCanonical || return nothing
        moves = with_worm(moves, WORM_WEIGHTS[1])
        to_sector!(s, moves, Sector.G)
        w = sector_weight(moves[3])
        check_weight_ratio!(cell, s, set, spec, pot, "G"; w)
        check_worm_constant!(cell, s, set, spec, pot, w)
        swap && check_swap!(cell, s, moves, spec, pot, action, ensemble, L, "G")
    catch err
        refusal!(cell, "swap and G sector", err)
    end
    return nothing
end

in_group("NoInteraction") && @testset "log_weight of free particles covaries with the scale" begin
    # ln W(sX; sL, τ) = ln W(X; L, τ/s²) - d N M ln s without potential and interaction
    s = System(NoPotential(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 3)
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

in_group("NoInteraction") && @testset "copy_configuration! refuses systems that differ" begin
    mk(; N = 3, M = 6, L = 6.0, dim = 2, ensemble = Canonical()) =
        System(NoPotential(); N, M, β = 1.0, cell = Box(Periodic(L); dim), ensemble, seed = 5)
    base = mk()
    @test copy_configuration!(mk(), base) isa System
    @test_throws ArgumentError copy_configuration!(mk(; N = 2), base)
    @test_throws ArgumentError copy_configuration!(mk(; M = 8), base)
    @test_throws ArgumentError copy_configuration!(mk(; L = 7.0), base)
    @test_throws ArgumentError copy_configuration!(mk(; dim = 3), base)
    @test_throws ArgumentError copy_configuration!(mk(; N = 3, ensemble = GrandCanonical(0.5; capacity = 4)), base)
    grand = mk(; N = 2, ensemble = GrandCanonical(0.5; capacity = 6))
    @test_throws ArgumentError copy_configuration!(mk(), grand)
    @test_throws ArgumentError copy_configuration!(grand, base)
    @test copy_configuration!(mk(; N = 2, ensemble = GrandCanonical(0.5; capacity = 6)), grand) isa System
end

# The cell that holds the images: one particle in a box of 1.5, its worldline winding once round it, so that
# the image sums of the links weigh a percent of the link and the winding is not zero. Free particle, since
# only the kinetic part sees the images.
const IMAGE_SPEC = (name = "NoInteraction (winding)", U = NoInteraction(), dim = 2, L = 1.5, β = 1.0, λ = 0.5, make = nothing, θ0 = NaN, offset = 0.0, reach = Inf, contact = Inf)

# The worldline winds once along the first axis, in steps of L/M, on the first axis; the others are at the origin.
function winding_system(spec, pot, action, ensemble, L)
    s = build(spec, pot, action, ensemble, L; N = 1)
    x = parent(positions(s))
    x .= 0.0
    for j in 1:nslices(s)
        x[1, j, 1] = (j - 1) * L / nslices(s)
    end
    t = copy_configuration!(build(spec, pot, action, ensemble, L; N = 1), s)
    return t, canonical_moves(t)
end

# The cells at the smallest boxes, where the periodic images of the links weigh: a Brownian configuration with an
# exchange cycle (`exchange_system`) in a box of `width` link widths √(2λτ). The primitive pair potential
# under the primitive action sits at the smallest box that a pair propagator admits, 8√(2λτ); the free cell and the
# primitive harmonic cell are below it, where the centroid virial is exact all the same, and the primitive pair
# potential under the total-force action at six link widths, above the range of 3 of its pair potential. The harmonic
# interaction under the total-force action at six link widths is refused, which its cell records.
# Only the centroid virial is compared, at the contract of `centroid_reference`. The last cell has no interaction
# and an optical lattice, a box of two periods (about 4.9 link widths), where the forces of Chin come from the lattice alone.
const SMALLEST_BOX_CELLS = (
    (name = "NoInteraction", action = "Primitive", ensemble = "Canonical", width = 4.0),
    (name = "HarmonicInteraction", action = "Primitive", ensemble = "Canonical", width = 4.0),
    (name = "HarmonicInteraction", action = "TakahashiImada", ensemble = "Canonical", width = 6.0),
    (name = "PrimitivePairInteraction (Aziz)", action = "Primitive", ensemble = "GrandCanonical", width = 8.0),
    (name = "PrimitivePairInteraction (Aziz)", action = "TakahashiImada", ensemble = "GrandCanonical", width = 6.0),
    (name = "PairPotentialInteraction (Aziz)", action = "Primitive", ensemble = "GrandCanonical", width = 8.0),
    (name = "HarmonicInteraction", action = "Chin", ensemble = "Canonical", width = 6.0),
    (name = "PrimitivePairInteraction (Aziz)", action = "Chin", ensemble = "GrandCanonical", width = 6.0),
    (name = "NoInteraction", action = "Chin", ensemble = "Canonical", L = 2.0, potential = "OpticalLattice"),
)

# A free Brownian path per particle from a uniform point of the box, and one exchange cycle, so that the link from the last
# bead of a particle to the first of the next is of the order of the box (the first seed that puts a pair within the
# reach of the interaction and beyond half of it). The steps are those of a free link.
function exchange_system(spec, pot, action, ensemble, L)
    for seed in 17:200
        s = build(spec, pot, action, ensemble, L; seed)
        rng, n = Random.Xoshiro(seed), nparticles(s)
        2 <= n <= 4 || continue
        σ = sqrt(2 * spec.λ * timestep(s))
        x = zeros(spec.dim, M_CELL, n)
        for p in 1:n, a in 1:spec.dim
            x[a, 1, p] = L * rand(rng)
            for j in 2:M_CELL
                x[a, j, p] = x[a, j - 1, p] + σ * randn(rng)
            end
        end
        next = collect(1:n)
        (next[1], next[2]) = (2, 1)
        copy_configuration!(s, x, next)
        d = smallest_separation(s, L)
        d < spec.reach && (isinf(spec.reach) || d > 0.5 * spec.reach) && return s, ensemble isa GrandCanonical ? worm_moves(s) : canonical_moves(s)
    end
    throw(ArgumentError("no arrangement: no seed gives an exchange cycle and a pair in range for $(spec.name) at L = $L"))
end

refusal_reason(cell, outcome) = for entry in REFUSALS
    startswith(outcome, "refused: " * first(entry)) && (length(entry) == 2 || startswith(cell[1], entry[2])) && return last(entry)
end

# The interactions of the composition matrix that this file has no row for, each with the issue that owns the row.
const NOT_IN_ORACLE = ()

# The cells whose system is refused at construction carry no value to compare and are not cells of the design (rows of
# `REFUSALS`): the dipolar interaction with a core under the fourth-order actions, whose force jumps at the core, and
# without one under `Primitive` and `Chin` at its default α = 0, where a slice without the force term does not bound its
# attraction (docs/derivations.md §17). The optical lattice is two-dimensional, and a system of another dimension refuses it.
live_cell(spec, pot, action, ensemble) =
    !(spec.name == "EwaldDipolarInteraction" && action != "Primitive") &&
    !(spec.name == "EwaldDipolarInteraction (rcore 0)" && action != "TakahashiImada") &&
    !(pot.name == "OpticalLattice" && spec.dim != 2)

# What an estimator sees of an interaction is its class (`INTERACTION_CLASSES` of the composition matrix); the design is a
# pairwise cover of class × potential × action × ensemble, whose cells take the members of the class in turn, and every
# interaction that the cover leaves out has a cell of its own.
const CLASSES = collect(values(CompositionMatrix.INTERACTION_CLASSES))
class_of(spec) = findfirst(c -> spec.name in c || replace(spec.name, " (3D)" => "", " (user type)" => "") in c, CLASSES)

const DESIGN_CELLS = Ref{Vector{Any}}()
function design_cells()
    isassigned(DESIGN_CELLS) && return DESIGN_CELLS[]
    specs, pots, actions, ensembles = collect(MATRIX_INTERACTIONS), collect(POTENTIALS), collect(ACTIONS), collect(ENSEMBLES)
    classes = map(class_of, specs)
    members(c, p, a, e) = [s for (s, k) in zip(specs, classes) if k == c && live_cell(s, pots[p], actions[a][1], ensembles[e][1])]
    nclass = length(CompositionMatrix.INTERACTION_CLASSES)
    turn = Dict{Int, Int}()
    cells = []
    for (c, p, a, e) in pairwise_cover(nclass, length(pots), length(actions), length(ensembles); allowed = t -> !isempty(members(t...)))
        m = members(c, p, a, e)
        k = turn[c] = get(turn, c, 0) + 1
        push!(cells, (m[mod1(k, length(m))], pots[p], actions[a], ensembles[e]))
    end
    for spec in specs
        any(c -> first(c).name == spec.name, cells) && continue
        pot, action = first((p, a) for a in actions for p in pots if live_cell(spec, p, a[1], "Canonical"))
        push!(cells, (spec, pot, action, ensembles[1]))
    end
    DESIGN_CELLS[] = cells
    return cells
end

# the cells of the run: the pairwise design, or the full product
function matrix_cells()
    in_cell_group(cell) = in_group(first(cell).name)
    get(ENV, "PIMC_FULL_MATRIX", "0") == "1" && return filter(in_cell_group, [(spec, pot, a, e) for spec in collect(MATRIX_INTERACTIONS) for pot in collect(POTENTIALS) for a in collect(ACTIONS) for e in collect(ENSEMBLES)])
    return filter(in_cell_group, design_cells())
end

in_group("NoInteraction") && @testset "the cells cover the axes" begin
    registry = Set(I.name for I in CompositionMatrix.INTERACTIONS)
    mine = Set(spec.name for spec in MATRIX_INTERACTIONS if !startswith(spec.name, "InverseSquareInteraction (3D)") && !endswith(spec.name, "(user type)"))
    # every interaction of the matrix has a row here or an owner; every row is an interaction of the matrix
    # every interaction is in one group and every group has its file
    @test sort(collect(Iterators.flatten(values(DERIVATIVE_GROUPS)))) == sort([spec.name for spec in MATRIX_INTERACTIONS])
    @test all(g -> isfile(joinpath(@__DIR__, "..", "system", "derivative_matrix_$(g).jl")), keys(DERIVATIVE_GROUPS))
    @test setdiff(registry, mine) == Set(first.(NOT_IN_ORACLE))
    @test issubset(mine, registry)
    cellkey(c)::NTuple{4, Any} = (class_of(first(c)), c[2].name, c[3][1], c[4][1])
    pairs_of(keys) = Set((a, x, b, y) for k in keys for (a, x) in enumerate(k) for (b, y) in enumerate(k) if a < b)
    live = [
        cellkey((spec, pot, a, e)) for spec in collect(MATRIX_INTERACTIONS) for pot in collect(POTENTIALS) for a in collect(ACTIONS) for e in collect(ENSEMBLES) if live_cell(spec, pot, a[1], e[1])
    ]
    design = map(cellkey, design_cells())
    @test pairs_of(design) == pairs_of(live)
    @test Set(first(c).name for c in design_cells()) == Set(spec.name for spec in MATRIX_INTERACTIONS)
    @test length(design) < length(live)
end

@testset "derivative matrix" begin
    for (spec, pot, (aname, action), (ename, ensemble)) in matrix_cells()
        check_cell!((spec.name, pot.name, aname, ename), spec, pot, action, ensemble)
    end
    if in_group("NoInteraction")
        # the images: a winding worldline in a small box
        let spec = IMAGE_SPEC, pot = POTENTIALS[1]
            check_cell!((spec.name, pot.name, "Primitive", "Canonical"), spec, pot, Primitive(), Canonical(); arrange = winding_system, N = 1, swap = false)
        end
    end
    # an anisotropic term next to a pair potential in a trap under TakahashiImada, where the virial estimators and their
    # derivatives take the Hessian tensor of the force term composed over the terms (docs/derivations.md §36); the
    # pairwise design holds the sum, the trap and the action in pairs, not together
    let name = "InteractionSum (Ewald Coulomb + harmonic)"
        if in_group(name) && get(ENV, "PIMC_FULL_MATRIX", "0") != "1"
            check_cell!((name, POTENTIALS[2].name, ACTIONS[2][1], "Canonical"), only(filter(x -> x.name == name, MATRIX_INTERACTIONS)), POTENTIALS[2], ACTIONS[2][2], Canonical())
        end
    end
    for cell in SMALLEST_BOX_CELLS
        in_group(cell.name) || continue
        base = only(filter(x -> x.name == cell.name, MATRIX_INTERACTIONS))
        spec = merge(base, (name = cell.name * " (smallest box)",))
        L = haskey(cell, :L) ? cell.L : cell.width * sqrt(2 * spec.λ * spec.β / M_CELL) * (1 + 1.0e-9)
        action, ensemble = Dict(ACTIONS)[cell.action], Dict(ENSEMBLES)[cell.ensemble]
        pot = get(cell, :potential, POTENTIALS[1].name) |> n -> only(filter(p -> p.name == n, POTENTIALS))
        check_cell!((spec.name, pot.name, cell.action, cell.ensemble), spec, pot, action, ensemble; arrange = exchange_system, swap = false, L, centroid_only = true)
    end
    refusals = Dict{Tuple{String, String}, Int}()
    for (cell, outcome) in sort!(collect(OUTCOMES); by = first)
        if outcome == "pass"
            @test true
        elseif startswith(outcome, "refused: ")
            reason = refusal_reason(cell, outcome)
            @test reason !== nothing
            refusals[(outcome, something(reason, "unlisted"))] = get(refusals, (outcome, something(reason, "unlisted")), 0) + 1
        else
            @test outcome == "pass"
            @info "FAIL" cell outcome
        end
    end
    # every cell of the default run is live: the package builds it and the arrangement exists
    if get(ENV, "PIMC_FULL_MATRIX", "0") != "1"
        for (spec, pot, (aname, _), (ename, _)) in matrix_cells()
            @test haskey(LAYOUTS, (spec.name, pot.name, aname, ename))
        end
    end
    full = get(ENV, "PIMC_FULL_MATRIX", "0") == "1"
    full && @info "cells of the full run without an exchange cycle" count(l -> get(l.spec, :exchange, true) && l.cycles == l.n, values(LAYOUTS))
    # the arrangement of every live cell: pairs in range, a hard core nearly in contact, a cycle longer than one
    for (cell, lay) in LAYOUTS
        startswith(cell[1], "NoInteraction (winding)") && continue
        endswith(cell[1], "(smallest box)") && (@test lay.cycles < lay.n; @test lay.separation < min(lay.spec.reach, lay.L / 2); continue)
        @test lay.n >= 2
        get(lay.spec, :exchange, true) && !full && @test lay.cycles < lay.n
        @test lay.separation < min(lay.spec.reach, lay.L / 2)
        @test lay.separation <= lay.spec.contact
    end
    # the images are non-negligible and the winding is not zero in the cell that is made for them
    for (cell, lay) in LAYOUTS
        startswith(cell[1], "NoInteraction (winding)") || continue
        @test lay.winding >= 1 - 1.0e-12
        link = lay.longest * lay.L
        bare = -link^2 / (4 * IMAGE_SPEC.λ * IMAGE_SPEC.β / M_CELL)
        @test torus_log_propagator([link, 0.0], [0.0, 0.0], Box(Periodic(lay.L); dim = 2), IMAGE_SPEC.λ, IMAGE_SPEC.β / M_CELL) - bare > 1.0e-3 * abs(bare) + 1.0e-2
    end
    physical(reason) = startswith(reason, "physical")
    @info "derivative matrix" cells = length(unique(k[1:4] for k in keys(OUTCOMES))) passes = count(==("pass"), values(OUTCOMES)) refused_physical = sum(n for ((_, r), n) in refusals if physical(r); init = 0) refused_debt = sum(n for ((_, r), n) in refusals if !physical(r); init = 0) failed = count(p -> startswith(p.second, "fail"), OUTCOMES)
    for ((outcome, reason), n) in sort!(collect(refusals); by = last, rev = true)
        @info "refusal ×$n: $outcome => $reason"
    end
end

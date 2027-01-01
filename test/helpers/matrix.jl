# The composition matrix (#326, epic F): the axes of the package, built from the types it exports,
# the table of declared outcomes, and the covering design of the sampled levels. The files
# system/matrix_*.jl run it; docs/architecture/decisions/0142-composition-matrix.md states the design.
#
# An axis is a tuple of members. A member is a NamedTuple that carries a constructor and the data of a
# small system that holds it (`dim`, `L`, `β`, `λ`, `V`). The test `system/matrix_axes.jl` takes every
# exported type of the package and requires it to be a member of an axis, a product of one (`PREPARED_TYPES`),
# or listed in `NOT_AXIS` with its reason, so a new exported type fails it until it is covered.
#
# Three levels run on the axes. Level (i), `boundary_product`: every cell of the whole product of the moves and of
# the observables builds and passes the boundary checks, or the package throws an `ArgumentError` there, and the
# outcome equals the row of the declared tables that matches the cell. A refusal that no row declares fails, and so
# does a row whose cells now work. Level (ii): where a fast path or an executor is requested, a public counter shows
# that it ran. Level (iii): the moves on a pairwise covering design (`pairwise_cover`) compare the target of every
# accepted log ratio with the change of `log_weight`; system/derivative_matrix_*.jl, system/coverage_stationarity_*.jl
# and system/matrix_executors_*.jl check values on covers of their own.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: prepare_interaction, check_invariants, observe!, cloud_size, is_confining, check_thermalise
using PathIntegralMonteCarlo: SystemFacts, system_facts, per_particle_accumulator, HostLoop
using PathIntegralMonteCarlo: Solo, propose!, accept!, reject!, log_ratios, is_possible, is_applicable, log_weight
# The cost of the files is the compile of the systems of the cells, not the code of the tables.
Base.Experimental.@optlevel 0

# ---- axes -------------------------------------------------------------------------------

const ACTIONS = (
    (name = "Primitive", make = Primitive),
    (name = "TakahashiImada", make = TakahashiImada),
    (name = "Chin", make = Chin),
)

const ENSEMBLES = (
    (name = "Canonical", make = Canonical),
    (name = "GrandCanonical", make = () -> GrandCanonical(0.5; capacity = 6)),
)

const N_CELL, M_CELL = 3, 6

# The simulation cells, as the boundary of every axis: `L` is the side in which the member fits, and the sides that
# differ are whole multiples of it, so that the period of a lattice fits too. On a line only the first and the last differ.
const CELLS = (
    (name = "cubic", boundaries = (L, dim) -> ntuple(Returns(Periodic(L)), dim)),
    (name = "rectangular", boundaries = (L, dim) -> ntuple(d -> Periodic(d == dim ? 2L : L), dim)),
    (name = "slab", boundaries = (L, dim) -> ntuple(d -> d == dim ? Open() : Periodic(L), dim)),
    (name = "open", boundaries = (L, dim) -> ntuple(Returns(Open()), dim)),
)
cells_of(dim) = dim == 1 ? (CELLS[1], CELLS[end]) : CELLS

# The boundaries in imaginary time. `extra` beads give an open path the links, and so the time step and the pair
# tables, of the closed one, and the odd bead count that `Chin` needs.
const TIMES = (
    (name = "periodic", make = PeriodicTime, extra = 0),
    (name = "open", make = () -> OpenTime(GaussianTrial(0.5)), extra = 1),
)

# The external potentials. `dim` is the dimension of the member where it has one, 0 where any
# dimension serves; `L` the box in which the potential fits periodically.
const POTENTIALS = (
    (name = "NoPotential", make = NoPotential, dim = 0, L = 0.0),
    (name = "HarmonicTrap", make = () -> HarmonicTrap(1.0), dim = 0, L = 0.0),
    (name = "OpticalLattice", make = () -> OpticalLattice(2.0, lattice_angles(1)), dim = 2, L = 0.0),
    (name = "StandingWaves", make = () -> StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5), dim = 2, L = 6.0),
    (name = "PotentialSum", make = () -> PotentialSum(HarmonicTrap(1.0, 1.5), StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5)), dim = 2, L = 15.0),
)

const AZIZ_RMAX = 3.0
const TABULATED_R = collect(range(0.4, 3.0; length = 40))
const TABULATED = () -> TabulatedPairPotential(TABULATED_R, 2.0 .* exp.(-3.0 .* TABULATED_R))

struct MatrixAnisotropic2D <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential end
PathIntegralMonteCarlo.anisotropic_pair_potential(::MatrixAnisotropic2D, x, y, z) = 0.5 * exp(-(x * x + 2.0 * y * y))

struct MatrixAnisotropic3D <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential end
PathIntegralMonteCarlo.anisotropic_pair_potential(::MatrixAnisotropic3D, x, y, z) =
    0.5 * (1.0 + 0.3 * z * z / (x * x + y * y + z * z + 0.5)) * exp(-(x * x + y * y + z * z))

# The interactions: one representative of every type, the variants that change a code path (the
# pair potential of the two pair interactions, the rcore of the dipolar one) and the dimensions of the
# exact propagators. `V` is the external potential of the small system of the member and `dim`, `L`,
# `β`, `λ` its box; `range` is true where the interaction has a finite range.
const INTERACTIONS = (
    (name = "NoInteraction", make = NoInteraction, dim = 2, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "HarmonicInteraction", make = () -> HarmonicInteraction(0.5), dim = 2, V = "HarmonicTrap", L = 10.0, β = 1.0, λ = 0.5),
    (name = "ContactInteraction", make = () -> ContactInteraction(1.0; rmax = 1.2, ngrid = 8), dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5),
    (name = "LiebLinigerInteraction", make = () -> LiebLinigerInteraction(2.0), dim = 1, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "HardRodInteraction", make = () -> HardRodInteraction(0.3), dim = 1, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "InverseSquareInteraction", make = () -> InverseSquareInteraction(1.0), dim = 2, V = "HarmonicTrap", L = 10.0, β = 1.0, λ = 0.5),
    (name = "ScaledInteraction", make = () -> ScaledInteraction(HarmonicInteraction(0.5), 0.5), dim = 2, V = "OpticalLattice", L = 10.0, β = 1.0, λ = 0.5),
    (
        name = "PrimitivePairInteraction (Aziz)",
        make = () -> PrimitivePairInteraction(AzizPotential(); rmax = AZIZ_RMAX, cutoff = CutoffMode.ShiftedForce),
        dim = 3, V = "NoPotential", L = 9.0, β = 0.5, λ = 6.0596, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        name = "PrimitivePairInteraction (Tabulated)",
        make = () -> PrimitivePairInteraction(TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce),
        dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        # an exact propagator and a pair potential, each reading a link in its own convention
        name = "InteractionSum (contact + tabulated)",
        make = () -> InteractionSum(ContactInteraction(1.0; rmax = 2.4, ngrid = 24), PrimitivePairInteraction(TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        dim = 2, V = "HarmonicTrap", L = 12.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        name = "PairPotentialInteraction (Aziz)",
        make = () -> PairPotentialInteraction(AzizPotential(); rmax = AZIZ_RMAX, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce),
        dim = 3, V = "NoPotential", L = 9.0, β = 0.5, λ = 6.0596, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        name = "PairPotentialInteraction (Aziz, tail)",
        make = () -> PairPotentialInteraction(AzizPotential(); rmax = AZIZ_RMAX, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected),
        dim = 3, V = "NoPotential", L = 9.0, β = 0.5, λ = 6.0596, cutoff = CutoffMode.TailCorrected,
    ),
    (
        name = "PairPotentialInteraction (HardCore)",
        make = () -> PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.6, ngrid = 8, nangle = 4, cutoff = CutoffMode.Hard),
        dim = 3, V = "HarmonicTrap", L = 10.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.Hard,
    ),
    (
        name = "AnisotropicPairInteraction (2D)",
        make = () -> AnisotropicPairInteraction(MatrixAnisotropic2D(); rmax = 2.5, ngrid = 9, cutoff = CutoffMode.ShiftedForce),
        dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        name = "AnisotropicPairInteraction (3D)",
        make = () -> AnisotropicPairInteraction(MatrixAnisotropic3D(); rmax = 2.5, ngrid = 8, nangle = 4, cutoff = CutoffMode.ShiftedForce),
        dim = 3, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.ShiftedForce,
    ),
    (name = "EwaldCoulombInteraction", make = () -> EwaldCoulombInteraction(1.0; tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "EwaldDipolarInteraction", make = () -> EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "EwaldDipolarInteraction (rcore 0)", make = () -> EwaldDipolarInteraction(0.5; tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    # an anisotropic term with a term without bead terms: the links carry the separation vectors of their ends
    (name = "InteractionSum (Ewald Coulomb + harmonic)", make = () -> InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-4), HarmonicInteraction(0.3)), dim = 3, V = "HarmonicTrap", L = 6.0, β = 1.0, λ = 0.5),
)

# The (interaction, potential) pairs of the matrix: every interaction in free space and in a trap, and the
# two-dimensional ones also in the two lattices.
potentials_of(I) = I.dim == 2 ? map(p -> p.name, POTENTIALS) : ("NoPotential", "HarmonicTrap")
const SYSTEMS = Tuple((I.name, V) for I in INTERACTIONS for V in potentials_of(I))

# The moves, with the constructor of a move that fits the small systems (a cycle of at most three
# particles, a worm gap of at most M/2).
const MOVES = (
    (name = "Displace", make = () -> Displace(0.5)),
    (name = "MultiTryDisplace", make = () -> MultiTryDisplace(0.5; trials = 3)),
    (name = "EventChainDisplace", make = () -> EventChainDisplace(0.5)),
    (name = "Reshape", make = () -> Reshape(3)),
    (name = "EndReshape", make = () -> EndReshape(3)),
    (name = "Permute", make = () -> Permute(3)),
    (name = "Wind", make = () -> Wind()),
    (name = "DelayedAcceptance", make = () -> DelayedAcceptance(Displace(0.5), CoarseSliceScreen(2))),
    (name = "OpenClose", make = () -> OpenClose(3; sector_weight = 0.8)),
    (name = "AdvanceRecede", make = () -> AdvanceRecede(2)),
    (name = "Swap", make = () -> Swap(3)),
)

# The observables, as constructors of `(s, moves, c)`, with the variants that change a code path: the momenta of the
# two momentum-resolved ones, the regions of the region density matrix and the parameter of the two derivatives.
# `s` is a `System` or its `SystemFacts` (the same call validates both), `c` the ensemble and the dimension of the cell.
# The estimators of the G sector take the moves.
per_particle(T, s::System, c; kwargs...) = T(s; kwargs...)
per_particle(T, f::SystemFacts, c; kwargs...) = T(f, per_particle_accumulator(c.ensemble); kwargs...)
# whether the cells of the observable `O` take the interaction named `name` (every interaction unless `O.interactions` says)
applies(O, name) = get(O, :interactions, _ -> true)(name)
const OBSERVABLES = (
    (name = "ThermodynamicEnergy", make = (s, m, c) -> ThermodynamicEnergy(s)),
    (name = "VirialEnergy", make = (s, m, c) -> VirialEnergy(s)),
    (name = "CentroidVirialEnergy", make = (s, m, c) -> CentroidVirialEnergy(s)),
    (name = "ControlVariateEnergy", make = (s, m, c) -> ControlVariateEnergy(s)),
    (name = "MixedEnergy", make = (s, m, c) -> MixedEnergy(s)),
    (name = "PotentialEnergy", make = (s, m, c) -> PotentialEnergy(s)),
    (name = "Pressure", make = (s, m, c) -> Pressure(s)),
    (name = "SpecificHeat", make = (s, m, c) -> SpecificHeat(s)),
    (name = "Density", make = (s, m, c) -> Density(s; nbins = 8)),
    (name = "PairDistance", make = (s, m, c) -> per_particle(PairDistance, s, c; nbins = 8, rmax = 2.0)),
    (name = "PairCorrelation", make = (s, m, c) -> PairCorrelation(s; nbins = 8, rmax = 2.0)),
    (name = "BondOrientationalOrder", make = (s, m, c) -> BondOrientationalOrder(s; rmax = 2.0, nbins = 8, rmax_corr = 2.0)),
    (name = "SteinhardtOrder", make = (s, m, c) -> SteinhardtOrder(s; rmax = 2.0)),
    (name = "StructureFactor", make = (s, m, c) -> StructureFactor(s, MomentumShells(); nmax = 1)),
    (name = "DensityITCF (shells)", make = (s, m, c) -> DensityITCF(s, MomentumShells(); nmax = 1)),
    (name = "DensityITCF (grid)", make = (s, m, c) -> DensityITCF(s, MomentumGrid(); nmax = 1)),
    (name = "PermutationCycles", make = (s, m, c) -> per_particle(PermutationCycles, s, c)),
    (name = "WindingNumber", make = (s, m, c) -> WindingNumber(s; wmax = 2)),
    (name = "WindingSuperfluidFraction", make = (s, m, c) -> per_particle(WindingSuperfluidFraction, s, c)),
    (name = "SuperfluidTensor", make = (s, m, c) -> SuperfluidTensor(s)),
    (name = "LocalEnergyProfile", make = (s, m, c) -> LocalEnergyProfile(s, Cells(4))),
    (name = "LocalPressureProfile", make = (s, m, c) -> LocalPressureProfile(s, Cells(4))),
    (name = "RotationalSuperfluidFraction", make = (s, m, c) -> RotationalSuperfluidFraction(s; rmax = 2.0)),
    (name = "ParticleNumber", make = (s, m, c) -> ParticleNumber(s)),
    (name = "Compressibility", make = (s, m, c) -> Compressibility(s)),
    (name = "CanonicalFreeEnergy", make = (s, m, c) -> CanonicalFreeEnergy(s)),
    (name = "CanonicalProjection (energy)", make = (s, m, c) -> CanonicalProjection(s, ThermodynamicEnergy(s))),
    (name = "CanonicalProjection (cycles)", make = (s, m, c) -> CanonicalProjection(s, per_particle(PermutationCycles, s, c))),
    (name = "CanonicalProjection (centroid virial)", make = (s, m, c) -> CanonicalProjection(s, CentroidVirialEnergy(s))),
    (name = "GreensFunction (shells)", make = (s, m, c) -> GreensFunction(s, m, MomentumShells(); nmax = 1)),
    (name = "GreensFunction (grid)", make = (s, m, c) -> GreensFunction(s, m, MomentumGrid(); nmax = 1)),
    (name = "OneBodyDensityMatrix", make = (s, m, c) -> OneBodyDensityMatrix(s, m; nbins = 8, rmax = 2.0)),
    (name = "CondensateFraction", make = (s, m, c) -> CondensateFraction(s, m)),
    (name = "RegionDensityMatrix (cells)", make = (s, m, c) -> RegionDensityMatrix(s, m, Cells(4))),
    (name = "RegionDensityMatrix (shells)", make = (s, m, c) -> RegionDensityMatrix(s, m, [Shell(zeros(c.dim); rmax = 1.0)])),
    (name = "RegionDensityMatrix (oscillator)", make = (s, m, c) -> RegionDensityMatrix(s, m, OscillatorBasis(; length = 1.0, nmax = 2))),
    (name = "FreeEnergyDerivative (interaction)", make = (s, m, c) -> FreeEnergyDerivative(s; parameter = Parameter.Interaction)),
    # the first term of a sum; on an interaction that is not a sum the term is the interaction, the path of
    # `Parameter.Interaction`, so the cells take the sums alone (`applies`)
    (name = "FreeEnergyDerivative (interaction term)", make = (s, m, c) -> FreeEnergyDerivative(s; parameter = Parameter.InteractionTerm(1)), interactions = startswith("InteractionSum")),
    (name = "FreeEnergyDerivative (potential)", make = (s, m, c) -> FreeEnergyDerivative(s; parameter = Parameter.Potential)),
    (name = "FreeEnergyDerivative (chemical potential)", make = (s, m, c) -> FreeEnergyDerivative(s; parameter = Parameter.ChemicalPotential)),
    (name = "ParameterDerivative (interaction)", make = (s, m, c) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)),
    (name = "ParameterDerivative (potential)", make = (s, m, c) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Potential)),
    (name = "ParameterDerivative (chemical potential)", make = (s, m, c) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.ChemicalPotential)),
    (name = "ParameterDerivative (virial)", make = (s, m, c) -> ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Potential)),
    (name = "ParameterDerivative (centroid virial)", make = (s, m, c) -> ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction)),
    (name = "OperatorITCF (potential)", make = (s, m, c) -> OperatorITCF(s, ParameterOperator(Parameter.Potential))),
    (name = "OperatorITCF (interaction)", make = (s, m, c) -> OperatorITCF(s, ParameterOperator(Parameter.Interaction))),
    (name = "OperatorITCF (cross)", make = (s, m, c) -> OperatorITCF(s, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))),
    (name = "FidelitySusceptibility (interaction)", make = (s, m, c) -> FidelitySusceptibility(s; parameter = Parameter.Interaction)),
    (name = "FidelitySusceptibility (interaction term)", make = (s, m, c) -> FidelitySusceptibility(s; parameter = Parameter.InteractionTerm(1)), interactions = startswith("InteractionSum")),
    (name = "FidelitySusceptibility (potential)", make = (s, m, c) -> FidelitySusceptibility(s; parameter = Parameter.Potential)),
    (name = "FidelitySusceptibility (chemical potential)", make = (s, m, c) -> FidelitySusceptibility(s; parameter = Parameter.ChemicalPotential)),
    (name = "TimeSeries", make = (s, m, c) -> TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),))),
)

# The moves of a cell: the move under test, with OpenClose where the ensemble needs it to reach the sector
# that the move acts in.
function step_moves(move, ensemble)
    m = move.make()
    ensemble.name == "Canonical" && return (m,)
    return m isa OpenClose ? (m,) : (OpenClose(3; sector_weight = 0.8), m)
end

# ---- construction -----------------------------------------------------------------------

by_name(axis, name) = only(filter(m -> m.name == name, collect(axis)))

# The prepared interactions are cached: preparing a pair table is not what the cells test.
const PREPARED = Dict{Tuple{String, Box, Float64, Float64}, Any}()
prepared(I, cell, β) = get!(() -> prepare_interaction(I.make(), ndims(cell), β / M_CELL, I.λ, cell), PREPARED, (I.name, cell, I.λ, β))

# The arguments of the `System` of a cell. `β` other than the member's keeps the box of the
# member and prepares any τ-dependent pair table at `β / M_CELL` (a ladder or schedule of the run level).
function system_arguments(I, A, E, V; C = CELLS[1], T = TIMES[1], seed = 17, N = N_CELL, cache_pairs = true, β = I.β, kwargs...)
    pot, dim = by_name(POTENTIALS, V), cell_dim(I, V)
    V0 = pot.make()
    # a trap takes a box of 14 cloud sizes at least, so that the virial and area estimators apply
    L = pot.L > 0 ? pot.L : is_confining(V0, 1) ? max(I.L, 14 * cloud_size(V0, I.λ, I.β)) : I.L
    cell = Box(C.boundaries(L, dim)...)
    U = prepared(I, cell, Float64(β))
    return V0, U, (; N, M = M_CELL + T.extra, β = Float64(β), cell, λ = I.λ, action = A.make(), ensemble = E.make(), time = T.make(), seed, cache_pairs, kwargs...)
end

function system(I, A, E, V; kwargs...)
    V0, U, k = system_arguments(I, A, E, V; kwargs...)
    return System(V0, U; k...)
end

# The facts of the system of a cell, validated by the checks of the `System` constructor without building it.
function facts(I, A, E, V; kwargs...)
    V0, U, k = system_arguments(I, A, E, V; kwargs...)
    return system_facts(V0, U; k...)
end

# The context of the observables of a cell (`OBSERVABLES`).
cell_dim(I, V) = (p = by_name(POTENTIALS, V); p.dim > 0 ? p.dim : I.dim)
cell_context(I, E, V) = (; ensemble = E.make(), dim = cell_dim(I, V))

# The moves that the estimators of the G sector of a cell take: the same tuple on a system and on its facts.
cell_worm_moves() = (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.8), AdvanceRecede(2), Swap(3))

# ---- declared outcomes ---------------------------------------------------------------------

# A row declares that the cells it matches are refused with `message` as a part of the `ArgumentError`
# at the boundary. A field of `cell` is a name, a tuple of names, a predicate on the name, or `"*"`. `kind` is
# `:debt` where the combination is physically valid and the package does not provide it, with the issue
# that owns it, and `:physical` where the quantity or the combination is not defined, with the reason.
# The rows are in the order of the checks of the package, so that the first row that matches a cell
# is the refusal the package makes first. A row that matches no cell, or whose cells do not all refuse, fails.
# The fields after the fifth of a move or an observable are the simulation cell and the time boundary. A row that ends
# before them holds for all of them, and a key that ends before them is the cubic cell in periodic time.
matches(pattern, name) = pattern == "*" || (pattern isa Function ? pattern(name) : pattern isa Tuple ? name in pattern : pattern == name)

declared_row(declared, key) =
    findfirst(row -> all(k -> matches(row.cell[k], get(key, k, k == 6 ? CELLS[1].name : TIMES[1].name)), eachindex(row.cell)), declared)

debt(issue, reason) = (; kind = :debt, issue, reason)
physical(reason) = (; kind = :physical, issue = 0, reason)

# The cells of a move: (interaction, potential, action, ensemble, move, simulation cell, time).
const OPEN_CELLS = ("slab", "open")
const NOT_PRIMITIVE = !=("Primitive")
const TRAPS = ("HarmonicTrap", "PotentialSum")
const NOT_TRAP = !in(TRAPS)
const EWALD = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)")
const DECLARED_MOVES = (
    (
        cell = (EWALD, "*", "*", "*", "*", "open"), message = "requires a 3D all-periodic or 2D+1D slab cell",
        why = debt(324, "item 12: the long-range sums with more than one open axis"),
    ),
    (
        cell = ("PairPotentialInteraction (Aziz, tail)", "*", "*", "*", "*", OPEN_CELLS), message = "requires a periodic cell of finite volume",
        why = physical("the tail correction integrates the potential over a uniform density beyond the cutoff, which a cloud on an open axis does not have"),
    ),
    (
        cell = ("*", "*", "*", "GrandCanonical", "*", "*", "open"), message = "requires the Canonical ensemble",
        why = physical("the projection of a trial wavefunction is that of a fixed number of particles"),
    ),
    (
        cell = ("*", NOT_TRAP, "*", "*", "*", OPEN_CELLS), message = "requires a confining potential along that axis",
        why = physical("without confinement on an open axis the partition function diverges"),
    ),
    (
        cell = (("EwaldCoulombInteraction", "InteractionSum (Ewald Coulomb + harmonic)"), "*", "*", "GrandCanonical", "*", "slab"), message = "needs the Canonical ensemble",
        why = physical("without a sheet of the opposite charge the energy falls faster than linearly in N, so no chemical potential bounds the sum over N"),
    ),
    (
        cell = ("EwaldDipolarInteraction", "*", ("TakahashiImada", "Chin"), "*", "*"), message = "jumps at the hard core",
        why = debt(324, "item 1: the fourth-order force terms of an anisotropic interaction with a core"),
    ),
    (
        cell = ("EwaldDipolarInteraction (rcore 0)", "*", ("Primitive", "Chin"), "*", "*"), message = "does not bound the attractive channel",
        why = physical("the attraction -2D/r³ of coreless dipoles is not integrable at r = 0 on a slice without the force term (every slice of Primitive, the odd or even slices of Chin at α = 0 or 1), so the weight is not normalisable (docs/derivations.md §17)"),
    ),
    (
        cell = ("*", "*", "*", "*", ("Permute", "Wind", "OpenClose", "AdvanceRecede", "Swap"), "*", "open"), message = "not supported on OpenTime systems",
        why = physical("an open path projects a symmetric trial wavefunction onto the bosonic ground state without exchange, winding or worms (docs/architecture/decisions/0179-path-integral-ground-state-open-paths.md)"),
    ),
    (
        cell = ("*", "*", "*", "*", ("EventChainDisplace", "DelayedAcceptance"), "*", "open"), message = "not supported on OpenTime systems",
        why = debt(471, "the trial wavefunction as an event source, and the end weights in the screens"),
    ),
    (
        cell = (EWALD, "*", "*", "*", "EventChainDisplace", "slab"), message = "does not support interaction",
        why = debt(324, "item 12: the event bounds of the slab sums"),
    ),
    (
        cell = ("*", "*", "*", "*", "Wind", "open"), message = "requires at least one periodic axis",
        why = physical("no path winds around an open axis"),
    ),
    (
        cell = ("*", "*", "*", "Canonical", ("AdvanceRecede", "Swap")), message = "no move acts in the current sector",
        why = physical("the worm moves act in the open sector, which a canonical chain never reaches"),
    ),
    (
        cell = ("*", "*", "*", "*", "EndReshape", "*", "periodic"), message = "requires an OpenTime system",
        why = physical("EndReshape regrows open path ends, which only exist on OpenTime systems"),
    ),
)

# The cells of an observable: (observable, interaction, potential, action, ensemble, simulation cell, time).
const VIRIALS = ("VirialEnergy", "ParameterDerivative (virial)")
const CENTROIDS = ("CentroidVirialEnergy", "ControlVariateEnergy", "ParameterDerivative (centroid virial)", "CanonicalProjection (centroid virial)")
const EXACT_PROPAGATORS = ("AnisotropicPairInteraction (2D)", "AnisotropicPairInteraction (3D)", "ContactInteraction", "HardRodInteraction", "InverseSquareInteraction", "LiebLinigerInteraction", "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (Aziz, tail)", "PairPotentialInteraction (HardCore)")
const SUMS = ("InteractionSum (contact + tabulated)",)
const ANISOTROPIC = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)")
const DECLARED_OBSERVABLES = (
    # the cell of the observables built on it, then the time boundary, then the ensemble and the external potential
    (cell = (("Density", "PairCorrelation", "StructureFactor", "DensityITCF (shells)", "DensityITCF (grid)", "GreensFunction (shells)", "GreensFunction (grid)", "RegionDensityMatrix (cells)"), "*", "*", "*", "*", OPEN_CELLS), message = "requires an all-periodic cell", why = debt(472, "observables on open axes: a finite window, or the wavevectors along the periodic axes")),
    (cell = ("WindingNumber", "*", "*", "*", "*", "open"), message = "require at least one periodic axis", why = physical("no path winds around an open axis")),
    (cell = (("PermutationCycles", "WindingNumber", "WindingSuperfluidFraction", "SuperfluidTensor", "RotationalSuperfluidFraction", "CanonicalProjection (cycles)"), "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = physical("cycles, windings and enclosed areas belong to closed paths")),
    (cell = (("ParticleNumber", "Compressibility"), "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = physical("N is fixed in the ground state of an open path")),
    (cell = ("SpecificHeat", "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = physical("the heat capacity is a quantity of finite temperature")),
    (cell = (("StructureFactor", "DensityITCF (shells)", "DensityITCF (grid)", "GreensFunction (shells)", "GreensFunction (grid)", "OneBodyDensityMatrix", "CondensateFraction", "RegionDensityMatrix (cells)", "RegionDensityMatrix (shells)"), "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = debt(471, "the middle slice, or the path cut there")),
    (cell = ((VIRIALS..., CENTROIDS..., "Pressure", "LocalEnergyProfile", "LocalPressureProfile"), "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = debt(471, "the end terms of the virials, the pressure and the local profiles")),
    (cell = (o -> startswith(o, r"FreeEnergyDerivative|ParameterDerivative|OperatorITCF|FidelitySusceptibility"), "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = debt(471, "parameter derivatives and imaginary-time correlations of an open path")),
    (cell = ("MixedEnergy", "*", "*", "*", "*", "*", "periodic"), message = "requires an OpenTime system", why = physical("MixedEnergy evaluates the local energy of the trial wavefunction at open path ends")),
    (cell = ("SpecificHeat", "*", "*", "*", "GrandCanonical"), message = "needs the canonical ensemble", why = physical("N fluctuates in the grand-canonical ensemble, where the derivative at fixed N is not defined")),
    (cell = (("Compressibility", "CanonicalFreeEnergy", "CanonicalProjection (energy)", "CanonicalProjection (cycles)"), "*", "*", "*", "Canonical"), message = "needs the grand-canonical ensemble", why = physical("the compressibility, N-resolved free energies and canonical projection require particle-number fluctuations")),
    (cell = (("FreeEnergyDerivative (chemical potential)", "ParameterDerivative (chemical potential)", "FidelitySusceptibility (chemical potential)"), "*", "*", "*", "Canonical"), message = "requires the GrandCanonical ensemble", why = physical("a canonical system has no chemical potential")),
    (cell = (("FreeEnergyDerivative (interaction)", "FreeEnergyDerivative (interaction term)", "ParameterDerivative (interaction)", "ParameterDerivative (centroid virial)", "OperatorITCF (interaction)", "OperatorITCF (cross)", "FidelitySusceptibility (interaction)", "FidelitySusceptibility (interaction term)"), "NoInteraction", "*", "*", "*"), message = "has no parameter to differentiate", why = physical("NoInteraction has no parameter")),
    (cell = (("OperatorITCF (interaction)", "OperatorITCF (cross)", "FidelitySusceptibility (interaction)", "FidelitySusceptibility (interaction term)"), "HardRodInteraction", "*", "*", "*"), message = "infinite second-order correlator variance", why = physical("rod-length link derivatives diverge as 1/g at contact, making the second moment of products of adjacent link derivatives infinite (docs/derivations.md §46)")),
    (cell = (VIRIALS, "*", NOT_TRAP, "*", "*"), message = "needs a confining potential", why = physical("the virial rests on a density that vanishes at the box faces")),
    (cell = (("FreeEnergyDerivative (potential)", "ParameterDerivative (potential)", "ParameterDerivative (virial)", "OperatorITCF (potential)", "OperatorITCF (cross)", "FidelitySusceptibility (potential)"), "*", "NoPotential", "*", "*"), message = "does not implement has_parameter_derivative", why = physical("NoPotential has no parameter")),
    (cell = ("RotationalSuperfluidFraction", "*", NOT_TRAP, "*", "*"), message = "needs a confining potential", why = physical("the rotational superfluid fraction is defined about the centre of a trap")),
    (cell = ("RotationalSuperfluidFraction", "*", "PotentialSum", "*", "*"), message = "needs a potential invariant under rotation", why = physical("the square lattice of the sum fixes the axes")),
    (cell = (("WindingSuperfluidFraction", "CondensateFraction"), "*", TRAPS, "*", "*"), message = "(confining is true)", why = physical("winding and the zero-momentum mode need a periodic box free of a trap")),
    (cell = ("Compressibility", "*", "*", "*", "GrandCanonical", OPEN_CELLS), message = "requires an all-periodic cell", why = debt(472, "the compressibility as ∂N/∂μ, without a volume")),
    (cell = ("SuperfluidTensor", "*", TRAPS, "*", "*", !=("open")), message = "is_confining is true", why = physical("winding needs paths free along every periodic axis")),
    (cell = ("RotationalSuperfluidFraction", ("HardRodInteraction", "LiebLinigerInteraction"), "*", "*", "*"), message = "needs at least two dimensions", why = physical("a rotation needs two axes")),
    (cell = ("BondOrientationalOrder", ("HardRodInteraction", "LiebLinigerInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)", "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (Aziz, tail)", "PairPotentialInteraction (HardCore)", "AnisotropicPairInteraction (3D)", ANISOTROPIC...), "*", "*", "*"), message = "requires a two-dimensional system", why = physical("two-dimensional bond-orientational order is defined in two dimensions")),
    (cell = (("RegionDensityMatrix (oscillator)", "SteinhardtOrder"), ("AnisotropicPairInteraction (2D)", "ContactInteraction", "HardRodInteraction", "HarmonicInteraction", "InverseSquareInteraction", "LiebLinigerInteraction", "NoInteraction", "ScaledInteraction", SUMS...), "*", "*", "*"), message = "requires a three-dimensional system", why = physical("the oscillator basis and Steinhardt order are three-dimensional")),
    (cell = ("RegionDensityMatrix (oscillator)", "*", "*", "*", "*", "*", "open"), message = "not supported on OpenTime systems", why = debt(471, "the path cut at the middle slice")),
    (cell = ("Pressure", "*", !=("NoPotential"), "*", "*"), message = "needs a box without an external potential", why = physical("the volume derivative at fixed external potential is not the pressure")),
    # the interaction decides next
    (cell = (CENTROIDS, "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "needs a smooth primitive pair potential", why = debt(416, "with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = (VIRIALS, "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "has no pair virial", why = debt(416, "with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = ("Pressure", "EwaldDipolarInteraction", "NoPotential", "Primitive", "*"), message = "not supported for anisotropic interaction", why = debt(416, "with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = ("LocalPressureProfile", "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "not supported for anisotropic interaction", why = debt(416, "with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = ("LocalPressureProfile", EWALD, "*", "*", "*", "slab"), message = "not supported for anisotropic interaction", why = debt(324, "item 12: the slab sums under a scaling of the cell")),
    (cell = ((VIRIALS..., CENTROIDS..., "Pressure", "LocalPressureProfile"), "ContactInteraction", "*", "*", "*"), message = "has a discontinuity", why = physical("the table cut at rmax = 1.2 of the matrix jumps at its cutoff, which adds the surface term of docs/derivations.md §18.1 that no configuration carries; a larger rmax removes it")),
    (cell = ((VIRIALS..., CENTROIDS...), "PairPotentialInteraction (Aziz, tail)", "*", "*", "*"), message = "has a discontinuity", why = physical("the unshifted Aziz table at rmax = 3.0 jumps at its cutoff, which adds a virial surface term that virial estimators refuse while Pressure includes the analytical tail")),
    (cell = ("CanonicalProjection (centroid virial)", "*", "*", "*", "Canonical"), message = "needs the grand-canonical ensemble", why = physical("canonical projection conditions a grand-canonical sample on N")),
    (cell = (("PotentialEnergy", "MixedEnergy"), (EXACT_PROPAGATORS..., SUMS...), "*", "*", "*"), message = "requires a pointwise pair potential", why = physical("exact pair propagators integrate out the bare pair potential over τ and do not expose a pointwise V_pair(r)")),
    (cell = (("PotentialEnergy", "MixedEnergy"), "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "without a hard core", why = physical("a hard-core interaction has infinite bare potential inside the core radius")),
    (cell = ("MixedEnergy", "*", NOT_TRAP, "*", "*"), message = "with GaussianTrial on a periodic box requires", why = physical("the trial wavefunction of `TIMES` does not vanish at the faces of the boxes without a trap, where its Laplacian then has a surface term")),
)

# An anisotropic interaction of the user's own, which declares its bead terms: the check of the bead terms
# (`check_bead_terms`, through `check_system`) refuses it outside three dimensions, a check that the anisotropic
# interactions of the package meet in their own preparation first.
struct UserAnisotropic <: PathIntegralMonteCarlo.AbstractInteraction end
PathIntegralMonteCarlo.is_anisotropic(::UserAnisotropic) = true
PathIntegralMonteCarlo.has_bead_terms(::UserAnisotropic) = true

# One step on the executor `ex`, which checks the system before it runs.
run_on(s, moves, ex) = thermalise!(Replicas(s, moves; count = 1); steps = 1, executor = ex)

# Refusals that no cell of the product reaches: an interaction that is not a member of `INTERACTIONS`, which would add
# system types, or an executor or run-level call on an open path. A row is a small system and a call on it
# (`nothing` for the construction), and `outside_refusals` reads its refusal on the facts and on the built system, or on
# the built system alone (`built`) where the call has no method on the facts.
const DECLARED_OUTSIDE = (
    (
        name = "ContactInteraction (g0 = 2), free-energy derivative",
        make = () -> ContactInteraction(2.0; rmax = 2.4, ngrid = 8),
        dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive", call = s -> FreeEnergyDerivative(s; parameter = Parameter.Interaction),
        message = "moves its hard core", why = debt(416, "the surface term of the moving hard core exceeds 10⁻⁶ of the estimator above a/√(2λτ) = 0.02 (docs/derivations.md §33)"),
    ),
    (
        name = "ContactInteraction (g0 = 2), energy derivative",
        make = () -> ContactInteraction(2.0; rmax = 2.4, ngrid = 8),
        dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive", call = s -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        message = "moves its hard core", why = debt(416, "the surface term of the moving hard core exceeds 10⁻⁶ of the estimator above a/√(2λτ) = 0.02 (docs/derivations.md §33)"),
    ),
    (
        name = "ContactInteraction (g0 = 2), pressure",
        make = () -> ContactInteraction(2.0; rmax = 2.4, ngrid = 8),
        dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive", call = Pressure,
        message = "moves its hard core", why = debt(416, "the surface term of the moving hard core under box scaling exceeds 10⁻⁶ of the estimator above a/√(2λτ) = 0.02 (docs/derivations.md §33, §35)"),
    ),
    (
        name = "InteractionSum (contact g0 = 2 + harmonic), free-energy derivative of the contact term",
        make = () -> InteractionSum(ContactInteraction(2.0; rmax = 2.4, ngrid = 8), HarmonicInteraction(0.3)),
        dim = 2, V = "NoPotential", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive", call = s -> FreeEnergyDerivative(s; parameter = Parameter.InteractionTerm(1)),
        message = "moves its hard core", why = debt(416, "the surface term of the moving hard core exceeds 10⁻⁶ of the estimator above a/√(2λτ) = 0.02 (docs/derivations.md §33)"),
    ),
    (
        name = "LiebLinigerInteraction (box below 8√(2λτ))",
        make = () -> LiebLinigerInteraction(2.0),
        dim = 1, V = "NoPotential", L = 3.0, β = 1.0, λ = 0.5, action = "Primitive", call = nothing,
        message = "is too small for a pair propagator", why = physical("a pair propagator needs a box of 8√(2λτ), where the images its pair links leave out weigh below e⁻⁸"),
    ),
    (
        name = "UserAnisotropic (two dimensions)",
        make = () -> UserAnisotropic(),
        dim = 2, V = "NoPotential", L = 12.0, β = 1.0, λ = 0.5, action = "Primitive", call = nothing,
        message = "primitive anisotropic interaction needs dim = 3", why = physical("a primitive anisotropic interaction reads the three components of the separation"),
    ),
    (
        name = "InteractionSum (Ewald dipolar with core + Aziz)",
        make = () -> InteractionSum(EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), PrimitivePairInteraction(AzizPotential(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5, action = "Primitive", call = CentroidVirialEnergy,
        message = "needs a smooth primitive pair potential", why = physical("the weight of the dipolar term jumps at its core, a surface term of docs/derivations.md §18.1 that no configuration carries; every term of a sum must have the gradient"),
    ),
    (
        name = "InteractionSum (Ewald dipolar without core + Aziz)",
        make = () -> InteractionSum(EwaldDipolarInteraction(0.5; tol = 1.0e-4), PrimitivePairInteraction(AzizPotential(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5, action = "Chin", call = nothing,
        message = "does not bound the attractive channel", why = physical("a bounded term does not cancel the divergence of the attraction of the coreless dipolar term on a slice without the force term (docs/derivations.md §17)"),
    ),
    (
        name = "InteractionSum (Ewald dipolar without core + Aziz, primitive)",
        make = () -> InteractionSum(EwaldDipolarInteraction(0.5; tol = 1.0e-4), PrimitivePairInteraction(AzizPotential(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5, action = "Primitive", call = nothing,
        message = "does not bound the attractive channel", why = physical("a bounded term does not cancel the divergence of the attraction of the coreless dipolar term, and Primitive has no force term (docs/derivations.md §17)"),
    ),
    (
        name = "ScaledInteraction (sum with a hard core, scale 0)",
        make = () -> ScaledInteraction(InteractionSum(HardRodInteraction(0.3), HarmonicInteraction(0.5)), 0.0),
        dim = 1, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5, action = "Primitive", call = x -> FreeEnergyDerivative(x; parameter = Parameter.Interaction),
        message = "at scale = 0 is undefined", why = physical("the derivative with respect to the scale of a hard core at zero strength does not exist"),
    ),
    (
        name = "CheckerboardEx (open time)",
        make = () -> HarmonicInteraction(0.5), dim = 2, V = "HarmonicTrap", T = "open", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive",
        built = (true,), call = s -> run_on(s, (Displace(0.5), Reshape(2)), CheckerboardEx(HostLoop())),
        message = "does not support OpenTime", why = debt(471, "the decomposition of an open path"),
    ),
    (
        name = "KernelEx (open time, 4 lanes)",
        make = () -> HarmonicInteraction(0.5), dim = 2, V = "HarmonicTrap", T = "open", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive",
        built = (true,), call = s -> run_on(s, (Displace(0.5), Reshape(2)), KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 4)),
        message = "not yet supported on OpenTime", why = debt(471, "the lanes of an open path"),
    ),
    (
        name = "anneal! (open time)",
        make = () -> HarmonicInteraction(0.5), dim = 2, V = "HarmonicTrap", T = "open", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive",
        built = (true,), call = s -> anneal!(Replicas(s, (Displace(0.5), Reshape(2)); count = 2), [1.0, 1.5]; steps_per_stage = 1),
        message = "not supported on OpenTime systems", why = debt(471, "population annealing in the projection time"),
    ),
    (
        name = "TimeSeries of PairDistance (open time)",
        make = () -> HarmonicInteraction(0.5), dim = 2, V = "HarmonicTrap", T = "open", L = 10.0, β = 1.0, λ = 0.5, action = "Primitive",
        built = (true,), call = s -> measure!(s, (Displace(0.5),), (TimeSeries(IOBuffer(), (PairDistance(s; rmax = 2.0),)),); steps = 1),
        message = "PairDistance channel of TimeSeries is not supported", why = debt(471, "the channel at the middle slice"),
    ),
)

# The refusal of every row of `DECLARED_OUTSIDE` on the facts and on the built system, and the rows whose outcome differs
# from the row.
function outside_refusals()
    wrong = String[]
    for row in DECLARED_OUTSIDE
        A, T = by_name(ACTIONS, row.action), by_name(TIMES, get(row, :T, "periodic"))
        for built in get(row, :built, (false, true))
            x = nothing
            result = outcome(() -> (x = built ? system(row, A, ENSEMBLES[1], row.V; T) : facts(row, A, ENSEMBLES[1], row.V; T); row.call === nothing || row.call(x)))
            result !== nothing && occursin(row.message, result) ||
                push!(wrong, "$(row.name) ($(built ? "system" : "facts")): $(repr(result)), the row says $(row.message)")
        end
    end
    return wrong
end

# ---- outcomes -----------------------------------------------------------------------------

"""
    outcome(f)

`nothing` if `f()` runs, the message of the `ArgumentError` if it throws one. Any other exception is
rethrown: a `MethodError`, `BoundsError` or a failed invariant is a defect, not a refusal.
"""
function outcome(f)
    try
        f()
        return nothing
    catch e
        e isa ArgumentError && return first(split(e.msg, '\n'))
        rethrow()
    end
end

"""
    compare_outcome!(mismatches, declared, key, result)

Compare the `result` of `outcome` for the cell `key` with the rows of `declared`, push a line to `mismatches` for an
undeclared refusal, a declared refusal that now works, or a refusal with another message than the row's, and return
the index of the row that declares the cell, 0 for none.
"""
function compare_outcome!(mismatches, declared, key, result)
    k = declared_row(declared, key)
    if k === nothing
        result === nothing || push!(mismatches, "undeclared refusal: $key: $result")
        return 0
    end
    row = declared[k]
    if result === nothing
        push!(mismatches, "declared refusal now works: $key: row $k ($(row.message))")
    elseif !occursin(row.message, result)
        push!(mismatches, "wrong refusal: $key: $result, row $k says $(row.message)")
    end
    return k
end

# The same comparison as a test, for the cells that run: the index of the declaring row or `nothing`.
function check_outcome(declared, key, result)
    mismatches = String[]
    k = compare_outcome!(mismatches, declared, key, result)
    @test isempty(mismatches)
    isempty(mismatches) || @info only(mismatches)
    return k == 0 ? nothing : k
end

# A witness is a cell of the product that a row of the table matches: one for the row and one for every member that
# the row names on the axes `axes`. A row with `skip` is not run.
function row_witnesses(declared, universe; axes = 1:length(first(universe)))
    found = Set{eltype(universe)}()
    for (k, row) in enumerate(declared)
        get(row, :skip, false) && continue
        matching = [u for u in universe if declared_row(declared, u) == k]
        isempty(matching) && error("row $k of the table matches no cell of the product")
        push!(found, first(matching))
        for a in axes
            row.cell[a] == "*" && continue
            for v in unique(u[a] for u in matching)
                push!(found, first(u for u in matching if u[a] == v))
            end
        end
    end
    return found
end

# Every row of a table is the first match of a cell of the product, so that a row cannot outlive its cells.
dead_rows(declared, used) = [k for k in eachindex(declared) if !(k in used) && !get(declared[k], :skip, false)]

# The systems of the product: (interaction, potential, action, ensemble, simulation cell, time).
boundary_systems() = [
    (i, v, A.name, E.name, C.name, T.name) for (i, v) in SYSTEMS for A in ACTIONS for E in ENSEMBLES
        for C in cells_of(cell_dim(by_name(INTERACTIONS, i), v)) for T in TIMES
]

"""
    boundary_product() -> (; mismatches, dead_moves, dead_observables, cells, rows)

Level (i) on the whole product, read from the facts. For every system of `SYSTEMS` × `ACTIONS` × `ENSEMBLES` × `CELLS` × `TIMES`,
`system_facts` makes the checks of the `System` constructor without building it; every move of `MOVES` passes the
boundary checks of `thermalise!` (`check_thermalise`) on the facts and every observable of `OBSERVABLES` is
constructed on them, or the package refuses with the row of `DECLARED_MOVES` or `DECLARED_OBSERVABLES` that matches
the cell. The boundary code takes the facts, which have one type, so the product compiles almost nothing for each
system: a refusal that depends on any number of axes is read, not only one that a covering design holds. That the
facts give the verdict of the built system is `boundary_equivalence`, which takes `rows`: every system with the rows
that its move cells and its observable cells match.
"""
function boundary_product()
    mismatches = String[]
    cells = 0
    rows = map(boundary_systems()) do system
        out = boundary_cell(system)
        cells += length(out.moves) + length(out.observables)
        moves = Set(compare_outcome!(mismatches, DECLARED_MOVES, key, result) for (key, result) in out.moves)
        observables = Set{Int}(compare_outcome!(mismatches, DECLARED_OBSERVABLES, key, result) for (key, result) in out.observables)
        (; system, moves, observables)
    end
    dead_moves = dead_rows(DECLARED_MOVES, union((r.moves for r in rows)...))
    dead_observables = dead_rows(DECLARED_OBSERVABLES, union((r.observables for r in rows)...))
    return (; mismatches, dead_moves, dead_observables, cells, rows)
end

# The outcomes of the cells of one system, on the facts (`built = false`) or on the built system and its observables
# (`built = true`): dictionaries from the key of a move cell (interaction, potential, action, ensemble, move, simulation cell, time) and
# of an observable cell (observable, interaction, potential, action, ensemble, simulation cell, time) to `nothing` or the message of the refusal.
function boundary_cell((i, v, a, e, c, t); built = false)
    I, A, E, C, T = by_name(INTERACTIONS, i), by_name(ACTIONS, a), by_name(ENSEMBLES, e), by_name(CELLS, c), by_name(TIMES, t)
    moves = Dict{NTuple{7, String}, Union{Nothing, String}}()
    observables = Dict{NTuple{7, String}, Union{Nothing, String}}()
    x = nothing
    refused = outcome(() -> (x = built ? system(I, A, E, v; C, T) : facts(I, A, E, v; C, T)))
    for mv in MOVES
        moves[(I.name, v, A.name, E.name, mv.name, C.name, T.name)] = refused !== nothing ? refused : outcome(() -> check_thermalise(x, step_moves(mv, E)))
    end
    if refused === nothing
        c, worm = cell_context(I, E, v), cell_worm_moves()
        for O in OBSERVABLES
            observables[(O.name, I.name, v, A.name, E.name, C.name, T.name)] = outcome(() -> O.make(x, worm, c))
        end
    end
    return (; moves, observables)
end

"""
    boundary_equivalence(rows) -> (; differ, systems, cells)

The facts give the verdict of the built system: on a sample of systems, every move and observable cell has the
same outcome, the same refusal with the same message or none, on the facts as on the built `System` and the
observables constructed on it. The sample holds, for every row of `DECLARED_MOVES` and `DECLARED_OBSERVABLES`, a
system that the row refuses a cell of, with all its neighbouring cells (every move and every observable on that
system), and systems of every member of the other axes; a system already in the sample is
preferred, so that few types are built. Returns the cells whose outcomes differ, and the size of the sample.
"""
function boundary_equivalence(rows)
    chosen = NTuple{6, String}[]
    # the cell is a value: a system that differs from a chosen one in it alone is of a type that is compiled already
    compiled(t) = any(u -> u[[1, 2, 3, 4, 6]] == t[[1, 2, 3, 4, 6]], chosen)
    pick!(keys) = (isempty(keys) || any(in(chosen), keys)) || push!(chosen, keys[something(findfirst(compiled, keys), 1)])
    foreach(k -> pick!([r.system for r in rows if k in r.moves]), eachindex(DECLARED_MOVES))
    foreach(k -> pick!([r.system for r in rows if k in r.observables]), eachindex(DECLARED_OBSERVABLES))
    for axis in 1:6, name in unique(r.system[axis] for r in rows)
        pick!([r.system for r in rows if r.system[axis] == name])
    end
    differ = String[]
    cells = 0
    for key in chosen
        f, b = boundary_cell(key), boundary_cell(key; built = true)
        for (fd, bd) in ((f.moves, b.moves), (f.observables, b.observables)), key in union(keys(fd), keys(bd))
            cells += 1
            get(fd, key, "absent") == get(bd, key, "absent") ||
                push!(differ, "$key: facts $(repr(get(fd, key, "absent"))), system $(repr(get(bd, key, "absent")))")
        end
    end
    return (; differ, systems = length(chosen), cells)
end

# ---- covering design ---------------------------------------------------------------------

"""
    pairwise_cover(levels...) -> Vector{NTuple}

A deterministic greedy covering array of strength two: tuples of indices, one per axis, so that for
every two axes every pair of levels (`levels[k]` is the number of members of axis `k`) appears in at least
one tuple. `allowed(tuple)` excludes tuples. The greedy rule takes the lexicographically first tuple
that covers the most uncovered pairs.
"""
function pairwise_cover(levels::Int...; allowed = Returns(true), seed = ())
    k = length(levels)
    uncovered = Set{Tuple{Int, Int, Int, Int}}()
    for a in 1:k, b in (a + 1):k, i in 1:levels[a], j in 1:levels[b]
        push!(uncovered, (a, i, b, j))
    end
    all_tuples = [t for t in Iterators.product(map(n -> 1:n, levels)...) if allowed(t)]
    possible = Set{Tuple{Int, Int, Int, Int}}()
    for t in all_tuples, a in 1:k, b in (a + 1):k
        push!(possible, (a, t[a], b, t[b]))
    end
    intersect!(uncovered, possible)
    chosen = NTuple{k, Int}[]
    for t in seed
        push!(chosen, t)
        for a in 1:k, b in (a + 1):k
            delete!(uncovered, (a, t[a], b, t[b]))
        end
    end
    while !isempty(uncovered)
        best, gain = first(all_tuples), -1
        for t in all_tuples
            g = count(((a, b),) -> (a, t[a], b, t[b]) in uncovered, [(a, b) for a in 1:k for b in (a + 1):k])
            g > gain && ((best, gain) = (t, g))
        end
        push!(chosen, best)
        for a in 1:k, b in (a + 1):k
            delete!(uncovered, (a, best[a], b, best[b]))
        end
    end
    return chosen
end

# ---- levels (ii) and (iii) of the moves -------------------------------------------------------

const SYSTEM_SET = Set(SYSTEMS)

# The files of the cells hold the cells of the interactions of one group, so that each file holds the compile of a few
# interactions (the cost is the compile of each system type). The axes test asserts that the groups partition the
# interactions and that each group has its file.
const MATRIX_GROUPS = (
    a = ("NoInteraction", "HarmonicInteraction", "ContactInteraction", "LiebLinigerInteraction", "HardRodInteraction"),
    b = ("InverseSquareInteraction", "ScaledInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)", "InteractionSum (contact + tabulated)", "PairPotentialInteraction (Aziz, tail)"),
    c = ("PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)", "AnisotropicPairInteraction (2D)", "AnisotropicPairInteraction (3D)", "EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)"),
)

group_of_file(path) = getfield(MATRIX_GROUPS, Symbol(match(r"_([abc])\.jl$", basename(path))[1]))

move_index(t) = (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name, ACTIONS[t[3]].name, ENSEMBLES[t[4]].name, MOVES[t[5]].name)

# The covering design of the live move cells: every two members of two different axes meet in one cell. The cells of
# the design take steps.
const MOVE_DESIGN = Ref{Vector{NTuple{5, Int}}}()
function move_design()
    isassigned(MOVE_DESIGN) && return MOVE_DESIGN[]
    live(t) = (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name) in SYSTEM_SET && declared_row(DECLARED_MOVES, move_index(t)) === nothing
    MOVE_DESIGN[] = pairwise_cover(length(INTERACTIONS), length(POTENTIALS), length(ACTIONS), length(ENSEMBLES), length(MOVES); allowed = live)
    return MOVE_DESIGN[]
end

design_keys() = sort!([move_index(t) for t in move_design()])

# The sector weight of the OpenClose of every cell, which `log_weight` needs while a worm is open.
const CELL_SECTOR_WEIGHT = 0.8

# Open a worm with the OpenClose `oc` of the cell: its proposals are accepted as they come, which is a configuration of
# the open sector and not a sample of it.
function to_sector_by!(s, oc, target)
    for _ in 1:400
        sector(s) == target && return true
        plan = propose!(oc, s, Solo(s))
        is_possible(plan) || continue
        isfinite(log_ratios(oc, s, plan).target) ? accept!(oc, s, plan) : reject!(oc, s, plan)
    end
    return sector(s) == target
end
open_worm!(s, oc) = to_sector_by!(s, oc, Sector.G)

# The cells whose every proposal has weight zero, with the reason: the oracle has no accepted proposal to read, and the
# cell asserts that the move proposed and that no proposal had a finite weight, so that the row fails when one has.
const ZERO_WEIGHT_CELLS = (
    (cell = ("HardRodInteraction", "*", "*", "*", "Permute"), why = physical("an exchange of two rods in one dimension makes their worldlines cross")),
)

"""
    step_cell!(I, A, E, V, mv)

Steps of the move `mv` on a fresh system of the cell, read without a chain. Level (iii): the target of `log_ratios` of
every proposal of finite weight, accepted by force, is the change of `log_weight`, the sampled weight read from the
positions and the permutation alone, to a relative 10⁻⁹ of the weight, so that a move that runs with a wrong weight fails
here. The move is called directly, so no other path can stand in for it. A move is read in every sector it acts in that
the ensemble of the cell reaches: the worm moves once the OpenClose of the cell has opened a worm, and a move of both
sectors in Z and, where the cell has an OpenClose, in G. The lifted `EventChainDisplace` has no log ratio: it takes sweeps, and
its counter shows that it acted (level ii).
"""
function step_cell!(I, A, E, V, mv)
    # an exchange needs partners within reach, so its system starts with the worldlines close together
    s = mv.name in ("Permute", "Swap") ? system(I, A, E, V; initial_extent = 1.0) : system(I, A, E, V)
    moves = step_moves(mv, E)
    move, oc = last(moves), first(moves)
    if move isa EventChainDisplace
        for _ in 1:40
            attempts(move) > 0 && break
            thermalise!(s, moves; steps = 10)
        end
        @test attempts(move) > 0
    else
        zero = any(row -> all(matches(p, n) for (p, n) in zip(row.cell, (I.name, V, A.name, E.name, mv.name))), ZERO_WEIGHT_CELLS)
        # G is reached through the OpenClose of the cell (a move of G alone opens its worm as before)
        reach_g = oc isa OpenClose || !is_applicable(move, Sector.Z)
        sectors = filter(t -> is_applicable(move, t) && (t == Sector.Z || reach_g), (Sector.Z, Sector.G))
        for target in sectors
            @test to_sector_by!(s, oc, target)
            checked = possible = 0
            for _ in 1:400
                checked >= 3 && break
                plan = propose!(move, s, Solo(s))
                # a worm move that finds no partner at this worm takes another worm
                is_possible(plan) || (target == Sector.G && to_sector_by!(s, oc, Sector.Z) && open_worm!(s, oc); continue)
                possible += 1
                logw = log_ratios(move, s, plan).target
                if isfinite(logw)
                    lw0 = log_weight(s; sector_weight = CELL_SECTOR_WEIGHT)
                    accept!(move, s, plan)
                    @test logw ≈ log_weight(s; sector_weight = CELL_SECTOR_WEIGHT) - lw0 atol = 1.0e-9 * max(1.0, abs(lw0)) rtol = 1.0e-9
                    checked += 1
                else
                    reject!(move, s, plan)
                end
                sector(s) == target || to_sector_by!(s, oc, target)
            end
            @test zero ? checked == 0 && possible > 0 : checked > 0
            zero || checked > 0 || @info "no proposal of finite weight" I.name V A.name E.name mv.name target
        end
    end
    @test check_invariants(s)
    return nothing
end

"""
    test_move_steps(interactions)

Levels (ii) and (iii) of the moves on the cells of the live design whose interaction is in `interactions`. Level (i),
the outcome at the boundary, is read on the whole product by `boundary_product`.
"""
function test_move_steps(interactions)
    stepped = 0
    for (iname, V, aname, ename, mname) in design_keys()
        iname in interactions || continue
        step_cell!(by_name(INTERACTIONS, iname), by_name(ACTIONS, aname), by_name(ENSEMBLES, ename), V, by_name(MOVES, mname))
        stepped += 1
    end
    return stepped
end

# ---- executors ----------------------------------------------------------------------------

using PathIntegralMonteCarlo: replica_moves, copy_configuration!, BinningAccumulator, pool!, generator, uniform

# The executors that run in a test process. `DistributedEx` and `MPIEx` need worker processes and a launcher, so
# they are named in `EXECUTORS_NOT_RUN` with the issue that owns running them in the matrix.
const EXECUTORS = (
    (name = "SerialEx", make = SerialEx, host = true),
    (name = "ThreadedEx", make = ThreadedEx, host = true),
    (name = "KernelEx (HostLoop)", make = () -> KernelEx(HostLoop()), host = true),
    (name = "KernelEx (CPU, 1 lane)", make = () -> KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 1), host = false),
    (name = "KernelEx (CPU, 4 lanes)", make = () -> KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 4), host = false),
    (name = "CheckerboardEx (HostLoop)", make = () -> CheckerboardEx(HostLoop()), host = true),
    (name = "CheckerboardEx (HostLoop, Permute)", make = () -> CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2), host = true),
)

const EXECUTORS_NOT_RUN = (
    (name = "DistributedEx", issue = 322, why = "needs worker processes: system/replicas_distributed.jl runs it on one system"),
    (name = "MPIEx", issue = 322, why = "needs an MPI launcher: system/mpi_ext.jl runs it on one system"),
)

# The sets of moves of an executor cell.
const MOVESETS = (
    (name = "canonical", make = s -> (Displace(0.5), Reshape(3), Permute(3))),
    (name = "multi-try", make = s -> (MultiTryDisplace(0.5; trials = 3), Reshape(3))),
    (name = "event chain", make = s -> (EventChainDisplace(0.5), Reshape(3))),
    (name = "worm", make = s -> worm_moves(s)),
    (name = "checkerboard", make = s -> (Displace(0.5), Reshape(2))),
)

# The systems of the executor cells: (interaction, potential, action, ensemble), chosen so that every action and
# both ensembles occur and that the finite-range and the unbounded-range interactions both do.
const EXECUTOR_SYSTEMS = (
    ("NoInteraction", "NoPotential", "Primitive", "GrandCanonical"),
    ("HarmonicInteraction", "HarmonicTrap", "TakahashiImada", "Canonical"),
    ("ContactInteraction", "NoPotential", "Primitive", "Canonical"),
    ("ContactInteraction", "NoPotential", "Chin", "GrandCanonical"),
    ("LiebLinigerInteraction", "NoPotential", "Primitive", "Canonical"),
    ("InteractionSum (contact + tabulated)", "NoPotential", "Primitive", "Canonical"),
)

# A grand-canonical system needs OpenClose among its moves.
function moveset_moves(ms, s, ensemble)
    moves = ms.make(s)
    return ensemble == "GrandCanonical" && !any(m -> m isa OpenClose, moves) ? (OpenClose(3; sector_weight = 0.8), moves...) : moves
end

executor_system(key; N = 4, seed = 5, kwargs...) =
    system(by_name(INTERACTIONS, key[1]), by_name(ACTIONS, key[3]), by_name(ENSEMBLES, key[4]), key[2]; N, seed, kwargs...)

# ---- level (ii) of the observables -------------------------------------------------------

# What an observable sees of an interaction is its class: no interaction, a smooth pair potential of infinite range, a
# finite-range pair table, an exact propagator in one dimension, a long-range Ewald sum. The covering design holds the
# pairs of an observable and a class; the member of the class that a cell takes rotates with the observable, so that
# every member is in cells, and the witnesses hold the members that a row of the table names.
const INTERACTION_CLASSES = (
    free = ("NoInteraction",),
    smooth = ("HarmonicInteraction", "ScaledInteraction"),
    table = (
        "ContactInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)",
        "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (Aziz, tail)", "PairPotentialInteraction (HardCore)",
        "AnisotropicPairInteraction (2D)", "AnisotropicPairInteraction (3D)", "InteractionSum (contact + tabulated)",
    ),
    propagator = ("LiebLinigerInteraction", "HardRodInteraction", "InverseSquareInteraction"),
    ewald = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)"),
)

# The systems that the package builds: the construction refusals are those of `DECLARED_MOVES` with `move = "*"`.
function constructible()
    return Set(
        (i, v, a, e) for (i, v) in SYSTEMS for a in map(x -> x.name, ACTIONS) for e in map(x -> x.name, ENSEMBLES)
            if (row = declared_row(DECLARED_MOVES, (i, v, a, e, "*"))) === nothing || DECLARED_MOVES[row].cell[5] != "*"
    )
end

observable_key(o, i, v, a, e) = (OBSERVABLES[o].name, i, v, ACTIONS[a].name, ENSEMBLES[e].name)

const OBSERVABLE_CELLS = Ref{Vector{NTuple{5, String}}}()
function observable_cells()
    isassigned(OBSERVABLE_CELLS) && return OBSERVABLE_CELLS[]
    built = constructible()
    stepped = Set(k[1:4] for k in design_keys())
    classes = collect(values(INTERACTION_CLASSES))
    # the members of a class that a cell can take, those of a system that a move cell steps first (its compile is paid)
    function members(o, c, v, a, e)
        V, A, E = POTENTIALS[v].name, ACTIONS[a].name, ENSEMBLES[e].name
        m = [i for i in classes[c] if applies(OBSERVABLES[o], i) && (i, V) in SYSTEM_SET && (i, V, A, E) in built && declared_row(DECLARED_OBSERVABLES, observable_key(o, i, V, a, e)) === nothing]
        shared = filter(i -> (i, V, A, E) in stepped, m)
        return isempty(shared) ? m : shared
    end
    cover = pairwise_cover(
        length(OBSERVABLES), length(classes), length(POTENTIALS), length(ACTIONS), length(ENSEMBLES);
        allowed = t -> !isempty(members(t...)),
    )
    keys = Set{NTuple{5, String}}()
    for t in cover
        m = members(t...)
        push!(keys, observable_key(t[1], m[mod1(t[1] + t[3] + t[4] + t[5], length(m))], POTENTIALS[t[3]].name, t[4], t[5]))
    end
    # every interaction is in a cell with its own free-space or trapped system, at the first action that it can take
    for I in INTERACTIONS
        any(k -> k[2] == I.name, keys) && continue
        A = first(A.name for A in ACTIONS if (I.name, I.V, A.name, ENSEMBLES[1].name) in built)
        push!(keys, (OBSERVABLES[1].name, I.name, I.V, A, ENSEMBLES[1].name))
    end
    OBSERVABLE_CELLS[] = sort!(collect(keys))
    return OBSERVABLE_CELLS[]
end

# Every cell samples its observable without a chain: `observe!` on the configuration of a fresh system, counted (level
# ii) and finite where it is an estimate. An estimator of the G sector also observes with a worm open, which the
# OpenClose of its moves opens.
const G_SECTOR_ESTIMATORS = (GreensFunction, OneBodyDensityMatrix, CondensateFraction, RegionDensityMatrix)
function observe_cell!(s, o, moves)
    gsector = any(T -> o isa T, G_SECTOR_ESTIMATORS)
    for _ in 1:2
        observe!(o, s)
    end
    if gsector
        @test open_worm!(s, only(filter(m -> m isa OpenClose, moves)))
        for _ in 1:2
            observe!(o, s)
        end
    end
    @test sample_count(o) > 0
    if hasmethod(estimate, Tuple{typeof(o)}) && !gsector
        @test all(isfinite, estimate(o).mean)
    end
    return nothing
end

"""
    test_observable_cells(interactions)

Level (ii) of the observables on the cells of `observable_cells()` whose interaction is in `interactions`: each
samples. Level (i), the outcome at the boundary, is read on the whole product by `boundary_product`.
"""
function test_observable_cells(interactions)
    cells = filter(key -> key[2] in interactions, observable_cells())
    for (oname, iname, V, aname, ename) in cells
        s = system(by_name(INTERACTIONS, iname), by_name(ACTIONS, aname), by_name(ENSEMBLES, ename), V)
        I, E = by_name(INTERACTIONS, iname), by_name(ENSEMBLES, ename)
        moves = cell_worm_moves()
        observe_cell!(s, by_name(OBSERVABLES, oname).make(s, moves, cell_context(I, E, V)), moves)
    end
    return length(cells)
end

# The cells of an executor: (executor, interaction, potential, action, ensemble, moveset). A row with `skip` names cells
# that are not run, for the reason of its `why`; every other row is a refusal at the boundary, as in `DECLARED_MOVES`.
const CHECKERBOARDS = ("CheckerboardEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)")
const KERNEL_CPU = ("KernelEx (CPU, 1 lane)", "KernelEx (CPU, 4 lanes)")
const DECLARED_EXECUTORS = (
    (cell = ("CheckerboardEx (HostLoop)", "*", "*", "*", "*", "canonical"), message = "Permute move exactly when", why = physical("the executor without permute sweeps runs no Permute")),
    (cell = ("CheckerboardEx (HostLoop, Permute)", "*", "*", "*", "*", ("checkerboard", "worm", "multi-try", "event chain")), message = "Permute move exactly when", why = physical("the executor with permute sweeps runs the Permute that the tuple holds")),
    (cell = (CHECKERBOARDS, ("LiebLinigerInteraction", "HarmonicInteraction"), "*", "*", "*", "*"), message = "requires a finite-range interaction", why = physical("the decomposition into cells needs an interaction that vanishes beyond a cutoff")),
)

# The host executors, in the order of the covering design, and the cells of the product that they are run on.
const HOST_EXECUTORS = map(e -> e.name, filter(e -> e.host, collect(EXECUTORS)))
const EXECUTOR_UNIVERSE = [(e, key..., ms.name) for e in HOST_EXECUTORS for key in EXECUTOR_SYSTEMS for ms in MOVESETS]

# The cells that the host executors run: a pairwise cover of executor × set of moves × system, the witnesses of the rows of
# `DECLARED_EXECUTORS`, and the twin of every `SerialEx` cell on `ThreadedEx` (and the other way round), the two
# being one chain to the bit.
const EXECUTOR_CELLS = Ref{Vector{NTuple{6, String}}}()
function executor_cells()
    isassigned(EXECUTOR_CELLS) && return EXECUTOR_CELLS[]
    cover = pairwise_cover(length(HOST_EXECUTORS), length(MOVESETS), length(EXECUTOR_SYSTEMS))
    keys = Set{NTuple{6, String}}((HOST_EXECUTORS[t[1]], EXECUTOR_SYSTEMS[t[3]]..., MOVESETS[t[2]].name) for t in cover)
    union!(keys, row_witnesses(DECLARED_EXECUTORS, EXECUTOR_UNIVERSE))
    for k in collect(keys)
        k[1] == "SerialEx" && push!(keys, ("ThreadedEx", k[2:end]...))
        k[1] == "ThreadedEx" && push!(keys, ("SerialEx", k[2:end]...))
    end
    EXECUTOR_CELLS[] = sort!(collect(keys))
    return EXECUTOR_CELLS[]
end

# The cells of the device files: each is a system with a set of moves whose kernels compile on the CPU backend.
const KERNEL_CELLS = (
    (EXECUTOR_SYSTEMS[2], "canonical"),
    (EXECUTOR_SYSTEMS[1], "worm"),
    (EXECUTOR_SYSTEMS[2], "event chain"),
    (EXECUTOR_SYSTEMS[3], "event chain"),
)

# A system of an executor cell, run by the executor `ex`. Returns the replicas and the energy observable.
function executor_cell(ex, key, ms; steps = 200)
    s = executor_system(key)
    moves = moveset_moves(ms, s, key[4])
    e = ex.make()
    r = Replicas(s, moves; count = 2, executor = e)
    start = copy(vec(positions(r[1])))
    thermalise!(r; steps, executor = e)
    E, N = ThermodynamicEnergy(s), ParticleNumber(s)
    measure!(r, (E, N); steps, every = 4, executor = e)
    return r, (E, N), start
end

# Level (ii) of an executor cell: the replicas hold a configuration that the run changed, every move that acts in the
# executor attempted, and the samples of the observable were pooled.
function check_executor_run(ex, r, (E, N), start, ms, ensemble)
    @test check_invariants(r)
    @test vec(positions(r[1])) != start
    # a closed system is sampled at every sample time of every replica; one that can open a worm (a grand canonical
    # ensemble, or the open-close move) in the closed sector only, which a short chain may not visit at all
    partial = ensemble == "GrandCanonical" || ms.name == "worm"
    for o in (E, N)
        @test sample_count(o) <= 2 * 50
        partial || @test sample_count(o) == 2 * 50
    end
    # every move counts its attempts, also on the checkerboard, whose passes count in the moves they stand for
    for m in replica_moves(r, 1)
        @test attempts(m) > 0
    end
    return nothing
end

"""
    test_executor_cells(cells)

Level (i) and (ii) of the executor cells `cells` (executor, interaction, potential, action, ensemble, set of moves): each is
refused as `DECLARED_EXECUTORS` says or runs, and a run changes the configuration, pools its samples and shows
its moves attempted. Returns the values of the energy of the cells that ran, for the comparisons of level (iii).
"""
function test_executor_cells(cells)
    energies = Dict{Tuple{String, NTuple{4, String}, String}, Tuple{Float64, Vector{Float64}}}()
    used = Set{Int}()
    ran = 0
    for cell in cells
        exname, key, msname = cell[1], NTuple{4, String}(cell[2:5]), cell[6]
        ex, ms = by_name(EXECUTORS, exname), by_name(MOVESETS, msname)
        k = declared_row(DECLARED_EXECUTORS, cell)
        k === nothing || push!(used, k)
        if k !== nothing && get(DECLARED_EXECUTORS[k], :skip, false)
            continue
        end
        local r, E, start
        result = outcome(() -> ((r, E, start) = executor_cell(ex, key, ms)))
        check_outcome(DECLARED_EXECUTORS, cell, result)
        if result === nothing
            check_executor_run(ex, r, E, start, ms, key[4])
            energies[(exname, key, ms.name)] = (sample_count(E[1]) >= 2 ? estimate(E[1]).mean : NaN, copy(vec(positions(r[1]))))
            ran += 1
        end
    end
    return (; energies, used, ran)
end

# The link reading of a sum under `CheckerboardEx` (#396): two worldlines that are close by minimum image at every
# slice while their relative coordinate goes once round the box on the link 1 → 2 (a moves +5.9 and b -5.9 along x in a
# box of 12). The exact term reads that link jointly and the pair-potential term at its two minimum-image ends, so a fold
# that hands every term the joint reading changes the energy. In the second configuration the pair leaves the cutoff
# at slice 5 and returns at slice 6, where the energy of a pair-potential term read at both ends of a link would lose a
# half. In the third the two worldlines are one exchange cycle, so the fold reads the link M → 1 through the permutation. The checkerboard energy of a configuration is compared with ThermodynamicEnergy of the host on the same one;
# the moves of the checkerboard pass act between the two samples, which is why the host reads every configuration.
const SUM_LINK_CONFIGURATIONS = (
    (a = [0.0, 5.9, 4.4, 2.9, 1.5, 0.1], b = [0.5, -5.4, 4.9, 3.4, 2.0, 0.6], next = [1, 2]),
    (a = [0.0, 5.9, 4.4, 2.9, 1.5, 0.1], b = [0.5, -5.4, -4.0, -2.6, -1.2, 0.4], next = [1, 2]),
    # the two worldlines exchanged: the link M → 1 of each particle ends on the other
    (a = [0.0, 5.9, 4.4, 2.9, 1.5, 1.2], b = [0.5, -5.4, 4.9, 3.4, 2.0, 0.6], next = [2, 1]),
)
#
# The same comparison holds for the centroid virial, whose fold reads every term of the sum in its own form
# (`centroid_pair_virial`), on the checkerboard and in the workgroup kernel of the KernelAbstractions CPU backend, and
# under Chin, whose slice weight cⱼ multiplies the pair-potential term alone. The contact table of the member reaches
# 2.4, so that the link of the second configuration lies inside both ranges. Returns the pairs (executor, host).
function sum_link_values(ex, O; action = "Primitive")
    key = ("InteractionSum (contact + tabulated)", "NoPotential", action, "Canonical")
    out = NTuple{2, Float64}[]
    for conf in SUM_LINK_CONFIGURATIONS
        s = executor_system(key; N = 2)
        r = Replicas(s, (Displace(0.3), Reshape(2)); count = 1, executor = ex)
        x = zeros(2, M_CELL, 2)
        x[1, :, 1] .= conf.a
        x[1, :, 2] .= conf.b
        copy_configuration!(r[1], x, conf.next)
        E = O(r[1])
        host = 0.0
        for _ in 1:2
            measure!(r, (E,); steps = 1, every = 1, executor = ex)
            H = O(r[1])
            observe!(H, r[1])
            observe!(H, r[1])
            host += estimate(H).mean / 2
        end
        push!(out, (estimate(E).mean, host))
    end
    return out
end

# the bead passes of the checkerboard alone, so that the two worldlines keep their arrangement between the samples
checkerboard_beads() = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 0, permute_sweeps = 0)

# ---- observables on the executors -----------------------------------------------------------

# The observable axis on the executors: every pair of an executor and an observable (the full product of the two axes,
# 6 × 33 with an observable of the user's own), each on the first system of `OBSERVABLE_EXECUTOR_SYSTEMS` whose observable constructor accepts it (the
# sum in a trap for most, a pair potential alone in a free box for the winding, the pressure and the specific heat, the
# grand canonical ensemble with the worm for the estimators of the number and of the G sector). The observables of one
# executor and one system are measured together, so that a system and an executor compile once, and the order of the
# systems leaves three of them, the cost of the axis being one compile per system and executor; a declared refusal is
# called alone. The checkerboard with the permute sweeps stands for both checkerboards: the two take their samples
# through one code path, and the one with the sweeps also samples exchanged worldlines. `CHAINS_PER_CELL` replicas run
# as chains of one batch, each in a configuration of its own; the grand canonical replicas are thermalised first, so
# that their sector weights differ and their worms open and close. Each of `SAMPLES_PER_CELL` calls of `measure!`
# takes one sample, at its end, of the configuration that it leaves in the replicas, and then `measure!` with `SerialEx`
# observes each replica in that configuration (`host_sample!`) into observables of its own, which are pooled at the
# end: the two means are equal to rounding (`OBSERVABLE_EXECUTOR_RTOL`), the same samples of the same chains taken by
# another code path. No statistics enter.
const OBSERVABLE_EXECUTOR_SYSTEMS = (
    ("InteractionSum (contact + tabulated)", "HarmonicTrap", "Primitive", "Canonical"),
    ("PrimitivePairInteraction (Tabulated)", "NoPotential", "Primitive", "Canonical"),
    ("NoInteraction", "NoPotential", "Primitive", "GrandCanonical"),
)
# the box of a system of the observable axis: that of its member, wider for the pair potential alone, so that the
# checkerboard holds four cells of its cutoff
observable_executor_system(key) = key[1] == "PrimitivePairInteraction (Tabulated)" ? executor_system(key; cell = Box(Periodic(12.0); dim = 3)) : executor_system(key)
const OBSERVABLE_EXECUTOR_RTOL = 1.0e-10
const SAMPLES_PER_CELL = 8
const CHAINS_PER_CELL = 2
# the observables that only the grand canonical system of the axis accepts
const GRAND_CANONICAL_ESTIMATORS = (
    "Compressibility", "CanonicalFreeEnergy", "CanonicalProjection (energy)", "CanonicalProjection (cycles)", "CanonicalProjection (centroid virial)",
    "GreensFunction (shells)", "GreensFunction (grid)", "OneBodyDensityMatrix", "CondensateFraction",
    "RegionDensityMatrix (cells)", "RegionDensityMatrix (shells)", "FreeEnergyDerivative (chemical potential)", "ParameterDerivative (chemical potential)",
)

# The cells (executor, observable) that are refused or not compared, as in `DECLARED_MOVES`; a row with `skip` is not run.
const DECLARED_OBSERVABLE_EXECUTORS = (
    (cell = ("*", "RegionDensityMatrix (oscillator)"), skip = true, message = "", why = physical("the oscillator basis requires a three-dimensional worm system, whereas the worm system of OBSERVABLE_EXECUTOR_SYSTEMS is two-dimensional and the three-dimensional system has no OpenClose move; its executor path is the host-copy path shared with RegionDensityMatrix (shells)")),
    (cell = ("*", "TimeSeries"), message = "cannot be shared across Replicas", why = physical("a TimeSeries streams samples sequentially to one caller-supplied IO handle; measure each system or Tempering rung into its own TimeSeries")),
    (cell = ("*", "MixedEnergy"), skip = true, message = "", why = physical("MixedEnergy requires an OpenTime system, whereas OBSERVABLE_EXECUTOR_SYSTEMS are PeriodicTime; its executor paths are covered by test/system/pigs.jl and test/quality/inference.jl")),
)

# An observable of the user's own, a method of the public `observe!` that pushes the sum of the squared coordinates of
# the beads: the witness that every executor runs an observable outside the package, read from the configuration so
# that the comparison with the host reads it too. It is on the observable axis of the executors alone;
# `system/matrix_axes.jl` reads the exported observables.
struct UserObservable{A}
    acc::A
end
# It draws, as an observable may, from the generator it is handed.
PathIntegralMonteCarlo.observe!(o::UserObservable, s::System) = (push!(o.acc, sum(abs2, positions(s)) + uniform(generator(s))); nothing)
PathIntegralMonteCarlo.estimate(o::UserObservable) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::UserObservable) = length(o.acc)
# On the executors the shells cover most of the box of the grand canonical system (L = 6) in two parts, so that the
# open worm of every chain adds to the matrix, regrown with the observer stream of its chain, with the sector weight
# of its own replica.
const ON_EXECUTORS = (
    (name = "RegionDensityMatrix (shells)", make = (s, m, c) -> RegionDensityMatrix(s, m, [Shell(zeros(c.dim); rmax = 1.5), Shell(zeros(c.dim); rmin = 1.5, rmax = 3.0)])),
)
on_executors(O) = (k = findfirst(W -> W.name == O.name, ON_EXECUTORS); k === nothing ? O : ON_EXECUTORS[k])
const EXECUTOR_OBSERVABLES = (map(on_executors, OBSERVABLES)..., (name = "UserObservable", make = (s, m, c) -> UserObservable(BinningAccumulator())))

# The moves of an executor on a system of the observable axis, with the moves that the system or the executor requires.
# The worm opens one link, so that the estimators that read the ends of a worm one link apart (the regions) sample it.
function observable_executor_moves(exname, key)
    if key[4] == "GrandCanonical"
        exname in CHECKERBOARDS || return (Displace(0.5), OpenClose(1; sector_weight = 0.8))
        return exname == "CheckerboardEx (HostLoop, Permute)" ?
            (Displace(0.5), Reshape(2), Permute(2), OpenClose(1; sector_weight = 0.8, weight = 3.0)) :
            (Displace(0.5), Reshape(2), OpenClose(1; sector_weight = 0.8, weight = 2.0))
    end
    exname in CHECKERBOARDS || return (Displace(0.5),)
    return exname == "CheckerboardEx (HostLoop, Permute)" ? (Displace(0.5), Reshape(2), Permute(2)) : (Displace(0.5), Reshape(2))
end

# The moves with which `SerialEx` observes replica `i` of `r` as it is: a displacement too small to change a coordinate
# (the configuration stays fixed to the bit) and an OpenClose with the sector weight of the replica at a selection
# weight too small to be drawn.
const FROZEN = 1.0e-300
function host_moves(r, i, key)
    key[4] == "GrandCanonical" || return (Displace(FROZEN),)
    oc = only(filter(m -> m isa OpenClose, replica_moves(r, i)))
    return (Displace(FROZEN), OpenClose(1; sector_weight = sector_weight(oc), weight = FROZEN))
end
host_sample!(r, i, key, moves, observables) = measure!(r[i], moves, observables; steps = 1, every = 1)

# The mean of an observable, flattened: that of its estimate where it has one, of its distribution otherwise; the
# message of the refusal when it has none (too few samples). The errors are not compared: the executor pools the
# samples of every call as a part of its own, the host holds them as one series.
flat_values!(out, x::Number) = push!(out, Float64(x))
flat_values!(out, x::Union{Tuple, NamedTuple, AbstractArray}) = (foreach(y -> flat_values!(out, y), x); out)
flat_values!(out, x) = out
function estimate_values(o)
    read = hasmethod(estimate, Tuple{typeof(o)}) ? estimate : distribution
    local e
    result = outcome(() -> (e = read(o)))
    result === nothing || return result
    return flat_values!(Float64[], e isa NamedTuple && haskey(e, :mean) ? e.mean : e)
end
same_values(a::AbstractString, b::AbstractString) = a == b
same_values(a::Vector{Float64}, b::Vector{Float64}) =
    length(a) == length(b) && all(((x, y),) -> isequal(x, y) || isapprox(x, y; rtol = OBSERVABLE_EXECUTOR_RTOL, atol = 1.0e-12), zip(a, b))
same_values(a, b) = false

# `SAMPLES_PER_CELL` calls of `measure!` with the observables `names` on the system `key` and the executor `exname`,
# each taking one sample at its end; with `compare`, `SerialEx` observes each replica after each call and the estimates
# are compared. Returns the outcome of the calls.
function run_observable_executor(exname, key, names; compare = true)
    ex = by_name(EXECUTORS, exname).make()
    s = observable_executor_system(key)
    moves = observable_executor_moves(exname, key)
    c = cell_context(by_name(INTERACTIONS, key[1]), by_name(ENSEMBLES, key[4]), key[2])
    make = n -> by_name(EXECUTOR_OBSERVABLES, n).make
    r = Replicas(s, moves; count = CHAINS_PER_CELL, executor = ex)
    key[4] == "GrandCanonical" && thermalise!(r; steps = 200, executor = SerialEx())
    obs = Tuple(make(n)(r[1], moves, c) for n in names)
    hmoves = [host_moves(r, i, key) for i in 1:CHAINS_PER_CELL]
    host = [Tuple(make(n)(r[i], hmoves[i], c) for n in names) for i in 1:CHAINS_PER_CELL]
    steps = exname in CHECKERBOARDS ? 1 : 2
    opened = 0
    unmoved = true
    for _ in 1:SAMPLES_PER_CELL
        # the twin makes the same moves with an observable that draws nothing: the chains are those of `r`, whatever
        # it measures, and their observer counters those of its sample time, at which SerialEx observes each chain
        twin = deepcopy(r)
        result = outcome(() -> measure!(r, obs; steps, every = steps, executor = ex))
        result === nothing || return result
        measure!(twin, (ThermodynamicEnergy(twin[1]),); steps, every = steps, executor = ex)
        for i in 1:CHAINS_PER_CELL
            unmoved &= positions(twin[i]) == positions(r[i])
            opened += sector(r[i]) == Sector.G
            host_sample!(twin, i, key, hmoves[i], host[i])
        end
    end
    @test unmoved
    compare || return nothing
    # the chains differ, and in the grand canonical ensemble a worm was open at a sample and the sector weights differ
    @test positions(r[1]) != positions(r[2])
    if key[4] == "GrandCanonical"
        @test opened > 0
        @test sector_weight(hmoves[1][2]) != sector_weight(hmoves[2][2])
    end
    foreach(i -> foreach(pool!, host[1], host[i]), 2:CHAINS_PER_CELL)
    for (n, o, h) in zip(names, obs, host[1])
        @test sample_count(o) == sample_count(h)
        a, b = estimate_values(o), estimate_values(h)
        # the regions read the open worms of the chains, each with the sector weight of its own replica
        opened > 0 && startswith(n, "RegionDensityMatrix") && @test a isa Vector && any(!iszero, a)
        same = same_values(a, b)
        @test same
        same || @info "observable on an executor differs from the host" exname key n a b
    end
    return nothing
end

# The rows of `DECLARED_OBSERVABLE_EXECUTORS` that a cell of the executors `executors` matches: each is met when they run.
observable_executor_rows(executors) =
    Set(k for (k, row) in enumerate(DECLARED_OBSERVABLE_EXECUTORS) for e in executors for O in EXECUTOR_OBSERVABLES if declared_row(DECLARED_OBSERVABLE_EXECUTORS, (e, O.name)) == k)

"""
    test_observable_executors(executors)

The observable axis on the executors `executors`: every observable is refused as `DECLARED_OBSERVABLE_EXECUTORS` says,
or its estimate equals the host's on the same configurations. Returns the indices of the rows met.
"""
function test_observable_executors(executors; systems = OBSERVABLE_EXECUTOR_SYSTEMS)
    used = Set{Int}()
    for exname in executors
        groups = Dict{NTuple{4, String}, Vector{String}}()
        for O in EXECUTOR_OBSERVABLES
            cell = (exname, O.name)
            k = declared_row(DECLARED_OBSERVABLE_EXECUTORS, cell)
            k === nothing || push!(used, k)
            k !== nothing && get(DECLARED_OBSERVABLE_EXECUTORS[k], :skip, false) && continue
            # the first system whose observable constructor accepts the observable
            key = nothing
            for sk in OBSERVABLE_EXECUTOR_SYSTEMS
                s = observable_executor_system(sk)
                moves = observable_executor_moves(exname, sk)
                c = cell_context(by_name(INTERACTIONS, sk[1]), by_name(ENSEMBLES, sk[4]), sk[2])
                outcome(() -> O.make(s, moves, c)) === nothing && (key = sk; break)
            end
            @test key !== nothing
            key === nothing && (@info "no system of the observable axis accepts" O.name; continue)
            key in systems || continue
            if k === nothing
                push!(get!(groups, key, String[]), O.name)
            else
                check_outcome(DECLARED_OBSERVABLE_EXECUTORS, cell, run_observable_executor(exname, key, (O.name,); compare = false))
            end
        end
        for (key, names) in groups
            result = run_observable_executor(exname, key, Tuple(names))
            result === nothing && continue
            # an undeclared refusal of the group: each observable alone names the one refused
            for n in names
                check_outcome(DECLARED_OBSERVABLE_EXECUTORS, (exname, n), run_observable_executor(exname, key, (n,); compare = false))
            end
        end
    end
    return used
end

# ---- run-level machinery ----------------------------------------------------------------------

# The cells of a run-level driver: (driver, executor, interaction, potential, action, ensemble). A driver runs the
# systems of its ladder, schedule or batch: `Tempering` on two systems that differ in β, `Tempering (adaptive)` on a
# ladder of three rungs built from a rung constructor whose interior point `thermalise!` adapts, `TemperingBatch` on a
# batch of two ladders, `anneal!` on four replicas.
const RUNLEVEL = (
    (name = "Tempering", executors = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)")),
    (name = "Tempering (adaptive)", executors = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)")),
    (name = "TemperingBatch", executors = ("KernelEx (HostLoop)",)),
    (name = "anneal!", executors = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)")),
)

const RUNLEVEL_SYSTEMS = EXECUTOR_SYSTEMS[[1, 2, 3, 5]]

const DECLARED_RUNLEVEL = (
    (cell = ("*", "CheckerboardEx (HostLoop)", ("LiebLinigerInteraction", "HarmonicInteraction"), "*", "*", "*"), message = "requires a finite-range interaction", why = physical("the decomposition into cells needs an interaction that vanishes beyond a cutoff")),
)

function runlevel_cell(driver, exname, key)
    ex = by_name(EXECUTORS, exname).make()
    I, A, E = by_name(INTERACTIONS, key[1]), by_name(ACTIONS, key[3]), by_name(ENSEMBLES, key[4])
    sa = system(I, A, E, key[2]; N = 4, seed = 1)
    β2 = 1.3 * I.β
    # the second system holds the configuration setup of the first at another β
    sb = system(I, A, E, key[2]; N = 4, seed = 2, β = β2)
    is_cb = exname in CHECKERBOARDS
    cb_moves = exname == "CheckerboardEx (HostLoop)"
    if driver == "Tempering"
        moves = E.name == "GrandCanonical" ? worm_moves(sa) : (cb_moves ? (Displace(0.5), Reshape(3)) : canonical_moves(sa))
        t = Tempering([sa, sb], moves)
        thermalise!(t; steps = is_cb ? 8 : 40, swap_every = is_cb ? 4 : 10, executor = ex)
        @test check_invariants(sa) && check_invariants(sb)
        return swap_rates(t)
    elseif driver == "Tempering (adaptive)"
        moves = E.name == "GrandCanonical" ? worm_moves(sa) : (cb_moves ? (Displace(0.5), Reshape(3)) : canonical_moves(sa))
        build = (β, seed) -> system(I, A, E, key[2]; N = 4, seed, β)
        t = Tempering(build, moves, [I.β, 1.15 * I.β, β2]; seed = 3)
        thermalise!(t; steps = is_cb ? 16 : 60, swap_every = is_cb ? 4 : 10, executor = ex, adapt = 1)
        @test all(i -> check_invariants(t[i]), eachindex(t))
        @test issorted(ladder_points(t)) && ladder_points(t)[[1, 3]] == [I.β, β2]
        # the checkpoint of the adapted ladder, read into a ladder built the same way, holds its points and rungs
        buf = IOBuffer()
        write_state(buf, t)
        t2 = Tempering(build, moves, [I.β, 1.15 * I.β, β2]; seed = 3)
        read_state!(seekstart(buf), t2)
        @test ladder_points(t2) == ladder_points(t) && all(i -> positions(t2[i]) == positions(t[i]), eachindex(t))
        return swap_rates(t)
    elseif driver == "TemperingBatch"
        moves = E.name == "GrandCanonical" ? worm_moves(sa) : canonical_moves(sa)
        build = (β, seed) -> system(I, A, E, key[2]; N = 4, seed, β)
        tb = TemperingBatch(build, moves, [I.β, β2]; ladders = 2, seed = 3)
        thermalise!(tb; steps = 40, swap_every = 10, executor = ex)
        @test all(c -> check_invariants(PathIntegralMonteCarlo.chain(tb, c)), 1:PathIntegralMonteCarlo.nchains(tb))
        buf = IOBuffer()
        write_state(buf, tb)
        tb2 = TemperingBatch(build, moves, [I.β, β2]; ladders = 2, seed = 3)
        read_state!(seekstart(buf), tb2)
        @test all(c -> positions(PathIntegralMonteCarlo.chain(tb2, c)) == positions(PathIntegralMonteCarlo.chain(tb, c)), 1:PathIntegralMonteCarlo.nchains(tb))
        return swap_rates(tb)
    end
    moves = E.name == "GrandCanonical" ? worm_moves(sa) : (Displace(0.5), Reshape(3))
    r = Replicas(sa, moves; count = 4, executor = ex)
    res = anneal!(r, [I.β, 1.1 * I.β, 1.2 * I.β]; steps_per_stage = is_cb ? 2 : 10, executor = ex, interaction = I.make())
    @test check_invariants(r)
    @test isfinite(res.log_Z_ratio)
    return res
end

function test_runlevel_cells(; drivers = map(d -> d.name, RUNLEVEL))
    used = Set{Int}()
    for d in RUNLEVEL, exname in d.executors, key in RUNLEVEL_SYSTEMS
        d.name in drivers || continue
        cell = (d.name, exname, key...)
        result = outcome(() -> runlevel_cell(d.name, exname, key))
        k = check_outcome(DECLARED_RUNLEVEL, cell, result)
        k === nothing || push!(used, k)
    end
    return used
end

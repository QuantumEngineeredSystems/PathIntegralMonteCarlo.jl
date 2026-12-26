# The composition matrix (#326, epic F): the axes of the package, built from the types it exports,
# the table of declared outcomes, and the covering design of the sampled levels. The files
# system/matrix_*.jl run it; docs/architecture/decisions/0142-composition-matrix.md states the design.
#
# An axis is a tuple of members. A member is a NamedTuple that carries a constructor and the data of a
# small system that holds it (`dim`, `L`, `β`, `λ`, `V`). The gate `system/matrix_axes.jl` takes every
# exported type of the package and requires it to be a member of an axis, a product of one (`PRODUCTS`),
# or listed in `NOT_AXIS` with its reason, so a new exported type fails it until it is covered.
#
# Three levels run on the axes. Level (i), `outcome`: a cell builds and takes a step, or the
# package throws an `ArgumentError` at the boundary, and the outcome equals the row of `DECLARED` that
# matches the cell. A refusal that no row declares fails, and so does a row whose cell now works.
# Level (ii): where a fast path or an executor is requested, a public counter shows that it ran. Level (iii):
# values (system/coverage_stationarity_*.jl, system/derivative_matrix_*.jl, system/matrix_executors_*.jl) on a pairwise covering design
# of the axes (`pairwise_cover`), not on the product.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: prepare_interaction, check_invariants, observe!, cloud_size, is_confining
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

# The external potentials. `dim` is the dimension of the member where it has one, 0 where any
# dimension serves; `L` the box in which the potential fits periodically.
const POTENTIALS = (
    (name = "NoPotential", make = NoPotential, dim = 0, L = 0.0),
    (name = "HarmonicTrap", make = () -> HarmonicTrap(1.0), dim = 0, L = 0.0),
    (name = "OpticalLattice", make = () -> OpticalLattice(2.0, lattice_angles(1)), dim = 2, L = 0.0),
    (name = "StandingWaves", make = () -> StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5), dim = 2, L = 6.0),
)

const AZIZ_RMAX = 3.0
const TABULATED_R = collect(range(0.4, 3.0; length = 40))
const TABULATED = () -> TabulatedPairPotential(TABULATED_R, 2.0 .* exp.(-3.0 .* TABULATED_R))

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
        name = "PairPotentialInteraction (Aziz)",
        make = () -> PairPotentialInteraction(AzizPotential(); rmax = AZIZ_RMAX, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce),
        dim = 3, V = "NoPotential", L = 9.0, β = 0.5, λ = 6.0596, cutoff = CutoffMode.ShiftedForce,
    ),
    (
        name = "PairPotentialInteraction (HardCore)",
        make = () -> PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.6, ngrid = 8, nangle = 4, cutoff = CutoffMode.Hard),
        dim = 3, V = "HarmonicTrap", L = 10.0, β = 1.0, λ = 0.5, cutoff = CutoffMode.Hard,
    ),
    (name = "EwaldCoulombInteraction", make = () -> EwaldCoulombInteraction(1.0; tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "EwaldDipolarInteraction", make = () -> EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
    (name = "EwaldDipolarInteraction (rcore 0)", make = () -> EwaldDipolarInteraction(0.5; tol = 1.0e-4), dim = 3, V = "NoPotential", L = 6.0, β = 1.0, λ = 0.5),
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
    (name = "Permute", make = () -> Permute(3)),
    (name = "OpenClose", make = () -> OpenClose(3; sector_weight = 0.8)),
    (name = "AdvanceRecede", make = () -> AdvanceRecede(2)),
    (name = "Swap", make = () -> Swap(3)),
)

# The observables, as constructors of `(s, moves)`, with the variants that change a code path: the momenta of the
# two momentum-resolved ones, the regions of the region density matrix and the parameter of the two derivatives.
# The estimators of the G sector take the moves.
const OBSERVABLES = (
    (name = "ThermodynamicEnergy", make = (s, m) -> ThermodynamicEnergy(s)),
    (name = "VirialEnergy", make = (s, m) -> VirialEnergy(s)),
    (name = "CentroidVirialEnergy", make = (s, m) -> CentroidVirialEnergy(s)),
    (name = "Pressure", make = (s, m) -> Pressure(s)),
    (name = "SpecificHeat", make = (s, m) -> SpecificHeat(s)),
    (name = "Density", make = (s, m) -> Density(s; nbins = 8)),
    (name = "PairDistance", make = (s, m) -> PairDistance(s; nbins = 8, rmax = 2.0)),
    (name = "PairCorrelation", make = (s, m) -> PairCorrelation(s; nbins = 8, rmax = 2.0)),
    (name = "StructureFactor", make = (s, m) -> StructureFactor(s; nmax = 1)),
    (name = "DensityITCF (shells)", make = (s, m) -> DensityITCF(s, MomentumShells(); nmax = 1)),
    (name = "DensityITCF (grid)", make = (s, m) -> DensityITCF(s, MomentumGrid(); nmax = 1)),
    (name = "PermutationCycles", make = (s, m) -> PermutationCycles(s)),
    (name = "WindingNumber", make = (s, m) -> WindingNumber(s; wmax = 2)),
    (name = "WindingSuperfluidFraction", make = (s, m) -> WindingSuperfluidFraction(s)),
    (name = "RotationalSuperfluidFraction", make = (s, m) -> RotationalSuperfluidFraction(s; rmax = 2.0)),
    (name = "ParticleNumber", make = (s, m) -> ParticleNumber(s)),
    (name = "Compressibility", make = (s, m) -> Compressibility(s)),
    (name = "GreensFunction (shells)", make = (s, m) -> GreensFunction(s, m, MomentumShells(); nmax = 1)),
    (name = "GreensFunction (grid)", make = (s, m) -> GreensFunction(s, m, MomentumGrid(); nmax = 1)),
    (name = "OneBodyDensityMatrix", make = (s, m) -> OneBodyDensityMatrix(s, m; nbins = 8, rmax = 2.0)),
    (name = "CondensateFraction", make = (s, m) -> CondensateFraction(s, m)),
    (name = "RegionDensityMatrix (cells)", make = (s, m) -> RegionDensityMatrix(s, m, Cells(4))),
    (name = "RegionDensityMatrix (shells)", make = (s, m) -> RegionDensityMatrix(s, m, [Shell(zeros(s.dim); rmax = 1.0)])),
    (name = "RegionDensityMatrix (oscillator)", make = (s, m) -> RegionDensityMatrix(s, m, OscillatorBasis(; length = 1.0, nmax = 2))),
    (name = "FreeEnergyDerivative (interaction)", make = (s, m) -> FreeEnergyDerivative(s; parameter = Parameter.Interaction)),
    (name = "FreeEnergyDerivative (potential)", make = (s, m) -> FreeEnergyDerivative(s; parameter = Parameter.Potential)),
    (name = "FreeEnergyDerivative (chemical potential)", make = (s, m) -> FreeEnergyDerivative(s; parameter = Parameter.ChemicalPotential)),
    (name = "ParameterDerivative (interaction)", make = (s, m) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)),
    (name = "ParameterDerivative (potential)", make = (s, m) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Potential)),
    (name = "ParameterDerivative (chemical potential)", make = (s, m) -> ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.ChemicalPotential)),
    (name = "ParameterDerivative (virial)", make = (s, m) -> ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Potential)),
    (name = "ParameterDerivative (centroid virial)", make = (s, m) -> ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction)),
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
const PREPARED = Dict{Tuple{String, Int, Float64, Float64}, Any}()

function system(I, A, E, V; seed = 17, N = N_CELL, cache_pairs = true, kwargs...)
    pot = by_name(POTENTIALS, V)
    dim = pot.dim > 0 ? pot.dim : I.dim
    V0 = pot.make()
    # a trap takes a box of 14 cloud sizes at least, so that the virial and area estimators apply
    L = pot.L > 0 ? pot.L : is_confining(V0) ? max(I.L, 14 * cloud_size(V0, I.λ, I.β)) : I.L
    U = get!(() -> prepare_interaction(I.make(), dim, I.β / M_CELL, I.λ, L), PREPARED, (I.name, dim, L, I.λ))
    return System(
        V0, U; N, M = M_CELL, β = I.β, L, dim, λ = I.λ,
        action = A.make(), ensemble = E.make(), seed, cache_pairs, kwargs...,
    )
end

# ---- declared outcomes ---------------------------------------------------------------------

# A row declares that the cells it matches are refused with `message` as a part of the `ArgumentError`
# at the boundary. A field of `cell` is a name, a tuple of names, a predicate on the name, or `"*"`. `kind` is
# `:debt` where the combination is physically valid and the package does not provide it, with the issue
# that owns it, and `:physical` where the quantity or the combination is not defined, with the reason.
# The rows are in the order of the checks of the package, so that the first row that matches a cell
# is the refusal the package makes first. A row that matches no cell, or whose cells do not all refuse, fails.
matches(pattern, name) = pattern == "*" || (pattern isa Function ? pattern(name) : pattern isa Tuple ? name in pattern : pattern == name)

declared_row(declared, key) = findfirst(row -> all(matches(p, n) for (p, n) in zip(row.cell, key)), declared)

debt(issue, reason) = (; kind = :debt, issue, reason)
physical(reason) = (; kind = :physical, issue = 0, reason)

# The cells of a move: (interaction, potential, action, ensemble, move).
const NOT_PRIMITIVE = !=("Primitive")
const EWALD = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)")
const DECLARED_MOVES = (
    (
        cell = ("EwaldDipolarInteraction", "*", ("TakahashiImada", "Chin"), "*", "*"), message = "jumps at the hard core",
        why = debt(324, "item 1: the fourth-order force terms of an anisotropic interaction with a core"),
    ),
    (
        cell = ("EwaldDipolarInteraction (rcore 0)", "*", "Chin", "*", "*"), message = "does not bound the attractive channel",
        why = debt(337, "an interaction with an unbounded attractive channel under an action that cannot normalise its weight"),
    ),
    (
        cell = ("*", "*", "*", "Canonical", ("AdvanceRecede", "Swap")), message = "no move acts in the current sector",
        why = physical("the worm moves act in the open sector, which a canonical chain never reaches"),
    ),
    (
        cell = ("*", !=("NoPotential"), "*", "*", "EventChainDisplace"), message = "requires NoPotential",
        why = debt(324, "item 6: EventChainDisplace for every external potential"),
    ),
    (
        cell = ("*", "*", NOT_PRIMITIVE, "*", "EventChainDisplace"), message = "requires Primitive() action",
        why = debt(324, "item 6: EventChainDisplace for every action"),
    ),
    (
        cell = (
            ("LiebLinigerInteraction", "InverseSquareInteraction", "PrimitivePairInteraction (Tabulated)", EWALD...), "*", "*", "*", "EventChainDisplace",
        ),
        message = "does not support interaction", why = debt(324, "item 6: the event rate of the exact propagators, tabulated primitive pair potentials and Ewald sums"),
    ),
)

# The cells of an observable: (observable, interaction, potential, action, ensemble).
const VIRIALS = ("VirialEnergy", "ParameterDerivative (virial)")
const CENTROIDS = ("CentroidVirialEnergy", "ParameterDerivative (centroid virial)")
const EXACT_PROPAGATORS = ("ContactInteraction", "HardRodInteraction", "InverseSquareInteraction", "LiebLinigerInteraction", "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)")
const ANISOTROPIC = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)")
const NOT_TRAP = !=("HarmonicTrap")
const DECLARED_OBSERVABLES = (
    # the ensemble and the external potential decide first
    (cell = (("Pressure", "SpecificHeat"), "*", "*", "*", "GrandCanonical"), message = "needs the canonical ensemble", why = physical("N fluctuates in the grand-canonical ensemble, where the derivative at fixed N is not defined")),
    (cell = ("Compressibility", "*", "*", "*", "Canonical"), message = "needs the grand-canonical ensemble", why = physical("the compressibility is the fluctuation of N")),
    (cell = (("FreeEnergyDerivative (chemical potential)", "ParameterDerivative (chemical potential)"), "*", "*", "*", "Canonical"), message = "requires the GrandCanonical ensemble", why = physical("a canonical system has no chemical potential")),
    (cell = (("FreeEnergyDerivative (interaction)", "ParameterDerivative (interaction)", "ParameterDerivative (centroid virial)"), "NoInteraction", "*", "*", "*"), message = "has no parameter to differentiate", why = physical("NoInteraction has no parameter")),
    (cell = (("FreeEnergyDerivative (potential)", "ParameterDerivative (potential)", "ParameterDerivative (virial)"), "*", "NoPotential", "*", "*"), message = "does not implement has_parameter_derivative", why = physical("NoPotential has no parameter")),
    (cell = (VIRIALS, "*", NOT_TRAP, "*", "*"), message = "needs a confining potential", why = physical("the virial rests on a density that vanishes at the box faces")),
    (cell = ("RotationalSuperfluidFraction", "*", NOT_TRAP, "*", "*"), message = "needs a confining potential", why = physical("the rotational superfluid fraction is defined about the centre of a trap")),
    (cell = (("WindingSuperfluidFraction", "CondensateFraction"), "*", "HarmonicTrap", "*", "*"), message = "(confining is true)", why = physical("winding and the zero-momentum mode need a periodic box free of a trap")),
    (cell = ("RotationalSuperfluidFraction", ("HardRodInteraction", "LiebLinigerInteraction"), "*", "*", "*"), message = "needs at least two dimensions", why = physical("a rotation needs two axes")),
    (cell = ("RegionDensityMatrix (oscillator)", ("ContactInteraction", "HardRodInteraction", "HarmonicInteraction", "InverseSquareInteraction", "LiebLinigerInteraction", "NoInteraction", "ScaledInteraction"), "*", "*", "*"), message = "requires a three-dimensional system", why = physical("the oscillator basis is three-dimensional")),
    (cell = ("Pressure", "*", !=("NoPotential"), "*", "Canonical"), message = "needs a box without an external potential", why = physical("the volume derivative at fixed external potential is not the pressure")),
    # the interaction decides next
    (cell = ("ParameterDerivative (centroid virial)", ("HardRodInteraction", "InverseSquareInteraction"), "*", "*", "*"), message = "is not supported for", why = debt(344, "the parameter derivative of the pair gradients is not derived")),
    (cell = ("ParameterDerivative (centroid virial)", "LiebLinigerInteraction", "*", "*", "*"), message = "is not supported for", why = debt(344, "LiebLinigerInteraction gradients")),
    (cell = (CENTROIDS, "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "needs a smooth primitive pair potential", why = physical("with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = (VIRIALS, "EwaldDipolarInteraction", "*", "Primitive", "*"), message = "has no pair virial", why = physical("with rcore > 0 the weight jumps at the core, a surface term that no configuration carries")),
    (cell = ((VIRIALS..., CENTROIDS...), ANISOTROPIC, "*", ("TakahashiImada", "Chin"), "*"), message = "anisotropic pair potential", why = debt(324, "item 1: the Hessian of the pair potential in the virial of the fourth-order actions")),
    (cell = ((VIRIALS..., CENTROIDS...), "ContactInteraction", "*", "*", "*"), message = "has a discontinuity", why = debt(344, "the contact table jumps at its cutoff: #330")),
    (cell = (("Pressure", "SpecificHeat"), EXACT_PROPAGATORS, "*", "*", "Canonical"), message = "not supported for exact pair propagators", why = debt(323, "item 1: the volume and second τ derivative of the exact pair propagators")),
    (cell = (("Pressure", "SpecificHeat"), ANISOTROPIC, "*", "*", "Canonical"), message = "not supported for anisotropic interactions", why = debt(323, "item 1: the volume and second τ derivative of anisotropic interactions")),
    (cell = (("DensityITCF (shells)", "DensityITCF (grid)"), "*", "*", "Chin", "*"), message = "not supported for the Chin action", why = debt(344, "DensityITCF under Chin at odd lags")),
)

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
    check_outcome(declared, key, result) -> Union{Nothing, Int}

Compare the `result` of `outcome` for the cell `key` with the rows of `declared`, and return the index of the row
that declares it. An undeclared refusal fails, a declared refusal that now works fails, and so does a refusal with
another message than the row's.
"""
function check_outcome(declared, key, result)
    k = declared_row(declared, key)
    if k === nothing
        @test result === nothing
        result === nothing || @info "undeclared refusal" key result
    else
        row = declared[k]
        @test result !== nothing
        result === nothing && @info "declared refusal now works" key row.message
        result === nothing || (@test occursin(row.message, result); occursin(row.message, result) || @info "wrong refusal" key result row.message)
    end
    return k
end

# Every row of the table concerns at least one cell of the product, so that a row cannot outlive its cells.
function check_rows_live(declared, used)
    for (k, row) in enumerate(declared)
        @test k in used
    end
    return nothing
end

# A witness is a cell of the product that a row of the table matches. For every row, one witness for the row and one for
# every member that the row names on the axes `axes`: the covering designs hold the pairs of members, the witnesses the
# cells whose outcome depends on a member or on a triple. A row with `skip` is not run.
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

# ---- level (i) and (ii) of the moves --------------------------------------------------------

using PathIntegralMonteCarlo: check_thermalise

const SYSTEM_SET = Set(SYSTEMS)

# The files of the moves and of the observables hold the cells of the interactions of one group, so that each file
# holds the compile of a few interactions (the cost is the compile of each system type). The axes test asserts that the
# groups partition the interactions and that each group has its files.
const MATRIX_GROUPS = (
    a = ("NoInteraction", "HarmonicInteraction", "ContactInteraction", "LiebLinigerInteraction", "HardRodInteraction"),
    b = ("InverseSquareInteraction", "ScaledInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)"),
    c = ("PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)", "EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)"),
)

group_of_file(path) = getfield(MATRIX_GROUPS, Symbol(match(r"_([abc])\.jl$", basename(path))[1]))

move_key(I, V, A, E, mv) = (I.name, V, A.name, E.name, mv.name)

const MOVE_UNIVERSE = [(i, v, a.name, e.name, m.name) for (i, v) in SYSTEMS for a in ACTIONS for e in ENSEMBLES for m in MOVES]

move_index(t) = (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name, ACTIONS[t[3]].name, ENSEMBLES[t[4]].name, MOVES[t[5]].name)

# The covering design of the live move cells: every two members of two different axes meet in one cell. The cells of
# the design take a step.
const MOVE_DESIGN = Ref{Vector{NTuple{5, Int}}}()
function move_design()
    isassigned(MOVE_DESIGN) && return MOVE_DESIGN[]
    live(t) = (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name) in SYSTEM_SET && declared_row(DECLARED_MOVES, move_index(t)) === nothing
    MOVE_DESIGN[] = pairwise_cover(length(INTERACTIONS), length(POTENTIALS), length(ACTIONS), length(ENSEMBLES), length(MOVES); allowed = live)
    return MOVE_DESIGN[]
end

design_keys() = Set(move_index(t) for t in move_design())

# The cells whose outcome is read at the boundary: the live design, the pairs of members that only a refused cell holds,
# and the witnesses of the rows of `DECLARED_MOVES` (one for each row and for each member that it names). A refusal
# depends on a few axes; a row that names a triple is held by its witnesses.
const MOVE_CELLS = Ref{Vector{NTuple{5, String}}}()
function move_cells()
    isassigned(MOVE_CELLS) && return MOVE_CELLS[]
    cover = pairwise_cover(
        length(INTERACTIONS), length(POTENTIALS), length(ACTIONS), length(ENSEMBLES), length(MOVES);
        allowed = t -> (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name) in SYSTEM_SET, seed = move_design(),
    )
    keys = Set(move_index(t) for t in cover)
    union!(keys, row_witnesses(DECLARED_MOVES, MOVE_UNIVERSE))
    MOVE_CELLS[] = sort!(collect(keys))
    return MOVE_CELLS[]
end

# A step of the cell: the move acts (level ii: a move of the tuple that never attempts is a silent skip), and the
# invariants of the system hold. The worm moves wait for the open sector.
function step_cell!(I, A, E, V, mv)
    s = system(I, A, E, V)
    moves = step_moves(mv, E)
    thermalise!(s, moves; steps = 16)
    target = last(moves)
    for _ in 1:40
        attempts(target) > 0 && break
        thermalise!(s, moves; steps = 50)
    end
    @test attempts(target) > 0
    @test check_invariants(s)
    return nothing
end

"""
    test_move_cells(interactions)

Level (i) of the moves for the cells of `move_cells()` whose interaction is in `interactions`: each builds and passes
the boundary checks of `thermalise!`, or is refused as `DECLARED_MOVES` says. The cells of the live design take a step.
"""
function test_move_cells(interactions)
    design = design_keys()
    used = Set{Int}()
    stepped = 0
    systems = Dict{NTuple{4, String}, Any}()
    for key in move_cells()
        key[1] in interactions || continue
        iname, V, aname, ename, mname = key
        I, A, E, mv = by_name(INTERACTIONS, iname), by_name(ACTIONS, aname), by_name(ENSEMBLES, ename), by_name(MOVES, mname)
        s, built = get!(systems, key[1:4]) do
            s = nothing
            built = outcome(() -> (s = system(I, A, E, V)))
            (s, built)
        end
        result = built !== nothing ? built : outcome(() -> check_thermalise(s, step_moves(mv, E)))
        k = check_outcome(DECLARED_MOVES, key, result)
        k === nothing || push!(used, k)
        if result === nothing && key in design
            step_cell!(I, A, E, V, mv)
            stepped += 1
        end
    end
    return (; used, stepped)
end

# ---- executors ----------------------------------------------------------------------------

using PathIntegralMonteCarlo: HostLoop, replica_moves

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
)

# A grand-canonical system needs OpenClose among its moves.
function moveset_moves(ms, s)
    moves = ms.make(s)
    return s.ensemble isa GrandCanonical && !any(m -> m isa OpenClose, moves) ? (OpenClose(3; sector_weight = 0.8), moves...) : moves
end

executor_system(key; N = 4, seed = 5) =
    system(by_name(INTERACTIONS, key[1]), by_name(ACTIONS, key[3]), by_name(ENSEMBLES, key[4]), key[2]; N, seed)

# ---- level (i) and (ii) of the observables ---------------------------------------------------

# What an observable sees of an interaction is its class: no interaction, a smooth pair potential of infinite range, a
# finite-range pair table, an exact propagator in one dimension, a long-range Ewald sum. The covering design holds the
# pairs of an observable and a class; the member of the class that a cell takes rotates with the observable, so that
# every member is in cells, and the witnesses hold the members that a row of the table names.
const INTERACTION_CLASSES = (
    free = ("NoInteraction",),
    smooth = ("HarmonicInteraction", "ScaledInteraction"),
    table = (
        "ContactInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)",
        "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)",
    ),
    propagator = ("LiebLinigerInteraction", "HardRodInteraction", "InverseSquareInteraction"),
    ewald = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)"),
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
    classes = collect(values(INTERACTION_CLASSES))
    # the members of a class that a cell can take, and the one that rotates in
    members(o, c, v, a, e) = [
        i for i in classes[c] if (i, POTENTIALS[v].name) in SYSTEM_SET && (i, POTENTIALS[v].name, ACTIONS[a].name, ENSEMBLES[e].name) in built &&
            declared_row(DECLARED_OBSERVABLES, observable_key(o, i, POTENTIALS[v].name, a, e)) === nothing
    ]
    cover = pairwise_cover(
        length(OBSERVABLES), length(classes), length(POTENTIALS), length(ACTIONS), length(ENSEMBLES);
        allowed = t -> !isempty(members(t...)),
    )
    keys = Set{NTuple{5, String}}()
    for t in cover
        m = members(t...)
        push!(keys, observable_key(t[1], m[mod1(t[1] + t[3] + t[4] + t[5], length(m))], POTENTIALS[t[3]].name, t[4], t[5]))
    end
    # every interaction is in a cell with its own free-space or trapped system
    for I in INTERACTIONS
        any(k -> k[2] == I.name, keys) && continue
        push!(keys, (OBSERVABLES[1].name, I.name, I.V, ACTIONS[1].name, ENSEMBLES[1].name))
    end
    universe = [
        (O.name, i, v, A.name, E.name) for O in OBSERVABLES for (i, v) in SYSTEMS for A in ACTIONS for E in ENSEMBLES if (i, v, A.name, E.name) in built
    ]
    union!(keys, row_witnesses(DECLARED_OBSERVABLES, universe; axes = (2,)))
    OBSERVABLE_CELLS[] = sort!(collect(keys))
    return OBSERVABLE_CELLS[]
end

# Every cell is stepped on its observable: sampled, counted (level ii), and finite where it is an estimate.
function observe_cell!(s, o, moves)
    gsector = o isa PathIntegralMonteCarlo.GSectorEstimator
    if gsector
        measure!(s, moves, (o,); steps = 40, every = 4)
    else
        for _ in 1:4
            observe!(o, s)
        end
    end
    @test sample_count(o) > 0
    # a sector estimator is a ratio over the closed-sector weight, which a short chain may not have visited
    if !gsector && hasmethod(estimate, Tuple{typeof(o)})
        e = estimate(o)
        @test isfinite(e.mean)
    end
    return nothing
end

"""
    test_observable_cells(interactions)

The cells of `observable_cells()` whose interaction is in `interactions`: each builds and is refused as
`DECLARED_OBSERVABLES` says, or samples.
"""
function test_observable_cells(interactions)
    used = Set{Int}()
    systems = Dict{NTuple{4, String}, Any}()
    cells = filter(key -> key[2] in interactions, observable_cells())
    for key in cells
        oname, iname, V, aname, ename = key
        I, A, E, O = by_name(INTERACTIONS, iname), by_name(ACTIONS, aname), by_name(ENSEMBLES, ename), by_name(OBSERVABLES, oname)
        s = get!(() -> system(I, A, E, V), systems, key[2:5])
        moves = worm_moves(s)
        o = nothing
        result = outcome(() -> (o = O.make(s, moves)))
        k = check_outcome(DECLARED_OBSERVABLES, key, result)
        k === nothing || push!(used, k)
        result === nothing && observe_cell!(s, o, moves)
    end
    return (; used, cells = length(cells))
end

# The cells of an executor: (executor, interaction, potential, action, ensemble, moveset). A row with `skip` names cells
# that are not run, for the reason of its `why`; every other row is a refusal at the boundary, as in `DECLARED_MOVES`.
const CHECKERBOARDS = ("CheckerboardEx (HostLoop)", "CheckerboardEx (HostLoop, Permute)")
const KERNEL_CPU = ("KernelEx (CPU, 1 lane)", "KernelEx (CPU, 4 lanes)")
const DECLARED_EXECUTORS = (
    (cell = ("*", "*", !=("NoPotential"), "*", "*", "event chain"), message = "requires NoPotential", why = debt(324, "item 6: EventChainDisplace for every external potential")),
    (cell = ("*", "*", "*", NOT_PRIMITIVE, "*", "event chain"), message = "requires Primitive() action", why = debt(324, "item 6: EventChainDisplace for every action")),
    (cell = ("*", ("LiebLinigerInteraction", "InverseSquareInteraction"), "*", "*", "*", "event chain"), message = "does not support interaction", why = debt(324, "item 6: the event rate of the exact propagators")),
    (cell = (CHECKERBOARDS, "*", "*", "*", "GrandCanonical", "*"), message = "requires the Canonical ensemble", why = debt(322, "steps 9 to 11: the checkerboard on the generic moves gives it the grand canonical ensemble")),
    (cell = (CHECKERBOARDS, "*", "*", NOT_PRIMITIVE, "*", "*"), message = "requires the Primitive action", why = debt(322, "steps 9 to 11: the checkerboard on the generic moves gives it every action")),
    (cell = (CHECKERBOARDS, "*", "*", "*", "*", ("multi-try", "event chain")), message = "accepts only Displace, Reshape and Permute", why = debt(353, "MultiTryDisplace and EventChainDisplace on a cell region")),
    (cell = (CHECKERBOARDS, "*", "*", "*", "*", "worm"), message = "accepts only Displace, Reshape and Permute", why = debt(322, "steps 9 to 11: the worm on the checkerboard")),
    (cell = ("CheckerboardEx (HostLoop)", "*", "*", "*", "*", "canonical"), message = "Permute move exactly when", why = physical("the executor without permute sweeps runs no Permute")),
    (cell = ("CheckerboardEx (HostLoop, Permute)", "*", "*", "*", "*", "checkerboard"), message = "Permute move exactly when", why = physical("the executor with permute sweeps runs the Permute that the tuple holds")),
    (cell = (CHECKERBOARDS, ("LiebLinigerInteraction", "HarmonicInteraction"), "*", "*", "*", "*"), message = "requires a finite-range interaction", why = physical("the decomposition into cells needs an interaction that vanishes beyond a cutoff")),
    (cell = (KERNEL_CPU, "*", "*", "*", "*", "event chain"), skip = true, message = "", why = debt(365, "the first call of EventChainDisplace compiles for minutes on the KernelAbstractions CPU backend")),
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
)

# A system of an executor cell, run by the executor `ex`. Returns the replicas and the energy observable.
function executor_cell(ex, key, ms; steps = 200)
    s = executor_system(key)
    moves = moveset_moves(ms, s)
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
function check_executor_run(ex, r, (E, N), start, ms)
    @test check_invariants(r)
    @test vec(positions(r[1])) != start
    # a closed system is sampled at every sample time of every replica; one that can open a worm (a grand canonical
    # ensemble, or the open-close move) in the closed sector only, which a short chain may not visit at all
    partial = r[1].ensemble isa GrandCanonical || ms.name == "worm"
    for o in (E, N)
        @test sample_count(o) <= 2 * 50
        partial || @test sample_count(o) == 2 * 50
    end
    if !(ex.name in CHECKERBOARDS)
        # the moves of the executors that run the move objects count their attempts (the checkerboard does not, #380)
        for m in replica_moves(r, 1)
            @test attempts(m) > 0
        end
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
            check_executor_run(ex, r, E, start, ms)
            energies[(exname, key, ms.name)] = (sample_count(E[1]) >= 2 ? estimate(E[1]).mean : NaN, copy(vec(positions(r[1]))))
            ran += 1
        end
    end
    return (; energies, used, ran)
end

# ---- run-level machinery ----------------------------------------------------------------------

# The cells of a run-level driver: (driver, executor, interaction, potential, action, ensemble). A driver runs the
# systems of its ladder, schedule or batch: `Tempering` on two systems that differ in β, `TemperingBatch` on a batch of
# two ladders, `anneal!` on four replicas.
const RUNLEVEL = (
    (name = "Tempering", executors = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)")),
    (name = "TemperingBatch", executors = ("KernelEx (HostLoop)",)),
    (name = "anneal!", executors = ("SerialEx", "ThreadedEx", "KernelEx (HostLoop)", "CheckerboardEx (HostLoop)")),
)

const RUNLEVEL_SYSTEMS = EXECUTOR_SYSTEMS[[1, 2, 3, 5]]

const DECLARED_RUNLEVEL = (
    (cell = ("*", "*", "ContactInteraction", "*", "*", "*"), message = "was tabulated for", why = debt(324, "item 11: pair tables at several τ, which a β ladder or schedule needs")),
    (cell = ("anneal!", "CheckerboardEx (HostLoop)", "*", "*", "*", "*"), message = "does not support executor", why = debt(322, "run-level machinery over one driver: anneal! on the checkerboard")),
    (cell = ("Tempering", ("KernelEx (HostLoop)", "CheckerboardEx (HostLoop)"), "*", "*", "*", "*"), message = "does not support executor", why = debt(322, "run-level machinery over one driver: Tempering on the kernel and checkerboard executors")),
    (cell = ("TemperingBatch", "*", "*", "*", "*", "GrandCanonical"), message = "canonical systems only", why = debt(322, "run-level machinery over one driver: the grand canonical ensemble in a tempering batch")),
    (cell = ("anneal!", "*", "*", "*", "*", "GrandCanonical"), message = "canonical systems only", why = debt(322, "run-level machinery over one driver: the grand canonical ensemble in population annealing")),
)

function runlevel_cell(driver, ex, key)
    I, A, E = by_name(INTERACTIONS, key[1]), by_name(ACTIONS, key[3]), by_name(ENSEMBLES, key[4])
    sa = system(I, A, E, key[2]; N = 4, seed = 1)
    β2 = 1.3 * I.β
    # the second system holds the configuration setup of the first at another β
    sb = System(
        sa.potential, sa.interaction; N = 4, M = M_CELL, β = β2, L = sa.L, dim = sa.dim, λ = I.λ,
        action = A.make(), ensemble = E.make(), seed = 2,
    )
    if driver == "Tempering"
        moves = E.name == "GrandCanonical" ? worm_moves(sa) : canonical_moves(sa)
        t = Tempering([sa, sb], moves)
        thermalise!(t; steps = 60, swap_every = 10, executor = ex)
        @test check_invariants(sa) && check_invariants(sb)
        return swap_rates(t)
    elseif driver == "TemperingBatch"
        tb = TemperingBatch(sa, canonical_moves(sa), [I.β, β2]; ladders = 2)
        thermalise!(tb; steps = 60, swap_every = 10, executor = ex)
        @test all(c -> check_invariants(PathIntegralMonteCarlo.chain(tb, c)), 1:PathIntegralMonteCarlo.nchains(tb))
        return swap_rates(tb)
    end
    moves = E.name == "GrandCanonical" ? worm_moves(sa) : (Displace(0.5), Reshape(3))
    r = Replicas(sa, moves; count = 4, executor = ex)
    res = anneal!(r, [I.β, 1.1 * I.β, 1.2 * I.β]; steps_per_stage = 20, executor = ex)
    @test check_invariants(r)
    @test isfinite(res.log_Z_ratio)
    return res
end

function test_runlevel_cells(; drivers = map(d -> d.name, RUNLEVEL))
    used = Set{Int}()
    for d in RUNLEVEL, exname in d.executors, key in RUNLEVEL_SYSTEMS
        d.name in drivers || continue
        cell = (d.name, exname, key...)
        result = outcome(() -> runlevel_cell(d.name, by_name(EXECUTORS, exname).make(), key))
        k = check_outcome(DECLARED_RUNLEVEL, cell, result)
        k === nothing || push!(used, k)
    end
    return used
end

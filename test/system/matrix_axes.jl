# The axes and level (i) of the composition matrix (#326, docs/architecture/decisions/0142-composition-matrix.md):
# every exported type of the package is a member of an axis of the matrix, a product of one, or named in `NOT_AXIS`
# with its reason, the enumerations have no instance that an axis does not use, every cell of the whole product of
# the moves and of the observables builds or is refused as a row of the tables declares, and every row is the first
# match of a cell. A new exported type that is in none of them fails here, so it cannot enter the package without a
# cell of the matrix, and a refusal of any combination of axes cannot enter without a row.
#
# A type declares its axis by its supertype (the abstract types of the axes are public: `AbstractPotential`,
# `AbstractInteraction`, `AbstractAction`, `AbstractEnsemble`, `AbstractMove`, `AbstractExecutor`,
# `AbstractPairPotential`) and an observable by its method of `observe!`. This is a test that reads
# `names(PathIntegralMonteCarlo)`, `subtypes` and `methods`. It walks no source text, and it is not a gate that a
# maintained package performs.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))
using InteractiveUtils: subtypes

const P = PathIntegralMonteCarlo

typename(T) = Base.unwrap_unionall(T).name

# The concrete subtypes that the package and its loaded extensions define. A test file that ran before this one in the
# same worker may have defined subtypes of its own (a test potential, a test interaction), which `subtypes` also returns.
const PACKAGE_MODULES = Set{Module}([P; filter(m -> Base.get_extension(P, nameof(m)) === m, Base.loaded_modules_array())])
function concrete_subtypes(T)
    found = Set{Core.TypeName}()
    function walk(S)
        for U in subtypes(S)
            isabstracttype(U) ? walk(U) : Base.moduleroot(parentmodule(U)) in PACKAGE_MODULES && push!(found, typename(U))
        end
        return nothing
    end
    walk(T)
    return found
end

names_of(types) = Set(String(t.name) for t in types)

# The interactions that `prepare_interaction` returns, covered through the interaction that prepares them.
const PREPARED_TYPES = ("ContactPropagator", "InverseSquarePropagator", "PairPotentialPropagator", "AnisotropicPairPropagator", "EwaldCoulomb", "EwaldDipolar")

# The pair potentials constructed by breakup helpers, covered through the helper that builds them.
const PREPARED_PAIR_TYPES = ("BreakupShortRangePotential",)

# The exported types that are no axis, with the reason.
const NOT_AXIS = (
    ("Box", "the simulation cell of a System"),
    ("Periodic", "periodic per-axis boundary condition of a Box"),
    ("Open", "open per-axis boundary condition of a Box"),
    ("PeriodicTime", "periodic imaginary-time boundary condition of a System (finite-T PIMC)"),
    ("OpenTime", "open imaginary-time boundary condition of a System (zero-T PIGS)"),
    ("ConstantTrial", "constant trial wavefunction for OpenTime PIGS"),
    ("GaussianTrial", "Gaussian trial wavefunction for OpenTime PIGS"),
    ("JastrowTrial", "McMillan pair-Jastrow trial wavefunction for OpenTime PIGS"),
    ("GaussianBreakup", "Gaussian Ewald splitting policy of EwaldCoulombInteraction and EwaldDipolarInteraction"),
    ("OptimisedBreakup", "Natoli-Ceperley L2-optimised breakup policy of EwaldCoulombInteraction and EwaldDipolarInteraction"),
    ("System", "the object that every cell builds"),
    ("SystemFacts", "the validated description of a System, which the boundary product reads"),
    ("Plan", "the move protocol of the moves"),
    ("Lanes", "the execution context of a move (lane primitives)"),
    ("Solo", "the context of a move on one system (move protocol)"),
    ("Until", "the stopping rule of `measure!`, an argument of the run"),
    ("AnnealingResult", "the result of `anneal!`"),
    ("MaxEnt", "the covariance-aware Maximum Entropy analytic continuation configuration"),
    ("SpectralResult", "the reconstructed spectrum and diagnostics of `analytic_continue`"),
    ("MBARResult", "the result of `mbar`"),
    ("TauExtrapolation", "the result of `extrapolate_tau`"),
    ("ConvergenceResult", "the result of `converge`"),
    ("BinningAccumulator", "the accumulator inside the observables"),
    ("HistogramAccumulator", "the accumulator inside the observables"),
    ("RatioAccumulator", "the accumulator inside the observables"),
    ("Cells", "the regions of `RegionDensityMatrix (cells)`"),
    ("Shell", "the regions of `RegionDensityMatrix (shells)`"),
    ("OscillatorBasis", "the regions of `RegionDensityMatrix (oscillator)`"),
    ("MomentumShells", "the momenta of `GreensFunction (shells)` and `DensityITCF (shells)`"),
    ("MomentumGrid", "the momenta of `GreensFunction (grid)` and `DensityITCF (grid)`"),
    ("ParameterOperator", "slice operator conjugate to a Parameter for `OperatorITCF`"),
    ("PhiloxStream", "the random stream of the batch executors"),
    ("CellStream", "the random stream of the device kernels"),
    ("LinkImages", "a helper of the pair links"),
    ("HostLoop", "the backend of `KernelEx (HostLoop)`"),
    ("Chains", "the batch that `KernelEx` builds"),
    ("ChainFirst", "a storage order of the batch of a `KernelEx` with no effect on the chain"),
    ("ChainLast", "a storage order of the batch of a `KernelEx` with no effect on the chain"),
    ("ChainLayout", "the root of the two storage orders"),
    ("ShortRangeScreen", "stage-1 short-range screening policy for `DelayedAcceptance`"),
    ("CoarseSliceScreen", "stage-1 coarse-slice screening policy for `DelayedAcceptance`"),
    ("CoarseInteractionScreen", "stage-1 coarse-interaction screening policy for `DelayedAcceptance`"),
    ("AnalyticTail", "analytic tail proposal density policy for OpenClose"),
    ("AdaptiveTail", "adaptive grid tail proposal density policy for OpenClose"),
    ("ParticlePartition", "particle-index subsystem partition for Renyi entanglement entropy"),
    ("SpatialPartition", "spatial subsystem partition for Renyi entanglement entropy"),
    ("HalfSpace", "half-space spatial region of `SpatialPartition`"),
    ("BoxRegion", "rectangular box spatial region of `SpatialPartition`"),
    ("SwapEstimator", "direct two-replica swap estimator for second Renyi entropy"),
    ("RenyiSwap", "coupled two-replica extended-ensemble sampler for second Renyi entropy"),
)

# The enumerations: the instances that the axes use. A new instance fails the test until an axis uses it.
const ENUM_USES = (
    CutoffMode = Set(["Hard", "ShiftedForce", "TailCorrected"]),
    CellPath = Set(["Auto", "Cells", "Scan"]),
    Sector = Set(["Z", "G"]),
    QueryKind = Set(["Near", "Partner", "Slab", "Pairs"]),
    Centre = Set(["Origin", "Centroids"]),
    # `Parameter.Kind`, the kind of a `Parameter.T`
    ParameterKind = Set(["Interaction", "Potential", "ChemicalPotential"]),
)

@testset "every exported type is covered" begin
    exported = [getfield(P, n) for n in names(P) if isdefined(P, n) && getfield(P, n) isa Type]
    exported_names = Set(String(nameof(T)) for T in exported)

    member(axis, f) = Set(typename(typeof(f(m))) for m in axis)
    potentials = member(POTENTIALS, m -> m.make())
    interactions = member(INTERACTIONS, m -> m.make())
    actions = member(ACTIONS, m -> m.make())
    ensembles = member(ENSEMBLES, m -> m.make())
    moves = member(MOVES, m -> m.make())
    executors = member(EXECUTORS, m -> m.make())
    not_run = Set(typename(getfield(P, Symbol(m.name))) for m in EXECUTORS_NOT_RUN)
    products = Set(typename(getfield(P, Symbol(n))) for n in PREPARED_TYPES)

    @test concrete_subtypes(P.AbstractPotential) == potentials
    @test concrete_subtypes(P.AbstractInteraction) == union(interactions, products)
    @test concrete_subtypes(P.AbstractAction) == actions
    @test concrete_subtypes(P.AbstractEnsemble) == ensembles
    @test concrete_subtypes(P.AbstractMove) == moves
    @test concrete_subtypes(P.AbstractExecutor) == union(executors, not_run)

    # every interaction of the product prepares to one of the prepared types, and every prepared type is the product of one
    prepared = Set(typename(typeof(get!(() -> prepare_interaction(I.make(), I.dim, I.β / M_CELL, I.λ, Box(Periodic(I.L); dim = I.dim)), PREPARED, (I.name, I.dim, I.L, I.λ, Float64(I.β))))) for I in INTERACTIONS)
    @test issubset(prepared, union(interactions, products))
    @test issubset(products, prepared)

    # the pair potentials of the two pair interactions
    used_pair = Set{Core.TypeName}()
    for I in INTERACTIONS
        U = I.make()
        U isa Union{PairPotentialInteraction, PrimitivePairInteraction} && push!(used_pair, typename(typeof(U).parameters[1]))
    end
    prepared_pair = Set(typename(getfield(P, Symbol(n))) for n in PREPARED_PAIR_TYPES)
    @test concrete_subtypes(P.AbstractPairPotential) == union(used_pair, prepared_pair)

    # the observables: the exported types with a method of `observe!` are those that OBSERVABLES builds
    observed = Set{String}()
    for m in methods(P.observe!)
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) >= 2 || continue
        T = Base.unwrap_unionall(sig.parameters[2])
        T isa DataType && String(nameof(T)) in exported_names && push!(observed, String(nameof(T)))
    end
    probes = [
        (facts(by_name(INTERACTIONS, i), ACTIONS[1], by_name(ENSEMBLES, e), v), cell_context(by_name(INTERACTIONS, i), by_name(ENSEMBLES, e), v)) for (i, e, v) in (
                ("HarmonicInteraction", "Canonical", "HarmonicTrap"), ("HarmonicInteraction", "GrandCanonical", "HarmonicTrap"),
                ("NoInteraction", "Canonical", "NoPotential"), ("PairPotentialInteraction (HardCore)", "GrandCanonical", "HarmonicTrap"),
            )
    ]
    push!(
        probes,
        (
            system_facts(HarmonicTrap(1.0); N = N_CELL, M = 5, β = 1.0, cell = Box(Periodic(14.0); dim = 2), λ = 0.5, time = OpenTime(GaussianTrial(0.5))),
            (; ensemble = Canonical(), dim = 2),
        ),
    )
    function built_type(O)
        for (s, c) in probes
            o = try
                O.make(s, cell_worm_moves(), c)
            catch e
                e isa ArgumentError ? nothing : rethrow()
            end
            o === nothing || return String(nameof(typeof(o)))
        end
        error("no probe system builds $(O.name)")
    end
    built = Set(built_type(O) for O in OBSERVABLES)
    @test observed == built

    # an exported type is a member of an axis, a product, an observable, the run level, an abstract root, or in NOT_AXIS
    roots = Set(["AbstractBoundary", "AbstractTimeBoundary", "AbstractTrialWavefunction", "AbstractPotential", "AbstractInteraction", "AbstractAction", "AbstractEnsemble", "AbstractMove", "AbstractScreen", "AbstractTailDensity", "AbstractExecutor", "AbstractPairPotential", "AbstractAnisotropicPairPotential", "AbstractMomenta", "AbstractEwaldBreakup", "AbstractPartition", "AbstractSpatialRegion"])
    run_level = Set(["Replicas", "Tempering", "TemperingBatch"])
    covered = reduce(
        union,
        (names_of.([potentials, interactions, actions, ensembles, moves, executors, not_run, used_pair, prepared_pair, products])..., observed, roots, run_level, Set(first.(NOT_AXIS)));
        init = Set{String}(),
    )
    uncovered = sort!(collect(setdiff(exported_names, covered)))
    @test isempty(uncovered)
    isempty(uncovered) || @info "exported types in no axis and not in NOT_AXIS" uncovered
    # a name that an axis covers is not also excused
    @test isempty(intersect(Set(first.(NOT_AXIS)), union(observed, names_of.([interactions, moves, executors])...)))
    @test all(n -> n in exported_names, first.(NOT_AXIS))
end

# Level (i) on the whole product of the moves and of the observables: every refusal, of any number of axes, is a row.
@testset "the boundary of the whole product" begin
    r = boundary_product()
    @test isempty(r.mismatches)
    isempty(r.mismatches) || @info "cells whose outcome is not the declared one" r.mismatches
    @test isempty(r.dead_moves)
    @test isempty(r.dead_observables)
    isempty(r.dead_moves) && isempty(r.dead_observables) || @info "rows that are the first match of no cell" r.dead_moves r.dead_observables
    # the facts give the verdict of the built system and its observables, on a sample that holds every row
    q = boundary_equivalence()
    @test q.cells >= 40
    @test isempty(q.differ)
    isempty(q.differ) || @info "cells whose facts and system verdicts differ" q.differ
end

# The product reads the facts, so the constructor must refuse what `system_facts` refuses and nothing else: on two
# systems, every keyword of the constructor at values that are invalid or at the edge of validity, the two calls end
# with the same exception and message, or both succeed. A refusal of the constructor that `check_system` does not make
# shows here where one of these values reaches it; one that none reaches is the review rule of ADR 0142.
function constructor_outcome(f)
    try
        f()
        return "accepted"
    catch e
        return string(typeof(e), ": ", first(split(sprint(showerror, e), '\n')))
    end
end
const INVALID_KEYWORDS = (
    N = (-1, 0), β = (0.0, -1.0, Inf, NaN),
    cell = (
        Box(Periodic(1.0e-3); dim = 2), Box(Periodic(12.0), Periodic(8.0)),
        Box(Open(); dim = 2), Box(Periodic(12.0), Open()),
        Box(Periodic(12.0); dim = 1), Box(Periodic(12.0); dim = 3),
    ),
    M = (-3, 1, 2), τ = (0.25, 0.3),
    λ = (0.0, -0.5, Inf), initial_extent = (0.0, -1.0, 100.0), cell_slots = (-1,),
    seed = (Int128(2)^126, big(2)^130),
)
@testset "the facts and the constructor refuse the same keywords" begin
    bases = (
        (HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.4, ngrid = 24), (N = 2, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), λ = 0.5)),
        (NoPotential(), HardRodInteraction(0.3), (N = 2, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 1), λ = 0.5, ensemble = GrandCanonical(1.0; capacity = 6))),
    )
    differ = []
    cells = 0
    for (V, U, kw) in bases, (key, values) in pairs(INVALID_KEYWORDS), v in values
        # τ is given in place of M
        args = key == :τ ? merge(Base.structdiff(kw, NamedTuple{(:M,)}), (τ = v,)) : merge(kw, NamedTuple{(key,)}((v,)))
        a = constructor_outcome(() -> system_facts(V, U; args...))
        b = constructor_outcome(() -> System(V, U; args...))
        a == b || push!(differ, (key, v, a, b))
        cells += 1
    end
    @test cells >= 40
    @test isempty(differ)
    isempty(differ) || @info "keywords that the facts and the constructor treat differently" differ
end

# The refusals of the interactions outside the product, on the facts and on the built system alike.
@testset "the refusals outside the product" begin
    wrong = outside_refusals()
    @test isempty(wrong)
    isempty(wrong) || @info "rows of DECLARED_OUTSIDE whose outcome differs" wrong
end

@testset "the enumerations are used" begin
    for (name, used) in pairs(ENUM_USES)
        m = name == :ParameterKind ? P.Parameter.Kind : getfield(P, name)
        @test Set(string.(instances(m.T))) == used
    end
    # every kind of parameter is a value the observable axis takes
    @test Set(string(p.kind) for p in (Parameter.Interaction, Parameter.InteractionTerm(1), Parameter.Potential, Parameter.ChemicalPotential)) ==
        ENUM_USES.ParameterKind
    cutoffs = Set(string(I.cutoff) for I in INTERACTIONS if haskey(I, :cutoff))
    @test cutoffs == ENUM_USES.CutoffMode
end

@testset "the declared refusals concern cells of the product" begin
    axes_moves = (map(I -> I.name, INTERACTIONS), map(p -> p.name, POTENTIALS), map(a -> a.name, ACTIONS), map(e -> e.name, ENSEMBLES), map(m -> m.name, MOVES))
    axes_obs = (map(o -> o.name, OBSERVABLES), map(I -> I.name, INTERACTIONS), map(p -> p.name, POTENTIALS), map(a -> a.name, ACTIONS), map(e -> e.name, ENSEMBLES))
    for (rows, axes) in ((DECLARED_MOVES, axes_moves), (DECLARED_OBSERVABLES, axes_obs))
        for (k, row) in enumerate(rows)
            # a name in a row is a member of its axis, and the row matches a cell of the product
            for (pattern, axis) in zip(row.cell, axes)
                pattern isa Union{String, Tuple} || continue
                for name in (pattern isa String ? (pattern,) : pattern)
                    @test name == "*" || name in axis
                end
            end
            @test any(key -> declared_row(rows, key) == k, Iterators.product(axes...))
            @test row.why.kind in (:debt, :physical)
            @test row.why.kind == :physical || row.why.issue > 0
        end
    end
    # the executors that the matrix does not run are named with an owner
    @test all(m -> m.issue > 0, EXECUTORS_NOT_RUN)
end

@testset "every interaction has its files and its class" begin
    names = sort([I.name for I in INTERACTIONS])
    @test sort(collect(Iterators.flatten(values(MATRIX_GROUPS)))) == names
    @test sort(collect(Iterators.flatten(values(INTERACTION_CLASSES)))) == names
    for g in keys(MATRIX_GROUPS)
        file = joinpath(@__DIR__, "matrix_cells_$(g).jl")
        @test isfile(file)
        @test group_of_file(file) == getfield(MATRIX_GROUPS, g)
    end
end

@testset "the covering designs are covering" begin
    # every two members of two axes that some live cell holds together are in one cell of the design
    function pairs_of(cells)
        found = Set{Tuple{Int, Int, Int, Int}}()
        for t in cells, a in eachindex(t), b in (a + 1):length(t)
            push!(found, (a, t[a], b, t[b]))
        end
        return found
    end
    live_moves = [
        t for t in Iterators.product(1:length(INTERACTIONS), 1:length(POTENTIALS), 1:length(ACTIONS), 1:length(ENSEMBLES), 1:length(MOVES)) if
            (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name) in SYSTEM_SET &&
            declared_row(DECLARED_MOVES, (INTERACTIONS[t[1]].name, POTENTIALS[t[2]].name, ACTIONS[t[3]].name, ENSEMBLES[t[4]].name, MOVES[t[5]].name)) === nothing
    ]
    @test pairs_of(move_design()) == pairs_of(live_moves)
    @test all(t -> t in live_moves, move_design())
    built = constructible()
    live_obs = [
        t for t in Iterators.product(1:length(OBSERVABLES), 1:length(INTERACTIONS), 1:length(POTENTIALS), 1:length(ACTIONS), 1:length(ENSEMBLES)) if
            (INTERACTIONS[t[2]].name, POTENTIALS[t[3]].name, ACTIONS[t[4]].name, ENSEMBLES[t[5]].name) in built && applies(OBSERVABLES[t[1]], INTERACTIONS[t[2]].name) &&
            declared_row(DECLARED_OBSERVABLES, (OBSERVABLES[t[1]].name, INTERACTIONS[t[2]].name, POTENTIALS[t[3]].name, ACTIONS[t[4]].name, ENSEMBLES[t[5]].name)) === nothing
    ]
    # the cells that run hold every pair of members that a live cell holds
    index(axis, name) = findfirst(m -> m.name == name, collect(axis))
    classes = collect(values(INTERACTION_CLASSES))
    class_of(name) = findfirst(c -> name in c, classes)
    obs_ran = [
        (index(OBSERVABLES, k[1]), class_of(k[2]), index(POTENTIALS, k[3]), index(ACTIONS, k[4]), index(ENSEMBLES, k[5])) for k in observable_cells()
    ]
    live_class = [(t[1], class_of(INTERACTIONS[t[2]].name), t[3], t[4], t[5]) for t in live_obs]
    @test pairs_of(live_class) ⊆ pairs_of(obs_ran)
    @test Set(k[2] for k in observable_cells()) == Set(I.name for I in INTERACTIONS)
    exec_ran = [(findfirst(==(k[1]), HOST_EXECUTORS), index(MOVESETS, k[6]), findfirst(==(k[2:5]), collect(EXECUTOR_SYSTEMS))) for k in executor_cells()]
    all_exec = [(a, b, c) for a in eachindex(HOST_EXECUTORS) for b in eachindex(MOVESETS) for c in eachindex(EXECUTOR_SYSTEMS)]
    @test pairs_of(all_exec) ⊆ pairs_of(exec_ran)
    # every row of the executor table is held by a cell that runs
    ran = Set(executor_cells())
    for (k, row) in enumerate(DECLARED_EXECUTORS)
        get(row, :skip, false) && continue
        @test any(c -> declared_row(DECLARED_EXECUTORS, c) == k, ran)
    end
end

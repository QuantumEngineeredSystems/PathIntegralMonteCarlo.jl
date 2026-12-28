# The cells of the stationarity coverage matrix (#146 N6) and their exact references; the test
# files system/coverage_stationarity_*.jl run them. Every cell of move × action × ensemble ×
# interaction is excluded by a row of `EXCLUSIONS`, or belongs to the covering design
# `designed_cell` and is sampled with the move dominating the chain and compared with an exact
# finite-M value of the same two-particle system (`pair_reference` for two particles in a
# harmonic trap, `pair_ring_reference` on a ring for the move that needs a translation-invariant
# bulk); an excluded cell has a row that states its reason and whose premise the test asserts, so
# a row that goes stale fails. The outcome of every cell (construction, boundary checks, a step of
# the move) is in system/matrix_moves_*.jl.
#
# The exact values are those of the weight the sampler uses: the pair action as the package
# evaluates it, so a sampled energy also checks `pair_action_derivative` against the τ derivative
# of the action. The system is two particles with N ≤ 2 (grand-canonical with capacity two), so
# that the relative coordinate carries the whole pair problem. Canonical chains without
# `Permute` or `Swap` keep the identity permutation and are compared with two distinguishable
# particles; with either move they are compared with two bosons. Grand-canonical chains always
# carry the worm moves with `Swap`, so they are compared with the ensemble of up to two bosons,
# P(N) ∝ e^{βμN} Z_N (`grand_canonical_moments`), with μ at which ⟨N⟩ ≈ 1. Each cell is one test
# set, so that its first comparison enters the combined pull test
# (docs/architecture/decisions/0036-combined-pull-test.md); the error bars account for
# autocorrelation, and a cell fails at five standard errors.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: prepare_interaction, is_anisotropic, check_invariants
# The registry of the composition matrix, in a module of its own since its axes have the names of the tables below.
module CompositionMatrix
    include(joinpath(@__DIR__, "matrix.jl"))
end
include(joinpath(@__DIR__, "references.jl"))
include(joinpath(@__DIR__, "transfer_matrix.jl"))
include(joinpath(@__DIR__, "pair_reference.jl"))

const ACTIONS = (("Primitive", Primitive()), ("TakahashiImada", TakahashiImada()), ("Chin", Chin()))
const ENSEMBLES = ("Canonical", "GrandCanonical")
const MOVES = ("Displace", "MultiTryDisplace", "EventChainDisplace", "Reshape", "Permute", "OpenClose", "AdvanceRecede", "Swap")

const M = 4          # even, for Chin
const β = 1.0

# One interaction of the matrix with its two reference systems: `trap` for the moves that run
# in `HarmonicTrap(k)` (box side 16) and `ring` for the move that needs `NoPotential`. A system
# is the dimension, the kinetic scale, β, and the grid of its reference.
const INTERACTIONS = (
    (
        name = "NoInteraction", U = NoInteraction(),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "HarmonicInteraction", U = HarmonicInteraction(1.5),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "ContactInteraction", U = ContactInteraction(1.0; rmax = 2.5, ngrid = 60),
        trap = (; dim = 2, k = 1.0, λ = 0.5, ref = (; n = 60, ny = 40, lmax = 8)), ring = nothing,
    ),
    (
        name = "LiebLinigerInteraction", U = LiebLinigerInteraction(2.0),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "HardRodInteraction", U = HardRodInteraction(0.4),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "InverseSquareInteraction", U = InverseSquareInteraction(1.0),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "ScaledInteraction", U = ScaledInteraction(HarmonicInteraction(1.5), 0.5),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 5.0, λ = 0.5, n = 24),
    ),
    (
        name = "PrimitivePairInteraction (Aziz)", U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce),
        trap = (; dim = 3, k = 0.5, λ = 6.0596, ref = (; n = 60, ny = 40, lmax = 10, R = 12.0)), ring = (; L = 9.0, λ = 6.0596, n = 192),
    ),
    (
        name = "PrimitivePairInteraction (Tabulated)", U = PrimitivePairInteraction(CompositionMatrix.TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce),
        trap = (; dim = 1, k = 1.0, λ = 0.5, ref = (; n = 121, X = 8.0)), ring = (; L = 6.0, λ = 0.5, n = 96),
    ),
    (
        name = "InteractionSum (contact + tabulated)",
        U = InteractionSum(ContactInteraction(1.0; rmax = 2.4, ngrid = 24), PrimitivePairInteraction(CompositionMatrix.TABULATED(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)),
        trap = (; dim = 2, k = 1.0, λ = 0.5, ref = (; n = 40, ny = 30, lmax = 8)), ring = nothing,
    ),
    (
        name = "PairPotentialInteraction (Aziz)", U = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 16, nangle = 8, nsquare = 2, cutoff = CutoffMode.ShiftedForce),
        trap = (; dim = 3, k = 0.5, λ = 6.0596, ref = (; n = 36, ny = 24, lmax = 10, R = 12.0)), ring = (; L = 15.0, λ = 6.0596, n = 200),
    ),
    (
        name = "PairPotentialInteraction (HardCore)", U = PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.6, ngrid = 60, nangle = 24),
        trap = (; dim = 3, k = 1.0, λ = 0.5, ref = (; n = 60, ny = 40, lmax = 10)), ring = (; L = 6.0, λ = 0.5, n = 192),
    ),
    (name = "EwaldCoulombInteraction", U = EwaldCoulombInteraction(1.0; tol = 1.0e-4), trap = (; dim = 3, k = 1.0, λ = 0.5), ring = nothing),
    (name = "EwaldDipolarInteraction", U = EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), trap = (; dim = 3, k = 1.0, λ = 0.5), ring = nothing),
    (name = "EwaldDipolarInteraction (rcore 0)", U = EwaldDipolarInteraction(0.5; tol = 1.0e-4), trap = (; dim = 3, k = 1.0, λ = 0.5), ring = nothing),
    (name = "InteractionSum (Ewald Coulomb + harmonic)", U = InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-4), HarmonicInteraction(0.3)), trap = (; dim = 3, k = 1.0, λ = 0.5), ring = nothing),
)

# The interactions of the composition matrix (helpers/matrix.jl) that have no row in `INTERACTIONS`, with the issue that owns it.
const NOT_IN_STATIONARITY = ()

const BOX = 16.0     # of the trap systems

# The systems of a cell, as `System` builds them. The interaction is prepared once per time step.
const PREPARED = Dict{Tuple{String, Int, Float64, Float64}, Any}()
function prepared(spec, dim, τ, λ, L)
    return get!(() -> prepare_interaction(spec.U, dim, τ, λ, L), PREPARED, (spec.name, dim, τ, L))
end

function build(spec, topology, action, ensemble; seed, μ = 0.0)
    system = getfield(spec, topology)
    ens = ensemble == "Canonical" ? Canonical() : GrandCanonical(μ; capacity = 2)
    if topology == :trap
        U = prepared(spec, system.dim, β / M, system.λ, BOX)
        return System(HarmonicTrap(system.k), U; N = 2, M, β, L = BOX, dim = system.dim, λ = system.λ, action, ensemble = ens, seed, initial_extent = 1.0)
    end
    U = prepared(spec, 1, β / M, system.λ, system.L)
    return System(NoPotential(), U; N = 2, M, β, L = system.L, dim = 1, λ = system.λ, action, ensemble = ens, seed, initial_extent = 1.0)
end

# The exact finite-M reference of a system, shared by the cells that sample it. The exact
# partition functions give the chemical potential at which ⟨N⟩ ≈ 1 for the grand-canonical cells.
const REFERENCES = Dict{Tuple{String, Symbol, String}, Any}()
function reference(spec, topology, aname, action)
    return get!(REFERENCES, (spec.name, topology, aname)) do
        system = getfield(spec, topology)
        if topology == :trap
            prepare(τ) = prepared(spec, system.dim, τ, system.λ, BOX)
            return pair_reference(prepare, action, β, M; dim = system.dim, k = system.k, λ = system.λ, system.ref...)
        end
        return pair_ring_reference(τ -> prepared(spec, 1, τ, system.λ, system.L), action, β, M; system.L, system.λ, system.n)
    end
end

# The moves of a cell, with the move under test dominating the chain, and whether the exact
# reference is the one of bosons. A grand-canonical chain adds the worm moves with `Swap`.
function chain(move, ensemble)
    weight = 9
    worm = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2))
    moves, bosons = if move == "Displace"
        (Displace(1.0; weight), Reshape(2)), false
    elseif move == "MultiTryDisplace"
        (MultiTryDisplace(1.0; trials = 4, weight), Reshape(2)), false
    elseif move == "EventChainDisplace"
        (EventChainDisplace(1.0; weight), Reshape(3; weight = 3)), false
    elseif move == "Reshape"
        (Displace(1.0), Reshape(2; weight)), false
    elseif move == "Permute"
        (Displace(1.0), Reshape(2), Permute(2; weight = 4)), true
    elseif move == "OpenClose"
        (OpenClose(M - 1; sector_weight = 0.3, weight = 4), AdvanceRecede(2), Reshape(2)), false
    elseif move == "AdvanceRecede"
        (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2; weight = 4), Reshape(2)), false
    else
        (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2; weight = 4), Reshape(2), Displace(1.0)), true
    end
    ensemble == "Canonical" && return moves, bosons
    return move in ("OpenClose", "AdvanceRecede", "Swap") ? moves : (moves..., worm...), true
end

# ---- exclusions -------------------------------------------------------------------------
#
# A row excludes the cells that match its `interaction`, `action`, `move` (a name, or "*") and
# `reason`. `holds(cell)` asserts the premise of the reason for one cell: that the cell still
# throws an `ArgumentError` with the message (`refuses`), or that the structural fact that
# stops an exact reference is still true (`premise`).

# The cell throws an ArgumentError matching `message` when built and run. Cells that differ
# only in the move share the outcome of a refusal at construction, so it is computed once.
const REFUSALS = Dict{Tuple{String, String, String, String, Bool}, Bool}()
function refuses(message)
    return function (spec, aname, action, ensemble, move)
        key = (message, spec.name, aname, ensemble, move == "EventChainDisplace")
        return get!(REFUSALS, key) do
            try
                s = build(spec, move == "EventChainDisplace" && spec.ring !== nothing ? :ring : :trap, action, ensemble; seed = 1)
                thermalise!(s, first(chain(move, ensemble)); steps = 10)
                false
            catch e
                e isa ArgumentError && occursin(message, e.msg)
            end
        end
    end
end

const EXCLUSIONS = (
    (
        interaction = ("EwaldCoulombInteraction", "EwaldDipolarInteraction", "EwaldDipolarInteraction (rcore 0)", "InteractionSum (Ewald Coulomb + harmonic)"), action = ("Primitive", "TakahashiImada", "Chin"), move = "*",
        reason = "the periodic Ewald sum depends on the displacement vector in the cubic box, so the relative coordinate has no partial-wave reduction and two particles are a point of a six-dimensional torus, beyond a dense transfer matrix; no exact finite-M value is available",
        holds = (spec, aname, action, ensemble, move) -> is_anisotropic(prepared(spec, 3, β / M, 0.5, 6.0)) && !PathIntegralMonteCarlo.is_exact_propagator(prepared(spec, 3, β / M, 0.5, 6.0)),
    ),
    (
        interaction = ("ContactInteraction", "InteractionSum (contact + tabulated)"), action = ("Primitive", "TakahashiImada", "Chin"), move = "EventChainDisplace",
        reason = "EventChainDisplace needs the translation-invariant bulk (NoPotential), where the pair of a two-dimensional contact interaction is a point of a four-dimensional torus, beyond a dense transfer matrix; it is refused in a trap",
        holds = refuses("EventChainDisplace requires"),
    ),
    (
        interaction = ("NoInteraction", "HarmonicInteraction", "LiebLinigerInteraction", "HardRodInteraction", "InverseSquareInteraction", "ScaledInteraction", "PrimitivePairInteraction (Aziz)", "PrimitivePairInteraction (Tabulated)", "PairPotentialInteraction (Aziz)", "PairPotentialInteraction (HardCore)"),
        action = ("TakahashiImada", "Chin"), move = "EventChainDisplace",
        reason = "EventChainDisplace is defined for the Primitive action only",
        holds = refuses("requires Primitive() action"),
    ),
    (
        interaction = ("LiebLinigerInteraction", "InverseSquareInteraction", "PrimitivePairInteraction (Tabulated)"), action = ("Primitive",), move = "EventChainDisplace",
        reason = "EventChainDisplace has no event rate for these interactions",
        holds = refuses("does not support interaction"),
    ),
)

function exclusion(iname, aname, move)
    for row in EXCLUSIONS
        iname in row.interaction && aname in row.action && (row.move == "*" || row.move == move) && return row
    end
    return nothing
end

# ---- one cell ---------------------------------------------------------------------------

const STEPS = 100_000
const NSIGMA = 5      # about 10³ comparisons share the false-failure bound of the suite

# One cell: the chain with the move under test dominating, against the exact value.
function sample_cell(spec, topology, aname, action, ensemble, move; seed)
    ref = reference(spec, topology, aname, action)
    gc = ensemble == "GrandCanonical"
    μ = -log(ref.Z[2]) / β
    exact = gc ? grand_canonical_moments(ref.Z, ref.E, β, μ; V = 1.0) : nothing
    s = build(spec, topology, action, ensemble; seed, μ)
    moves, bosons = chain(move, ensemble)
    E, C = ThermodynamicEnergy(s), PermutationCycles(s)
    N = ParticleNumber(s)
    observables = gc ? (E, N) : (E, C)
    if topology == :ring
        r = Replicas(s, moves; count = 4)
        thermalise!(r; steps = 10_000)
        measure!(r, observables; steps = STEPS ÷ 4, every = 10)
        @test check_invariants(r)
    else
        thermalise!(s, moves; steps = 10_000)
        measure!(s, moves, observables; steps = STEPS, every = 10)
        @test check_invariants(s)
    end
    if gc
        @test agrees(estimate(E), exact.energy; nσ = NSIGMA)
        @test agrees(estimate(N), exact.N; nσ = NSIGMA)
    elseif bosons
        @test agrees(estimate(E), ref.E[3]; nσ = NSIGMA)
        ref.exchange > 1.0e-6 ? @test(agrees(estimate(C), ref.exchange; nσ = NSIGMA)) : @test(estimate(C).mean < 1.0e-3)
    else
        @test agrees(estimate(E), ref.energy_distinguishable; nσ = NSIGMA)
        @test estimate(C).mean == 0
    end
    return nothing
end

# The sampled cells of one interaction. Sampling every cell of the product costs a compile of the
# system, the chain and the observables per (interaction, action, ensemble), which is the larger
# part of the time and says nothing new once the move kernel has met the action and the
# interaction family. Each interaction therefore takes three of its six (action, ensemble)
# systems, one per action, with both ensembles among them, and spreads the seven moves over them
# so that, across the interactions of a file, every move meets every action and both ensembles.
# `j` counts the interactions of the file that have sampled cells, `m` is the index of the move in
# `DESIGN_MOVES`. `EventChainDisplace` is defined for `Primitive` on the ring only and takes the
# ensemble of the Primitive system of its interaction.
const DESIGN_MOVES = filter(!=("EventChainDisplace"), collect(MOVES))

function designed_cell(j, move)
    grand(a) = mod(a - 1 + j, length(ACTIONS)) == 1 ? 2 : 1
    move == "EventChainDisplace" && return (1, grand(1))
    a = mod(findfirst(==(move), DESIGN_MOVES) + j, length(ACTIONS)) + 1
    return a, grand(a)
end

"""
    test_registry_covered()

Every interaction of the composition matrix has a row in `INTERACTIONS` or is named in `NOT_IN_STATIONARITY` with its issue, and every
row is an interaction of the matrix.
"""
function test_registry_covered()
    registry = Set(I.name for I in CompositionMatrix.INTERACTIONS)
    mine = Set(spec.name for spec in INTERACTIONS)
    @test setdiff(registry, mine) == Set(first.(NOT_IN_STATIONARITY))
    @test issubset(mine, registry)
    return nothing
end

"""
    test_coverage_stationarity(names)

The cells of the interactions `names` of `INTERACTIONS` are all (move, action, ensemble) triples.
Each is excluded by the row of `EXCLUSIONS` that matches it, whose premise must hold, or it is
a cell of the covering design `designed_cell`, sampled and compared with its exact value, or it
is skipped by the design. The design is asserted to meet every move with every action and both
ensembles, and every interaction with every action and both ensembles. Every row that concerns
one of the interactions excludes at least one cell.
"""
function test_coverage_stationarity(names)
    specs = filter(sp -> sp.name in names, collect(INTERACTIONS))
    @test length(specs) == length(names)
    used = Set{Int}()
    sampled, excluded, skipped = 0, 0, 0
    design = Set{Tuple{Int, String, Int, Int}}()   # (position of the interaction, move, action, ensemble)
    j = -1
    for (i, spec) in enumerate(INTERACTIONS)
        spec.name in names || continue
        live = any(exclusion(spec.name, aname, move) === nothing for (aname, _) in ACTIONS, move in MOVES)
        live && (j += 1)
        for (a, (aname, action)) in enumerate(ACTIONS), (e, ensemble) in enumerate(ENSEMBLES), (m, move) in enumerate(MOVES)
            row = exclusion(spec.name, aname, move)
            if row !== nothing
                push!(used, findfirst(==(row), EXCLUSIONS))
                excluded += 1
                @testset "excluded: $(spec.name), $aname, $ensemble, $move" begin
                    @test row.holds(spec, aname, action, ensemble, move)
                end
                continue
            end
            if designed_cell(j, move) != (a, e)
                skipped += 1
                continue
            end
            sampled += 1
            push!(design, (j, move, a, e))
            @testset "$(spec.name), $aname, $ensemble, $move" begin
                seed = 10_000 + 1_000 * i + 100 * a + 10 * e + m
                sample_cell(spec, move == "EventChainDisplace" ? :ring : :trap, aname, action, ensemble, move; seed)
            end
        end
    end
    @test sampled + excluded + skipped == length(names) * length(ACTIONS) * length(ENSEMBLES) * length(MOVES)
    for move in DESIGN_MOVES
        @test Set(a for (_, mv, a, _) in design if mv == move) == Set(1:length(ACTIONS))
        @test Set(e for (_, mv, _, e) in design if mv == move) == Set(1:length(ENSEMBLES))
    end
    for k in 0:j
        @test Set(a for (jj, mv, a, _) in design if jj == k && mv != "EventChainDisplace") == Set(1:length(ACTIONS))
        @test Set(e for (jj, _, _, e) in design if jj == k) == Set(1:length(ENSEMBLES))
    end
    concerned = Set(findall(row -> any(in(names), row.interaction), EXCLUSIONS))
    @test concerned == used
    return (; sampled, excluded, skipped)
end

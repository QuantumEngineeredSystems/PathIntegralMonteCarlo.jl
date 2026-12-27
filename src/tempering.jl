# Non-reversible parallel tempering (Syed et al., J. R. Stat. Soc. B 84, 321 (2022),
# arXiv:1905.02939) with the deterministic even-odd (DEO) swap schedule. It depends on
# replicas.jl and run.jl, and nothing depends on it. Every replica owns its system, moves and
# generator; local exploration runs in parallel through an executor, and swaps run in
# deterministic pair order using the ladder's own generator, so SerialEx and ThreadedEx are
# bit-identical (docs/architecture/decisions/0089-non-reversible-tempering.md). A ladder built
# from a rung constructor also tunes its interior points during `thermalise!`, from the measured
# rejection rates (ladder_adaptation.jl, docs/architecture/decisions/0143-adaptive-tempering.md).

# Deterministic 126-bit seed for the swap generator derived from the replica seeds, using the
# same SplitMix64 mixing as `replica_seed` so it never coincides with any system's stream.
function tempering_seed(systems::AbstractVector{<:System})
    h = UInt64(0x243f6a8885a308d3)
    for s in systems
        bits = reinterpret(UInt128, rng_seed(s))
        lo = UInt64(bits & typemax(UInt64))
        hi = UInt64(bits >> 64)
        h = splitmix64(h ⊻ splitmix64(splitmix64(lo) ⊻ hi))
    end
    a = splitmix64(h)
    b = splitmix64(a)
    return Int128((UInt128(1) << 126) | (UInt128(a >> 2) << 64) | UInt128(b))
end

# Deterministic 126-bit seed for one DEO pair `(pair_idx, pair_idx + 1)` on swap round
# `round`, derived from the ladder's base seed so paired MPI ranks decide identically without
# a central coordinator.
function pair_swap_seed(base_seed::Int128, round::Int, pair_idx::Int)
    bits = reinterpret(UInt128, base_seed)
    lo = UInt64(bits & typemax(UInt64))
    hi = UInt64(bits >> 64)
    h = splitmix64(splitmix64(splitmix64(lo) ⊻ hi) ⊻ UInt64(round))
    h = splitmix64(h ⊻ UInt64(pair_idx))
    a = splitmix64(h)
    b = splitmix64(a)
    return Int128((UInt128(1) << 126) | (UInt128(a >> 2) << 64) | UInt128(b))
end

has_worm(::Tuple{}) = false
has_worm(::Tuple{OpenClose, Vararg}) = true
has_worm(moves::Tuple) = has_worm(Base.tail(moves))

ensemble_μ(::Canonical) = 0.0
ensemble_μ(e::GrandCanonical) = chemical_potential(e)

# ---------------------------------------------------------------------------------------------
# Exact action evaluation for cross-replica swaps (docs/derivations.md §21).
# Core finite-M weight terms live in `system.jl`; tempering adds grand-canonical μ and worm weights.

"""
    log_weight_difference(s_a::System, moves_a::Tuple, s_b::System, moves_b::Tuple) -> Float64

The log acceptance ratio ln[π_a(X_b) π_b(X_a) / (π_a(X_a) π_b(X_b))] of swapping the
configurations of two replicas (docs/derivations.md §21), with `moves_a` and `moves_b` the
move tuples of the replicas (the sector weight and the largest gap of their [`OpenClose`](@ref)
enter where a worm is open). With the same τ the kinetic action and the propagator
normalisation cancel, leaving ln A = -[(U_a(X_b) + U_b(X_a)) - (U_a(X_a) + U_b(X_b))] with U_k the
external-potential, pair-action and (for coupled forces) total-force action of replica k
(Zhao & Todo, Phys. Rev. E 113, 065304 (2026)); the other terms are added where the replicas
differ. It equals the difference of [`log_weight`](@ref) of the four configuration and Hamiltonian
pairs, which is how it is checked.
"""
function log_weight_difference(s_a::System, m_a::Tuple, s_b::System, m_b::Tuple)
    Δ = (s_a.β * ensemble_μ(s_a.ensemble) - s_b.β * ensemble_μ(s_b.ensemble)) *
        (nparticles(s_b) - nparticles(s_a))

    if has_worm(m_a)
        oc_a, oc_b = worm_move(m_a), worm_move(m_b)
        mbar_a, mbar_b = largest_gap(oc_a, s_a), largest_gap(oc_b, s_b)
        if worm_open(s_b)
            worm_gap(s_b) <= mbar_a || return -Inf
            Δ += log_sector_constant(oc_a, s_a, mbar_a, nparticles(s_b)) -
                log_sector_constant(oc_b, s_b, mbar_b, nparticles(s_b))
        end
        if worm_open(s_a)
            worm_gap(s_a) <= mbar_b || return -Inf
            Δ += log_sector_constant(oc_b, s_b, mbar_b, nparticles(s_a)) -
                log_sector_constant(oc_a, s_a, mbar_a, nparticles(s_a))
        end
    elseif worm_open(s_a) || worm_open(s_b)
        return -Inf
    end

    # Fast path when both replicas share β, V, U and action (e.g. a μ-only ladder).
    same_hamiltonian(s_a, s_b) && return Δ

    if s_a.τ != s_b.τ
        Δ -= 0.5 * s_a.dim * (present_links(s_b) - present_links(s_a)) * log(s_a.τ / s_b.τ)
        Δ += kinetic_log_weight(s_b, s_a.τ) + kinetic_log_weight(s_a, s_b.τ) -
            kinetic_log_weight(s_a, s_a.τ) - kinetic_log_weight(s_b, s_b.τ)
    end

    if !same_potential(s_a, s_b)
        Δ += -s_a.τ * cross_potential_sum(s_a, s_b) - s_b.τ * cross_potential_sum(s_b, s_a) +
            s_a.τ * cached_potential_sum(s_a) + s_b.τ * cached_potential_sum(s_b)
    end

    if interacting(s_a.interaction) && !same_interaction(s_a, s_b)
        Δ_pair = pair_action_swap_delta(s_a, s_b)
        Δ_pair == -Inf && return -Inf
        Δ += Δ_pair
    end

    if coupled_forces(s_a)
        Δ += -cross_weighted_force_sum(s_a, s_b) -
            cross_weighted_force_sum(s_b, s_a) +
            cached_weighted_force_sum(s_a) +
            cached_weighted_force_sum(s_b)
    end

    return Δ
end

# Single-replica contribution ln[π_eval(X_cfg) / π_eval(X_eval)] to the swap log acceptance
# ratio. Uses only the caches of `s_eval` and the raw configuration `(r, next, count, worm)` of
# `s_cfg`, so two paired MPI ranks each compute their own half and sum `half_a + half_b`.
function half_log_weight_difference(s_eval::System, m_eval::Tuple, s_cfg::System, m_cfg::Tuple)
    Δ = s_eval.β * ensemble_μ(s_eval.ensemble) * (nparticles(s_cfg) - nparticles(s_eval))

    if has_worm(m_eval)
        oc_eval = worm_move(m_eval)
        mbar_eval = largest_gap(oc_eval, s_eval)
        if worm_open(s_cfg)
            worm_gap(s_cfg) <= mbar_eval || return -Inf
            Δ += log_sector_constant(oc_eval, s_eval, mbar_eval, nparticles(s_cfg))
        end
        if worm_open(s_eval)
            Δ -= log_sector_constant(oc_eval, s_eval, mbar_eval, nparticles(s_eval))
        end
    elseif worm_open(s_eval) || worm_open(s_cfg)
        return -Inf
    end

    same_hamiltonian(s_eval, s_cfg) && return Δ

    if s_eval.τ != s_cfg.τ
        Δ -= 0.5 * s_eval.dim * (present_links(s_cfg) - present_links(s_eval)) * log(s_eval.τ)
        Δ += kinetic_log_weight(s_cfg, s_eval.τ) - kinetic_log_weight(s_eval, s_eval.τ)
    end

    if !same_potential(s_eval, s_cfg)
        Δ += -s_eval.τ * cross_potential_sum(s_eval, s_cfg) + s_eval.τ * cached_potential_sum(s_eval)
    end

    if interacting(s_eval.interaction) && !same_interaction(s_eval, s_cfg)
        u = cross_pair_action_sum(s_eval, s_cfg)
        u == -Inf && return -Inf
        Δ += u - cached_pair_action_sum(s_eval)
    end

    if coupled_forces(s_eval)
        Δ += -cross_weighted_force_sum(s_eval, s_cfg) +
            cached_weighted_force_sum(s_eval)
    end

    return Δ
end

# ---------------------------------------------------------------------------------------------
# Configuration exchange and cache refresh.

function swap_configurations!(s_a::System, m_a::Tuple, s_b::System, m_b::Tuple)
    mbar_a = has_worm(m_a) ? largest_gap(worm_move(m_a), s_a) : 0
    mbar_b = has_worm(m_b) ? largest_gap(worm_move(m_b), s_b) : 0
    return swap_configurations!(s_a, s_b, mbar_a, mbar_b, same_potential(s_a, s_b), same_interaction(s_a, s_b))
end

# ---------------------------------------------------------------------------------------------
# Tempering

"""
The rungs of a [`Tempering`](@ref) ladder made of systems the caller built: no coordinate, so the
schedule cannot be adapted.
"""
struct FixedRungs end

# The rungs of a ladder built from a rung constructor: `build(x, seed)`, the coordinates `x` of the K
# rungs (written only by `adapt_ladder!`) and the seed the rungs were built from.
struct BuiltRungs{B}
    build::B
    points::Vector{Float64}
    seed::Int128
end

"""
    Tempering(systems, moves; seed)
    Tempering(build, moves, points; seed)

Non-reversible parallel tempering (Syed et al., J. R. Stat. Soc. B 84, 321 (2022)) across a
ladder of `K >= 2` replicas with the deterministic even-odd (DEO) swap schedule. Every
replica must share the spatial dimension, bead count `M`, box side `L`, kinetic scale `λ`, and
stored particle capacity (fixed `N` in [`Canonical`](@ref), `capacity` in
[`GrandCanonical`](@ref)), and no two may alias the same [`System`](@ref).

`moves` is either a vector of `K` move tuples (one per replica) or a single move tuple,
which is duplicated once per replica so that replicas share no mutable state. `seed` is the seed of
the ladder: its swap generator (`Xoshiro`), so that [`SerialEx`](@ref) and [`ThreadedEx`](@ref) give
bit-identical results, and in the second form the systems of the rungs too, through
[`replica_seed`](@ref). It is optional in both forms: by default derived from the seeds of
`systems`, or drawn from the operating system for a built ladder, as [`System`](@ref) draws its own.

The first form takes the systems as given. The second is a ladder along one coordinate `x` of the
Hamiltonian (an inverse temperature, an interaction strength, a potential depth, a chemical
potential, any number a system is built from). `build(x::Float64, seed::Int128)` returns the
[`System`](@ref) at coordinate `x` with the generator of `seed`, always of one concrete type, and
`points` is the strictly monotone vector of the `K` coordinates: its first and last entries are the
end points and its length is the number of replicas, and both stay fixed. `thermalise!` with
`adapt > 0` ([`adapt_ladder!`](@ref)) moves the interior points; `measure!` never does. Read the
points with [`ladder_points`](@ref).

Index `t[i]` reads the `i`-th replica system, `length(t)` is `K`. An adapted ladder replaces the
systems of its interior rungs, so read `t[i]` and build observables after [`thermalise!`](@ref).
The diagnostics describe the ladder as it is now (since construction, or since the last move of the
points): [`swap_rates`](@ref), [`rejection_rates`](@ref), [`communication_barrier`](@ref),
[`round_trips`](@ref), [`replica_round_trips`](@ref), [`round_trip_rate`](@ref) and
[`swap_rounds`](@ref). `Tempering` keeps no checkpoint: a frozen adapted ladder is not persisted.
"""
mutable struct Tempering{S <: System, M <: Tuple, R} <: AbstractLadder
    const systems::Vector{S}
    const moves::Vector{M}
    const rungs::R                       # FixedRungs or BuiltRungs
    const stats::SwapStatistics{Matrix{Int}, Matrix{Float64}}
    even::Bool
    rounds::Int
    frozen::Bool                         # set by measure!: the points never move again
    const seed::Int128
    const rng::Xoshiro
end

function check_ladder(systems::AbstractVector{<:System}, moves::AbstractVector{<:Tuple})
    K = length(systems)
    K >= 2 || throw(ArgumentError("tempering needs at least 2 replicas, got $K"))
    length(moves) == K || throw(ArgumentError("need one move tuple per replica: got $(length(moves)) for $K replicas"))
    allunique(objectid, systems) || throw(ArgumentError("replicas must be distinct System instances"))
    s1 = first(systems)
    for i in 2:K
        si = systems[i]
        si.dim == s1.dim || throw(ArgumentError("replica $i has dim = $(si.dim), expected $(s1.dim)"))
        si.M == s1.M || throw(ArgumentError("replica $i has M = $(si.M), expected $(s1.M)"))
        si.L == s1.L || throw(ArgumentError("replica $i has L = $(si.L), expected $(s1.L)"))
        si.λ == s1.λ || throw(ArgumentError("replica $i has λ = $(si.λ), expected $(s1.λ)"))
        capacity(si) == capacity(s1) ||
            throw(ArgumentError("replica $i has capacity $(capacity(si)), expected $(capacity(s1))"))
    end
    for m in moves
        cumulative_weights(m)
    end
    return nothing
end

function Tempering(
        systems::AbstractVector{S}, moves::AbstractVector{M};
        seed::Integer = tempering_seed(systems),
    ) where {S <: System, M <: Tuple}
    return assemble(Vector{S}(systems), Vector{M}(moves), FixedRungs(), seed)
end

function Tempering(
        systems::AbstractVector{S}, moves::M;
        seed::Integer = tempering_seed(systems),
    ) where {S <: System, M <: Tuple}
    return Tempering(systems, [duplicate(moves) for _ in eachindex(systems)]; seed)
end

function Tempering(
        build::B, moves, points::AbstractVector{<:Real};
        seed::Integer = rand(RandomDevice(), UInt64),
    ) where {B}
    x = Float64[Float64(v) for v in points]
    check_points(x)
    typemin(Int128) <= seed <= typemax(Int128) || throw(ArgumentError("seed must fit in an Int128"))
    rung_seed = Int128(seed)
    systems = [build(x[i], replica_seed(rung_seed, i)) for i in eachindex(x)]
    all(s -> s isa System, systems) || throw(ArgumentError("build must return a System"))
    S = typeof(first(systems))
    all(s -> s isa S, systems) ||
        throw(ArgumentError("build returned systems of different types: the rungs must share one concrete type"))
    move_tuples = moves isa Tuple ? [duplicate(moves) for _ in x] : collect(moves)
    return assemble(Vector{S}(systems), Vector{eltype(move_tuples)}(move_tuples), BuiltRungs(build, x, rung_seed), tempering_seed(systems))
end

function assemble(systems::Vector{S}, moves::Vector{M}, rungs::R, seed::Integer) where {S <: System, M <: Tuple, R}
    check_ladder(systems, moves)
    typemin(Int128) <= seed <= typemax(Int128) || throw(ArgumentError("seed must fit in an Int128"))
    return Tempering{S, M, R}(
        systems, moves, rungs, SwapStatistics(length(systems), 1), true, 0, false, Int128(seed), Xoshiro(Int128(seed)),
    )
end

Base.length(t::Tempering) = length(t.systems)
Base.eachindex(t::Tempering) = eachindex(t.systems)
Base.getindex(t::Tempering, i::Int) = t.systems[i]

"""
    ladder_points(ladder) -> Vector{Float64}

The coordinates of the `K` rungs of a ladder built from a rung constructor (an inverse-temperature
vector for a [`TemperingBatch`](@ref)): the end points set by the caller and the interior points as
adapted so far. Throws an `ArgumentError` for a [`Tempering`](@ref) of given systems, which has no
coordinate.
"""
ladder_points(t::Tempering{<:System, <:Tuple, <:FixedRungs}) =
    throw(ArgumentError("a ladder of given systems has no coordinate: build it from a rung constructor"))
ladder_points(t::Tempering) = copy(t.rungs.points)

replica_round_trips(t::Tempering) = vec(copy(t.stats.trips))

# One DEO communication round: attempt swaps on all disjoint even or odd adjacent pairs, recording
# each, then flip the parity.
function swap_round!(t::Tempering)
    K = length(t)
    start = t.even ? 1 : 2
    for i in start:2:(K - 1)
        s_a, m_a = t.systems[i], t.moves[i]
        s_b, m_b = t.systems[i + 1], t.moves[i + 1]
        Δ = log_weight_difference(s_a, m_a, s_b, m_b)
        accepted = metropolis(t.rng, Δ)
        record_swap!(t.stats, 1, i, acceptance_probability(Δ), accepted)
        accepted && swap_configurations!(s_a, m_a, s_b, m_b)
    end
    t.even = !t.even
    t.rounds += 1
    return nothing
end

function sweep_from!(
        s::System, moves::Tuple, cumulative::Tuple, offset::Int, chunk::Int,
        observables::Tuple, every::Int, tune::Bool,
    )
    fit_cells!(s)
    v = observing(s)
    for step in (offset + 1):(offset + chunk)
        select_and_step!(moves, cumulative, rand(s.rng), s, tune, Solo())
        refit_cells!(s)
        step % every == 0 && observe_all!(observables, v, sector(s))
    end
    return nothing
end

function run_tempering_thermalise_local!(t::Tempering, steps::Int, swap_every::Int, executor::AbstractExecutor)
    K = length(t)
    cumulatives = [check_thermalise(t.systems[i], t.moves[i]) for i in 1:K]
    for i in 1:K
        resume_all!(t.moves[i])
    end
    done = 0
    while done < steps
        chunk = min(swap_every, steps - done)
        foreach_replica(
            i -> (fit_cells!(t.systems[i]); sweep!(t.systems[i], t.moves[i], cumulatives[i], chunk, (), typemax(Int), true)),
            executor, K,
        )
        done += chunk
        chunk == swap_every && swap_round!(t)
    end
    for i in 1:K
        settle_all!(t.moves[i])
    end
    return nothing
end

run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::SerialEx) =
    run_tempering_thermalise_local!(t, steps, swap_every, executor)
run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::ThreadedEx) =
    run_tempering_thermalise_local!(t, steps, swap_every, executor)
function run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::AbstractExecutor)
    executor isa MPIEx && throw(missing_extension(executor))
    throw(unsupported_executor("Tempering", executor))
end

check_adaptable(t::Tempering{<:System, <:Tuple, <:FixedRungs}) =
    throw(ArgumentError("a ladder of given systems has no coordinate to adapt: build it from a rung constructor"))
function check_adaptable(t::Tempering)
    t.frozen && throw(ArgumentError("the ladder is frozen: measure! has run, and the points move only before it"))
    return nothing
end

# The interior rungs at the new coordinates, all built and checked before any is installed. A rung
# keeps what `carry_over!` says it keeps.
function rebuilt_rungs(t::Tempering, points::Vector{Float64})
    rungs = Vector{eltype(t.systems)}(undef, length(t) - 2)
    for i in 2:(length(t) - 1)
        rung = t.rungs.build(points[i], replica_seed(t.rungs.seed, i))
        rung isa eltype(t.systems) ||
            throw(ArgumentError("build returned a $(typeof(rung)) at coordinate $(points[i]) and a $(eltype(t.systems)) before: the rungs must share one concrete type"))
        rungs[i - 1] = carry_over!(rung, t.systems[i])
    end
    return rungs
end

function install_rungs!(t::Tempering, rungs::Vector, points::Vector{Float64})
    for i in 2:(length(t) - 1)
        t.systems[i] = rungs[i - 1]
    end
    copyto!(t.rungs.points, points)
    return nothing
end

"""
    thermalise!(t::Tempering; steps, swap_every = 100, executor = ThreadedEx(), adapt = 0)

Apply `steps` local Monte Carlo moves per replica with move-size tuning, performing one
deterministic even-odd swap round after every `swap_every` moves, and settle all move sizes
at the end. Local exploration runs through `executor` ([`SerialEx`](@ref),
[`ThreadedEx`](@ref), or [`MPIEx`](@ref)); `SerialEx` and `ThreadedEx` give bit-identical
results. Returns `nothing`.

With `adapt = A > 0`, a ladder built from a rung constructor moves its interior points `A` times,
with the end points and the number of replicas fixed: `A` stages of doubling length fill the first
half of `steps`, each followed by [`adapt_ladder!`](@ref), and the second half runs on the final
ladder, which leaves the diagnostics of the ladder that [`measure!`](@ref) uses. The default `adapt
= 0` leaves the points where they are and changes nothing.

What the adaptation optimises: it equalises the rejection rates of the adjacent pairs, which
minimises the communication barrier and maximises the DEO round trip rate `1 / (2 + 2Λ)` of the
rungs *if the rung at the end of the ladder that the configurations leave and re-enter draws
independent samples between swap rounds*. A PIMC rung at a high temperature or a shallow potential
does not: its configurations are as correlated as those of any other rung. The round trips then
need not be what limits the error of the cold rung, and the schedule can cost more than it earns
(docs/architecture/decisions/0143-adaptive-tempering.md has the measured cases: against an equally
spaced ladder that makes no round trips it reached the target error 2 to 5 times sooner, against a
geometric ladder in β that already makes them 3 to 7 times later). Compare it with your best
hand-set ladder, geometric for β, on the quantity you want before relying on it; issue #387 owns a
schedule that targets the error of the cold rung. The adaptation is a thermalisation device only: `measure!` never moves the points,
and `thermalise!` with `adapt > 0` after a `measure!` throws an `ArgumentError`. Needs
`steps >= 4 (2^A - 1) swap_every`; `MPIEx` does not adapt.
"""
function thermalise!(
        t::Tempering; steps::Integer, swap_every::Integer = 100,
        executor::AbstractExecutor = ThreadedEx(), adapt::Integer = 0,
    )
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    adapt >= 0 || throw(ArgumentError("adapt must be non-negative"))
    adapt == 0 && return run_tempering_thermalise!(t, Int(steps), Int(swap_every), executor)
    executor isa MPIEx && throw(ArgumentError("MPIEx does not adapt the ladder: each rank holds one rung"))
    return thermalise_adapting!(n -> run_tempering_thermalise!(t, n, Int(swap_every), executor), t, Int(steps), Int(swap_every), Int(adapt))
end

function run_tempering_measure_local!(
        t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int,
        executor::AbstractExecutor,
    ) where {O <: Tuple}
    K = length(t)
    cumulatives = [check_measure(t.systems[i], t.moves[i], obs[i]) for i in 1:K]
    for i in 1:K
        select_stream!(obs[i], rng_seed(t.systems[i]))
    end
    done = 0
    while done < steps
        chunk = min(swap_every, steps - done)
        offset = done
        foreach_replica(
            i -> sweep_from!(t.systems[i], t.moves[i], cumulatives[i], offset, chunk, obs[i], every, false),
            executor, K,
        )
        done += chunk
        chunk == swap_every && swap_round!(t)
    end
    return nothing
end

run_tempering_measure!(t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::SerialEx) where {O <: Tuple} =
    run_tempering_measure_local!(t, obs, steps, swap_every, every, executor)
run_tempering_measure!(t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::ThreadedEx) where {O <: Tuple} =
    run_tempering_measure_local!(t, obs, steps, swap_every, every, executor)
function run_tempering_measure!(t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::AbstractExecutor) where {O <: Tuple}
    executor isa MPIEx && throw(missing_extension(executor))
    throw(unsupported_executor("Tempering", executor))
end

function tempering_measure!(
        t::Tempering, obs::Vector{O}; steps::Integer, swap_every::Integer,
        every::Integer, executor::AbstractExecutor,
    ) where {O <: Tuple}
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    K = length(t)
    length(obs) == K || throw(ArgumentError("need one observable tuple per replica: got $(length(obs)) for $K replicas"))
    t.frozen = true
    return run_tempering_measure!(t, obs, Int(steps), Int(swap_every), Int(every), executor)
end

"""
    measure!(t::Tempering, observables; steps, swap_every = 100, every = 10, executor = ThreadedEx())

Apply `steps` local Monte Carlo moves per replica with frozen move sizes, sampling
`observables[i]` on replica `i` every `every` moves and performing one deterministic
even-odd swap round after every `swap_every` moves. `observables` is a vector of `length(t)`
tuples or named tuples, one per replica. Local exploration runs through `executor`
([`SerialEx`](@ref), [`ThreadedEx`](@ref), or [`MPIEx`](@ref)); `SerialEx` and
`ThreadedEx` give bit-identical results. Returns `nothing`.
"""
function measure!(
        t::Tempering, observables::AbstractVector{O}; steps::Integer, swap_every::Integer = 100,
        every::Integer = 10, executor::AbstractExecutor = ThreadedEx(),
    ) where {O <: Tuple}
    return tempering_measure!(t, Vector{O}(observables); steps, swap_every, every, executor)
end

function measure!(
        t::Tempering, observables::AbstractVector{O}; steps::Integer, swap_every::Integer = 100,
        every::Integer = 10, executor::AbstractExecutor = ThreadedEx(),
    ) where {O <: NamedTuple}
    return tempering_measure!(t, [values(o) for o in observables]; steps, swap_every, every, executor)
end

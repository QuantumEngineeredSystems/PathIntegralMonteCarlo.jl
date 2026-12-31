# Non-reversible parallel tempering (Syed et al., J. R. Stat. Soc. B 84, 321 (2022),
# arXiv:1905.02939) with the deterministic even-odd (DEO) swap schedule. It depends on
# replicas.jl and run.jl, and nothing depends on it. Every replica owns its system, moves and
# generator; local exploration runs in parallel through an executor, and the swap of each pair
# draws from a Philox stream keyed by the ladder seed and the pair, so SerialEx, ThreadedEx and
# MPIEx on any number of ranks give the same chain
# (docs/architecture/decisions/0089-non-reversible-tempering.md, 0150). A ladder built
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
enter where a worm is open). It is the sum of the two [`log_weight_ratio`](@ref)s of the
configurations, X_a under the Hamiltonian of b and X_b under that of a, in this order, which is how
every executor evaluates a swap. With the same τ the kinetic action and the propagator normalisation
cancel, leaving ln A = -[(U_a(X_b) + U_b(X_a)) - (U_a(X_a) + U_b(X_b))] with U_k the
external-potential, pair-action and (for coupled forces) total-force action of replica k
(Zhao & Todo, Phys. Rev. E 113, 065304 (2026)); the other terms are added where the replicas
differ. It equals the difference of [`log_weight`](@ref) of the four configuration and Hamiltonian
pairs, which is how it is checked.
"""
function log_weight_difference(s_a::System, m_a::Tuple, s_b::System, m_b::Tuple)
    Δ1 = log_weight_ratio(s_a, m_a, s_b, m_b)
    Δ1 == -Inf && return -Inf
    return Δ1 + log_weight_ratio(s_b, m_b, s_a, m_a)
end

"""
    log_weight_ratio(s::System, moves::Tuple, other::System, other_moves::Tuple) -> Float64

The log ratio ln[π_other(X) / π_s(X)] of the weights of the configuration X of `s` under the
Hamiltonian, ensemble and worm sector of `other` (with its move tuple `other_moves`) and under its own,
from the caches of `s` and the parameters of `other` alone: the configuration and caches of `other`
are not read, so the rank that holds X evaluates it (docs/derivations.md §21). `-Inf` where X has no
weight under `other` (a worm gap beyond the largest gap of `other`, a hard-core overlap).
"""
function log_weight_ratio(s::System, m_s::Tuple, o::System, m_o::Tuple)
    n = nparticles(s)
    Δ = (o.β * ensemble_μ(o.ensemble) - s.β * ensemble_μ(s.ensemble)) * n

    if worm_open(s)
        has_worm(m_s) && has_worm(m_o) || return -Inf
        oc_s, oc_o = worm_move(m_s), worm_move(m_o)
        mbar_s, mbar_o = largest_gap(oc_s, s), largest_gap(oc_o, o)
        worm_gap(s) <= mbar_o || return -Inf
        Δ += log_sector_constant(oc_o, o, mbar_o, n) - log_sector_constant(oc_s, s, mbar_s, n)
    end

    # Fast path when both replicas share β, V, U and action (e.g. a μ-only ladder).
    same_hamiltonian(s, o) && return Δ

    if s.τ != o.τ
        Δ -= 0.5 * s.dim * present_links(s) * log(o.τ / s.τ)
        Δ += kinetic_log_weight(s, o.τ) - kinetic_log_weight(s, s.τ)
    end

    if !same_potential(s, o) || coupled_forces(s) != coupled_forces(o)
        Δ += potential_action_ratio(s, o)
    end

    u_tail_s = interaction_tail_energy(s.interaction)
    u_tail_o = interaction_tail_energy(o.interaction)
    if u_tail_s != 0.0 || u_tail_o != 0.0
        Δ -= (o.τ * u_tail_o - s.τ * u_tail_s) * present_link_pairs(s)
    end

    if (interacting(s.interaction) || interacting(o.interaction)) && !same_interaction(s, o)
        Δ_pair = !interacting(s.interaction) ? cross_pair_action_sum(o, s) : pair_action_ratio(s, o)
        Δ_pair == -Inf && return -Inf
        Δ += Δ_pair
    end

    if coupled_forces(s) && coupled_forces(o)
        Δ += force_action_ratio(s, o)
    elseif coupled_forces(o)
        Δ -= cross_weighted_force_sum(o, s)
    elseif coupled_forces(s)
        Δ += cached_weighted_force_sum(s)
    end

    if is_open_time(s) && !same_time(s.time, o.time)
        lt_o = endpoints_log_trial(o.time, s.r, n, s.cell)
        lt_o == -Inf && return -Inf
        Δ += lt_o - endpoints_log_trial(s.time, s.r, n, s.cell)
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
replica must share the spatial dimension, bead count `M`, cell, kinetic scale `λ`, and
stored particle capacity (fixed `N` in [`Canonical`](@ref), `capacity` in
[`GrandCanonical`](@ref)), and no two may alias the same [`System`](@ref).

`moves` is either a vector of `K` move tuples (one per replica) or a single move tuple,
which is duplicated once per replica so that replicas share no mutable state. `seed` is the seed of
the ladder: the key of the Philox streams of its swap decisions, one per adjacent pair, so that
[`SerialEx`](@ref), [`ThreadedEx`](@ref) and [`MPIEx`](@ref) on any number of ranks give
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
[`swap_rounds`](@ref). [`write_state`](@ref) and [`read_state!`](@ref) checkpoint the whole ladder, its
adapted points and frozen flag included.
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
    const swap_counters::Vector{UInt64}  # K - 1: blocks drawn by the swap stream of each adjacent pair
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
        si.cell == s1.cell || throw(ArgumentError("replica $i has cell = $(si.cell), expected $(s1.cell)"))
        si.λ == s1.λ || throw(ArgumentError("replica $i has λ = $(si.λ), expected $(s1.λ)"))
        is_open_time(si) == is_open_time(s1) ||
            throw(ArgumentError("replica $i has a different imaginary-time boundary condition than replica 1"))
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
        systems, moves, rungs, SwapStatistics(length(systems), 1), true, 0, false, Int128(seed), zeros(UInt64, length(systems) - 1),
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

# The swap decision of adjacent pair `(i, i + 1)`: the Metropolis test of `Δ` on the next uniform of
# the Philox stream of the pair, block `swap_counters[i]` of stream `i` under the key of the ladder seed
# (all 128 bits of it, mixed as `replica_seed` mixes them). Every executor, and every rank of `MPIEx`,
# draws the decision of a pair from this stream, so the chain is the same whichever executor runs it;
# distinct pairs and successive rounds of one pair draw from distinct blocks, so no two decisions share
# a uniform.
swap_accepted(t::Tempering, i::Int, Δ::Float64) = metropolis(swap_stream(t, i, view(t.swap_counters, i)), Δ)

swap_stream(t::Tempering, i::Int, counter) = PhiloxStream(ladder_key(t.seed), i, counter)

"""
    swap_uniform(t::Tempering, i::Int) -> Float64

The uniform in [0, 1) that the next swap attempt of the adjacent pair `(i, i + 1)` compares with
`exp(Δ)`, read without drawing it: block `n` of the Philox stream `i` under the key of the ladder
seed, where `n` counts the attempts of that pair so far. Distinct pairs, and successive attempts of
one pair, draw distinct blocks. The count is part of the ladder state: it survives the moves of the
points by [`adapt_ladder!`](@ref) and a checkpoint ([`write_state`](@ref)), and under [`MPIEx`](@ref)
every rank holds it after a call. Throws an `ArgumentError` unless `1 <= i < length(t)`.
"""
function swap_uniform(t::Tempering, i::Int)
    1 <= i < length(t) || throw(ArgumentError("pair index $i is outside 1:$(length(t) - 1)"))
    return uniform(swap_stream(t, i, Ref(t.swap_counters[i])))
end

function ladder_key(seed::Int128)
    bits = reinterpret(UInt128, seed)
    return splitmix64(splitmix64(UInt64(bits & typemax(UInt64))) ⊻ UInt64(bits >> 64))
end

# The swap of adjacent pair `(i, i + 1)` with both rungs in memory: the log ratio as the sum of the two
# `log_weight_ratio`s (`log_weight_difference`), the keyed decision, its record, and the exchange.
function swap_pair!(t::Tempering, i::Int)
    s_a, m_a = t.systems[i], t.moves[i]
    s_b, m_b = t.systems[i + 1], t.moves[i + 1]
    Δ = log_weight_difference(s_a, m_a, s_b, m_b)
    accepted = swap_accepted(t, i, Δ)
    record_swap!(t.stats, 1, i, acceptance_probability(Δ), accepted)
    accepted && swap_configurations!(s_a, m_a, s_b, m_b)
    return nothing
end

# One DEO communication round: attempt swaps on all disjoint even or odd adjacent pairs, recording
# each, then flip the parity.
function swap_round!(t::Tempering)
    for i in (t.even ? 1 : 2):2:(length(t) - 1)
        swap_pair!(t, i)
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
    ctx = Solo(s)
    for step in (offset + 1):(offset + chunk)
        select_and_step!(moves, cumulative, uniform(s.choices), s, tune, ctx)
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
[`ThreadedEx`](@ref), [`MPIEx`](@ref) on any number of ranks up to `length(t)`,
[`KernelEx`](@ref), or [`CheckerboardEx`](@ref)). `SerialEx`, `ThreadedEx` and `MPIEx` give
bit-identical results; `KernelEx` and `CheckerboardEx` use Philox streams and share the same
DEO swap schedule. Returns `nothing`.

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
`steps >= 4 (2^A - 1) swap_every`. Under `MPIEx` every rank holds the same swap statistics after
each stage and every rung, computes the same points and rebuilds every interior rung from the same
configurations, so an adapted ladder is the `SerialEx` one to the bit.
"""
function thermalise!(
        t::Tempering; steps::Integer, swap_every::Integer = 100,
        executor::AbstractExecutor = ThreadedEx(), adapt::Integer = 0,
    )
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    adapt >= 0 || throw(ArgumentError("adapt must be non-negative"))
    adapt == 0 && return run_tempering_thermalise!(t, Int(steps), Int(swap_every), executor)
    return thermalise_adapting!(n -> run_tempering_thermalise!(t, n, Int(swap_every), executor), t, Int(steps), Int(swap_every), Int(adapt))
end

function run_tempering_measure_local!(
        t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int,
        executor::AbstractExecutor,
    ) where {O <: Tuple}
    K = length(t)
    cumulatives = [check_measure(t.systems[i], t.moves[i], obs[i]) for i in 1:K]
    for i in 1:K
        select_stream!(obs[i], chain_label(t.systems[i]))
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
    run_tempering_measure!(t, obs, Int(steps), Int(swap_every), Int(every), executor)
    t.frozen = true
    return nothing
end

"""
    measure!(t::Tempering, observables; steps, swap_every = 100, every = 10, executor = ThreadedEx())

Apply `steps` local Monte Carlo moves per replica with frozen move sizes, sampling
`observables[i]` on replica `i` every `every` moves and performing one deterministic
even-odd swap round after every `swap_every` moves. `observables` is a vector of `length(t)`
tuples or named tuples, one per replica. Local exploration runs through `executor`
([`SerialEx`](@ref), [`ThreadedEx`](@ref), [`MPIEx`](@ref) on any number of ranks up to
`length(t)`, [`KernelEx`](@ref), or [`CheckerboardEx`](@ref)). Returns `nothing`.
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

"""
    AbstractMove

A Metropolis–Hastings update of a [`System`](@ref). Moves are passed to [`thermalise!`](@ref)
and [`measure!`](@ref) as a tuple, so selection is statically dispatched; a move is chosen
with probability proportional to its `weight`. Each move counts its attempts and acceptances. `Displace` and `Reshape` tune their size ([`move_size`](@ref))
towards a target acceptance window, and `OpenClose` its sector weight towards half of the
time in the G sector, during thermalisation; during measurement they are frozen.

The set of moves is closed: `Displace`, `MultiTryDisplace`, `EventChainDisplace`, `Reshape`,
`EndReshape`, `Permute`, `Wind`, `DelayedAcceptance` and the worm moves `OpenClose`, `AdvanceRecede` and
`Swap` share the system's scratch buffers and their detailed balance is tested against exact
results, so `AbstractMove` is
not an extension point: the functions that tune a move are internal, and [`propose!`](@ref),
[`accept!`](@ref) and [`reject!`](@ref) are public to check a move, not to implement one. It is
public so that a user can name it in a signature. A move instance holds mutable counters and its
tuned size, so it belongs to one chain; give every system its own moves ([`canonical_moves`](@ref),
[`worm_moves`](@ref)).
"""
abstract type AbstractMove end
derived_fields(::Type{<:AbstractMove}) = (:weight, :stats)

"""
    move_size(m::AbstractMove)

Current size of move `m`: the maximal displacement of [`Displace`](@ref), the maximal
window of [`Reshape`](@ref) and [`EndReshape`](@ref), the window of [`Permute`](@ref) and [`Swap`](@ref), the
winding quantum `1` of [`Wind`](@ref), the largest gap of [`OpenClose`](@ref) and the
largest step of [`AdvanceRecede`](@ref), in links.
A window is used clamped to at most M - 1 links of the system it is applied to, and a step of
`AdvanceRecede` to one link less than the largest gap of the open worm.
"""
function move_size end

"""Leave tuning: a move whose tuned size is not the last one tried sets it here."""
settle!(::AbstractMove) = nothing

"""Resume tuning: undo what `settle!` set, so that tuning continues where it stopped."""
resume!(::AbstractMove) = nothing

"""Throw an `ArgumentError` if the tuning of `move` has not found a usable size."""
check_tuned(::AbstractMove) = nothing

"""
    is_applicable(move::AbstractMove, sector::Sector.T) -> Bool

Whether `move` acts on configurations of `sector`. A move that does not is skipped by the
driver there, which is the identity kernel: [`Permute`](@ref), [`Wind`](@ref),
[`EndReshape`](@ref) and [`EventChainDisplace`](@ref) act on closed configurations
(`Sector.Z`) only, [`AdvanceRecede`](@ref) and [`Swap`](@ref) on an open worm (`Sector.G`)
only, [`Displace`](@ref), [`MultiTryDisplace`](@ref), [`Reshape`](@ref) and
[`OpenClose`](@ref) in both sectors, and [`DelayedAcceptance`](@ref) delegates to its wrapped
move. It is a query on the closed set of moves
([`AbstractMove`](@ref PathIntegralMonteCarlo.AbstractMove)), not an extension point.
"""
function is_applicable end

const TUNE_EVERY = 100

"""
Attempt and acceptance counts of one move, in total and in the current tuning window, held in
an array of four (`ATTEMPTED`, `ACCEPTED`, `WINDOW_ATTEMPTED`, `WINDOW_ACCEPTED`) so that a
chain of a batch holds them as a view; the batch itself holds them with a chain index.
"""
struct MoveStats{V <: AbstractArray{Int}}
    counts::V
end

MoveStats() = MoveStats(zeros(Int, 4))

const ATTEMPTED, ACCEPTED, WINDOW_ATTEMPTED, WINDOW_ACCEPTED = 1, 2, 3, 4

function selection_weight(weight::Real)
    0 < weight < Inf || throw(ArgumentError("weight must be positive and finite, got $weight"))
    return Float64(weight)
end

"""Fraction of accepted attempts since construction."""
function acceptance_rate(m::AbstractMove)
    c = m.stats.counts
    return c[ATTEMPTED] == 0 ? 0.0 : c[ACCEPTED] / c[ATTEMPTED]
end

"""Number of attempts since construction."""
attempts(m::AbstractMove) = m.stats.counts[ATTEMPTED]

function record!(c::MoveStats, accepted::Bool)
    n = c.counts
    # bounds: `MoveStats()` holds four counts, and a batch four per chain (`batched`)
    @inbounds begin
        n[ATTEMPTED] += 1
        n[WINDOW_ATTEMPTED] += 1
        if accepted
            n[ACCEPTED] += 1
            n[WINDOW_ACCEPTED] += 1
        end
    end
    return nothing
end

"""
Add `attempted` attempts, `accepted` of them accepted, to the totals of `c` and not to its tuning window: the
counting of an executor that runs its own passes and tunes on a window of its own (`CheckerboardEx`).
"""
function add_attempts!(c::MoveStats, attempted::Int, accepted::Int)
    n = c.counts
    # bounds: as in record!
    @inbounds begin
        n[ATTEMPTED] += attempted
        n[ACCEPTED] += accepted
    end
    return nothing
end

"""Acceptance rate over the current tuning window; starts the next window."""
function window_rate!(c::MoveStats)
    n = c.counts
    rate = n[WINDOW_ACCEPTED] / n[WINDOW_ATTEMPTED]
    n[WINDOW_ATTEMPTED] = 0
    n[WINDOW_ACCEPTED] = 0
    return rate
end

"""
    tuned_step(step, rate, step_min, step_max) -> Float64

The step of a displacement after a tuning window of acceptance `rate`: shrunk by 10 % below
20 % acceptance, grown by 10 % above 30 %, and kept within [`step_min`, `step_max`]. The single
rule by which `Displace`, `MultiTryDisplace` and the cells of a checkerboard tune their step,
during thermalisation only. The mobility of a worldline, its mean-square displacement per
step, is flat from 15 % to 30 % acceptance and falls beyond, and where the acceptance hardly
depends on the step it is largest at the largest step, which a window below that acceptance
reaches (ADR 0129).
"""
@inline function tuned_step(step::Float64, rate::Float64, step_min::Float64, step_max::Float64)
    rate < 0.2 && (step *= 0.9)
    rate > 0.3 && (step *= 1.1)
    return clamp(step, step_min, step_max)
end

window_full(c::MoveStats) = @inbounds(c.counts[WINDOW_ATTEMPTED]) >= TUNE_EVERY   # bounds: see record!

# The stream of the choices that do not depend on the configuration (which particle, slice and
# window a move takes): the one that all chains of a batch follow while the particle number is
# fixed, so that their lanes run the same move on the same indices, and the chain's own when
# the range of the particle index differs between chains.
@inline choice_stream(s) = fixed_particle_number(s) ? s.choices : s.rng

"""
    metropolis(rng, logratio) -> Bool

Accept with probability min(1, exp(`logratio`)), on exactly one uniform of `rng` whatever
`logratio` is; a NaN is rejected.

The uniform is drawn whether or not it is needed: a log-ratio that is zero in exact
arithmetic, such as that of a rigid displacement of a cycle whose pairs are all out of range,
comes out as rounding noise of either sign, and the sign depends on the exp, log1p and fused
multiply-adds of the device. A draw that the sign decides would shift every later draw of the
chain between executors, which then no longer take the same decisions.

[`draw_metropolis`](@ref) is the same rule for a stream that is a value, and returns the stream
after the draw; `metropolis` is its answer for a generator that advances in place.
"""
@inline metropolis(rng::AbstractRNG, logratio::Float64) = first(draw_metropolis(rng, logratio))

"""
    draw_metropolis(rng, logratio) -> (accepted, rng′)

The acceptance test of [`metropolis`](@ref) and the generator after its one draw. The single
implementation of the rule: the moves of a system, the workgroup kernels, the tempering swaps and
the cells of a checkerboard all accept through it.
"""
@inline function draw_metropolis(rng, logratio::Float64)
    u, rng = draw_uniform(rng)
    return logratio >= 0 || u < exp(logratio), rng
end

# ---------------------------------------------------------------------------------------------
# The move protocol (docs/architecture/decisions/0134-move-protocol.md). A Metropolis move is
# three functions, and the driver `attempt!` is the one body that every move shares:
#
#   propose!(move, s, ctx)     draws the proposal, stages it in the scratch of `s` and returns
#                              a `Plan`; nothing of `s` that is configuration or cache changes
#   commit!(move, s, plan)     writes the staged proposal into the configuration and its caches
#   release!(move, s, plan)    frees the scratch that `propose!` claimed (a collected cycle),
#                              nothing for the moves that claim none
#
# `accept!` is `commit!`, the finishing of the staged force cache and `release!`; `reject!` is
# the force cache's discard and `release!`. The configuration is untouched until `commit!`, so
# there is nothing to restore. The acceptance uniform is drawn by the driver, after `propose!`
# and only for a plan that is possible. A refused plan claims no scratch.
#
# The public `accept!` and `reject!` check that the plan is possible and current; the driver
# calls the same bodies without the check, which its own control flow makes true.

"""
    Plan

What [`propose!`](@ref) returns: whether the proposal is possible ([`is_possible`](@ref)), its log
acceptance ratio ([`log_acceptance`](@ref)) that the driver compares with a uniform, the isbits
`data` that `commit!` and `release!` need, whose type is the move's, and the `stamp` that ties
the plan to the proposal of its system that is current. A plan is not possible for an attempt
that the move refuses before it has a proposal (no particle to move, an empty candidate set, a
proposal whose reverse could not be reached); a refused attempt is a rejection that draws no
acceptance uniform and stages nothing.
"""
struct Plan{D}
    possible::Bool
    logratio::Float64
    data::D
    stamp::Int
end

# Every host plan takes the next number of the proposals of its system; a workgroup plan is
# internal to the kernel and has stamp 0.
@inline function next_stamp(::Solo, s::System)
    stamp = s.work.proposals[] + 1
    s.work.proposals[] = stamp
    return stamp
end
@inline next_stamp(::Lanes, ::System) = 0
@inline Plan(ctx::Lanes, s::System, data, logratio::Float64) = Plan(true, logratio, data, next_stamp(ctx, s))
@inline refused(ctx::Lanes, s::System, data) = Plan(false, 0.0, data, next_stamp(ctx, s))

"""
    is_possible(plan::Plan) -> Bool

Whether the move had a proposal to stage. Only a possible plan is finished by
[`accept!`](@ref) or [`reject!`](@ref) and has [`log_ratios`](@ref).
"""
is_possible(plan::Plan) = plan.possible

"""
    log_acceptance(plan::Plan) -> Float64

The log acceptance ratio of a possible plan, the sum of the two parts of
[`log_ratios`](@ref), which the Metropolis test compares with a uniform.
"""
function log_acceptance(plan::Plan)
    plan.possible || throw(ArgumentError("a refused plan has no acceptance ratio"))
    return plan.logratio
end

"""
    propose!(move::AbstractMove, s::System, ctx::Lanes) -> Plan

Propose `move` on `s` in the execution context `ctx` without deciding it. [`Reshape`](@ref),
[`Permute`](@ref), [`Swap`](@ref), [`OpenClose`](@ref) and [`AdvanceRecede`](@ref) take any
[`Lanes`](@ref), the host [`Solo`](@ref) or the lanes of a workgroup, where the plan of the
leading lane is the proposal and the plans of the other lanes are placeholders; the other moves
take `Solo` only, and a workgroup runs them by its own kernels. The move draws from the generator
of `s`, stages the proposal in its scratch and returns the [`Plan`](@ref) with the log
acceptance ratio that [`metropolis`](@ref) takes. The configuration and its caches stay as they
were, so the proposal is finished by exactly one of [`accept!`](@ref) and [`reject!`](@ref),
which a test can force. Between `propose!` and that call nothing may touch `s`: no other
`propose!`, no move, no change of the configuration. Only [`log_ratios`](@ref) and the accessors
of the plan may be called.
"""
function propose! end

# the plan must be possible and the last one that `propose!` returned for `s`, not finished
function check_plan(s::System, plan::Plan)
    plan.possible || throw(ArgumentError("the plan is refused: there is no proposal to finish"))
    plan.stamp == s.work.proposals[] ||
        throw(ArgumentError("the plan is stale: it was finished, or `propose!` has run again since"))
    return nothing
end

"""
    accept!(move::AbstractMove, s::System, plan::Plan)

Make the proposal staged by `propose!` the configuration of `s`: write it, update the caches that
the move keeps and release the scratch. The `plan` must be possible and the last one that
`propose!(move, s, ctx)` returned for `s`, unfinished, with `s` untouched since, and its
proposal must have nonzero weight (a finite or positive [`log_acceptance`](@ref)): a proposal of
weight zero, such as an overlap of hard cores, is not a configuration and can only be rejected.
Otherwise it throws an `ArgumentError` and leaves `s` and the `plan` as they are. The `plan` is
spent afterwards.
"""
function accept!(move::AbstractMove, s::System, plan::Plan)
    check_plan(s, plan)
    plan.logratio == -Inf && throw(ArgumentError("a proposal of weight zero cannot be accepted; reject! it"))
    accept_staged!(move, s, plan)
    s.work.proposals[] += 1
    return nothing
end

"""
    reject!(move::AbstractMove, s::System, plan::Plan)

Discard the proposal staged by `propose!`, leaving `s` as it was before it, caches included. The
`plan` is subject to the conditions of [`accept!`](@ref) and spent afterwards.
"""
function reject!(move::AbstractMove, s::System, plan::Plan)
    check_plan(s, plan)
    reject_staged!(move, s, plan)
    s.work.proposals[] += 1
    return nothing
end

@inline function accept_staged!(move::AbstractMove, s::System, plan::Plan)
    commit!(move, s, plan)
    finish_force_proposal!(s, true)
    release!(move, s, plan)
    return nothing
end

@inline function reject_staged!(move::AbstractMove, s::System, plan::Plan)
    finish_force_proposal!(s, false)
    release!(move, s, plan)
    return nothing
end

release!(::AbstractMove, ::System, ::Plan) = nothing

"""
    attempt!(move::AbstractMove, s::System, ctx::Lanes) -> Bool

One Metropolis attempt of `move` on `s`: [`propose!`](@ref), then one uniform of the generator
of `s` decides (none for an attempt the move refuses), then [`accept!`](@ref) or
[`reject!`](@ref). Returns whether the proposal was accepted, on the leading lane of `ctx` (the
other lanes get `false`). The decision and the finishing of the proposal run on one lane
([`once`](@ref)). The lifted [`EventChainDisplace`](@ref) has its own method.
"""
@inline function attempt!(move::AbstractMove, s::System, ctx::Lanes)
    plan = propose!(move, s, ctx)
    plan.possible || return false   # nothing is staged, and no uniform is drawn
    return once(ctx, false) do
        accepted = metropolis(s.rng, plan.logratio)
        accepted ? accept_staged!(move, s, plan) : reject_staged!(move, s, plan)
        accepted
    end
end

# ---------------------------------------------------------------------------------------------
# Action pieces. All take bead positions as vectors and the system for L, τ, λ.

"""Pair action of the link (a → a′) against (b → b′) leaving slice `j`, with a and a′ displaced by `δ`."""
@inline function pair_link(
        s::System, a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        b::AbstractVector{Float64}, b′::AbstractVector{Float64}, j::Int, δ = NoShift(),
    )
    if is_anisotropic(s.interaction) && has_bead_terms(s.interaction)
        cell = s.cell
        # bounds: anisotropic interactions require dim == 3 (checked by check_bead_terms)
        @inbounds begin
            g = bead_term_vec(
                s.interaction,
                min_image(a[1] + δ[1] - b[1], cell, 1),
                min_image(a[2] + δ[2] - b[2], cell, 2),
                min_image(a[3] + δ[3] - b[3], cell, 3),
            )
            g′ = bead_term_vec(
                s.interaction,
                min_image(a′[1] + δ[1] - b′[1], cell, 1),
                min_image(a′[2] + δ[2] - b′[2], cell, 2),
                min_image(a′[3] + δ[3] - b′[3], cell, 3),
            )
        end
        return slice_bead_pair_action(s, g, g′, j)
    end
    return slice_pair_action(s, link_geometry(s.interaction, a, a′, b, b′, δ, s.cell), j)
end

"""
Tabulate, in layer `slot` of `work.bead_terms`, the bead term (`bead_term`) of every bead of a
window of `m` links against the bead of every particle q of the near list on the slice of
that window bead: entry `[q, i, slot]` for the bead in column i of `window`, which lies on
slice `mod1(j0 + i - 1, M)`. `pair_sum_trial!` combines the entries of the two ends of a link,
so that each bead pair is evaluated once for its two links. Called after `mark_near!`, which
lists every particle for an interaction with bead terms. Does nothing for an interaction
without them.
"""
# Fill a single column `col` (slice `mod1(j0 + col - 1, M)`) of `s.work.bead_terms[:, col, slot]`.
@inline function bead_terms_col!(s::System, window::AbstractMatrix{Float64}, j0::Int, col::Int, slot::Int)
    has_bead_terms(s.interaction) || return nothing
    terms, rr_buf = s.work.bead_terms, s.work.pair_rr
    n = s.work.nnear[]
    checkbounds(terms, 1:n, col, slot)
    checkbounds(window, 1:s.dim, col)
    j = mod1(j0 + col - 1, s.M)
    if is_anisotropic(s.interaction)
        cell = s.cell
        # bounds: checkbounds above on terms and window; anisotropic interactions require dim == 3
        @inbounds begin
            ax, ay, az = window[1, col], window[2, col], window[3, col]
            for q in 1:n
                dx = min_image(ax - s.r[1, j, q], cell, 1)
                dy = min_image(ay - s.r[2, j, q], cell, 2)
                dz = min_image(az - s.r[3, j, q], cell, 3)
                terms[q, col, slot] = bead_term_vec(s.interaction, dx, dy, dz)
            end
        end
    else
        a = view(window, :, col)
        slice_squared_distances!(rr_buf, a, s.r, j, s.cell, n)
        # bounds: checkbounds above on terms and window; rr_buf has length ≥ capacity ≥ n
        @inbounds for q in 1:n
            terms[q, col, slot] = bead_term(s.interaction, rr_buf[q])
        end
    end
    return nothing
end

function bead_terms!(s::System, window::AbstractMatrix{Float64}, j0::Int, m::Int, slot::Int)
    has_bead_terms(s.interaction) || return nothing
    for i in 1:(m + 1)
        bead_terms_col!(s, window, j0, i, slot)
    end
    return nothing
end

# The sink of `pair_sum_trial!` that ignores the items.
@inline no_sink(k, q, u, present) = nothing

"""
Pair action of a proposed link (a on slice j → a′ on slice j+1), which is window link `i`
of trial layer `slot`, against the particles that `mark_near!` listed as near the moved
window, except `skip1` and `skip2`, whose own links on slice j are left out, and except
links that are absent in the G sector (`link_present`). With bead terms, the two ends of the
link are read from the table that the caller filled with `bead_terms!`. Every term of a listed
particle q is also stored in `pair_trial[q, i, slot]`, and a skipped one gets zero there, for
`commit_pairs!` to store once the proposal is accepted; a particle off the list has an exact
zero action and keeps its stale entry, which nothing reads. A term of `-Inf` (a hard-core
overlap, or a link the pair propagator gives zero weight) makes the proposal impossible
whatever the other terms are, so the sum stops there and returns `-Inf`; the trial layer is
then incomplete, which is harmless because a proposal of weight zero is never committed.
`sink(k, q, u, present)` is called for every item `k` of the near list, in order, with the particle `q`,
its action `u` (zero when it is skipped, `present` false), for a caller that wants the items and not
their sum.
"""
function pair_sum_trial!(
        s::System, a::AbstractVector{Float64}, a′::AbstractVector{Float64}, j::Int, skip1::Int, skip2::Int,
        i::Int, slot::Int, sink::F = no_sink,
    ) where {F}
    total = 0.0
    trial, near = s.work.pair_trial, s.work.near
    n = s.work.nnear[]
    open = worm_open(s)
    cached = pair_cached(s)
    checkbounds(s.r, :, j, :)
    cached && checkbounds(trial, :, i, slot)
    checkbounds(near, 1:n)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, i + 1, slot)
    if !has_bead_terms(s.interaction) && !vector_link(s.interaction) && j < s.M && s.dim <= 3
        rr_buf, rr′_buf, dd_buf = s.work.pair_rr, s.work.pair_rr_next, s.work.pair_sep[1]
        U = s.interaction
        exact = is_exact_propagator(U)
        if !pruned(s) && !exact
            slice_pair_link_geometry!(rr_buf, rr′_buf, dd_buf, a, a′, s.r, j, s.cell, n)
            # bounds: slice_pair_link_geometry! checked 1:n and trial was checked above
            @inbounds for q in 1:n
                if q == skip1 || q == skip2 || (open && !link_present(s, q, j))
                    cached && (trial[q, i, slot] = 0.0)
                    sink(q, q, 0.0, false)
                    continue
                end
                u = slice_pair_action(s, rr_buf[q], rr′_buf[q], dd_buf[q], j)
                u == -Inf && return -Inf
                cached && (trial[q, i, slot] = u)
                sink(q, q, u, true)
                total += u
            end
            return total
        elseif n >= 4
            # bounds: mark_near! fills near[1:n] ⊆ 1:N ≤ size(s.r, 3); rr_buf, rr′_buf, dd_buf have length ≥ N
            @inbounds indexed_slice_pair_link_geometry!(rr_buf, rr′_buf, dd_buf, near, a, a′, s.r, j, s.cell, n, exact)
            R = interaction_range(U)
            R2 = R * R
            no_core = link_zero_beyond_range(U)
            j′ = j + 1
            # bounds: indexed_slice_pair_link_geometry! checked 1:n and near holds particles of 1:N
            @inbounds for k in 1:n
                q = near[k]
                if q == skip1 || q == skip2 || (open && !link_present(s, q, j))
                    cached && (trial[q, i, slot] = 0.0)
                    sink(k, q, 0.0, false)
                    continue
                end
                rr, rr′, dd = rr_buf[k], rr′_buf[k], dd_buf[k]
                if no_core && (rr > R2 || rr′ > R2)
                    cached && (trial[q, i, slot] = 0.0)
                    sink(k, q, 0.0, true)
                    continue
                end
                link = link_reading(U, (rr, rr′, dd), rr, rr′)
                if exact && rr <= R2 && rr′ <= R2
                    link = link_reading(
                        U, joint_link(a, a′, view(s.r, :, j, q), view(s.r, :, j′, q), NoShift(), s.cell, R, rr, rr′, dd), rr, rr′,
                    )
                end
                u = slice_pair_action(s, link, j)
                u == -Inf && return -Inf
                cached && (trial[q, i, slot] = u)
                sink(k, q, u, true)
                total += u
            end
            return total
        end
    end
    # bounds: the checks above; the near list holds particles of 1:N (mark_near!), and q′ ∈ 1:N
    @inbounds for k in 1:n
        q = near[k]
        if q == skip1 || q == skip2 || (open && !link_present(s, q, j))
            cached && (trial[q, i, slot] = 0.0)
            sink(k, q, 0.0, false)
            continue
        end
        q′, j′ = successor(s, q, j)
        u = if has_bead_terms(s.interaction)
            slice_bead_pair_action(s, s.work.bead_terms[q, i, slot], s.work.bead_terms[q′, i + 1, slot], j)
        else
            pair_link(s, a, a′, view(s.r, :, j, q), view(s.r, :, j′, q′), j)
        end
        u == -Inf && return -Inf
        cached && (trial[q, i, slot] = u)
        sink(k, q, u, true)
        total += u
    end
    return total
end

"""
Pair action of the present link leaving bead j of particle p against the particles that
`mark_near!` listed for a window containing it, except `skip`, read from the cache (or
evaluated directly when `!pair_cached(s)`); links that are absent in the G sector are left
out. Every other entry is an exact zero.
"""
function cached_pair_sum(s::System, p::Int, j::Int, skip::Int)
    pair_cached(s) || return uncached_pair_sum(s, p, j, skip)
    total = 0.0
    near = s.work.near
    checkbounds(near, 1:s.work.nnear[])
    checkbounds(s.pairs, :, p, j)
    @inbounds for k in 1:s.work.nnear[] # bounds: the checks above, and the near list holds particles of 1:N
        q = near[k]
        (q == p || q == skip || !link_present(s, q, j)) && continue
        total += s.pairs[q, p, j]
    end
    return total
end

# `cached_pair_sum` evaluated from the positions. `sink` takes the items as in `pair_sum_trial!`; an absent link
# of `p` has none.
function uncached_pair_sum(s::System, p::Int, j::Int, skip::Int, sink::F = no_sink) where {F}
    link_present(s, p, j) || return 0.0
    total = 0.0
    near, n = s.work.near, s.work.nnear[]
    checkbounds(near, 1:n)
    checkbounds(s.r, :, j, p)
    p′, j′ = successor(s, p, j)
    a, a′ = view(s.r, :, j, p), view(s.r, :, j′, p′)
    open = worm_open(s)
    if !has_bead_terms(s.interaction) && !vector_link(s.interaction) && j < s.M && s.dim <= 3 && n >= 4
        rr_buf, rr′_buf, dd_buf = s.work.pair_rr, s.work.pair_rr_next, s.work.pair_sep[1]
        U = s.interaction
        exact = is_exact_propagator(U)
        # bounds: mark_near! fills near[1:n] ⊆ 1:N ≤ size(s.r, 3); rr_buf, rr′_buf, dd_buf have length ≥ N
        @inbounds indexed_slice_pair_link_geometry!(rr_buf, rr′_buf, dd_buf, near, a, a′, s.r, j, s.cell, n, exact)
        R = interaction_range(U)
        R2 = R * R
        no_core = link_zero_beyond_range(U)
        @inbounds for k in 1:n # bounds: indexed_slice_pair_link_geometry! checked 1:n; near ⊆ 1:N
            q = near[k]
            if q == p || q == skip || (open && !link_present(s, q, j))
                sink(k, q, 0.0, false)
                continue
            end
            rr, rr′, dd = rr_buf[k], rr′_buf[k], dd_buf[k]
            if no_core && (rr > R2 || rr′ > R2)
                sink(k, q, 0.0, true)
                continue
            end
            link = link_reading(U, (rr, rr′, dd), rr, rr′)
            if exact && rr <= R2 && rr′ <= R2
                link = link_reading(
                    U, joint_link(a, a′, view(s.r, :, j, q), view(s.r, :, j′, q), NoShift(), s.cell, R, rr, rr′, dd), rr, rr′,
                )
            end
            u = slice_pair_action(s, link, j)
            sink(k, q, u, true)
            total += u
        end
        return total
    end
    @inbounds for k in 1:n # bounds: the checks above, and the near list holds particles of 1:N
        q = near[k]
        if q == p || q == skip || (open && !link_present(s, q, j))
            sink(k, q, 0.0, false)
            continue
        end
        q′, _ = successor(s, q, j)
        u = pair_link(s, a, a′, view(s.r, :, j, q), view(s.r, :, j′, q′), j)
        sink(k, q, u, true)
        total += u
    end
    return total
end

"""
Pair action of the `m` present links of the chain starting at particle `p0`, slice `j0`, against
every particle, 1 ≤ m ≤ M so that the links lie on distinct slices. A pair with an absent link
holds zero in the cache, so when `pair_cached(s)` holds the sum reads every entry of the
column without testing which links are present; otherwise it evaluates each link over the near
particles of its worldline, one sum for each of the at most two worldlines of the window. The value
is that of the leading lane.
"""
function cached_window_action(ctx::Lanes, s::System, p0::Int, j0::Int, m::Int)
    interacting(s.interaction) || return 0.0
    checkbounds(s.r, :, j0, p0)
    1 <= m <= s.M || throw(ArgumentError("a chain of links needs 1 ≤ m ≤ M of them"))
    pair_cached(s) && return cached_links_action(ctx, s, p0, j0, m)
    m1 = min(m, s.M - j0 + 1)
    total = near_links_action(ctx, s, p0, j0, m1)
    m1 == m && return total
    return total + near_links_action(ctx, s, @inbounds(s.next[p0]), 1, m - m1) # bounds: p0 checked above
end

# The term `(i - 1) N + q` is the cached action of link `i` with the particle `q`.
function cached_links_action(ctx::Solo, s::System, p0::Int, j0::Int, m::Int)
    N, partials, pairs = nparticles(s), ctx.partials, s.pairs
    V = lane_count(m * N)
    checkbounds(partials, 1:V)
    # bounds: the check above, and those of the caller; chain_bead stays in 1:N × 1:M and q ∈ 1:N
    @inbounds for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        offset = (i - 1) * N
        if offset + N <= V   # the first V terms start their partial sums; the two arrays do not overlap (ivdep)
            @simd ivdep for q in 1:N
                partials[offset + q] = pairs[q, p, j]
            end
            partials[offset + p] = 0.0
        else
            for q in 1:N
                add_term!(partials, V, offset + q, q == p ? 0.0 : pairs[q, p, j])
            end
        end
    end
    return halve_partials!(partials, min(m * N, V))
end

function cached_links_action(ctx::Lanes, s::System, p0::Int, j0::Int, m::Int)
    N = nparticles(s)
    return lane_sum(ctx, m * N) do t
        i, q = divrem(t - 1, N)
        p, j = chain_bead(s, p0, j0 + i)
        # bounds: the checks of the caller; chain_bead stays in 1:N × 1:M and q + 1 ∈ 1:N
        @inbounds q + 1 == p ? 0.0 : s.pairs[q + 1, p, j]
    end
end

# The present links of worldline `p` from slice `j0` to `j0 + m - 1 ≤ M` against its near list, which the leading lane
# makes: the term `(i - 1) n + k` is the action of link `i` with the `k`-th particle of the list.
function near_links_action(ctx::Lanes, s::System, p::Int, j0::Int, m::Int)
    marked = once(() -> mark_worldline_near!(s, p), ctx, 0)
    (n,), _ = share(ctx, ((marked,), ()))
    return near_links_sum(ctx, s, p, j0, m, n)
end

function near_links_sum(ctx::Solo, s::System, p::Int, j0::Int, m::Int, n::Int)
    T = m * n
    T >= 1 || return 0.0
    q, V = ctx.partials, lane_count(T)
    checkbounds(q, 1:V)
    for i in 1:m
        offset = (i - 1) * n
        item(k, qk, u, present) = @inbounds add_term!(q, V, offset + k, u) # bounds: checkbounds(q, 1:V) above
        uncached_pair_sum(s, p, j0 + i - 1, 0, item)
    end
    return halve_partials!(q, min(T, V))
end

function near_links_sum(ctx::Lanes, s::System, p::Int, j0::Int, m::Int, n::Int)
    near = s.work.near
    checkbounds(near, 1:n)
    return lane_sum(ctx, m * n) do t
        i, k = divrem(t - 1, n)
        j = j0 + i
        # bounds: the check above and those of the caller; near holds particles of 1:N (mark_worldline_near!)
        @inbounds begin
            qk = near[k + 1]
            (qk == p || !link_present(s, qk, j)) && return 0.0
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, qk, j)
            return pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, qk), view(s.r, :, j′, q′), j)
        end
    end
end

# List the particles that may interact with a present link of worldline `p`; returns their number. The worldline whose
# successor is a head on slice 1 can span the gap, so its bounding sphere says nothing.
@inline function mark_worldline_near!(s::System, p::Int)
    if !pruned(s)
        mark_all!(s)
    elseif p == worm_head_predecessor(s)
        mark_all_present!(s)
    else
        mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
    end
    return s.work.nnear[]
end

function gather_chain!(buffer::AbstractMatrix{Float64}, s::System, p0::Int, j0::Int, m::Int)
    check_window(s, buffer, p0, j0, m)
    @inbounds for i in 0:m # bounds: check_window
        p, j = chain_bead(s, p0, j0 + i)
        for d in 1:s.dim
            buffer[d, i + 1] = s.r[d, j, p]
        end
    end
    return buffer
end

"""
Propose a window of m links: columns 1..m+1 of `bridge` become a free-particle bridge from
`start` to `finish` with interior beads sampled by [`levy_bridge!`](@ref).
"""
function propose_bridge!(
        s::System, bridge::AbstractMatrix{Float64}, start::AbstractVector{Float64}, finish::AbstractVector{Float64}, m::Int,
    )
    for d in 1:s.dim
        bridge[d, 1] = start[d]
        bridge[d, m + 1] = finish[d]
    end
    levy_bridge!(s.rng, view(bridge, :, 1:(m + 1)), s.cell, s.τ, s.λ)
    # keep the last column bit-identical to the stored bead: the bridge moves it to an image
    # of itself and wraps it back, which need not return the same number. The first column
    # is only wrapped, which leaves a stored bead as it is.
    for d in 1:s.dim
        bridge[d, m + 1] = finish[d]
    end
    return bridge
end

# Index k ∈ 1:n drawn with probability weights[k] / total. `skip` is an index of zero weight, never
# returned; the last line covers a draw beyond the rounded total.
@inline function draw_categorical(rng, weights::AbstractVector{Float64}, n::Int, total::Float64, skip::Int = 0)
    u = uniform(rng) * total
    acc = 0.0
    # bounds: k ∈ 1:n ≤ length(weights)
    @inbounds for k in 1:n
        acc += weights[k]
        if u <= acc && k != skip
            return k
        end
    end
    return skip == n ? n - 1 : n
end

# The particles of the permutation cycle of `start` go to `w.cycle`, flagged in `w.incycle` when
# `mark`; `clear_cycle!` resets the flags.
@inline function collect_cycle!(w, s, start::Int, mark::Bool)
    ncycle = 0
    q = start
    # bounds: permutation is a bijection on 1:N, so ncycle ≤ N and q ∈ 1:N
    @inbounds while true
        ncycle += 1
        w.cycle[ncycle] = q
        mark && (w.incycle[q] = true)
        q = s.next[q]
        q == start && break
    end
    return ncycle
end

@inline function clear_cycle!(w, ncycle::Int)
    # bounds: c ∈ 1:ncycle ≤ N and w.cycle[c] ∈ 1:N
    @inbounds for c in 1:ncycle
        w.incycle[w.cycle[c]] = false
    end
    return nothing
end

"""
Change of the potential action -τ Σ V over the interior beads 2..m of the chain starting at
particle `p0`, slice `j0`, when they move to the columns of `new`. The new values are stored
in `pot` for `write_chain!`; the old ones come from the system's cache.
"""
function interior_potential_change!(
        pot::AbstractVector{Float64}, s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int,
        cols::UnitRange{Int} = 2:m,
    )
    ΔV = 0.0
    check_window(s, new, p0, j0, m)
    checkbounds(pot, cols)
    isempty(cols) || 1 <= first(cols) <= last(cols) <= m + 1 || throw(ArgumentError("the columns lie outside the window"))
    @inbounds for i in cols # bounds: check_window, cols ⊆ 1:(m + 1), and checkbounds(pot, cols)
        p, j = chain_bead(s, p0, j0 + i - 1)
        v = bead_potential(s, view(new, :, i), j)
        pot[i] = v
        ΔV += v - s.pot[j, p]
    end
    return -s.τ * ΔV
end

"""
Potential action -τ Σ V of columns `cols` of `new`, which are beads about to be created at
chain positions j0 + i - 1; the values are stored in `pot` for `write_chain!`.
"""
function new_potential!(pot::AbstractVector{Float64}, s::System, new::AbstractMatrix{Float64}, j0::Int, cols::UnitRange{Int})
    checkbounds(new, 1:s.dim, cols)
    checkbounds(pot, cols)
    V = 0.0
    @inbounds for i in cols # bounds: both checks above
        v = bead_potential(s, view(new, :, i), j0 + i - 1)
        pot[i] = v
        V += v
    end
    return -s.τ * V
end

"""Σ V over the cached potentials of chain positions j0 + i - 1, i ∈ `cols`, of the chain from `p0`."""
function cached_potential(s::System, p0::Int, j0::Int, cols::UnitRange{Int})
    V = 0.0
    for i in cols
        p, j = chain_bead(s, p0, j0 + i - 1)
        V += s.pot[j, p]
    end
    return V
end

@inline slice_force_weighted(s::System) = s.action isa Chin || is_open_time(s)
@inline weighted_force_delta(s::System, j::Int, Δj::Float64) = slice_force_weighted(s) ? force_weight(s, j) * Δj : Δj
@inline finish_force_delta(s::System, Δ::Float64) = slice_force_weighted(s) ? -Δ : -force_weight(s) * Δ

"""
Change of the force term of the action, -Σ_j `force_weight(s, j)` ΔΣ|F|² over the slices of chain
positions j0 + i - 1, i ∈ `cols`, of the chain from particle `p0`, when the bead there takes
column i of `new` and is present: a bead that moves (Reshape, Swap) or one that is created
(closing or advancing a worm). The window is shorter than M, so every slice is met once.
Zero unless the forces are coupled (`coupled_forces`).
"""
function force_change_placed(s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, cols::UnitRange{Int})
    coupled_forces(s) || return 0.0
    checkbounds(new, 1:s.dim, cols)
    Δ = 0.0
    for i in cols
        p, j = chain_bead(s, p0, j0 + i - 1)
        load_forces!(s, j)
        Δ += weighted_force_delta(s, j, move_bead!(s, p, view(new, :, i), true))
        propose_forces!(s, j)
    end
    return finish_force_delta(s, Δ)
end

"""
The same change for two chains, from particles `n1` and `n2`, whose beads on the same slices
take the columns of `newA` and `newB` (Permute).
"""
function force_change_placed(
        s::System, newA::AbstractMatrix{Float64}, n1::Int, newB::AbstractMatrix{Float64}, n2::Int, j0::Int, cols::UnitRange{Int},
    )
    coupled_forces(s) || return 0.0
    checkbounds(newA, 1:s.dim, cols)
    checkbounds(newB, 1:s.dim, cols)
    Δ = 0.0
    for i in cols
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        load_forces!(s, j)
        Δj = move_bead!(s, pa, view(newA, :, i), true)
        Δj += move_bead!(s, pb, view(newB, :, i), true)
        Δ += weighted_force_delta(s, j, Δj)
        propose_forces!(s, j)
    end
    return finish_force_delta(s, Δ)
end

"""
The same change when the beads at chain positions j0 + i - 1, i ∈ `cols`, of the chain from
particle `p0` leave the configuration (opening a worm, receding, removing a worldline).
"""
function force_change_removed(s::System, p0::Int, j0::Int, cols::UnitRange{Int})
    coupled_forces(s) || return 0.0
    Δ = 0.0
    for i in cols
        p, j = chain_bead(s, p0, j0 + i - 1)
        load_forces!(s, j)
        Δ += weighted_force_delta(s, j, move_bead!(s, p, view(s.work.trial, :, p), false))
        propose_forces!(s, j)
    end
    return finish_force_delta(s, Δ)
end

"""
The same change when column i, i ∈ `cols`, of `new` is the bead of a new particle N + 1 on
slice mod1(j0 + i - 1, M) (inserting a worldline, advancing by a whole worldline). Every
slice is met once, as the columns span at most M slices.
"""
function force_change_inserted(s::System, new::AbstractMatrix{Float64}, j0::Int, cols::UnitRange{Int})
    coupled_forces(s) || return 0.0
    checkbounds(new, 1:s.dim, cols)
    p = nparticles(s) + 1   # move_bead! checks that the system has a label for it
    Δ = 0.0
    for i in cols
        j = mod1(j0 + i - 1, s.M)
        load_forces!(s, j)
        Δ += weighted_force_delta(s, j, move_bead!(s, p, view(new, :, i), true))
        propose_forces!(s, j)
    end
    return finish_force_delta(s, Δ)
end

"""
The same change when the first `ncycle` particles of `work.cycle` are displaced, their beads
taking the values `moved_cycle` holds on every slice (Displace). The beads keep whether
they are present.
"""
function force_change_shifted(s::System, ncycle::Int)
    coupled_forces(s) || return 0.0
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    checkbounds(w.moved_cycle, 1:s.dim, 1:s.M, 1:ncycle)
    Δ = 0.0
    for j in 1:s.M
        load_forces!(s, j)
        Δj = 0.0
        # bounds: the checks above, and the entries of w.cycle are particles of 1:N ⊆ 1:capacity,
        # which w.present holds (capacity entries by the System shape invariant)
        @inbounds for c in 1:ncycle
            p = w.cycle[c]
            Δj += move_bead!(s, p, view(w.moved_cycle, :, j, c), w.present[p])
        end
        Δ += weighted_force_delta(s, j, Δj)
        propose_forces!(s, j)
    end
    return finish_force_delta(s, Δ)
end

# ---------------------------------------------------------------------------------------------

"""
    Displace(step; weight = 1)

Rigid displacement of one permutation cycle by δ uniform in [-step, step]^dim. A particle is
chosen uniformly and its whole cycle moves, so the proposal is symmetric. The kinetic action
is unchanged; the acceptance is exp(-τ ΔΣV + ΔΣ ln ρ_pair) over the cycle's beads, its
links to other particles and the links between two of its members. A common shift keeps
those last separations only up to rounding, which can cross a step of the pair action
(a hard core, the edge of a table), so they are evaluated like the others. Acts in
both sectors: in the G sector the sums run over the present beads and links only, and the
beads of the worm's gap move with their worldline. Tuned towards 20–30 % acceptance ([`tuned_step`](@ref)), with
step ≤ L/2.
"""
struct Displace{F, S <: MoveStats} <: AbstractMove
    step::F       # a cell holding the current maximal displacement
    weight::Float64
    stats::S
end
derived_fields(::Type{<:Displace}) = (:step, :weight, :stats)

function Displace(step::Real; weight::Real = 1.0)
    0 < step < Inf || throw(ArgumentError("step must be positive and finite, got $step"))
    return Displace(fill(Float64(step)), selection_weight(weight), MoveStats())
end

move_size(m::Displace) = m.step[]
is_applicable(::Displace, ::Sector.T) = true

# Evaluate the pair-action change along links j = 1:(M - 1) of displaced worldline c (particle p)
# against partner worldline b[:, :, cb] (particle q) using precomputed separations, writing
# `pair_trial[q, j, c]` (and `pair_trial[p, j, e]` when `e > 0`, for two members of the same cycle).
@inline function displace_worldline_links_dim!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int, e::Int,
        open::Bool, logratio::Float64, ::Val{D},
    ) where {D}
    w = s.work
    rr_buf = w.pair_rr
    sx, sy, sz = w.pair_sep
    M, cell = s.M, s.cell
    U = s.interaction
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N, c, e ∈ 1:ncycle
        link = worldline_link_geometry(U, sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, j, cell, Val(D))
        u = slice_pair_action(s, link, j)
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        w.pair_trial[q, j, c] = present ? u : 0.0
        e > 0 && (w.pair_trial[p, j, e] = present ? u : 0.0)
        present && (logratio += u - s.pairs[q, p, j])
    end
    return logratio
end

function displace_worldline_links!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int, e::Int,
        open::Bool, logratio::Float64,
    )
    w = s.work
    sx, sy, sz = w.pair_sep
    worldline_separations!(sx, sy, sz, w.pair_rr, w.moved_cycle, c, b, cb, s.cell, s.M)
    s.dim == 3 && return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, logratio, Val(3))
    s.dim == 2 && return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, logratio, Val(2))
    return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, logratio, Val(1))
end

@inline function displace_worldline_links_uncached_dim!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
        open::Bool, logratio::Float64, ::Val{D},
    ) where {D}
    w = s.work
    rr_buf = w.pair_rr
    sx, sy, sz = w.pair_sep
    u_new = w.pair_mutual
    M, cell = s.M, s.cell
    U = s.interaction
    R = interaction_range(U)
    R2 = R * R
    no_core = link_zero_beyond_range(U)
    worldline_separations!(sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N, c ∈ 1:ncycle
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        present || continue
        if no_core && (rr_buf[j] > R2 || rr_buf[j + 1] > R2)
            u_new[j] = 0.0
            continue
        end
        link = worldline_link_geometry(U, sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, j, cell, Val(D))
        u = slice_pair_action(s, link, j)
        u == -Inf && return -Inf
        u_new[j] = u
    end
    worldline_separations!(sx, sy, sz, rr_buf, s.r, p, s.r, q, s.cell, M)
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        present || continue
        if no_core && (rr_buf[j] > R2 || rr_buf[j + 1] > R2)
            logratio += u_new[j]
            continue
        end
        link = worldline_link_geometry(U, sx, sy, sz, rr_buf, s.r, p, s.r, q, j, cell, Val(D))
        u_old = slice_pair_action(s, link, j)
        logratio += u_new[j] - u_old
    end
    return logratio
end

function displace_worldline_links_uncached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
        open::Bool, logratio::Float64,
    )
    s.dim == 3 && return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, logratio, Val(3))
    s.dim == 2 && return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, logratio, Val(2))
    return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, logratio, Val(1))
end

# Evaluate all M pair-action links between cycle member `c` (particle `p`, successor `c′`)
# and partner `q` whose trial worldline sits at `(b, cb)` with slice-1 successor `(b, cb′)`,
# recording into `w.pair_trial` (and symmetrically into layer `e` when `e > 0`).
function displace_pair_cached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, e::Int, open::Bool, logratio::Float64,
    )
    w = s.work
    rr_buf = w.pair_rr
    M, dim = s.M, s.dim
    # bounds: c, c′, e ∈ 1:ncycle ≤ N, cb, cb′ in axes(b, 3), p, q ∈ 1:N, j ∈ 1:M under the System shape invariant
    @inbounds if has_bead_terms(s.interaction)
        if is_anisotropic(s.interaction)
            g = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c), view(b, :, 1, cb), s.cell)
            for j in 1:(M - 1)
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, j + 1, c), view(b, :, j + 1, cb), s.cell)
                u = slice_bead_pair_action(s, g, g′, j)
                g = g′
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                w.pair_trial[q, j, c] = present ? u : 0.0
                e > 0 && (w.pair_trial[p, j, e] = present ? u : 0.0)
                present && (logratio += u - s.pairs[q, p, j])
            end
            if !is_open_time(s)
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell)
                u = slice_bead_pair_action(s, g, g′, M)
                present = !open || (link_present(s, p, M) && link_present(s, q, M))
                w.pair_trial[q, M, c] = present ? u : 0.0
                e > 0 && (w.pair_trial[p, M, e] = present ? u : 0.0)
                present && (logratio += u - s.pairs[q, p, M])
            end
        else
            worldline_squared_distances!(rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
            g = bead_term(s.interaction, rr_buf[1])
            for j in 1:(M - 1)
                g′ = bead_term(s.interaction, rr_buf[j + 1])
                u = slice_bead_pair_action(s, g, g′, j)
                g = g′
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                w.pair_trial[q, j, c] = present ? u : 0.0
                e > 0 && (w.pair_trial[p, j, e] = present ? u : 0.0)
                present && (logratio += u - s.pairs[q, p, j])
            end
            if !is_open_time(s)
                g′ = bead_term(s.interaction, squared_distance(view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell))
                u = slice_bead_pair_action(s, g, g′, M)
                present = !open || (link_present(s, p, M) && link_present(s, q, M))
                w.pair_trial[q, M, c] = present ? u : 0.0
                e > 0 && (w.pair_trial[p, M, e] = present ? u : 0.0)
                present && (logratio += u - s.pairs[q, p, M])
            end
        end
    elseif dim <= 3
        logratio = displace_worldline_links!(s, b, c, cb, p, q, e, open, logratio)
        if !is_open_time(s)
            u = pair_link(
                s, view(w.moved_cycle, :, M, c), view(w.moved_cycle, :, 1, c′),
                view(b, :, M, cb), view(b, :, 1, cb′), M,
            )
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            w.pair_trial[q, M, c] = present ? u : 0.0
            e > 0 && (w.pair_trial[p, M, e] = present ? u : 0.0)
            present && (logratio += u - s.pairs[q, p, M])
        end
    else
        M_links = link_count(s)
        for j in 1:M_links
            j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
            u = pair_link(
                s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                view(b, :, j, cb), view(b, :, j′, cbj′), j,
            )
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            w.pair_trial[q, j, c] = present ? u : 0.0
            e > 0 && (w.pair_trial[p, j, e] = present ? u : 0.0)
            present && (logratio += u - s.pairs[q, p, j])
        end
    end
    if is_open_time(s)
        @inbounds begin # bounds: same System shape invariant as above (c, e ∈ 1:ncycle ≤ N, p, q ∈ 1:N)
            w.pair_trial[q, M, c] = 0.0
            e > 0 && (w.pair_trial[p, M, e] = 0.0)
        end
    end
    return logratio
end

# Uncached analogue of `displace_pair_cached!`: computes `u(trial) - u(old)` directly without
# reading or writing `s.pairs` or `w.pair_trial`.
function displace_pair_uncached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, open::Bool, logratio::Float64,
    )
    w = s.work
    rr_buf = w.pair_rr
    M, dim = s.M, s.dim
    # bounds: c, c′ ∈ 1:ncycle ≤ N, cb, cb′ in axes(b, 3), p, q ∈ 1:N, j ∈ 1:M under the System shape invariant
    @inbounds if has_bead_terms(s.interaction)
        if is_anisotropic(s.interaction)
            g = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c), view(b, :, 1, cb), s.cell)
            g_old = bead_term_at(s.interaction, view(s.r, :, 1, p), view(s.r, :, 1, q), s.cell)
            for j in 1:(M - 1)
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, j + 1, c), view(b, :, j + 1, cb), s.cell)
                u = slice_bead_pair_action(s, g, g′, j)
                g = g′
                g_old′ = bead_term_at(s.interaction, view(s.r, :, j + 1, p), view(s.r, :, j + 1, q), s.cell)
                u_old = slice_bead_pair_action(s, g_old, g_old′, j)
                g_old = g_old′
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                present && (logratio += u - u_old)
            end
            if !is_open_time(s)
                p′, q′ = s.next[p], s.next[q]
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell)
                u = slice_bead_pair_action(s, g, g′, M)
                g_old′ = bead_term_at(s.interaction, view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell)
                u_old = slice_bead_pair_action(s, g_old, g_old′, M)
                present = !open || (link_present(s, p, M) && link_present(s, q, M))
                present && (logratio += u - u_old)
            end
        else
            rr_old = w.pair_sep[1]
            worldline_squared_distances!(rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
            worldline_squared_distances!(rr_old, s.r, p, s.r, q, s.cell, M)
            g = bead_term(s.interaction, rr_buf[1])
            g_old = bead_term(s.interaction, rr_old[1])
            for j in 1:(M - 1)
                g′ = bead_term(s.interaction, rr_buf[j + 1])
                u = slice_bead_pair_action(s, g, g′, j)
                g = g′
                g_old′ = bead_term(s.interaction, rr_old[j + 1])
                u_old = slice_bead_pair_action(s, g_old, g_old′, j)
                g_old = g_old′
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                present && (logratio += u - u_old)
            end
            if !is_open_time(s)
                p′, q′ = s.next[p], s.next[q]
                g′ = bead_term(s.interaction, squared_distance(view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell))
                u = slice_bead_pair_action(s, g, g′, M)
                g_old′ = bead_term(s.interaction, squared_distance(view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell))
                u_old = slice_bead_pair_action(s, g_old, g_old′, M)
                present = !open || (link_present(s, p, M) && link_present(s, q, M))
                present && (logratio += u - u_old)
            end
        end
    elseif dim <= 3
        logratio = displace_worldline_links_uncached!(s, b, c, cb, p, q, open, logratio)
        if !is_open_time(s)
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            if present
                p′, q′ = s.next[p], s.next[q]
                u = pair_link(
                    s, view(w.moved_cycle, :, M, c), view(w.moved_cycle, :, 1, c′),
                    view(b, :, M, cb), view(b, :, 1, cb′), M,
                )
                u_old = pair_link(
                    s, view(s.r, :, M, p), view(s.r, :, 1, p′),
                    view(s.r, :, M, q), view(s.r, :, 1, q′), M,
                )
                logratio += u - u_old
            end
        end
    else
        M_links = link_count(s)
        for j in 1:M_links
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            present || continue
            j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
            p′, _ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            u = pair_link(
                s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                view(b, :, j, cb), view(b, :, j′, cbj′), j,
            )
            u_old = pair_link(
                s, view(s.r, :, j, p), view(s.r, :, j′, p′),
                view(s.r, :, j, q), view(s.r, :, j′, q′), j,
            )
            logratio += u - u_old
        end
    end
    return logratio
end

# the cycle that a displacement moves, held in `s.work.cycle` and flagged in `s.work.incycle`
struct CycleData
    ncycle::Int
end

# The components of a uniform shift in [-step, step]^dim that fill whole pairs of deviates;
# returns the next component.
@inline function draw_shift_pairs!(rng::AbstractRNG, shift::AbstractVector{Float64}, dim::Int, step::Float64)
    d = 1
    while d < dim
        u1, u2 = uniform2(rng)
        shift[d] = step * (2 * u1 - 1)
        shift[d + 1] = step * (2 * u2 - 1)
        d += 2
    end
    return d
end

# Draw a uniform shift in [-step, step]^dim into `shift[1:dim]`, for the host moves and the
# workgroup kernels alike, which read the same stream.
@inline function draw_shift!(rng::AbstractRNG, shift::AbstractVector{Float64}, dim::Int, step::Float64)
    d = draw_shift_pairs!(rng, shift, dim, step)
    d == dim && (shift[d] = step * (2 * uniform(rng) - 1))
    return nothing
end

# `draw_shift!` followed by one uniform deviate in [0, 1), which is returned.
@inline function draw_shift_and_uniform!(rng::AbstractRNG, shift::AbstractVector{Float64}, dim::Int, step::Float64)
    d = draw_shift_pairs!(rng, shift, dim, step)
    d == dim || return uniform(rng)
    u, u_sel = uniform2(rng)
    shift[d] = step * (2 * u - 1)
    return u_sel
end

# Two-endpoint trial wavefunction log-ratio for a single-particle OpenTime displacement whose
# proposed beads sit in layer 1 of `s.work.moved_cycle`.
@inline function displace_log_trial_diff(s::System, p::Int)
    w = s.work
    Δ1 = log_trial_diff(s, 1, p, view(w.moved_cycle, :, 1, 1))
    Δ1 == -Inf && return -Inf
    ΔM = log_trial_diff(s, s.M, p, view(w.moved_cycle, :, s.M, 1))
    ΔM == -Inf && return -Inf
    return Δ1 + ΔM
end

# Full pair-action change for a shifted cycle in `w.cycle[1:ncycle]` (shared by `Displace`
# and `DelayedAcceptance{Displace}` stage 2). Starts accumulating from `logratio` so
# `Displace` preserves exact summation order.
function displace_full_pairs!(s::System, ncycle::Int, δ::Float64, step::Float64, logratio::Float64 = 0.0)
    interacting(s.interaction) || return logratio
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    cached = pair_cached(s)
    cells_on = cells_active(s)
    jc = centre_slice(s)
    open = worm_open(s)
    ph = worm_head_predecessor(s)
    ε = shift_rounding(s, step, ncycle)
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `w.cycle[1:ncycle]` holds distinct
    # particles of `1:N`, and each column `c` of `partners` (`capacity × capacity`) receives
    # distinct particles other than its member `p` (each `q ∉ cycle` at most once here, each
    # other cycle member at most once below), so `npartners[c] ≤ N - 1` and every access lies
    # within the `System` shape invariant.
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        # the cycle was collected along the permutation, so bead 1 of its successor
        # s.next[p] is bead 1 of the next member
        c′ = c == ncycle ? 1 : c + 1
        cached && (w.npartners[c] = 0)
        use_cells = cells_on && p != ph
        moved_centre = view(w.moved_cycle, :, jc, c)
        if use_cells
            mark_displaced!(s, p, moved_centre, δ, ε)
            n_cand = w.nnear[]
        else
            n_cand = nparticles(s)
        end
        for k in 1:n_cand
            q = use_cells ? w.near[k] : k
            # a member of the cycle is shifted too and is evaluated in the loop below; a
            # particle out of range before and after has exact-zero pair actions, and
            # commit_worldline_pairs! leaves its entry as it is
            (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
            q′ = s.next[q]
            if cached
                w.npartners[c] += 1
                w.partners[w.npartners[c], c] = q
                logratio = displace_pair_cached!(s, s.r, c, c′, q, q′, p, q, 0, open, logratio)
            else
                logratio = displace_pair_uncached!(s, s.r, c, c′, q, q′, p, q, open, logratio)
            end
            # weight zero: the remaining links cannot change it
            logratio == -Inf && return -Inf
        end
    end
    # Links between members c < e of the cycle, both shifted: the separations equal the old
    # ones up to rounding, Δu_{pq,j} = u(shifted) - u(cached), which is zero except where
    # rounding crosses a step of u. A pair within the range bound can sit at the edge of
    # the range and is evaluated. A pair apart by more than the rounding of the shift
    # (`shift_rounding`) is out of range before and after, with an exact zero in the
    # cache and in the action, and is skipped. Each evaluated term goes to both members'
    # trial layers and both members list each other as partners, so that
    # commit_worldline_pairs! stores exactly what the acceptance used.
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; each pair `(c, e)` is visited once, so
    # partner counts stay ≤ N - 1 within `partners` (`capacity × capacity`)
    @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
        p, q = w.cycle[c], w.cycle[e]
        apart(s, p, q, ε) && continue
        c′, e′ = c + 1, e == ncycle ? 1 : e + 1
        if cached
            w.npartners[c] += 1
            w.partners[w.npartners[c], c] = q
            w.npartners[e] += 1
            w.partners[w.npartners[e], e] = p
            logratio = displace_pair_cached!(s, w.moved_cycle, c, c′, e, e′, p, q, e, open, logratio)
        else
            logratio = displace_pair_uncached!(s, w.moved_cycle, c, c′, e, e′, p, q, open, logratio)
        end
        logratio == -Inf && return -Inf
    end
    return logratio
end

# Pick a random cycle, draw a uniform shift in `[-step, step]^dim`, fill `w.moved_cycle` and
# `w.pot_cycle`, and return `(ncycle, Δ_ext)` (shared by `Displace` and `DelayedAcceptance{Displace}`).
@inline function propose_displace_shift!(s::System, step::Float64)
    rng, w = s.rng, s.work
    p0 = rand_range(choice_stream(s), 1, nparticles(s))
    ncycle = collect_cycle!(w, s, p0, true)
    draw_shift!(rng, w.shift, s.dim, step)
    Δ_ext = 0.0
    # bounds: collect_cycle! wrote ncycle ≤ N particles of 1:N to w.cycle; j ∈ 1:M, d ∈ 1:dim
    # under the System shape invariant
    @inbounds for c in 1:ncycle, j in 1:s.M
        pc = w.cycle[c]
        for d in 1:s.dim
            x = wrap(s.r[d, j, pc] + w.shift[d], s.cell, d)
            w.point[d] = x
            w.moved_cycle[d, j, c] = x
        end
        v = bead_potential(s, w.point, j)
        w.pot_cycle[j, c] = v
        # an absent bead keeps its stale potential up to date but has no weight
        bead_present(s, pc, j) && (Δ_ext -= s.τ * (v - s.pot[j, pc]))
    end
    return (ncycle, Δ_ext)
end

@inline function propose!(move::Displace, s::System, ctx::Solo)
    nparticles(s) >= 1 || return refused(ctx, s, CycleData(0))   # an empty grand-canonical system has nothing to move
    step = move.step[]
    ncycle, logratio = propose_displace_shift!(s, step)
    if is_open_time(s)
        Δt = displace_log_trial_diff(s, s.work.cycle[1])
        Δt == -Inf && return Plan(ctx, s, CycleData(ncycle), -Inf)
        logratio += Δt
    end
    logratio += force_change_shifted(s, ncycle)
    if interacting(s.interaction)
        logratio = displace_full_pairs!(s, ncycle, sqrt(sum_abs2(s.work.shift)), step, logratio)
    end
    return Plan(ctx, s, CycleData(ncycle), logratio)
end

function commit!(::Displace, s::System, plan::Plan{CycleData})
    w = s.work
    # bounds: the cycle was collected by propose! (ncycle ≤ N particles of 1:N in w.cycle), and
    # commit_worldline_pairs! reads the partner columns that it filled
    @inbounds for c in 1:plan.data.ncycle
        p = w.cycle[c]
        move_worldline!(s, p, view(w.moved_cycle, :, :, c), view(w.pot_cycle, :, c))
        commit_worldline_pairs!(s, p, c)
    end
    return nothing
end

release!(::Displace, s::System, plan::Plan{CycleData}) = clear_cycle!(s.work, plan.data.ncycle)

# Finite lower and upper step bounds for `Displace` and `MultiTryDisplace`: `[1e-3 h, h]` on
# periodic and mixed cells (`h = min_periodic_half`), and a finite cloud-based window on all-open cells.
@inline function displace_step_bounds(s::System)
    h = min_periodic_half(s.cell)
    isfinite(h) && return 1.0e-3 * h, h
    scale = max(cloud_size(s.potential, s.λ, s.β), sqrt(2 * s.λ * s.β))
    return 1.0e-3 * scale, 100.0 * scale
end

function tune_with_stats!(move::Displace, stats::MoveStats, s::System)
    window_full(stats) || return nothing
    rate = window_rate!(stats)
    lo, hi = displace_step_bounds(s)
    move.step[] = tuned_step(move.step[], rate, lo, hi)
    return nothing
end

tune!(move::Displace, s::System) = tune_with_stats!(move, move.stats, s)

# Exact log(exp(a) + exp(b)) without overflow, underflow, or @fastmath, handling -Inf cleanly.
@inline function logaddexp_exact(a::Float64, b::Float64)
    a == -Inf && return b
    b == -Inf && return a
    m = ifelse(a >= b, a, b)
    return m + log(exp(a - m) + exp(b - m))
end

"""
    MultiTryDisplace(step; trials = 8, weight = 1)

Multi-Try Metropolis rigid displacement of one permutation cycle (Liu, Liang and Wong 2000;
Calderhead 2014). A particle is chosen uniformly and its whole cycle moves. From the current
state x:

1. Draw K = `trials` independent displacements δ₁, …, δ_K uniform in [-step, step]^dim, giving
   trial states y_k = wrap(x + δ_k, L) with unnormalised weights w(y_k) = exp(Δ ln π(y_k)).
   Select y = y_j with probability w(y_j) / Σ_{k=1}^K w(y_k) (rejecting if all w(y_k) = 0).
2. Draw K - 1 reference displacements δ₁*, …, δ_{K-1}* uniform in [-step, step]^dim around y,
   giving x_m* = wrap(y + δ_m*, L) for m = 1, …, K - 1, and set x_K* = x (with w(x_K*) = 1).
3. Accept y with probability

       A(x → y) = min(1, (Σ_{k=1}^K w(y_k)) / (Σ_{m=1}^K w(x_m*))),

   evaluated in log-space with exact log-sum-exp.

Because the box proposal T(x, y) is symmetric and every particle in the cycle selects the same
cycle with the same probability, the move satisfies exact detailed balance in both sectors and
both ensembles (docs/derivations.md). On `KernelEx` with `lanes_per_chain > 1`, all lanes in
the workgroup evaluate the K trial and K - 1 reference proposals in parallel. Tuned towards
20–30 % acceptance ([`tuned_step`](@ref)), with step ≤ L/2.
"""
struct MultiTryDisplace{F, S <: MoveStats} <: AbstractMove
    step::F       # a cell holding the current maximal displacement
    trials::Int   # number of trial proposals K >= 1
    weight::Float64
    stats::S
end
derived_fields(::Type{<:MultiTryDisplace}) = (:step, :weight, :stats)

function MultiTryDisplace(step::Real; trials::Integer = 8, weight::Real = 1.0)
    0 < step < Inf || throw(ArgumentError("step must be positive and finite, got $step"))
    trials >= 1 || throw(ArgumentError("trials must be at least 1, got $trials"))
    return MultiTryDisplace(fill(Float64(step)), Int(trials), selection_weight(weight), MoveStats())
end

move_size(m::MultiTryDisplace) = m.step[]
is_applicable(::MultiTryDisplace, ::Sector.T) = true

# Evaluate Δ ln π(z) = ln π(z) - ln π(x) for the cycle `w.cycle[1:ncycle]` displaced by `shift`
# from x (when `from_chosen == false`) or from y_j = wrap(x + chosen, L) (when `from_chosen == true`).
# `rounding` is the `shift_rounding` of one shift of the cycle. Leaves `s` and `s.forces` unmodified; returns -Inf on any hard-core overlap.
function eval_multitry_displace_trial(
        s::System, ncycle::Int, shift::AbstractVector{Float64},
        from_chosen::Bool, chosen::AbstractVector{Float64}, δ_chosen::Float64, rounding::Float64,
    )
    w = s.work
    M, cell, τ, dim = s.M, s.cell, s.τ, s.dim
    coupled = coupled_forces(s)
    has_int = interacting(s.interaction)
    store_moved = coupled || has_int || is_open_time(s)
    logratio = 0.0
    # bounds: ncycle ≤ N, j ∈ 1:M, d ∈ 1:dim on System arrays
    @inbounds for c in 1:ncycle, j in 1:M
        p = w.cycle[c]
        for d in 1:dim
            base = from_chosen ? wrap(s.r[d, j, p] + chosen[d], cell, d) : s.r[d, j, p]
            x = wrap(base + shift[d], cell, d)
            w.point[d] = x
            store_moved && (w.moved_cycle[d, j, c] = x)
        end
        v = bead_potential(s, w.point, j)
        bead_present(s, p, j) && (logratio -= τ * (v - s.pot[j, p]))
    end
    if is_open_time(s)
        Δt = displace_log_trial_diff(s, w.cycle[1])
        Δt == -Inf && return -Inf
        logratio += Δt
    end
    if coupled
        logratio += force_change_shifted(s, ncycle)
        finish_force_proposal!(s, false)
    end
    if has_int
        cached = pair_cached(s)
        cells_on = cells_active(s)
        jc = centre_slice(s)
        open = worm_open(s)
        ph = worm_head_predecessor(s)
        δ_shift = sqrt(sum_abs2(shift))
        δ_bound = from_chosen ? δ_chosen + δ_shift : δ_shift
        ε = from_chosen ? 2 * rounding : rounding
        M_links = link_count(s)
        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, q ∈ 1:N on System arrays
        @inbounds for c in 1:ncycle
            p = w.cycle[c]
            c′ = c == ncycle ? 1 : c + 1
            moved_centre = view(w.moved_cycle, :, jc, c)
            use_cells = cells_on && p != ph
            if use_cells
                mark_displaced!(s, p, moved_centre, δ_bound, ε)
                n_cand = w.nnear[]
            else
                n_cand = nparticles(s)
            end
            for k in 1:n_cand
                q = use_cells ? w.near[k] : k
                (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
                for j in 1:M_links
                    present = !open || (link_present(s, p, j) && link_present(s, q, j))
                    present || continue
                    j′, cj′ = j < M ? (j + 1, c) : (1, c′)
                    p′, _ = successor(s, p, j)
                    q′, _ = successor(s, q, j)
                    a, a′ = view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′)
                    b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
                    u = pair_link(s, a, a′, b, b′, j)
                    u == -Inf && return -Inf
                    u_old = cached ? s.pairs[q, p, j] : pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), b, b′, j)
                    logratio += u - u_old
                end
            end
        end
        if ncycle > 1
            # bounds: c, e ∈ 1:ncycle ≤ N, j ∈ 1:M on System arrays
            @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
                p, q = w.cycle[c], w.cycle[e]
                apart(s, p, q, ε) && continue
                c′, e′ = c + 1, e == ncycle ? 1 : e + 1
                for j in 1:M_links
                    present = !open || (link_present(s, p, j) && link_present(s, q, j))
                    present || continue
                    j′, cj′, ej′ = j < M ? (j + 1, c, e) : (1, c′, e′)
                    p′, _ = successor(s, p, j)
                    q′, _ = successor(s, q, j)
                    u = pair_link(
                        s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                        view(w.moved_cycle, :, j, e), view(w.moved_cycle, :, j′, ej′), j,
                    )
                    u == -Inf && return -Inf
                    u_old = cached ? s.pairs[q, p, j] : pair_link(
                            s, view(s.r, :, j, p), view(s.r, :, j′, p′),
                            view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                        )
                    logratio += u - u_old
                end
            end
        end
    end
    return logratio
end

# Materialise the accepted cycle displacement `chosen` into `w.moved_cycle`, `w.pot_cycle`,
# force proposals (when coupled), and cached pair trial tables (when `pair_cached(s)`),
# then commit it to `s`.
# the cycle of a multi-try displacement and the step its trials were drawn with; the chosen
# displacement is column 1 of `s.work.old_a`
struct MultiTryData
    ncycle::Int
    step::Float64
    log_sum_y::Float64
    log_sum_x::Float64
end

commit!(::MultiTryDisplace, s::System, plan::Plan{MultiTryData}) =
    commit_multitry_displace!(s, plan.data.ncycle, view(s.work.old_a, :, 1), plan.data.step)

function commit_multitry_displace!(s::System, ncycle::Int, chosen::AbstractVector{Float64}, step::Float64)
    w = s.work
    M, cell, dim = s.M, s.cell, s.dim
    # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, d ∈ 1:dim on System arrays
    @inbounds for c in 1:ncycle, j in 1:M
        p = w.cycle[c]
        for d in 1:dim
            x = wrap(s.r[d, j, p] + chosen[d], cell, d)
            w.point[d] = x
            w.moved_cycle[d, j, c] = x
        end
        w.pot_cycle[j, c] = bead_potential(s, w.point, j)
    end
    if coupled_forces(s)
        force_change_shifted(s, ncycle)
    end
    if interacting(s.interaction) && pair_cached(s)
        cells_on = cells_active(s)
        jc = centre_slice(s)
        δ = sqrt(sum_abs2(chosen))
        ε = shift_rounding(s, step, ncycle)
        open = worm_open(s) || is_open_time(s)
        ph = worm_head_predecessor(s)
        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, q ∈ 1:N on System arrays
        @inbounds for c in 1:ncycle
            p = w.cycle[c]
            c′ = c == ncycle ? 1 : c + 1
            w.npartners[c] = 0
            moved_centre = view(w.moved_cycle, :, jc, c)
            use_cells = cells_on && p != ph
            if use_cells
                mark_displaced!(s, p, moved_centre, δ, ε)
                n_cand = w.nnear[]
            else
                n_cand = nparticles(s)
            end
            for k in 1:n_cand
                q = use_cells ? w.near[k] : k
                (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
                w.npartners[c] += 1
                w.partners[w.npartners[c], c] = q
                for j in 1:M
                    present = !open || (link_present(s, p, j) && link_present(s, q, j))
                    j′, cj′ = j < M ? (j + 1, c) : (1, c′)
                    q′, _ = successor(s, q, j)
                    u = present ? pair_link(
                            s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                            view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                        ) : 0.0
                    w.pair_trial[q, j, c] = u
                end
            end
        end
        if ncycle > 1
            # bounds: c, e ∈ 1:ncycle ≤ N, j ∈ 1:M on System arrays
            @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
                p, q = w.cycle[c], w.cycle[e]
                apart(s, p, q, ε) && continue
                c′, e′ = c + 1, e == ncycle ? 1 : e + 1
                w.npartners[c] += 1
                w.partners[w.npartners[c], c] = q
                w.npartners[e] += 1
                w.partners[w.npartners[e], e] = p
                for j in 1:M
                    present = !open || (link_present(s, p, j) && link_present(s, q, j))
                    j′, cj′, ej′ = j < M ? (j + 1, c, e) : (1, c′, e′)
                    u = present ? pair_link(
                            s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                            view(w.moved_cycle, :, j, e), view(w.moved_cycle, :, j′, ej′), j,
                        ) : 0.0
                    w.pair_trial[q, j, c] = u
                    w.pair_trial[p, j, e] = u
                end
            end
        end
    end
    @inbounds for c in 1:ncycle # bounds: c ∈ 1:ncycle ≤ N
        p = w.cycle[c]
        move_worldline!(s, p, view(w.moved_cycle, :, :, c), view(w.pot_cycle, :, c))
        commit_worldline_pairs!(s, p, c)
    end
    # the workgroup kernel commits through here, so the force cache is finished here as well
    # (a second finish by `accept!` finds nothing proposed)
    finish_force_proposal!(s, true)
    return nothing
end

release!(::MultiTryDisplace, s::System, plan::Plan{MultiTryData}) = clear_cycle!(s.work, plan.data.ncycle)

function propose!(move::MultiTryDisplace, s::System, ctx::Solo)
    nparticles(s) >= 1 || return refused(ctx, s, MultiTryData(0, 0.0, -Inf, 0.0))
    rng, w = s.rng, s.work
    p = rand_range(choice_stream(s), 1, nparticles(s))
    ncycle = collect_cycle!(w, s, p, true)
    step = move.step[]
    K = move.trials
    chosen = view(w.old_a, :, 1)
    rounding = shift_rounding(s, step, ncycle)   # that of every trial, which leave `s` as it is
    log_sum_y = -Inf
    # Step 1: draw K forward trials y_k = wrap(x + δ_k, L) and select y_j with probability w(y_j) / Σ w(y_k)
    # via exact online weighted reservoir sampling.
    for _ in 1:K
        u_sel = draw_shift_and_uniform!(rng, w.shift, s.dim, step)
        lw = eval_multitry_displace_trial(s, ncycle, w.shift, false, chosen, 0.0, rounding)
        if lw != -Inf
            first_finite = log_sum_y == -Inf
            log_sum_y = logaddexp_exact(log_sum_y, lw)
            if first_finite || u_sel < exp(lw - log_sum_y)
                @inbounds for d in 1:s.dim # bounds: d ∈ 1:s.dim on chosen, w.shift
                    chosen[d] = w.shift[d]
                end
            end
        end
    end
    if log_sum_y == -Inf
        clear_cycle!(w, ncycle)   # a refused plan has nothing to release
        return refused(ctx, s, MultiTryData(ncycle, step, -Inf, 0.0))
    end

    # Step 2: draw K - 1 reference points x_m* = wrap(y_j + δ_m*, L) around y_j, plus x_K* = x (lw = 0).
    δ_chosen = sqrt(sum_abs2(chosen))
    log_sum_x = 0.0
    for _ in 1:(K - 1)
        draw_shift!(rng, w.shift, s.dim, step)
        lw_ref = eval_multitry_displace_trial(s, ncycle, w.shift, true, chosen, δ_chosen, rounding)
        log_sum_x = logaddexp_exact(log_sum_x, lw_ref)
    end

    # Step 3: y_j is accepted with probability min(1, Σ w(y_k) / Σ w(x_m*)).
    return Plan(ctx, s, MultiTryData(ncycle, step, log_sum_y, log_sum_x), log_sum_y - log_sum_x)
end

function tune!(move::MultiTryDisplace, s::System)
    window_full(move.stats) || return nothing
    rate = window_rate!(move.stats)
    lo, hi = displace_step_bounds(s)
    move.step[] = tuned_step(move.step[], rate, lo, hi)
    return nothing
end

"""
    Reshape(slices; weight = 1, target = (0.6, 0.8), scale = 1.0)

Regrows the interior of a window of `m` links, `m` uniform in 2..slices (at most M-1),
starting at a uniformly chosen bead and following the permutation across slice M. The
interior is sampled exactly from the free-particle bridge ([`levy_bridge!`](@ref)), so the
kinetic action cancels against the proposal and the acceptance is
exp(-τ ΔΣV + ΔΣ ln ρ_pair) over the window. Acts in both sectors; a window that meets the
gap of an open worm is left as it is. During [`thermalise!`](@ref) only, `slices` is tuned
towards the acceptance window `target = (low, high)` (default `(0.6, 0.8)`); during
[`measure!`](@ref) it is frozen so detailed balance is exact. With `scale = 1.0` (default)
`slices` adjusts additively by ±1 per tuning window; with `scale > 1.0` (for example
`target = (0.3, 0.5), scale = 1.25`) it scales geometrically (`ceil(slices * scale)` /
`floor(slices / scale)`), converging across large `M` in O(log M) windows.
"""
struct Reshape{C, S <: MoveStats} <: AbstractMove
    slices::C           # a cell holding the current largest window
    weight::Float64
    target_low::Float64
    target_high::Float64
    scale::Float64      # multiplicative tuning factor (>= 1.0); 1.0 gives additive ±1
    stats::S
end
derived_fields(::Type{<:Reshape}) = (:slices, :weight, :target_low, :target_high, :scale, :stats)

function window_tuning_params(target::Tuple{Real, Real}, scale::Real)
    lo, hi = Float64(target[1]), Float64(target[2])
    0.0 < lo <= hi < 1.0 ||
        throw(ArgumentError("target acceptance window must satisfy 0 < low <= high < 1, got $target"))
    sc = Float64(scale)
    1.0 <= sc < Inf || throw(ArgumentError("scale must be at least 1 and finite, got $scale"))
    return lo, hi, sc
end

function tune_window!(move, stats::MoveStats, s::System, min_slices::Int)
    window_full(stats) || return nothing
    rate = window_rate!(stats)
    slices = move.slices[]
    if rate < move.target_low
        slices = move.scale > 1.0 ? min(slices - 1, floor(Int, slices / move.scale)) : slices - 1
    elseif rate > move.target_high
        slices = move.scale > 1.0 ? max(slices + 1, ceil(Int, slices * move.scale)) : slices + 1
    end
    move.slices[] = clamp(slices, min_slices, s.M - 1)
    return nothing
end

function Reshape(
        slices::Integer;
        weight::Real = 1.0,
        target::Tuple{Real, Real} = (0.6, 0.8),
        scale::Real = 1.0,
    )
    slices >= 2 || throw(ArgumentError("a reshape window needs at least two links, got $slices"))
    lo, hi, sc = window_tuning_params(target, scale)
    return Reshape(fill(Int(slices)), selection_weight(weight), lo, hi, sc, MoveStats())
end

move_size(m::Reshape) = m.slices[]
is_applicable(::Reshape, ::Sector.T) = true

"""
Whether the `m` links of the chain from particle `p0`, slice `j0`, are all present. A window
that meets the gap of an open worm is not reshaped; the move leaves the worm as it is, so
the same windows are refused before and after it.
"""
function window_present(s::System, p0::Int, j0::Int, m::Int)
    worm_open(s) || return true
    for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        link_present(s, p, j) || return false
    end
    return true
end

# the window of a reshape: `m` links from slice `j0` of the chain of particle `p0`
struct WindowData
    p0::Int
    j0::Int
    m::Int
end

# The number of terms of the pair action of `m` proposed links against the `n` particles of the near list. The sum
# runs over the items `(i, k)`, link `i` with the `k`-th particle `q` of the list, in the order `(i - 1) n + k`. For
# links that take the place of present ones (`replaces`) it is the change: with the pair cache a term is the new
# action of an item less the cached `pairs[q, p, j]` of the bead `(p, j)` that the link replaces. Without it the old
# action costs as much as the new one and is a term of its own: the new actions come first, then the old ones with a
# minus sign. A particle that is skipped or whose link is absent is an exact zero: the particle of the link itself,
# and that of the chain that starts at particle `other` on slice `j0` (0 for none), whose links `Permute` proposes at
# the same time.
window_pair_terms(s::System, m::Int, n::Int, replaces::Bool) = replaces && !pair_cached(s) ? 2 * m * n : m * n

# Add term `t` to the partial sum `mod1(t, V)` that owns it (`lane_sum`); the first `V` terms start their sums.
Base.@propagate_inbounds function add_term!(q::AbstractVector{Float64}, V::Int, t::Int, x::Float64)
    v = ((t - 1) & (V - 1)) + 1
    q[v] = t <= V ? x : q[v] + x
    return nothing
end

# The particle and slice of the link that leaves chain position `σ` of the chain from `p0`, or of a new worldline,
# which has no label yet (`p0 = 0`).
@inline window_bead(s::System, p0::Int, σ::Int) = p0 == 0 ? (0, mod1(σ, s.M)) : chain_bead(s, p0, σ)

# The bounds of `m` proposed links from `(p0, j0)` in the columns 1..m+1 of `new`: up to M links on absent ones, less
# than M in the place of present ones.
@inline function check_proposed_links(s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, replaces::Bool)
    replaces && return check_window(s, new, p0, j0, m)
    1 <= m <= s.M || throw(ArgumentError("a chain of links needs 1 ≤ m ≤ M of them"))
    checkbounds(s.r, :, j0, max(p0, 1))
    checkbounds(new, 1:s.dim, m + 1)
    return nothing
end

@inline skipped_particle(s::System, other::Int, j::Int) = other == 0 ? 0 : first(chain_bead(s, other, j))

# The host evaluates the actions of a link at once from the batched geometry and adds the items to the partial sums
# of its context as they come, in the order of `lane_sum`. The sinks hold the arrays and numbers that an item needs
# and not the system.
function window_pair_sum(
        ctx::Solo, s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, other::Int, slot::Int, replaces::Bool,
    )
    q, pairs, n = ctx.partials, s.pairs, s.work.nnear[]
    T = window_pair_terms(s, m, n, replaces)
    T >= 1 || return 0.0
    V = lane_count(T)
    check_proposed_links(s, new, p0, j0, m, replaces)
    other == 0 || check_window(s, new, other, j0, m)
    checkbounds(q, 1:V)
    if replaces && pair_cached(s)
        for i in 1:m
            p, j = window_bead(s, p0, j0 + i - 1)
            offset = (i - 1) * n
            # bounds: checkbounds(q, 1:V) above; pair_cached(s) fixes pairs to capacity × capacity × M, qk ∈ 1:N
            # from mark_near!, and check_proposed_links fixes (p, j)
            change(k, qk, u, present) = @inbounds add_term!(q, V, offset + k, present ? u - pairs[qk, p, j] : 0.0)
            pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, skipped_particle(s, other, j0 + i - 1), i, slot, change) == -Inf && return -Inf
        end
    else
        for i in 1:m
            p, j = window_bead(s, p0, j0 + i - 1)
            offset = (i - 1) * n
            added(k, qk, u, present) = @inbounds add_term!(q, V, offset + k, u) # bounds: checkbounds(q, 1:V) above
            pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, skipped_particle(s, other, j0 + i - 1), i, slot, added) == -Inf && return -Inf
        end
        replaces || return halve_partials!(q, min(T, V))
        for i in 1:m
            p, j = window_bead(s, p0, j0 + i - 1)
            offset = (m + i - 1) * n
            # bounds: checkbounds(q, 1:V) above
            removed(k, qk, u, present) = @inbounds add_term!(q, V, offset + k, present ? -u : 0.0)
            uncached_pair_sum(s, p, j, skipped_particle(s, other, j0 + i - 1), removed)
        end
    end
    return halve_partials!(q, min(T, V))
end

# The lanes of a workgroup evaluate the terms one by one, each writing its own entry `pair_trial[q, i, slot]`.
function window_pair_sum(
        ctx::Lanes, s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, other::Int, slot::Int, replaces::Bool,
    )
    near, trial, n = s.work.near, s.work.pair_trial, s.work.nnear[]
    cached, items = pair_cached(s), m * n
    check_proposed_links(s, new, p0, j0, m, replaces)
    other == 0 || check_window(s, new, other, j0, m)
    checkbounds(near, 1:n)
    cached && checkbounds(trial, :, 1:m, slot)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, 1:(m + 1), slot)
    return lane_sum(ctx, window_pair_terms(s, m, n, replaces)) do t
        is_old = t > items
        i, k = divrem((is_old ? t - items : t) - 1, n)
        i += 1
        k += 1
        p, j = window_bead(s, p0, j0 + i - 1)
        # bounds: check_proposed_links and check_window (p0, other ∈ 1:N or 0, j0 ∈ 1:M, m ≤ M, so window_bead gives a
        # particle of 1:N or 0 and a slice of 1:M for i ∈ 1:m; only links with p0 ∈ 1:N replace others), the checks
        # above (k ≤ n, i ≤ m), and the shapes that the constructor fixes: the near list holds particles q of 1:N
        # (mark_near!), `r` is dim × M × capacity, `pairs` capacity × capacity × M, and p′, q′ ∈ 1:N
        @inbounds begin
            qk = near[k]
            if qk == p || qk == skipped_particle(s, other, j0 + i - 1) || (worm_open(s) && !link_present(s, qk, j))
                cached && (trial[qk, i, slot] = 0.0)
                return 0.0
            end
            q′, j′ = successor(s, qk, j)
            b, b′ = view(s.r, :, j, qk), view(s.r, :, j′, q′)
            if is_old
                p′, _ = successor(s, p, j)
                return -pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), b, b′, j)
            end
            u = if has_bead_terms(s.interaction)
                slice_bead_pair_action(s, s.work.bead_terms[qk, i, slot], s.work.bead_terms[q′, i + 1, slot], j)
            else
                pair_link(s, view(new, :, i), view(new, :, i + 1), b, b′, j)
            end
            cached || return u
            trial[qk, i, slot] = u
            return u == -Inf || !replaces ? u : u - s.pairs[qk, p, j]   # weight zero whatever the cached action is
        end
    end
end

# The change of the pair action of the links that `new` puts in the place of the present ones.
@inline window_pair_delta(
    ctx::Lanes, s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, other::Int = 0, slot::Int = 1,
) = window_pair_sum(ctx, s, new, p0, j0, m, other, slot, true)

# The pair action of the links in `w.bridge_a` that a worm move puts on absent ones, on the chain from `(p0, j0)` or on
# a new worldline (`p0 = 0`).
@inline placed_window_action(ctx::Lanes, s::System, p0::Int, j0::Int, m::Int) =
    window_pair_sum(ctx, s, s.work.bridge_a, p0, j0, m, 0, 1, false)

# What the pair sum of a proposed window `(p0, j0, m)` (`w.old_a` -> `w.bridge_a`) reads: the near list and the bead
# terms. `mark = false` when the first stage of `DelayedAcceptance` already filled `w.near`.
@inline function stage_window_pairs!(s::System, j0::Int, m::Int, mark::Bool = true)
    interacting(s.interaction) || return nothing
    w = s.work
    mark && mark_near!(s, view(w.old_a, :, 1), m, w.bridge_a, w.old_a)
    bead_terms!(s, w.bridge_a, j0, m, 1)
    return nothing
end

# The change of the pair action of a proposed window on one thread, for `DelayedAcceptance`.
function single_window_full_pairs!(s::System, p0::Int, j0::Int, m::Int, mark::Bool = true)
    interacting(s.interaction) || return 0.0
    stage_window_pairs!(s, j0, m, mark)
    return window_pair_delta(Solo(s), s, s.work.bridge_a, p0, j0, m)
end

# Draw a `Reshape` window, grow the trial bridge in `w.bridge_a`, and return
# `(possible, WindowData, Δ_ext)` (shared by `Reshape` and `DelayedAcceptance{Reshape}`).
@inline function propose_reshape_setup!(move::Reshape, s::System)
    nparticles(s) >= 1 || return (false, WindowData(0, 0, 0), 0.0)   # an empty grand-canonical system has nothing to reshape
    w = s.work
    choice_rng = choice_stream(s)
    m = rand_range(choice_rng, 2, clamp(move.slices[], 2, s.M - 1))
    p0 = rand_range(choice_rng, 1, nparticles(s))
    j0 = is_open_time(s) ? rand_range(choice_rng, 1, s.M - m) : rand_range(choice_rng, 1, s.M)
    window_present(s, p0, j0, m) || return (false, WindowData(p0, j0, m), 0.0)
    old, new = w.old_a, w.bridge_a
    gather_chain!(old, s, p0, j0, m)
    propose_bridge!(s, new, view(old, :, 1), view(old, :, m + 1), m)
    Δ_ext = interior_potential_change!(w.pot_a, s, new, p0, j0, m)
    return (true, WindowData(p0, j0, m), Δ_ext)
end

# What the leading lane draws and stages for `Reshape`: the window, its bridge, its potential and forces, the
# particles that the pair sum visits and the bead terms, returned in the form that `share` takes. A function
# of its own, so that the closure of `once` shares no variable with `propose!`.
@inline function stage_reshape!(move::Reshape, s::System)
    possible, data, logratio = propose_reshape_setup!(move, s)
    (; p0, j0, m) = data
    if possible
        logratio += force_change_placed(s, s.work.bridge_a, p0, j0, 2:m)
        stage_window_pairs!(s, j0, m)
    end
    return (Int(possible), p0, j0, m), (logratio,)
end

function propose!(move::Reshape, s::System, ctx::Lanes)
    staged = once(() -> stage_reshape!(move, s), ctx, ((0, 0, 0, 0), (0.0,)))
    (possible, p0, j0, m), (logratio,) = share(ctx, staged)
    possible == 1 || return refused(ctx, s, WindowData(p0, j0, m))
    pairs = interacting(s.interaction) ? window_pair_delta(ctx, s, s.work.bridge_a, p0, j0, m) : 0.0
    return Plan(ctx, s, WindowData(p0, j0, m), logratio + pairs)
end

function commit!(::Reshape, s::System, plan::Plan{WindowData})
    (; p0, j0, m) = plan.data
    write_chain!(s, s.work.bridge_a, s.work.pot_a, p0, j0, m)
    commit_pairs!(s, p0, j0, m, 1, 0, 0, 1)
    return nothing
end

tune_with_stats!(move::Reshape, stats::MoveStats, s::System) = tune_window!(move, stats, s, 2)

tune!(move::Reshape, s::System) = tune_with_stats!(move, move.stats, s)

tune_with_stats!(::AbstractMove, ::MoveStats, ::System) = nothing

"""
    EndReshape(slices; weight = 1, target = (0.6, 0.8), scale = 1.0)

Open-end segment regrowth move for [`OpenTime`](@ref) (PIGS) systems (docs/derivations.md §54).
Picks a length `m` uniformly in `1..clamp(slices, 1, M - 1)`, a particle `p` uniformly in
`1..N`, and either the left end (`j = 1..m`, anchored at `j = m + 1`) or the right end
(`j = (M - m + 1)..M`, anchored at `j = M - m`) with probability `1/2`. The `m` links from
the anchor to the open end are regrown as an exact free-particle random walk on the torus
(`free_walk!`), cancelling the kinetic action against the proposal. The acceptance ratio is

    A = min(1, exp(Δ ln ψ_T(R_end) - τ ΔΣV + ΔS_force + ΔΣ ln ρ_pair)),

over the moved beads (including the half-weighted end bead `j = 1` or `j = M`) and the `m`
regrown links. During [`thermalise!`](@ref) only, `slices` is tuned towards `target` using
the same additive or geometric rule as [`Reshape`](@ref), clamped to `1..(M - 1)`. Refused on
[`PeriodicTime`](@ref) systems.
"""
struct EndReshape{C, S <: MoveStats} <: AbstractMove
    slices::C
    weight::Float64
    target_low::Float64
    target_high::Float64
    scale::Float64
    stats::S
end
derived_fields(::Type{<:EndReshape}) = (:slices, :weight, :target_low, :target_high, :scale, :stats)

function EndReshape(
        slices::Integer;
        weight::Real = 1.0,
        target::Tuple{Real, Real} = (0.6, 0.8),
        scale::Real = 1.0,
    )
    slices >= 1 || throw(ArgumentError("an end-reshape window needs at least one link, got $slices"))
    lo, hi, sc = window_tuning_params(target, scale)
    return EndReshape(fill(Int(slices)), selection_weight(weight), lo, hi, sc, MoveStats())
end

move_size(m::EndReshape) = m.slices[]
is_applicable(::EndReshape, sector::Sector.T) = sector == Sector.Z

struct EndWindowData
    p::Int
    j0::Int
    m::Int
    at_right::Bool
end

function propose!(move::EndReshape, s::System, ctx::Solo)
    nparticles(s) >= 1 || return refused(ctx, s, EndWindowData(0, 0, 0, false))
    w = s.work
    choice_rng = choice_stream(s)
    m = rand_range(choice_rng, 1, clamp(move.slices[], 1, s.M - 1))
    p = rand_range(choice_rng, 1, nparticles(s))
    at_right = rand(choice_rng, Bool)
    new = w.bridge_a
    if at_right
        j0 = s.M - m
        cols = 2:(m + 1)
        end_slice, end_col = s.M, m + 1
        # bounds: d ∈ 1:s.dim, j0 ∈ 1:(s.M - 1), p ∈ 1:N under System shape invariant
        @inbounds for d in 1:s.dim
            new[d, 1] = s.r[d, j0, p]
        end
        free_walk!(s.rng, view(new, :, 1:(m + 1)), s.cell, s.τ, s.λ)
    else
        j0 = 1
        cols = 1:m
        end_slice, end_col = 1, 1
        walk = view(w.old_a, :, 1:(m + 1))
        # bounds: d ∈ 1:s.dim, m + 1 ∈ 2:s.M, p ∈ 1:N under System shape invariant
        @inbounds for d in 1:s.dim
            walk[d, 1] = s.r[d, m + 1, p]
        end
        free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
        @inbounds for i in 1:(m + 1), d in 1:s.dim # bounds: i ∈ 1:(m + 1) ≤ s.M, d ∈ 1:s.dim
            new[d, i] = walk[d, m + 2 - i]
        end
    end

    Δ_trial = log_trial_diff(s, end_slice, p, view(new, :, end_col))
    Δ_trial == -Inf && return Plan(ctx, s, EndWindowData(p, j0, m, at_right), -Inf)

    logratio = Δ_trial + interior_potential_change!(w.pot_a, s, new, p, j0, m, cols) + force_change_placed(s, new, p, j0, cols)
    if interacting(s.interaction)
        if pruned(s)
            old = w.old_a
            gather_chain!(old, s, p, j0, m)
            mark_near!(s, view(old, :, 1), m, new, old)
        else
            mark_all!(s)
        end
        bead_terms!(s, new, j0, m, 1)
        for i in 1:m
            j = j0 + i - 1
            logratio += pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1) -
                cached_pair_sum(s, p, j, 0)
            logratio == -Inf && break
        end
    end

    return Plan(ctx, s, EndWindowData(p, j0, m, at_right), logratio)
end

function commit!(::EndReshape, s::System, plan::Plan{EndWindowData})
    (; p, j0, m, at_right) = plan.data
    cols = at_right ? (2:(m + 1)) : (1:m)
    write_chain!(s, s.work.bridge_a, s.work.pot_a, p, j0, m, cols)
    commit_pairs!(s, p, j0, m, 1, 0, 0, 1)
    return nothing
end

tune!(move::EndReshape, s::System) = tune_window!(move, move.stats, s, 1)

"""
    Permute(slices; weight = 1, cutoff = 6)

Permutation move. Choose particle n₁ and slice j₀ uniformly; with m = slices links
(at most M-1) and Eₖ the bead `m` slices further along particle k's chain, pick n₂ with
probability w(n₁, n₂)/Σ(n₁), where w(n₁, k) = ρ₀(x_{n₁}(j₀), Eₖ; mτ) ρ₀(xₖ(j₀), E_{n₁}; mτ)
and Σ(n₁) = Σₖ w(n₁, k). Both windows are regrown as free bridges onto each other's end
points and the permutation is exchanged. Detailed balance then requires the acceptance
min(1, Σ(n₁)/Σ′(n₁) · exp(-τ ΔΣV + ΔΣ ln ρ_pair)), with Σ′ evaluated in the new configuration.
Choosing n₂ = n₁ is a rejected attempt. Not tuned. In one dimension with a repulsive core a
two-particle exchange makes worldlines cross, so this move alone does not reach the winding
sectors of a ring: add [`Wind`](@ref) or use [`worm_moves`](@ref) ([`canonical_moves`](@ref)).

The sums run over the partners k whose end bead Eₖ lies within R = `cutoff` · √(2λmτ) of
x_{n₁}(j₀), on the torus: the weights are evaluated for the partners found and not for all N
particles. The exchange leaves that set unchanged, and an attempt with E_{n₁} beyond R is
rejected, since its reverse could not be proposed. The move is exact for every `cutoff`, which
must be positive and finite (an `ArgumentError` otherwise); a smaller one finds fewer partners
and at the default the dropped ρ₀(x_{n₁}, Eₖ; mτ) are below e⁻¹⁸ of its maximum (docs/derivations.md §6.1).
"""
struct Permute{S <: MoveStats} <: AbstractMove
    slices::Int
    weight::Float64
    cutoff::Float64
    stats::S
end

function partner_cutoff_factor(cutoff::Real)
    isfinite(cutoff) && cutoff > 0 || throw(ArgumentError("the partner cutoff must be positive and finite, in units of √(2λmτ), got $cutoff"))
    return Float64(cutoff)
end

function Permute(slices::Integer; weight::Real = 1.0, cutoff::Real = DEFAULT_PARTNER_CUTOFF)
    slices >= 2 || throw(ArgumentError("a permutation window needs at least two links, got $slices"))
    return Permute(Int(slices), selection_weight(weight), partner_cutoff_factor(cutoff), MoveStats())
end

move_size(m::Permute) = m.slices
is_applicable(::Permute, sector::Sector.T) = sector == Sector.Z

tune!(::Permute, ::System) = nothing

function chain_end(s::System, k::Int, jm::Int)
    p, j = chain_bead(s, k, jm)
    return view(s.r, :, j, p)
end

# the two chains of an exchange: `m` links from slice `j0` of particles `n1` and `n2`, and
# ln Σ(n₁) - ln Σ′(n₁), the part of the log ratio that the choice of the partner contributes
struct ExchangeData
    n1::Int
    n2::Int
    j0::Int
    m::Int
    log_partners::Float64
end

# The change of the action of link `i` between the two chains of an exchange (slice `j`, particles `pa`, `pb`), whose
# new action goes to `s.work.pair_mutual[i]`.
@inline function mutual_link_delta!(
        s::System, newA::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64},
        pa::Int, pb::Int, j::Int, i::Int,
    )
    u = pair_link(s, view(newA, :, i), view(newA, :, i + 1), view(newB, :, i), view(newB, :, i + 1), j)
    s.work.pair_mutual[i] = u
    u == -Inf && return -Inf
    return u - (pair_cached(s) ? s.pairs[pb, pa, j] : link_action(s, pa, pb, j))
end

# The change of the action of link `i` of the two exchanged chains against the near particles other than `pa` and `pb`.
@inline function permute_link_delta!(
        s::System, newA::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64},
        pa::Int, pb::Int, j::Int, i::Int,
    )
    u_a = pair_sum_trial!(s, view(newA, :, i), view(newA, :, i + 1), j, pa, pb, i, 1)
    u_a == -Inf && return -Inf
    u_b = pair_sum_trial!(s, view(newB, :, i), view(newB, :, i + 1), j, pa, pb, i, 2)
    u_b == -Inf && return -Inf
    return (u_a - cached_pair_sum(s, pa, j, pb)) + (u_b - cached_pair_sum(s, pb, j, pa))
end

# What the pair sums of an exchange read, the near list and the bead terms of both bridges, and the change of the
# pair action between the two chains, whose links go to `s.work.pair_mutual`. `mark = false` when the first stage of
# `DelayedAcceptance` already filled `s.work.near`.
function stage_permute_pairs!(s::System, n1::Int, n2::Int, j0::Int, m::Int, mark::Bool = true)
    interacting(s.interaction) || return 0.0
    w = s.work
    newA, newB = w.bridge_a, w.bridge_b
    mark && mark_near!(s, view(w.old_a, :, 1), m, newA, w.old_a, newB, w.old_b)
    bead_terms!(s, newA, j0, m, 1)
    bead_terms!(s, newB, j0, m, 2)
    total = 0.0
    for i in 1:m
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        total += mutual_link_delta!(s, newA, newB, pa, pb, j, i)
        total == -Inf && return -Inf   # weight zero: the remaining links cannot change it
    end
    return total
end

# The change of the pair action of the two exchanged chains against all other particles.
@inline function permute_pair_delta(ctx::Lanes, s::System, n1::Int, n2::Int, j0::Int, m::Int)
    w = s.work
    return window_pair_delta(ctx, s, w.bridge_a, n1, j0, m, n2, 1) + window_pair_delta(ctx, s, w.bridge_b, n2, j0, m, n1, 2)
end

# The change of the pair action of an exchange on one thread, for `DelayedAcceptance`.
function permute_full_pairs!(s::System, n1::Int, n2::Int, j0::Int, m::Int, mark::Bool = true)
    interacting(s.interaction) || return 0.0
    mutual = stage_permute_pairs!(s, n1, n2, j0, m, mark)
    return mutual == -Inf ? -Inf : mutual + permute_pair_delta(Solo(s), s, n1, n2, j0, m)
end

# The window of a `Permute` and the number of partners of its first particle, whose weights go to `s.work.logweights`:
# the partners are the particles whose end bead lies within R of x₁; n₁ is one of them or the reverse move could not
# choose n₂, whose chain then ends at E₁ (docs/derivations.md §6.1).
@inline function draw_permute_window!(s::System, m::Int, R_partner::Float64)
    choice_rng = choice_stream(s)
    n1 = rand_range(choice_rng, 1, nparticles(s))
    j0 = rand_range(choice_rng, 1, s.M)
    jm = j0 + m
    x1, E1 = view(s.r, :, j0, n1), chain_end(s, n1, jm)
    squared_distance(x1, E1, s.cell) <= R_partner * R_partner || return (n1, j0, 0)
    return (n1, j0, collect_permute_candidates!(s, x1, E1, j0, jm, m * s.τ, R_partner))
end

# The partner n₂ of a `Permute`, drawn from the normalised weights, whose weights of the reverse move replace them.
@inline function draw_permute_partner!(s::System, n1::Int, j0::Int, m::Int, ncand::Int, total::Float64)
    w = s.work
    n2 = @inbounds w.cycle[draw_categorical(s.rng, w.logweights, ncand, total)] # bounds: the draw ∈ 1:ncand ⊆ 1:capacity
    if n2 != n1
        # Σ′(n₁): the exchange leaves the set of partners unchanged
        jm = j0 + m
        permute_reverse_weights!(s, view(s.r, :, j0, n1), chain_end(s, n1, jm), chain_end(s, n2, jm), n1, n2, j0, jm, m * s.τ, ncand)
    end
    return n2
end

# The two bridges of an exchange in `s.work.bridge_a` and `s.work.bridge_b`, and the change of the external potential.
@inline function stage_permute_bridges!(s::System, n1::Int, n2::Int, j0::Int, m::Int)
    w = s.work
    oldA, oldB = gather_chain!(w.old_a, s, n1, j0, m), gather_chain!(w.old_b, s, n2, j0, m)
    newA = propose_bridge!(s, w.bridge_a, view(oldA, :, 1), view(oldB, :, m + 1), m)
    newB = propose_bridge!(s, w.bridge_b, view(oldB, :, 1), view(oldA, :, m + 1), m)
    return interior_potential_change!(w.pot_a, s, newA, n1, j0, m) + interior_potential_change!(w.pot_b, s, newB, n2, j0, m)
end

# Draw a `Permute` partner pair, compute forward/reverse partner weights, grow both exchanged bridges, and return
# `(possible, ExchangeData, Δ_base)` (shared by `Permute` and `DelayedAcceptance{Permute}`). Δ_base and
# `log_partners` are those of the leading lane.
@inline function propose_permute_setup!(move::Permute, s::System, ctx::Lanes)
    nparticles(s) >= 2 || return (false, ExchangeData(0, 0, 0, 0, 0.0), 0.0)
    w = s.work
    m = clamp(move.slices, 2, s.M - 1)
    R_partner = partner_cutoff(s, m * s.τ, move.cutoff)
    window = once(() -> draw_permute_window!(s, m, R_partner), ctx, (0, 0, 0))
    (n1, j0, ncand), _ = share(ctx, (window, ()))
    ncand == 0 && return (false, ExchangeData(n1, 0, j0, m, 0.0), 0.0)
    maxw, total = lane_logsumexp!(ctx, w.logweights, ncand)
    partner = once(() -> draw_permute_partner!(s, n1, j0, m, ncand, total), ctx, 0)
    (n2,), _ = share(ctx, ((partner,), ()))
    n2 == n1 && return (false, ExchangeData(n1, n2, j0, m, 0.0), 0.0)
    logΣ′ = lane_logsumexp(ctx, w.logweights, ncand)
    log_partners = once(() -> maxw + log(total) - logΣ′, ctx, 0.0)
    Δ_base = once(() -> log_partners + stage_permute_bridges!(s, n1, n2, j0, m), ctx, 0.0)
    return (true, ExchangeData(n1, n2, j0, m, log_partners), Δ_base)
end

function propose!(move::Permute, s::System, ctx::Lanes)
    possible, data, Δ_base = propose_permute_setup!(move, s, ctx)
    possible || return refused(ctx, s, data)
    (; n1, n2, j0, m) = data
    w = s.work
    staged = once(ctx, 0.0) do
        Δ_base + force_change_placed(s, w.bridge_a, n1, w.bridge_b, n2, j0, 2:m) + stage_permute_pairs!(s, n1, n2, j0, m)
    end
    interacting(s.interaction) || return Plan(ctx, s, data, staged)
    _, (logratio,) = share(ctx, ((), (staged,)))
    logratio == -Inf && return Plan(ctx, s, data, -Inf)
    return Plan(ctx, s, data, logratio + permute_pair_delta(ctx, s, n1, n2, j0, m))
end

commit!(::Permute, s::System, plan::Plan{ExchangeData}) = commit_permute!(s, plan.data.n1, plan.data.n2, plan.data.j0, plan.data.m)

@inline function commit_permute!(s::System, n1::Int, n2::Int, j0::Int, m::Int)
    w = s.work
    jm = j0 + m
    # chains n₁ and n₂ continue along each other's old tails from the end bead onward
    succ1, succ2 = s.next[n1], s.next[n2]
    exchange_tails!(s, n1, n2, jm)
    if jm > s.M
        for j in 1:(jm - s.M - 1)
            exchange_proposal_force_columns!(s, j, succ1, succ2)
        end
    end
    write_chain!(s, w.bridge_a, w.pot_a, n1, j0, m)
    write_chain!(s, w.bridge_b, w.pot_b, n2, j0, m)
    # the window lies before slice jm, or past slice M on rows that were not exchanged
    commit_pairs!(s, n1, j0, m, 1, 0, 0, 1)
    commit_pairs!(s, n2, j0, m, 2, 0, 0, 1)
    commit_mutual_pairs!(s, n1, n2, j0, m)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Collective cyclic winding shear (`Wind`, docs/derivations.md §39).

"""
    Wind(; weight = 1)

Collective winding move on closed configurations ([`Sector.Z`](@ref Sector),
docs/derivations.md §39). Picks a coordinate axis α ∈ 1:dim and a direction σ ∈ {+1, -1}
uniformly, orders the N particles by their coordinate at slice 1 along α (breaking ties by
label), defines the cyclic neighbour permutation π_σ(o_k) = o_{k + σ mod N}, and shears every
worldline linearly across all M slices by Δ_p = x_{π_σ(next[p])}(1) - x_{next[p]}(1) (using the
exact positive/negative ring gap along α so Σ_p Δ_p^(α) = σ L, and the minimum image along
axes β ≠ α) while setting `next'[p] = π_σ(next[p])`.

Slice 1 is unchanged, so the cyclic order is invariant, T_{α,-σ} is the exact inverse of
T_{α,σ}, and the Jacobian is unit lower-triangular (determinant 1). Every link of worldline p,
including the closing link M → 1, shifts by the same uniform velocity Δ_p / M, so the kinetic
cost is independent of the bead count M and the acceptance ratio is simply min(1, π(X′)/π(X)).
Total winding along α changes by W_α → W_α + σ in one step without crossing non-crossing 1D
worldlines, restoring canonical winding ergodicity on a 1D ring with strong contact repulsion
([`LiebLinigerInteraction`](@ref), [`HardRodInteraction`](@ref)). Not tuned.
"""
struct Wind{S <: MoveStats} <: AbstractMove
    weight::Float64
    stats::S
end

Wind(; weight::Real = 1.0) = Wind(selection_weight(weight), MoveStats())

move_size(::Wind) = 1
is_applicable(::Wind, sector::Sector.T) = sector == Sector.Z
tune!(::Wind, ::System) = nothing

struct WindData
    axis::Int
    dir::Int
end

# In-place shell sort of `order[1:n]` by `(r[α, 1, p], p)` ascending (allocation-free, GPU-safe).
function sort_by_coord!(order::AbstractVector{Int}, r::AbstractArray{Float64, 3}, α::Int, n::Int)
    checkbounds(order, 1:n)
    checkbounds(r, α, 1, 1:n)
    @inbounds for i in 1:n # bounds: checked above
        order[i] = i
    end
    for gap in SORT_GAPS
        gap < n || gap == 1 || continue
        @inbounds for i in (gap + 1):n # bounds: checkbounds above, and i - gap ≥ 1
            key = order[i]
            kx = r[α, 1, key]
            j = i
            while j > gap
                prev = order[j - gap]
                px = r[α, 1, prev]
                (px > kx || (px == kx && prev > key)) || break
                order[j] = prev
                j -= gap
            end
            order[j] = key
        end
    end
    return nothing
end

function propose!(::Wind, s::System, ctx::Solo)
    n = nparticles(s)
    nper = n_periodic_axes(s.cell)
    (n >= 1 && nper >= 1) || return refused(ctx, s, WindData(0, 0))
    w = s.work
    choice_rng = choice_stream(s)
    α = nper == 1 ? nth_periodic_axis(s.cell, 1) : nth_periodic_axis(s.cell, rand_range(choice_rng, 1, nper))
    σ = rand(choice_rng, Bool) ? 1 : -1

    order = w.cycle
    next_new = w.npartners
    shifts = w.slice
    sort_by_coord!(order, s.r, α, n)

    cell, dim, M = s.cell, s.dim, s.M
    # Compute next'[p] = π_σ(next[p]) and shift Δ[:, p] = x_{next'[p]}(1) - x_{next[p]}(1)
    # without touching w.near (which holds 1:N when !pruned(s)).
    # bounds: order[1:n] ⊆ 1:n ≤ capacity, s.prev[q] ∈ 1:n, shifts is dim × capacity, s.r is dim × M × capacity
    @inbounds for k in 1:n
        q = order[k]
        p = s.prev[q]
        k_next = σ == 1 ? (k == n ? 1 : k + 1) : (k == 1 ? n : k - 1)
        q_next = order[k_next]
        next_new[p] = q_next
        for d in 1:dim
            if d == α
                Ld = cell.length[d]
                if n == 1
                    shifts[d, p] = σ * Ld
                else
                    Δ = s.r[d, 1, q_next] - s.r[d, 1, q]
                    if σ == 1 && k == n
                        Δ += Ld
                    elseif σ == -1 && k == 1
                        Δ -= Ld
                    end
                    shifts[d, p] = Δ
                end
            else
                a = s.r[d, 1, q]
                b = s.r[d, 1, q_next]
                dfwd = min_image(b - a, cell, d)
                drev = min_image(a - b, cell, d)
                # Refuse the exact antipode |b - a| == L_d/2 symmetrically so forward and reverse match.
                dfwd == -drev || return refused(ctx, s, WindData(0, 0))
                shifts[d, p] = dfwd
            end
        end
    end

    moved = w.moved_cycle
    pot_new = w.pot_cycle
    Δ_pot = 0.0
    invM = inv(Float64(M))
    # bounds: p ∈ 1:n ≤ capacity, j ∈ 1:M, d ∈ 1:dim under System shape invariant
    @inbounds for p in 1:n
        for d in 1:dim
            moved[d, 1, p] = s.r[d, 1, p]
        end
        pot_new[1, p] = s.pot[1, p]
        for j in 2:M
            frac = (j - 1) * invM
            for d in 1:dim
                moved[d, j, p] = wrap(s.r[d, j, p] + frac * shifts[d, p], cell, d)
            end
            vp = bead_potential(s, view(moved, :, j, p), j)
            pot_new[j, p] = vp
            Δ_pot -= s.τ * (vp - s.pot[j, p])
        end
    end

    # Exact kinetic log-weight ratio over all M links of all N particles (periodic images included).
    Δ_kin = 0.0
    # bounds: p ∈ 1:n, j ∈ 1:M, next_new[p] ∈ 1:n, s.next[p] ∈ 1:n under System shape invariant
    @inbounds for p in 1:n
        for j in 1:M
            j′ = j < M ? j + 1 : 1
            p_old′ = j < M ? p : s.next[p]
            p_new′ = j < M ? p : next_new[p]
            Δ_kin += free_log_propagator(s, view(moved, :, j, p), view(moved, :, j′, p_new′), s.τ) -
                free_log_propagator(s, view(s.r, :, j, p), view(s.r, :, j′, p_old′), s.τ)
        end
    end

    logratio = Δ_kin + Δ_pot

    if interacting(s.interaction) && n >= 2
        cached = pair_cached(s)
        # bounds: p < q ∈ 1:n, j ∈ 1:M, pair_trial is capacity × M × capacity when cached
        @inbounds for j in 1:M
            j′ = j < M ? j + 1 : 1
            for p in 1:(n - 1)
                p_new′ = j < M ? p : next_new[p]
                a = view(moved, :, j, p)
                a′ = view(moved, :, j′, p_new′)
                for q in (p + 1):n
                    q_new′ = j < M ? q : next_new[q]
                    b = view(moved, :, j, q)
                    b′ = view(moved, :, j′, q_new′)
                    u_new = pair_link(s, a, a′, b, b′, j)
                    u_new == -Inf && return Plan(ctx, s, WindData(α, σ), -Inf)
                    cached && (w.pair_trial[q, j, p] = u_new)
                    u_old = cached ? s.pairs[q, p, j] : link_action(s, p, q, j)
                    logratio += u_new - u_old
                end
            end
        end
    end

    if coupled_forces(s)
        trial_x = w.trial
        present = w.present
        # Slice 1 is unchanged; recompute slices 2:M with nonzero force weight and stage candidates.
        # bounds: p ∈ 1:n ≤ capacity, d ∈ 1:dim, j ∈ 2:M under System shape invariant
        @inbounds for j in 2:M
            wf = force_weight(s, j)
            wf == 0.0 && continue
            for p in 1:n
                present[p] = true
                for d in 1:dim
                    trial_x[d, p] = moved[d, j, p]
                end
            end
            n < capacity(s) && (present[n + 1] = false)
            s.force_cache.running[1] = 0.0
            new_sum = trial_force_sum(s)
            propose_forces!(s, j)
            logratio -= wf * (new_sum - force_sum(s, j))
        end
    end

    return Plan(ctx, s, WindData(α, σ), logratio)
end

function commit!(::Wind, s::System, ::Plan{WindData})
    w = s.work
    n, dim, M = nparticles(s), s.dim, s.M
    moved = w.moved_cycle
    pot_new = w.pot_cycle
    next_new = w.npartners
    # bounds: p ∈ 1:n ≤ capacity, j ∈ 2:M, d ∈ 1:dim under System shape invariant
    @inbounds for p in 1:n
        for j in 2:M
            for d in 1:dim
                s.r[d, j, p] = moved[d, j, p]
            end
            s.pot[j, p] = pot_new[j, p]
        end
        q = next_new[p]
        s.next[p] = q
        s.prev[q] = p
    end
    if pair_cached(s) && n >= 2
        # bounds: p < q ∈ 1:n, j ∈ 1:M, pairs is capacity × capacity × M, pair_trial is capacity × M × capacity
        @inbounds for j in 1:M, p in 1:(n - 1), q in (p + 1):n
            u = w.pair_trial[q, j, p]
            s.pairs[q, p, j] = u
            s.pairs[p, q, j] = u
        end
    end
    if pruned(s)
        for p in 1:n
            refresh_bounds!(s, p)
        end
    end
    if coupled_forces(s)
        # Slices with zero force weight (e.g. odd slices of Chin(α = 0)) had no staged candidate
        # in propose!; mark them stale so a later read recomputes them at the new positions.
        for j in 2:M
            s.force_cache.proposed[j] || invalidate_forces!(s, j)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Canonical worm algorithm (docs/derivations.md §12). In the G sector one worldline is open:
# the `gap` links after the head are absent (see `worm_state`). The moves below act there, and
# each pair of complementary updates is one move, so its selection probability cancels.

# The time the chain spent in each sector, weighted so that their ratio estimates r = Z_G/Z_Z
# whatever the weight was: a G attempt at weight w counts 1/w, a Z attempt 1. A cycle is one
# stay in each sector, from the opening of a worm to the next, and the sums over the completed
# cycles give the uncertainty of the estimate (docs/derivations.md §12.4).
struct SectorTally
    g::Float64         # Σ 1/w over the G attempts
    z::Float64         # Z attempts
    attempts::Float64
    cycles::Int
    g_cycles::Float64  # g and z of the completed cycles, and the sums of their squares and products
    z_cycles::Float64
    gg::Float64
    gz::Float64
    zz::Float64
end

SectorTally() = SectorTally(0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

Base.:+(a::SectorTally, b::SectorTally) = SectorTally(
    a.g + b.g, a.z + b.z, a.attempts + b.attempts, a.cycles + b.cycles, a.g_cycles + b.g_cycles, a.z_cycles + b.z_cycles,
    a.gg + b.gg, a.gz + b.gz, a.zz + b.zz
)

const TALLY_CURRENT, TALLY_PREVIOUS = 1, 2
const CYCLE_G, CYCLE_Z = 1, 2
const LEDGER_WINDOWS, LEDGER_EPOCH_END, LEDGER_WAS_OPEN, LEDGER_BEGUN = 1, 2, 3, 4

# The tuning keeps the tally of the last two epochs, the windows from 2^(j-1) to 2^j and the
# running one: the transient of the first windows, which a stay in a sector that outlasts the
# weight carries into the sums, is forgotten once the tuning has run twice as long.
struct SectorLedger{T <: AbstractArray{SectorTally}, F <: AbstractArray{Float64}, Z <: AbstractArray{Int}}
    tallies::T   # 2 entries: TALLY_CURRENT, TALLY_PREVIOUS
    cycle::F     # 2 entries: CYCLE_G (g_now), CYCLE_Z (z_now)
    state::Z     # 4 entries: LEDGER_WINDOWS, LEDGER_EPOCH_END, LEDGER_WAS_OPEN, LEDGER_BEGUN
end

# Windows of the first epoch.
const SECTOR_EPOCH = 16

SectorLedger() = SectorLedger([SectorTally(), SectorTally()], [0.0, 0.0], [0, SECTOR_EPOCH, 0, 0])

sector_tally(l::SectorLedger) = l.tallies[TALLY_PREVIOUS] + l.tallies[TALLY_CURRENT]

function tally!(l::SectorLedger, open::Bool, w::Float64)
    t = l.tallies[TALLY_CURRENT]
    if open && l.state[LEDGER_WAS_OPEN] == 0
        if l.state[LEDGER_BEGUN] != 0
            g_now, z_now = l.cycle[CYCLE_G], l.cycle[CYCLE_Z]
            t = SectorTally(
                t.g, t.z, t.attempts, t.cycles + 1, t.g_cycles + g_now, t.z_cycles + z_now,
                t.gg + g_now^2, t.gz + g_now * z_now, t.zz + z_now^2
            )
        end
        l.state[LEDGER_BEGUN] = 1
        l.cycle[CYCLE_G] = 0.0
        l.cycle[CYCLE_Z] = 0.0
    end
    l.state[LEDGER_WAS_OPEN] = open ? 1 : 0
    if open
        inv_w = 1 / w
        l.cycle[CYCLE_G] += inv_w
        l.tallies[TALLY_CURRENT] = SectorTally(t.g + inv_w, t.z, t.attempts + 1, t.cycles, t.g_cycles, t.z_cycles, t.gg, t.gz, t.zz)
    else
        l.cycle[CYCLE_Z] += 1
        l.tallies[TALLY_CURRENT] = SectorTally(t.g, t.z + 1, t.attempts + 1, t.cycles, t.g_cycles, t.z_cycles, t.gg, t.gz, t.zz)
    end
    return nothing
end

function next_window!(l::SectorLedger)
    l.state[LEDGER_WINDOWS] += 1
    if l.state[LEDGER_WINDOWS] == l.state[LEDGER_EPOCH_END]
        l.tallies[TALLY_PREVIOUS] = l.tallies[TALLY_CURRENT]
        l.tallies[TALLY_CURRENT] = SectorTally()
        l.state[LEDGER_EPOCH_END] *= 2
        return true
    end
    return false
end

"""
    AbstractTailDensity

Tail proposal density policy for grand-canonical worldline insertion in [`OpenClose`](@ref):
[`AnalyticTail`](@ref) (the default) or [`AdaptiveTail`](@ref).
"""
abstract type AbstractTailDensity end

"""
    AnalyticTail()

Default tail proposal density for [`OpenClose`](@ref): the wrapped one-particle thermal Gaussian
in a [`HarmonicTrap`](@ref) or a [`PotentialSum`](@ref); for every other external potential uniform on the periodic axes and
Gaussian with the width of the one-particle cloud on the open axes (docs/derivations.md §12.8).
"""
struct AnalyticTail <: AbstractTailDensity end

const MAX_TAIL_BINS = 65_536

# Every cell probability is at least floor / nbins^dim. Below this bound it would drown in the rounding of the
# cumulative sum, which is of order eps(), and the cell would be drawn with another probability than it is charged with.
const MIN_CELL_PROBABILITY = 1.0e-9

default_tail_bins(dim::Int) = dim == 1 ? 32 : dim == 2 ? 16 : 8

"""
    AdaptiveTail(s::System; nbins = default_tail_bins(ndims(cell(s))), floor = 0.05, smoothing = 0.25)
    AdaptiveTail(dim::Integer; nbins = default_tail_bins(Int(dim)), floor = 0.05, smoothing = 0.25)

Adaptive grid proposal density for grand-canonical worldline insertion in [`OpenClose`](@ref)
(docs/derivations.md §43).

Partitions the simulation [`Box`](@ref), all of whose axes must be periodic, into a regular grid of `nbins` cells per axis
(`nbins^dim` cells in total). During [`thermalise!`](@ref), bead positions in closed
configurations are binned onto this grid; at each tuning window (every 100 `OpenClose`
attempts), the histogram is smoothed with periodic nearest-neighbour weight `smoothing` in
`[0, 1]` and mixed with the uniform distribution at weight `floor` in `(0, 1]` to form the
piecewise-constant density `q(x) = p[k(x)] / V_cell >= floor / volume(cell) > 0`. During
[`measure!`](@ref), the grid is frozen so that `Insert` and `Remove` satisfy exact detailed
balance identically for any external potential.

Before any tuning window completes, `q(x)` is uniform (`1 / volume(cell)`). Every system owns its
grid: replicas and the rungs of a tempering ladder start from a copy and learn their own, and a swap
of configurations leaves the grids in place. Throws an `ArgumentError` for `dim` outside `1:3`, `nbins < 1`, `nbins^dim > 65_536`, `floor` outside
`(0, 1]` or below `1.0e-9 * nbins^dim`, or `smoothing` outside `[0, 1]`. In the [`Canonical`](@ref)
ensemble no worldline is inserted, and the grid stays uniform.
"""
struct AdaptiveTail{A <: AbstractArray{Float64}} <: AbstractTailDensity
    dim::Int
    nbins::Int
    floor::Float64
    smoothing::Float64
    counts::A    # length K = nbins^dim: accumulated bead weights during thermalisation
    cdf::A       # length K: cumulative cell probabilities F[k] = Σ_{j=1}^k p[j], F[K] = 1.0
    logp::A      # length K: log cell probabilities ln(p[k])
end
derived_fields(::Type{<:AdaptiveTail}) = (:counts, :cdf, :logp)

function AdaptiveTail(dim::Integer; nbins::Integer = default_tail_bins(Int(dim)), floor::Real = 0.05, smoothing::Real = 0.25)
    1 <= dim <= 3 || throw(ArgumentError("AdaptiveTail dimension must be in 1:3, got $dim"))
    d = Int(dim)
    nbins >= 1 || throw(ArgumentError("AdaptiveTail requires nbins >= 1, got $nbins"))
    n = Int(nbins)
    max_n = d == 1 ? MAX_TAIL_BINS : d == 2 ? isqrt(MAX_TAIL_BINS) : Base.floor(Int, cbrt(Float64(MAX_TAIL_BINS)))
    n <= max_n || throw(ArgumentError("AdaptiveTail grid exceeds $MAX_TAIL_BINS cells (got nbins = $n in $d dimensions)"))
    fl = Float64(floor)
    (isfinite(fl) && 0.0 < fl <= 1.0) || throw(ArgumentError("AdaptiveTail floor must lie in (0, 1], got $floor"))
    sm = Float64(smoothing)
    (isfinite(sm) && 0.0 <= sm <= 1.0) || throw(ArgumentError("AdaptiveTail smoothing must lie in [0, 1], got $smoothing"))
    K = pow_dim(n, d)
    fl >= MIN_CELL_PROBABILITY * K || throw(ArgumentError("AdaptiveTail floor must be at least $MIN_CELL_PROBABILITY per cell, $(MIN_CELL_PROBABILITY * K) for $K cells, got $floor"))
    inv_K = 1.0 / Float64(K)
    counts = zeros(Float64, K)
    cdf = Float64[Float64(k) * inv_K for k in 1:K]
    cdf[K] = 1.0
    logp = fill(log(inv_K), K)
    return AdaptiveTail(d, n, fl, sm, counts, cdf, logp)
end

AdaptiveTail(s::System; kwargs...) = AdaptiveTail(s.dim; kwargs...)
AdaptiveTail(f::SystemFacts; kwargs...) = AdaptiveTail(f.dim; kwargs...)

"""
    OpenClose(slices; sector_weight = 1.0, weight = 1, tail = AnalyticTail())

Moves between the Z and the G sector. In the Z sector it opens a worm: head at a uniformly
chosen bead (one of N·M), gap g uniform in 1..m̄ with m̄ = slices (at most M-1), removing the
g links and g-1 beads after the head. In the G sector it closes the worm by regrowing the gap
as a free bridge from head to tail. The worm records m̄ when it opens and keeps it for as long
as it stays open: the G sector holds the worms with 1 ≤ g ≤ m̄, [`AdvanceRecede`](@ref) does
not grow a gap beyond it, and closing uses the recorded m̄ in C. The G sector carries the weight
C = w · (4πλm̄τ)^(-d/2) / (N M m̄) relative to the Z sector, with w the sector weight, so
with ρ₀(h, t; gτ) the free propagator of the periodic box between head and tail, summed
over the images of their separation, the acceptances are

    close: min(1, (4πλm̄τ)^(d/2) ρ₀(h, t; gτ) exp(-τ ΣV + Σ ln ρ_pair) / w)
    open:  the inverse ratio, with ΣV and Σ ln ρ_pair over the removed beads and links.

w sets the time spent in the G sector and leaves the Z-sector distribution unchanged, and so
does m̄. During thermalisation w is set to the value that gives the G sector half of the
`OpenClose` attempts. At fixed w the G sector holds a fraction w r/(1 + w r) of them, with r the
ratio of the partition functions of the two sectors, so the move estimates r from the time spent
in each sector, every G attempt counted as 1/w of a Z attempt, and sets w = 1/r̂ after every 100
attempts. The estimate pools all attempts of the thermalisation, which makes the changes of w
shrink as the thermalisation goes on, and a stay in a sector that lasts many windows moves it
only by its share of the attempts. The uncertainty of ln r̂ follows from the cycles, one stay in
each sector, that the thermalisation completed. At the end of every [`thermalise!`](@ref) the
move takes the weight of the completed cycles, and a further `thermalise!` resumes the tuning
where it stopped, so thermalising in several calls is the same chain as one call of the same
length. If fewer than 10 cycles were completed, or their uncertainty of ln r̂ exceeds 0.7, no
weight has been found yet: [`measure!`](@ref) then throws an `ArgumentError` instead of
starting, and its message suggests a first `sector_weight`. That happens when the
thermalisation is short against the time the system needs to go through 10 stays in each
sector. [`sector_weight`](@ref) returns the current value.

In the [`GrandCanonical`](@ref) ensemble the move also inserts and removes whole worldlines:
in the Z sector it opens or inserts, in the G sector it closes or removes, each with
probability 1/2. Insert adds a particle whose worldline is a worm of its own, with gap g
uniform in 1..m̄, its tail x on a uniform slice and its M - g present links a free random walk;
remove takes such a worm, an open worldline that is a particle of its own, out of the system.
The tail is drawn from a density q(x) chosen by `tail`: [`AnalyticTail`](@ref) (the default)
uses the wrapped thermal Gaussian of one particle in a [`HarmonicTrap`](@ref) or a
[`PotentialSum`](@ref), and for every other potential the uniform density on periodic and the Gaussian of the cloud on open axes;
[`AdaptiveTail`](@ref) learns a strictly positive piecewise-constant grid density from bead
positions during thermalisation and freezes it during measurement, so that detailed balance holds
for any external potential (docs/derivations.md §12.8, §43). With N the particle number before an insert,

    insert: min(1, w e^{βμ} (4πλm̄τ)^(-d/2) / ((N + 1) q(x)) · exp(-τ ΣV + Σ ln ρ_pair))
    remove: the inverse ratio, with q, ΣV and Σ ln ρ_pair at the tail, beads and links removed,

so the G sector of N stored worldlines carries the weight e^{βμN} C. An insert into a system
at its capacity is refused.

In a confining potential keep m̄ at or below about three quarters of M. A worm that is short
of nearly a whole worldline is held by the potential of its few remaining beads only, so it
spreads far beyond the thermal cloud, where it cannot close.
"""
struct OpenClose{F <: AbstractArray{Float64}, L <: SectorLedger, B, S <: MoveStats, T <: AbstractTailDensity} <: AbstractMove
    slices::Int
    weights::F       # 2 entries: OC_WEIGHT (sector_weight), OC_ESTIMATE (weight of last tuning window)
    ledger::L
    tuned::B         # a cell holding whether the weight had settled when thermalisation last ended
    weight::Float64
    stats::S
    tail::T
end
derived_fields(::Type{<:OpenClose}) = (:weights, :ledger, :tuned, :weight, :stats)

const OC_WEIGHT, OC_ESTIMATE = 1, 2

function OpenClose(slices::Integer; sector_weight::Real = 1.0, weight::Real = 1.0, tail::AbstractTailDensity = AnalyticTail())
    slices >= 1 || throw(ArgumentError("a worm gap needs at least one link, got $slices"))
    0 < sector_weight < Inf || throw(ArgumentError("sector_weight must be positive and finite, got $sector_weight"))
    w = Float64(sector_weight)
    return OpenClose(Int(slices), [w, w], SectorLedger(), fill(true), selection_weight(weight), MoveStats(), duplicate(tail))
end

check_tail(::AnalyticTail, ::Int, ::Box) = nothing
function check_tail(t::AdaptiveTail, dim::Int, cell::Box)
    t.dim == dim || throw(ArgumentError("AdaptiveTail was built for dimension $(t.dim), got system dimension $dim"))
    is_all_periodic(cell) || throw(ArgumentError("AdaptiveTail lays a finite grid over the cell and requires every axis to be periodic, got $cell; use AnalyticTail() on open axes"))
    return nothing
end

move_size(m::OpenClose) = m.slices
is_applicable(::OpenClose, ::Sector.T) = true

"""
    sector_weight(m::OpenClose)

Current weight w of the G sector relative to the Z sector (see [`OpenClose`](@ref)).
"""
sector_weight(m::OpenClose) = m.weights[OC_WEIGHT]

# The weight of the copy of a rung that another MPI rank holds, set to the weight its own rank tuned:
# the swap evaluates a configuration under the sector weight of the partner rung.
set_sector_weight!(m::OpenClose, w::Float64) = (m.weights[OC_WEIGHT] = w; nothing)

# Tuning pulls the weight into this range, a factor 10^±100.
const SECTOR_RANGE = 1.0e100
# Fraction of the attempts that should find a worm open. The cost of the exchange fraction
# falls from 1/3 to 1/2 without a loss in the energy, and no larger target gains consistently
# in either (docs/derivations.md §12.4).
const G_TARGET = 0.5
# A weight counts as tuned when the thermalisation completed at least this many cycles (a
# stay in each sector) and ln r̂ is uncertain by at most SECTOR_ERROR, a factor of 2, which
# leaves the G fraction within 0.17 of its target (docs/derivations.md §12.4).
const SECTOR_CYCLES = 10
const SECTOR_ERROR = 0.7

# Each sector holds at least this fraction of the attempts as far as the estimate goes.
# Without it a sector that the tuning has not left yet moves the weight by the number of
# attempts, and one stay in a sector then sends the weight down by many orders of magnitude;
# with it by a power of the number of windows. Once both sectors have their share the floor
# does nothing.
const SECTOR_FLOOR = 0.25

# The weight that gives the G sector its target share, G_TARGET/(1 - G_TARGET) · Z_Z/Z_G, from
# the G and Z time of the tally.
function target_weight(t::SectorTally, w::Float64)
    ratio = max(t.z, SECTOR_FLOOR * t.attempts) / max(t.g, SECTOR_FLOOR * t.attempts / w)
    return clamp(G_TARGET / (1 - G_TARGET) * ratio, 1 / SECTOR_RANGE, SECTOR_RANGE)
end

# Uncertainty of ln r̂ from the completed cycles: the regenerative estimate of the variance of
# a ratio of sums, Σ (g_i - r̂ z_i)² / (Σ g_i)².
function log_ratio_error(t::SectorTally)
    t.cycles >= 2 || return Inf
    r = t.g_cycles / t.z_cycles
    return sqrt(max(t.gg - 2r * t.gz + r^2 * t.zz, 0.0)) / t.g_cycles
end

# After every window, the weight of the estimate from the last two epochs and (for AdaptiveTail)
# the smoothed, floor-mixed grid proposal density from the accumulated bead histogram.
function tune!(move::OpenClose, s::System)
    l = move.ledger
    tally!(l, worm_open(s), move.weights[OC_WEIGHT])
    record_tail_density!(move.tail, s, s.ensemble, attempts(move))
    window_full(move.stats) || return nothing
    window_rate!(move.stats)
    rolled = next_window!(l)
    est = target_weight(sector_tally(l), move.weights[OC_WEIGHT])
    move.weights[OC_ESTIMATE] = est
    move.weights[OC_WEIGHT] = est
    rebuild_tail_density!(move.tail, rolled)
    return nothing
end

"""
Whether the thermalisation found the weight: the last two epochs of its tuning hold at least
10 cycles and the uncertainty of ln r̂ is at most 0.7. Otherwise the weight is still on its
way from its first value, or the sector stays were too long for the thermalisation. A move
that was never tuned keeps the weight it was built with and counts as settled.
"""
function settled(move::OpenClose)
    t = sector_tally(move.ledger)
    return move.ledger.state[LEDGER_WINDOWS] == 0 || (t.cycles >= SECTOR_CYCLES && log_ratio_error(t) <= SECTOR_ERROR)
end

"""
Leave tuning: the sector weight becomes that of the completed cycles, which hold no stay
that was still going on. The weight of the last window is kept for `resume!`, and a weight
that has not `settled` stays the current one for `measure!` to refuse.
"""
function settle!(move::OpenClose)
    # recorded here, where the cycles last changed: `measure!` reads it on every call
    move.tuned[] = settled(move)
    if move.tuned[] && move.ledger.state[LEDGER_WINDOWS] > 0
        t = sector_tally(move.ledger)
        move.weights[OC_WEIGHT] = clamp(G_TARGET / (1 - G_TARGET) * t.z_cycles / t.g_cycles, 1 / SECTOR_RANGE, SECTOR_RANGE)
    end
    return nothing
end

"""Resume tuning: the sector weight is again that of the last tuning window."""
function resume!(move::OpenClose)
    move.weights[OC_WEIGHT] = move.weights[OC_ESTIMATE]
    return nothing
end

function check_tuned(move::OpenClose)
    move.tuned[] && return nothing
    t = sector_tally(move.ledger)
    factor = round(exp(log_ratio_error(t)); sigdigits = 2)
    estimate = round(move.weights[OC_ESTIMATE]; sigdigits = 2)
    throw(
        ArgumentError(
            "the sector weight of OpenClose has not settled: its tuning completed $(t.cycles) of the $SECTOR_CYCLES cycles between the sectors that it needs, with the weight uncertain by a factor of $factor. Continue with thermalise!, which resumes the tuning, or build OpenClose with a first sector_weight near $estimate, the estimate so far."
        )
    )
end

"""Largest gap m̄ of the worms that `move` opens in `s`, a `System` or its `SystemFacts`: its `slices`, at most M - 1."""
largest_gap(move::OpenClose, s) = clamp(move.slices, 1, s.M - 1)

"""
ln[ρ_T(h, t; gτ)/(C(n) n M m̄)], the close acceptance factor, with logρ the exponent of the
torus propagator over the gap g, (4πλgτ)^(-d/2) its normalisation, and C(n) = w (4πλm̄τ)^(-d/2)/(n M m̄)
the constant of the G-sector weight relative to the Z sector (docs/derivations.md §12) at
the current sector weight w of `move` and the largest gap m̄. The product C(n) n M m̄ does
not depend on n, and the normalisations of the propagator and of C cancel to (m̄/g)^(d/2).
This is the one expression of C: `log_sector_constant` reads it at g = m̄ and ρ = 1.
"""
log_close_weight(s::System, move::OpenClose, mbar::Int, g::Int, logρ::Float64) =
    0.5 * s.dim * log(mbar / g) + logρ - log(move.weights[OC_WEIGHT])

"""
ln C(n) for n stored worldlines, the open one included, from `log_close_weight` at the
largest gap and ρ = 1, where it is -ln[(4πλm̄τ)^(d/2) C(n) n M m̄]. The insert and remove
acceptances and the G-sector estimators use it.
"""
log_sector_constant(move::OpenClose, s::System, mbar::Int, n::Int) =
    -log_close_weight(s, move, mbar, mbar, 0.0) - 0.5 * s.dim * log(4π * s.λ * mbar * s.τ) - log(n * s.M * mbar)

"""
Constant C of the G-sector weight of `s` at the current sector weight of `move` and its
largest gap in `s` (`log_sector_constant`). The G-sector estimators divide by it (§12.7).
"""
sector_constant(move::OpenClose, s::System) = exp(log_sector_constant(move, s, largest_gap(move, s), nparticles(s)))

# What a worm move hands from the leading lane to the others: the links whose pair action enters the ratio and the rest
# of the log ratio, in the form that `share` takes. The links are `m` from `(p0, j0)` on, placed (sign 1, in
# `w.bridge_a`, with `p0 = 0` for a new worldline) or removed (sign -1); sign 0 refuses the proposal.
const WormLinks = Tuple{NTuple{4, Int}, Tuple{Float64}}
const NO_LINKS = ((0, 0, 0, 0), (0.0,))
@inline removed_links(p0::Int, j0::Int, m::Int, logratio::Float64) = ((-1, p0, j0, m), (logratio,))

# Placed links also need the near list and the bead terms that their pair sum reads.
@inline function placed_links!(s::System, p0::Int, j0::Int, m::Int, logratio::Float64)
    if interacting(s.interaction)
        new = s.work.bridge_a
        mark_near!(s, view(new, :, 1), m, new)
        pruned(s) && j0 + m > s.M && include_near_predecessors!(s)
        bead_terms!(s, new, j0, m, 1)
    end
    return ((1, p0, j0, m), (logratio,))
end

# The plan of a worm move from what the leading lane staged. Every proposal passes the barriers of `share`, also a
# refused one and one without an interaction: the commit changes the sector, which every lane reads at the start of the
# step (`once`).
@inline function worm_plan(ctx::Lanes, s::System, data, staged::WormLinks)
    (sign, p0, j0, m), (logratio,) = share(ctx, staged)
    sign == 0 && return refused(ctx, s, data)
    interacting(s.interaction) || return Plan(ctx, s, data, logratio)
    pairs = sign > 0 ? placed_window_action(ctx, s, p0, j0, m) : -cached_window_action(ctx, s, p0, j0, m)
    return Plan(ctx, s, data, logratio + pairs)
end

# The four updates of OpenClose, in the order of the sector change they make: a closed worldline
# opens (Z → G), a worm closes (G → Z), a worldline is inserted (Z → G) or a worm that is a
# worldline of its own is removed (G → Z).
@enumx OpenCloseUpdate Open Close Insert Remove

# What the update commits: the worm that opens (`p`, `j`, gap `g`, largest gap `mbar`) or closes
# (`p`, `j`, `g`), the slice `j` and gap `g` of a worldline that is inserted, the particle `p`
# that is removed.
struct OpenCloseData
    update::OpenCloseUpdate.T
    p::Int
    j::Int
    g::Int
    mbar::Int
end

@inline function propose!(move::OpenClose, s::System, ctx::Lanes)
    data, staged = once(() -> stage_open_close!(move, s, s.ensemble), ctx, (OpenCloseData(OpenCloseUpdate.Open, 0, 0, 0, 0), NO_LINKS))
    return worm_plan(ctx, s, data, staged)
end

@inline stage_open_close!(move::OpenClose, s::System, ::Canonical) = worm_open(s) ? stage_close!(move, s) : stage_open!(move, s)

# Grand canonical: open or insert in Z, close or remove in G, each with probability 1/2, so
# the selection of either pair cancels (docs/derivations.md §12.8).
@inline function stage_open_close!(move::OpenClose, s::System, ensemble::GrandCanonical)
    worldline = rand(s.rng, Bool)
    if worm_open(s)
        return worldline ? stage_remove!(move, s, ensemble) : stage_close!(move, s)
    end
    return worldline ? stage_insert!(move, s, ensemble) : stage_open!(move, s)
end

function commit!(::OpenClose, s::System, plan::Plan{OpenCloseData})
    (; update, p, j, g, mbar) = plan.data
    w = s.work
    if update == OpenCloseUpdate.Open
        set_worm!(s, p, j, g, mbar)
        clear_links!(s, p, j, g)
    elseif update == OpenCloseUpdate.Close
        write_chain!(s, w.bridge_a, w.pot_a, p, j, g)
        set_worm!(s, 0, 0, 0)
        commit_pairs!(s, p, j, g, 1, 0, 0, 1)
    elseif update == OpenCloseUpdate.Insert
        commit_insert_worm!(s, j, s.M - g, g, mbar)
    else
        set_worm!(s, 0, 0, 0)
        remove_worldline!(s, p)
    end
    return nothing
end

# Change in homogeneous tail log-weight when a worm proposal removes (`> 0`) or adds (`< 0`)
# link-pairs; untyped in `s` so CPU `System` and GPU workgroup views share the exact formula.
@inline function tail_action_delta(s, signed_pairs::Int)
    u_tail = interaction_tail_energy(s.interaction)
    return u_tail == 0.0 ? 0.0 : signed_pairs * s.τ * u_tail
end

@inline function tail_action_delta(s, signed_links::Int, n_other::Int)
    u_tail = interaction_tail_energy(s.interaction)
    return u_tail == 0.0 ? 0.0 : signed_links * s.τ * n_other * u_tail
end

@inline function stage_open!(move::OpenClose, s::System)
    nparticles(s) >= 1 || return OpenCloseData(OpenCloseUpdate.Open, 0, 0, 0, 0), NO_LINKS   # an empty grand-canonical system has no bead to open at
    mbar = largest_gap(move, s)
    rng, w = s.rng, s.work
    p = rand_range(rng, 1, nparticles(s))
    j = rand_range(rng, 1, s.M)
    g = rand_range(rng, 1, mbar)
    old = gather_chain!(w.old_a, s, p, j, g)
    logρ = free_log_propagator(s, view(old, :, 1), view(old, :, g + 1), g * s.τ)
    # inverse of the close ratio: removed beads and links leave the weight
    tail_delta = tail_action_delta(s, g, nparticles(s) - 1)
    logratio = -log_close_weight(s, move, mbar, g, logρ) + s.τ * cached_potential(s, p, j, 2:g) +
        tail_delta + force_change_removed(s, p, j, 2:g)
    return OpenCloseData(OpenCloseUpdate.Open, p, j, g, mbar), removed_links(p, j, g, logratio)
end

# The open worm owns its largest gap m̄, which also enters C; g ≤ m̄ holds by construction.
@inline function stage_close!(move::OpenClose, s::System)
    p, j, g, mbar = worm_state(s)
    w = s.work
    ends = gather_chain!(w.old_a, s, p, j, g)   # columns 1 and g+1: head and tail
    new = propose_bridge!(s, w.bridge_a, view(ends, :, 1), view(ends, :, g + 1), g)
    logρ = free_log_propagator(s, view(new, :, 1), view(new, :, g + 1), g * s.τ)
    tail_delta = tail_action_delta(s, -g, nparticles(s) - 1)
    logratio = log_close_weight(s, move, mbar, g, logρ) + new_potential!(w.pot_a, s, new, j, 2:g) +
        tail_delta + force_change_placed(s, new, p, j, 2:g)
    return OpenCloseData(OpenCloseUpdate.Close, p, j, g, mbar), placed_links!(s, p, j, g, logratio)
end

"""
Per-axis tail density on a cell: uniform on each periodic axis (`1 / L_d`) and Gaussian of
standard deviation `σ` on each open axis (`(2πσ²)^{-1/2} exp(-x_d² / (2σ²))`). On an
all-periodic cell this is the uniform box density `volume(cell)^{-1}` and `σ` is unused.
"""
struct CellTail <: AbstractTailDensity
    σ::Float64
end

"""
Gaussian about the origin of standard deviation min(σ_a, L_a) in coordinate a, wrapped into the box:
q(x) = Π_a (2πσ_a²)^{-1/2} Σ_n e^{-(x_a + nL_a)²/2σ_a²}, sampled exactly by wrapping a normal draw.
"""
struct GaussianTail <: AbstractTailDensity
    σ::NTuple{3, Float64}
end

# The density that the policy of the move stands for in `s`. The analytic one is uniform on the
# periodic axes and Gaussian of width `cloud_size(V, λ, β)` on the open axes, unless the potential type
# provides a tighter proposal: in the harmonic trap and in a sum of potentials it is the Gaussian of the
# one-particle cloud of each axis, at most as wide as the side of a periodic axis. Where a periodic axis is
# not confined the cloud is infinite and the wrapped Gaussian of width L is uniform to a relative 2e^{-2π²} per coordinate, its image sum still exact.
@inline resolve_tail(move::OpenClose, s::System) = resolve_tail(move.tail, s.potential, s)
@inline resolve_tail(::AnalyticTail, V::AbstractPotential, s::System) = CellTail(cloud_size(V, s.λ, s.β))
@inline resolve_tail(::AnalyticTail, V::HarmonicTrap, s::System) = GaussianTail(axis_cloud_sizes(V, s.λ, s.β))
@inline resolve_tail(::AnalyticTail, V::PotentialSum, s::System) = GaussianTail(axis_cloud_sizes(V, s.λ, s.β))
@inline resolve_tail(q::AdaptiveTail, ::AbstractPotential, ::System) = q

# Linear index, in column-major order, of the grid cell of `q` that holds the position `x`.
@inline function tail_bin(q::AdaptiveTail, x::AbstractVector{Float64}, cell::Box)
    checkbounds(x, 1:q.dim)
    index, stride = 1, 1
    @inbounds for d in 1:q.dim # bounds: x is checked above, and cell.length has three entries, q.dim <= 3 by its constructor
        side = cell.length[d]
        i = clamped_floor((x[d] + 0.5 * side) * (q.nbins / side), 0, q.nbins - 1)
        index += i * stride
        stride *= q.nbins
    end
    return index
end

# Count the beads of one slice of a closed configuration, with the weight of the slice in a position observable.
# Only the insertion of a worldline draws from the grid, so the canonical ensemble counts nothing.
@inline record_tail_density!(::AbstractTailDensity, ::System, ::AbstractEnsemble, ::Int) = nothing
function record_tail_density!(q::AdaptiveTail, s::System, ::GrandCanonical, attempt_count::Int)
    worm_open(s) && return nothing
    j = mod1(attempt_count, s.M)
    weight = slice_position_weight(s, j)
    for p in 1:nparticles(s)
        # bounds: tail_bin clamps every axis to the grid, so the index is in 1:nbins^dim == eachindex(q.counts)
        @inbounds q.counts[tail_bin(q, view(s.r, :, j, p), s.cell)] += weight
    end
    return nothing
end

# Rebuild cdf and logp from the counts, smoothed over the periodic nearest neighbours and mixed with the
# uniform floor: p_k = (1 - ε) p̂_k + ε / K >= ε / K > 0 (docs/derivations.md §43). With `decay`, at the end of
# an epoch of the sector ledger, the counts are halved afterwards, so that the early burn-in loses weight.
@inline rebuild_tail_density!(::AnalyticTail, ::Bool) = nothing
function rebuild_tail_density!(q::AdaptiveTail, decay::Bool)
    (; dim, nbins, counts, cdf, logp) = q
    K = length(counts)
    total = 0.0
    @inbounds for k in 1:K # bounds: K == length(counts)
        total += counts[k]
    end
    total > 0.0 || return nothing   # no bead was counted yet: the density is still the uniform one
    neighbour_weight = q.smoothing / (2 * dim)
    running = 0.0
    @inbounds for k in 1:K # bounds: counts, cdf and logp have length K = nbins^dim, and a neighbour wraps within its axis
        neighbours = 0.0
        stride = 1
        for _ in 1:dim
            i = (k - 1) ÷ stride % nbins
            neighbours += counts[i == 0 ? k + (nbins - 1) * stride : k - stride]
            neighbours += counts[i == nbins - 1 ? k - (nbins - 1) * stride : k + stride]
            stride *= nbins
        end
        smoothed = (1.0 - q.smoothing) * counts[k] + neighbour_weight * neighbours
        p = (1.0 - q.floor) * smoothed / total + q.floor / K
        logp[k] = log(p)
        running += p
        cdf[k] = running
    end
    # rounding leaves the sum of the p_k next to one: normalise both arrays by it
    log_running = log(running)
    @inbounds for k in 1:K # bounds: as above
        cdf[k] /= running
        logp[k] -= log_running
        decay && (counts[k] *= 0.5)
    end
    @inbounds cdf[K] = 1.0 # bounds: K >= 1
    return nothing
end

# Draw the grid cell by bisection of the cumulative probabilities, then a uniform position in it.
function draw_tail!(rng::AbstractRNG, x::AbstractVector{Float64}, q::AdaptiveTail, cell::Box)
    u = uniform(rng)
    low, high = 1, length(q.cdf)
    while low < high
        middle = (low + high) >>> 1
        if u < @inbounds q.cdf[middle] # bounds: 1 <= low <= middle < high <= length(q.cdf)
            high = middle
        else
            low = middle + 1
        end
    end
    rest = low - 1
    for d in eachindex(x)
        i = rest % q.nbins
        rest ÷= q.nbins
        x[d] = wrap(cell.length[d] * ((i + uniform(rng)) / q.nbins - 0.5), cell, d)
    end
    return x
end

# ln q(x) = ln(p_k / V_cell) with the volume V_cell = V / K of a grid cell.
@inline function log_tail_density(q::AdaptiveTail, x::AbstractVector{Float64}, cell::Box)
    # bounds: tail_bin clamps every axis to the grid, so the index is in 1:nbins^dim == eachindex(q.logp)
    return @inbounds(q.logp[tail_bin(q, x, cell)]) + log(length(q.logp) / volume(cell))
end
"""Draw a tail position `x` from the density `q` on the cell `cell`."""
function draw_tail!(rng::AbstractRNG, x::AbstractVector{Float64}, q::CellTail, cell::Box)
    if is_all_periodic(cell)
        fill_uniform!(rng, x)
        for d in eachindex(x)
            x[d] = wrap(cell.length[d] * (x[d] - 0.5), cell, d)
        end
        return x
    end
    for d in eachindex(x)
        Ld = cell.length[d]
        x[d] = isfinite(Ld) ? wrap(Ld * (uniform(rng) - 0.5), cell, d) : q.σ * normal(rng)
    end
    return x
end

function draw_tail!(rng::AbstractRNG, x::AbstractVector{Float64}, q::GaussianTail, cell::Box)
    fill_normal!(rng, x)
    for d in eachindex(x)
        x[d] = wrap(min(q.σ[d], cell.length[d]) * x[d], cell, d)
    end
    return x
end

"""ln q(x) at a position `x` of the cell `cell`."""
function log_tail_density(q::CellTail, x::AbstractVector{Float64}, cell::Box)
    if is_all_periodic(cell)
        return is_cubic(cell) ? -length(x) * log(cell.length[1]) : -log(volume(cell))
    end
    c = 1 / (2 * q.σ^2)
    log_norm_open = -0.5 * log(2π * q.σ^2)
    total = 0.0
    for d in eachindex(x)
        Ld = cell.length[d]
        total += isfinite(Ld) ? -log(Ld) : log_norm_open - c * x[d]^2
    end
    return total
end

# The images of each coordinate of the box point x carry the weight of the Gaussian on the
# whole line that wrapping folds onto x; σ_d ≤ L_d keeps them within the summed range.
function log_tail_density(q::GaussianTail, x::AbstractVector{Float64}, cell::Box)
    log_norm, exponent, images = 0.0, 0.0, 1.0
    for d in eachindex(x)
        σ = min(q.σ[d], cell.length[d])
        c = 1 / (2 * σ^2)
        log_norm -= 0.5 * log(2π * σ^2)
        exponent += c * x[d]^2
        images *= 1 + image_weight(x[d], cell.length[d], c)
    end
    return log_norm - exponent + log(images)
end

"""
    tail_density(move::OpenClose, s::System, x::AbstractVector{Float64}) -> Float64

Proposal probability density `q(x)` from which [`OpenClose`](@ref) draws the tail position `x`
when inserting a worldline into `s` (and which Remove evaluates at the deleted tail). Throws an
`ArgumentError` if `length(x) != ndims(cell(s))` or if `move`'s tail density does not match `s`.
"""
function tail_density(move::OpenClose, s::System, x::AbstractVector{Float64})
    length(x) == s.dim || throw(ArgumentError("expected position of length $(s.dim), got $(length(x))"))
    check_tail(move.tail, s.dim, s.cell)
    return exp(log_tail_density(resolve_tail(move, s), x, s.cell))
end

"""
ln[e^{βμ} C(n) M m̄ / q(x)] for a G sector of n stored worldlines whose tail `x` was drawn
from the density `q`: the insert acceptance factor before the potential and pair terms of
the new worldline, and minus the remove one (docs/derivations.md §12.8, §43).
"""
log_insert_weight(s::System, move::OpenClose, mbar::Int, μ::Float64, n::Int, q::AbstractTailDensity, x::AbstractVector{Float64}) =
    s.β * μ + log_sector_constant(move, s, mbar, n) + log(s.M * mbar) - log_tail_density(q, x, s.cell)

# Insert (Z, N → G, N + 1): a worldline of its own with gap g uniform in 1..m̄, its tail x on
# a uniform slice drawn from the tail density q of the move, and its M - g links a free
# walk from there. With the walk density cancelling the kinetic weight of the new links,
#     A = min(1, e^{βμ} C(N + 1) M m̄ / q(x) · e^{-τ ΣV_new + Σu_new}),
# which for the uniform q = V^{-1} carries V, and for AdaptiveTail carries V_cell / p[k(x)].
@inline function stage_insert!(move::OpenClose, s::System, ensemble::GrandCanonical)
    nparticles(s) < capacity(s) || return OpenCloseData(OpenCloseUpdate.Insert, 0, 0, 0, 0), NO_LINKS   # the sampled ensemble ends at the capacity
    mbar = largest_gap(move, s)
    rng, w = s.rng, s.work
    jt = rand_range(rng, 1, s.M)
    g = rand_range(rng, 1, mbar)
    links = s.M - g
    walk = view(w.bridge_a, :, 1:(links + 1))
    q = resolve_tail(move, s)
    tail = draw_tail!(rng, view(walk, :, 1), q, s.cell)
    free_walk!(rng, walk, s.cell, s.τ, s.λ)
    tail_delta = tail_action_delta(s, -links, nparticles(s))
    logratio = log_insert_weight(s, move, mbar, chemical_potential(ensemble), nparticles(s) + 1, q, tail) + new_potential!(w.pot_a, s, w.bridge_a, jt, 1:(links + 1)) +
        tail_delta + force_change_inserted(s, w.bridge_a, jt, 1:(links + 1))
    return OpenCloseData(OpenCloseUpdate.Insert, 0, jt, g, mbar), placed_links!(s, 0, jt, links, logratio)
end

@inline function commit_insert_worm!(s::System, jt::Int, links::Int, g::Int, mbar::Int)
    w = s.work
    insert_worldline!(s, w.bridge_a, w.pot_a, jt, links)
    p = nparticles(s)
    set_worm!(s, p, mod1(jt + links, s.M), g, mbar)
    commit_pairs!(s, p, jt, links, 1, 0, 0, 1)
    return nothing
end

# Remove (G, N + 1 → Z, N), the inverse of insert: an open worldline of its own leaves with
# its M - g present links and M - g + 1 beads, m̄ is the one the worm recorded, and q is
# evaluated at its tail x,
#     A = min(1, q(x) e^{τ ΣV_removed - Σu_removed} / (e^{βμ} C(N + 1) M m̄)).
@inline function stage_remove!(move::OpenClose, s::System, ensemble::GrandCanonical)
    p, j, g, mbar = worm_state(s)
    s.next[p] == p || return OpenCloseData(OpenCloseUpdate.Remove, p, j, g, mbar), NO_LINKS   # the open worldline spans other particles
    links = s.M - g
    jt = mod1(j + g, s.M)
    tail = view(s.r, :, jt, p)
    tail_delta = tail_action_delta(s, links, nparticles(s) - 1)
    logratio = -log_insert_weight(s, move, mbar, chemical_potential(ensemble), nparticles(s), resolve_tail(move, s), tail) +
        s.τ * cached_potential(s, p, jt, 1:(links + 1)) +
        tail_delta + force_change_removed(s, p, jt, 1:s.M)
    return OpenCloseData(OpenCloseUpdate.Remove, p, j, g, mbar), removed_links(p, jt, links, logratio)
end

"""
    AdvanceRecede(slices; weight = 1)

Grows or shrinks the worm at its head or at its tail, each end and each direction with
probability 1/2, by k links with k uniform in 1..slices (at most m̄ - 1, with m̄ the largest
gap of the open worm, see [`OpenClose`](@ref)). Advance fills k absent beads next to the end
with a free random walk that starts there, forwards in imaginary time from the head and
backwards from the tail, and needs k < gap; recede removes the k links and beads at the end
and needs gap + k ≤ m̄, so the two are inverse to each other. The kinetic action cancels
against the walk, and the acceptance is min(1, exp(∓τ ΣV ± Σ ln ρ_pair)) over the added
(advance) or removed (recede) beads and links. Acts in the G sector only. Not tuned.

In the [`GrandCanonical`](@ref) ensemble the step is a whole worldline, M links, with
probability 1/(K + 1), and k uniform in 1..K otherwise, with K = min(slices, m̄ - 1). Advance
then grows M links and beads by the free walk past the head or before the tail onto a new
particle, and recede takes the M links before the head or after the tail out of the open
worldline's exchange cycle, with the particle they span; the gap stays. For N particles
before the step,

    advance: min(1, e^{βμ} N/(N + 1) · exp(-τ ΣV + Σ ln ρ_pair))
    recede:  min(1, e^{-βμ} N/(N - 1) · exp(τ ΣV - Σ ln ρ_pair)),

the recede only when the cycle spans two particles or more, and the advance not at the
capacity. Together with Insert and Remove of [`OpenClose`](@ref), which act on a worm that is
a particle of its own, this changes N inside exchange cycles too.
"""
struct AdvanceRecede{S <: MoveStats} <: AbstractMove
    slices::Int
    weight::Float64
    stats::S
end

function AdvanceRecede(slices::Integer; weight::Real = 1.0)
    slices >= 1 || throw(ArgumentError("a worm step needs at least one link, got $slices"))
    return AdvanceRecede(Int(slices), selection_weight(weight), MoveStats())
end

move_size(m::AdvanceRecede) = m.slices
tune!(::AdvanceRecede, ::System) = nothing
is_applicable(::AdvanceRecede, sector::Sector.T) = sector == Sector.G

# The eight updates of AdvanceRecede: the head or the tail of the worm advances or recedes by k
# links, or by a whole worldline (grand canonical).
@enumx WormStep AdvanceHead RecedeHead AdvanceTail RecedeTail AdvanceHeadWorldline RecedeHeadWorldline AdvanceTailWorldline RecedeTailWorldline

# What the update commits. `p`, `j`: the particle and slice that it writes the walk at, clears
# links at or splices the worldline at (the new head of a recede at the head, the head of the
# others, `a` and σ of a worldline); `p0`, `j0`: the first bead of an advance at the tail or of
# the links that a recede at the tail removes; `k` links; `g`, the gap before the update.
struct WormStepData
    update::WormStep.T
    p::Int
    j::Int
    p0::Int
    j0::Int
    k::Int
    g::Int
end

WormStepData(update::WormStep.T) = WormStepData(update, 0, 0, 0, 0, 0, 0)

@inline function propose!(move::AdvanceRecede, s::System, ctx::Lanes)
    data, staged = once(() -> stage_advance_recede!(move, s, s.ensemble), ctx, (WormStepData(WormStep.AdvanceHead), NO_LINKS))
    return worm_plan(ctx, s, data, staged)
end

# The limit of a closed configuration is 0, so that K = -1 refuses the move there.
@inline function stage_advance_recede!(move::AdvanceRecede, s::System, ::Canonical)
    rng = s.rng
    K = min(move.slices, worm_state(s).limit - 1)
    K >= 1 || return WormStepData(WormStep.AdvanceHead), NO_LINKS   # a worm of one link can neither grow nor shrink
    at_head, advance = rand(rng, Bool), rand(rng, Bool)
    return stage_worm_step!(s, at_head, advance, rand_range(rng, 1, K))
end

# Grand canonical: the step is k ∈ 1..K or a whole worldline, each with probability
# 1/(K + 1), which K depends on through m̄ only (docs/derivations.md §12.10).
@inline function stage_advance_recede!(move::AdvanceRecede, s::System, ensemble::GrandCanonical)
    rng = s.rng
    K = min(move.slices, worm_state(s).limit - 1)
    K >= 0 || return WormStepData(WormStep.AdvanceHead), NO_LINKS
    at_head, advance = rand(rng, Bool), rand(rng, Bool)
    k = rand_range(rng, 1, K + 1)
    k <= K && return stage_worm_step!(s, at_head, advance, k)
    return advance ? stage_advance_worldline!(s, ensemble, at_head) : stage_recede_worldline!(s, ensemble, at_head)
end

@inline function stage_worm_step!(s::System, at_head::Bool, advance::Bool, k::Int)
    if at_head
        return advance ? stage_advance_worm!(s, k) : stage_recede_worm!(s, k)
    else
        return advance ? stage_advance_tail!(s, k) : stage_recede_tail!(s, k)
    end
end

@inline function commit!(::AdvanceRecede, s::System, plan::Plan{WormStepData})
    (; update, p, j, p0, j0, k, g) = plan.data
    if update == WormStep.AdvanceHead
        commit_advance_worm!(s, p, j, k, g)
    elseif update == WormStep.RecedeHead
        set_worm!(s, p, j, g + k)
        clear_links!(s, p, j, k)
    elseif update == WormStep.AdvanceTail
        commit_advance_tail!(s, p, j, p0, j0, k, g)
    elseif update == WormStep.RecedeTail
        set_worm!(s, p, j, g + k)
        clear_links!(s, p0, j0, k)
    elseif update == WormStep.AdvanceHeadWorldline
        commit_advance_worldline!(s, p, j, true)
    elseif update == WormStep.AdvanceTailWorldline
        commit_advance_worldline!(s, p, j, false)
    elseif update == WormStep.RecedeHeadWorldline
        commit_recede_worldline!(s, p, j, true)
    else
        commit_recede_worldline!(s, p, j, false)
    end
    return nothing
end

"""
Particle `a` and chain position σ ∈ 2..M + 1 of the first of M beads that a whole worldline
adds or removes at the head (`at_head`) or at the tail of the open worm: the bead after the
head, or the tail itself. The bead before it is chain position σ - 1 of `a`.
"""
function worldline_start(s::System, at_head::Bool)
    p, j, g = worm_state(s)
    a, j′ = at_head ? (p, j) : chain_bead(s, p, j + g - 1)
    return a, j′ + 1
end

# Advance by a whole worldline (G, n → G, n + 1): M links and beads grown by a free walk from
# the head, forwards in imaginary time, or from the tail, backwards, so that the head or the
# tail moves by M links onto a new particle and the gap stays. The walk cancels the kinetic
# weight of the new links, and C(n + 1)/C(n) = n/(n + 1):
#     A = min(1, e^{βμ} n/(n + 1) · e^{-τ ΣV_new + Σu_new}),
# with V the bead potential of the action (W under Takahashi-Imada). An advance into a system
# at its capacity is refused.
@inline function stage_advance_worldline!(s::System, ensemble::GrandCanonical, at_head::Bool)
    n = nparticles(s)
    n < capacity(s) || return WormStepData(at_head ? WormStep.AdvanceHeadWorldline : WormStep.AdvanceTailWorldline), NO_LINKS   # the sampled ensemble ends at the capacity
    M, w = s.M, s.work
    a, σ = worldline_start(s, at_head)
    # in chain order: the head and the M new beads after it, or the M new beads and the old tail
    walk = view(w.old_a, :, 1:(M + 1))
    pe, je = at_head ? (a, σ - 1) : chain_bead(s, a, σ)
    for d in 1:s.dim
        walk[d, 1] = s.r[d, je, pe]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    for i in 1:(M + 1), d in 1:s.dim
        w.bridge_a[d, i] = walk[d, at_head ? i : M + 2 - i]
    end
    new, j0 = at_head ? (2:(M + 1), σ - 1) : (1:M, σ)
    tail_delta = tail_action_delta(s, -(M * n - worm_gap(s)))
    logratio = s.β * chemical_potential(ensemble) + log(n / (n + 1)) + new_potential!(w.pot_a, s, w.bridge_a, j0, new) +
        tail_delta + force_change_inserted(s, w.bridge_a, j0, new)
    update = at_head ? WormStep.AdvanceHeadWorldline : WormStep.AdvanceTailWorldline
    return WormStepData(update, a, σ, 0, 0, 0, 0), placed_links!(s, 0, mod1(j0, M), M, logratio)
end

@inline function commit_advance_worldline!(s::System, a::Int, σ::Int, at_head::Bool)
    M, w = s.M, s.work
    new = at_head ? (2:(M + 1)) : (1:M)
    j0 = at_head ? σ - 1 : σ
    q = splice_worldline!(s, a, σ, view(w.bridge_a, :, new), view(w.pot_a, new))
    at_head && set_worm!(s, q, σ - 1, worm_gap(s))
    p0, j0′ = chain_bead(s, a, j0)
    # the old links of `a` from slice σ on are now those of q, which the proposal saw as `a`
    commit_pairs!(s, p0, j0′, M, 1, a, q, σ)
    return nothing
end

# Recede by a whole worldline (G, n → G, n - 1), the inverse of the advance: the M links and
# beads before the head, the head included, or from the tail on, the tail included, leave,
# so that the head or the tail moves by M links and the gap stays. Possible only when the
# cycle of the open worldline spans two particles or more, next[head] ≠ head; the open
# worldline of its own leaves through Remove instead (OpenClose).
#     A = min(1, e^{-βμ} n/(n - 1) · e^{τ ΣV_removed - Σu_removed})
@inline function stage_recede_worldline!(s::System, ensemble::GrandCanonical, at_head::Bool)
    p = worm_state(s).head
    update = at_head ? WormStep.RecedeHeadWorldline : WormStep.RecedeTailWorldline
    s.next[p] == p && return WormStepData(update), NO_LINKS
    n = nparticles(s)
    if at_head
        # the new head is M links before the old one, on the same slice of the predecessor
        a, σ = predecessor(s, p), worm_state(s).slice + 1
    else
        a, σ = worldline_start(s, false)
    end
    p0, j0 = chain_bead(s, a, at_head ? σ - 1 : σ)   # first removed link
    tail_delta = tail_action_delta(s, s.M * (n - 1) - worm_gap(s))
    logratio = -s.β * chemical_potential(ensemble) + log(n / (n - 1)) + s.τ * cached_potential(s, a, σ, 1:s.M) +
        tail_delta + force_change_removed(s, a, σ, 1:s.M)
    return WormStepData(update, a, σ, 0, 0, 0, 0), removed_links(p0, j0, s.M, logratio)
end

@inline function commit_recede_worldline!(s::System, a::Int, σ::Int, at_head::Bool)
    excise_worldline!(s, a, σ)
    at_head && clear_links!(s, worm_state(s).head, worm_state(s).slice, 1)   # the link out of the new head
    return nothing
end

@inline function stage_advance_worm!(s::System, k::Int)
    p, j, g = worm_state(s)
    k < g || return WormStepData(WormStep.AdvanceHead), NO_LINKS
    w = s.work
    walk = view(w.bridge_a, :, 1:(k + 1))
    for d in 1:s.dim
        walk[d, 1] = s.r[d, j, p]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    tail_delta = tail_action_delta(s, -k, nparticles(s) - 1)
    logratio = new_potential!(w.pot_a, s, w.bridge_a, j, 2:(k + 1)) +
        tail_delta + force_change_placed(s, w.bridge_a, p, j, 2:(k + 1))
    return WormStepData(WormStep.AdvanceHead, p, j, 0, 0, k, g), placed_links!(s, p, j, k, logratio)
end

@inline function commit_advance_worm!(s::System, p::Int, j::Int, k::Int, g::Int)
    w = s.work
    write_chain!(s, w.bridge_a, w.pot_a, p, j, k + 1)
    p′, j′ = chain_bead(s, p, j + k)
    set_worm!(s, p′, j′, g - k)
    commit_pairs!(s, p, j, k, 1, 0, 0, 1)
    return nothing
end

@inline function stage_recede_worm!(s::System, k::Int)
    p, j, g = worm_state(s)
    g + k <= worm_state(s).limit || return WormStepData(WormStep.RecedeHead), NO_LINKS
    # new head: k beads back along the chain, on the predecessor of p past slice 1
    p′, j′ = j > k ? (p, j - k) : (predecessor(s, p), j - k + s.M)
    tail_delta = tail_action_delta(s, k, nparticles(s) - 1)
    logratio = s.τ * cached_potential(s, p′, j′, 2:(k + 1)) +
        tail_delta + force_change_removed(s, p′, j′, 2:(k + 1))
    return WormStepData(WormStep.RecedeHead, p′, j′, 0, 0, k, g), removed_links(p′, j′, k, logratio)
end

# The tail grows backwards in imaginary time: the k absent beads before it are filled by a
# free walk that starts at the tail, and the head stays where it is.
@inline function stage_advance_tail!(s::System, k::Int)
    p, j, g = worm_state(s)
    k < g || return WormStepData(WormStep.AdvanceTail), NO_LINKS
    w = s.work
    walk = view(w.old_a, :, 1:(k + 1))
    pt, jt = chain_bead(s, p, j + g)
    for d in 1:s.dim
        walk[d, 1] = s.r[d, jt, pt]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    # in chain order: column 1 is the new tail, column k+1 the old one
    for i in 1:(k + 1), d in 1:s.dim
        w.bridge_a[d, i] = walk[d, k + 2 - i]
    end
    p0, j0 = chain_bead(s, p, j + g - k)
    tail_delta = tail_action_delta(s, -k, nparticles(s) - 1)
    logratio = new_potential!(w.pot_a, s, w.bridge_a, j0, 1:k) +
        tail_delta + force_change_placed(s, w.bridge_a, p0, j0, 1:k)
    return WormStepData(WormStep.AdvanceTail, p, j, p0, j0, k, g), placed_links!(s, p0, j0, k, logratio)
end

@inline function commit_advance_tail!(s::System, p::Int, j::Int, p0::Int, j0::Int, k::Int, g::Int)
    w = s.work
    write_chain!(s, w.bridge_a, w.pot_a, p0, j0, k, 1:k)
    set_worm!(s, p, j, g - k)
    commit_pairs!(s, p0, j0, k, 1, 0, 0, 1)
    return nothing
end

@inline function stage_recede_tail!(s::System, k::Int)
    p, j, g = worm_state(s)
    g + k <= worm_state(s).limit || return WormStepData(WormStep.RecedeTail), NO_LINKS
    pt, jt = chain_bead(s, p, j + g)   # the tail and the k - 1 beads after it leave
    tail_delta = tail_action_delta(s, k, nparticles(s) - 1)
    logratio = s.τ * cached_potential(s, pt, jt, 1:k) +
        tail_delta + force_change_removed(s, pt, jt, 1:k)
    return WormStepData(WormStep.RecedeTail, p, j, pt, jt, k, g), removed_links(pt, jt, k, logratio)
end

"""
    Swap(slices; weight = 1, cutoff = 6)

Reconnects the worm's head to another worldline. With m = slices links (at most M-1) and
αₖ the bead m links after the bead of particle k on the head's slice, choose k ≠ head with
probability χₖ/Σ, χₖ = ρ₀(head, αₖ; mτ), Σ = Σₖ χₖ. The path from that bead δ to α is
removed and a free bridge from the head to α is grown in its place; δ becomes the head. The
acceptance is min(1, Σ/Σ′ · exp(-τ ΔΣV + ΔΣ ln ρ_pair)), with Σ′ = Σₖ ρ₀(δ, α′ₖ; mτ) over k ≠ δ
in the new configuration. Acts in the G sector only; needs N ≥ 2. Not tuned.

The sums run over the k whose αₖ lies within R = `cutoff` · √(2λmτ) of the head (of δ for
Σ′), on the torus, and an attempt whose reverse could not choose the old head is rejected. The move is exact for every `cutoff`, which must be positive and
finite (an `ArgumentError` otherwise; docs/derivations.md §12.3).
"""
struct Swap{S <: MoveStats} <: AbstractMove
    slices::Int
    weight::Float64
    cutoff::Float64
    stats::S
end

function Swap(slices::Integer; weight::Real = 1.0, cutoff::Real = DEFAULT_PARTNER_CUTOFF)
    slices >= 1 || throw(ArgumentError("a swap needs at least one link, got $slices"))
    return Swap(Int(slices), selection_weight(weight), partner_cutoff_factor(cutoff), MoveStats())
end

move_size(m::Swap) = m.slices
tune!(::Swap, ::System) = nothing
is_applicable(::Swap, sector::Sector.T) = sector == Sector.G

# the exchange of the head `p` with particle `d`: `m` links from slice `j` of the chain of `d`
# are regrown from the head, whose worm has gap `g`
struct SwapData
    p::Int
    d::Int
    j::Int
    m::Int
    g::Int
    log_partners::Float64   # ln Σ - ln Σ′
end

# The new head of a `Swap`, drawn from the normalised weights, and the number of partners of the reverse move, whose
# weights replace them; no partners when the reverse move could not choose the old head `p`.
@inline function draw_swap_partner!(s::System, p::Int, j::Int, m::Int, R_partner::Float64, ncand::Int, total::Float64)
    w = s.work
    jm, t = j + m, m * s.τ
    d = @inbounds w.cycle[draw_categorical(s.rng, w.logweights, ncand, total)] # bounds: the draw ∈ 1:ncand ⊆ 1:capacity
    # the reverse chooses the old head, whose chain ends on α_d in the new configuration
    xδ, Eα = view(s.r, :, j, d), chain_end(s, d, jm)
    squared_distance(xδ, Eα, s.cell) <= R_partner * R_partner || return (d, 0)
    # Σ′ around the new head δ, with the old head in slot 1
    @inbounds w.logweights[1] = free_log_propagator(s, xδ, Eα, t) # bounds: capacity ≥ N ≥ 2
    return (d, collect_partner_candidates!(s, xδ, jm, t, R_partner, d, p, 1))
end

# The bridge of a `Swap` from the head `(p, j)` in `s.work.bridge_a`, and the change of the external potential.
@inline function stage_swap_bridge!(s::System, p::Int, d::Int, j::Int, m::Int)
    w = s.work
    old = gather_chain!(w.old_a, s, d, j, m)
    new = propose_bridge!(s, w.bridge_a, view(s.r, :, j, p), view(old, :, m + 1), m)
    return interior_potential_change!(w.pot_a, s, new, d, j, m)
end

# Draw a `Swap` partner, compute forward/reverse partner weights, grow the trial bridge, and return
# `(possible, SwapData, Δ_base)` (shared by `Swap` and `DelayedAcceptance{Swap}`). Δ_base and `log_partners` are
# those of the leading lane.
@inline function propose_swap_setup!(move::Swap, s::System, ctx::Lanes)
    nparticles(s) >= 2 || return (false, SwapData(0, 0, 0, 0, 0, 0.0), 0.0)
    w = s.work
    m = clamp(move.slices, 1, s.M - 1)
    p, j, g = worm_state(s)
    # every particle other than the head's has a present path from slice j to its α (§12.3);
    # the candidates are those whose α lies within R of the head
    R_partner = partner_cutoff(s, m * s.τ, move.cutoff)
    collected = once(() -> collect_partner_candidates!(s, view(s.r, :, j, p), j + m, m * s.τ, R_partner, p, 0, 0), ctx, 0)
    (ncand,), _ = share(ctx, ((collected,), ()))
    ncand == 0 && return (false, SwapData(p, 0, j, m, g, 0.0), 0.0)
    maxw, total = lane_logsumexp!(ctx, w.logweights, ncand)
    partner = once(() -> draw_swap_partner!(s, p, j, m, R_partner, ncand, total), ctx, (0, 0))
    (d, ncand′), _ = share(ctx, (partner, ()))
    ncand′ == 0 && return (false, SwapData(p, d, j, m, g, 0.0), 0.0)
    logΣ′ = lane_logsumexp(ctx, w.logweights, ncand′)
    log_partners = once(() -> maxw + log(total) - logΣ′, ctx, 0.0)
    Δ_base = once(() -> log_partners + stage_swap_bridge!(s, p, d, j, m), ctx, 0.0)
    return (true, SwapData(p, d, j, m, g, log_partners), Δ_base)
end

function propose!(move::Swap, s::System, ctx::Lanes)
    possible, data, Δ_base = propose_swap_setup!(move, s, ctx)
    possible || return refused(ctx, s, data)
    (; d, j, m) = data
    w = s.work
    staged = once(ctx, 0.0) do
        stage_window_pairs!(s, j, m)
        Δ_base + force_change_placed(s, w.bridge_a, d, j, 2:m)
    end
    interacting(s.interaction) || return Plan(ctx, s, data, staged)
    _, (logratio,) = share(ctx, ((), (staged,)))
    return Plan(ctx, s, data, logratio + window_pair_delta(ctx, s, w.bridge_a, d, j, m))
end

commit!(::Swap, s::System, plan::Plan{SwapData}) = commit_swap!(s, plan.data.p, plan.data.d, plan.data.j, plan.data.m, plan.data.g)

@inline function commit_swap!(s::System, p::Int, d::Int, j::Int, m::Int, g::Int)
    w = s.work
    # the head's chain takes over d's chain from slice j+1, d takes over the gap and the tail
    exchange_tails!(s, p, d, j + 1)
    write_chain!(s, w.bridge_a, w.pot_a, p, j, m)
    set_worm!(s, d, j, g)
    clear_links!(s, d, j, 1)   # the link out of the new head
    # the proposal saw the head's tail as particle p and the window as particle d
    commit_pairs!(s, p, j, m, 1, p, d, j + 1)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# The proposed beads of a plan before it is decided, for a weight that couples the system to another one.

"""
    place_proposed!(x, move, s, plan, j) -> Bool

Write the beads that `plan` of `move` proposes on slice `j` into the columns of `x` (dim × particle), under the
labels they have once `commit!` has run, and leave the other columns. Returns whether the slice changes.
"""
function place_proposed! end

# Beads `cols` of a window from (p0, j0), whose beads past slice M belong to `next`.
function place_window!(
        x::AbstractMatrix{Float64}, s::System, beads::AbstractMatrix{Float64}, cols::UnitRange{Int}, p0::Int, next::Int, j0::Int, j::Int,
    )
    p, i = j >= j0 ? (p0, j - j0 + 1) : (next, j - j0 + 1 + s.M)
    i in cols || return false
    for d in 1:s.dim
        x[d, p] = beads[d, i]
    end
    return true
end

function place_proposed!(x::AbstractMatrix{Float64}, ::Displace, s::System, plan::Plan{CycleData}, j::Int)
    for c in 1:plan.data.ncycle, d in 1:s.dim
        x[d, s.work.cycle[c]] = s.work.moved_cycle[d, j, c]
    end
    return true
end

function place_proposed!(x::AbstractMatrix{Float64}, ::Reshape, s::System, plan::Plan{WindowData}, j::Int)
    (; p0, j0, m) = plan.data
    return place_window!(x, s, s.work.bridge_a, 2:m, p0, s.next[p0], j0, j)
end

function place_proposed!(x::AbstractMatrix{Float64}, ::EndReshape, s::System, plan::Plan{EndWindowData}, j::Int)
    (; p, j0, m, at_right) = plan.data
    return place_window!(x, s, s.work.bridge_a, at_right ? (2:(m + 1)) : (1:m), p, p, j0, j)
end

function place_proposed!(x::AbstractMatrix{Float64}, ::Permute, s::System, plan::Plan{ExchangeData}, j::Int)
    (; n1, n2, j0, m) = plan.data
    if j >= j0 + m   # the tails change label
        for d in 1:s.dim
            x[d, n1], x[d, n2] = x[d, n2], x[d, n1]
        end
        return true
    end
    place_window!(x, s, s.work.bridge_a, 2:m, n1, s.next[n2], j0, j)
    return place_window!(x, s, s.work.bridge_b, 2:m, n2, s.next[n1], j0, j)
end

function place_proposed!(x::AbstractMatrix{Float64}, ::Wind, s::System, ::Plan{WindData}, j::Int)
    j == 1 && return false   # the shear leaves slice 1
    for p in 1:nparticles(s), d in 1:s.dim
        x[d, p] = s.work.moved_cycle[d, j, p]
    end
    return true
end

# ---------------------------------------------------------------------------------------------
# Default move sets. Thermalisation tunes the sizes, so the starting values only need the
# right order of magnitude: a thermal wavelength and a quarter of the worldline.

function default_step(s::System)
    lo, hi = displace_step_bounds(s)
    return clamp(sqrt(2 * s.λ * s.β), lo, hi)
end
default_window(s::System) = default_window(s.M)

# Largest worm gap: half the worldline in a potential that confines along some axis or on a cell with an open axis,
# where a worm short of most of its worldline spreads beyond the thermal cloud and cannot close,
# and the whole worldline but one link otherwise, which closes faster on the measured lattices
# (docs/derivations.md §12.4).
default_gap(s::System) = (confines_some_axis(s.potential, s.dim) || !is_all_periodic(s.cell)) ? s.M ÷ 2 : s.M - 1
confines_some_axis(V::AbstractPotential, dim::Int) = is_confining(V, 1) || (dim >= 2 && is_confining(V, 2)) || (dim == 3 && is_confining(V, 3))

# Selection weight of a move on a window of beads relative to Displace, which moves all M
# beads of a cycle in one attempt. Against max(1, M/4), max(1, M/2) gains a factor of 1.04 to
# 1.29 in the energy error² at fixed time on the measured lattices, contact gases and
# many-particle traps, except two rows within their errors of one, and loses at most 8 % on
# few-particle systems, where Displace carries the decorrelation; heavier weights lose more
# there (docs/derivations.md §2, ADR 0048).
local_weight(s::System) = max(1.0, s.M / 2)

"""
    canonical_moves(s::System) -> (Displace, Reshape, Permute)

A fresh set of the canonical moves with sizes and weights taken from `s`: a displacement of
one thermal wavelength √(2λβ), windows of a quarter of the worldline, and max(1, M/2)
attempts of each window move per displacement. [`thermalise!`](@ref) tunes the sizes of `Displace` and
`Reshape` from there.

The set is not ergodic in one dimension with a repulsive core. [`Permute`](@ref) exchanges two
particles, and in one dimension every permutation between the identity and the cyclic one has
worldlines that cross, which a hard core (and, with its weight falling with the coupling, a strong
δ) forbids. On a ring the chain then never leaves the winding sector it starts in, W = 0, from
N = 3 on, and its energy is that of that sector, above the canonical one by 0.250 for
three hard-core bosons at ρ = 1, β = 2, λ = 1/2. Add [`Wind`](@ref) (for canonical chains at
moderate N) or use [`worm_moves`](@ref) (for any N) to sample the winding sectors
(docs/architecture/decisions/0125-reference-problems.md, 0160-cheaper-swaps-and-winding-move.md).

The set is exact but, on a lattice whose wells are deep against the temperature, not ergodic
in practice. It leaves the exact distribution stationary (tested against exact finite-M
results for one particle and three ideal bosons in such a lattice), but it does not carry a
worldline from one well to another: the tuned `Displace` step shrinks to the width of a well,
a `Reshape` window keeps its end beads, and `Permute` exchanges worldlines that already
overlap. The occupation of the wells then changes over far more steps than a run takes. In
the ring lattice `lattice_angles(25)` at depth 10 E_r and β = 5/E_r a single particle did not
leave its site in 4·10⁶ steps, and 31 contact-interacting bosons on 32 sites needed 2.5·10⁷ to
more than 10⁸ steps to remove all defects (doubly occupied sites and atoms between sites). A
chain that has removed them does not create the thermal defects of equilibrium either, so
even its energy is biased: E/N lies 0.004 to 0.008 below the worm value there. For those 31
bosons [`worm_moves`](@ref) relax the occupation with an autocorrelation time of about 10⁵
steps; they do not move a single particle between such wells either (0 to 6 hops in 4·10⁶
steps). See docs/architecture/decisions/0053-canonical-moves-deep-lattice.md.
"""
function canonical_moves(s::System)
    m, weight = default_window(s), local_weight(s)
    return is_open_time(s) ?
        (Displace(default_step(s)), Reshape(m; weight), EndReshape(m; weight)) :
        (Displace(default_step(s)), Reshape(m; weight), Permute(m; weight))
end

"""
    worm_moves(s::System; tail = AnalyticTail()) -> (Displace, Reshape, OpenClose, AdvanceRecede, Swap)

A fresh set for the worm algorithm with sizes and weights taken from `s` as in
[`canonical_moves`](@ref): permutations are sampled by [`Swap`](@ref) in the G sector, which
[`OpenClose`](@ref) enters and leaves. The largest gap of the worm is half the worldline in a
[`is_confining`](@ref PathIntegralMonteCarlo.is_confining) potential and M - 1 links otherwise.
`tail` sets the insertion tail proposal density of [`OpenClose`](@ref) ([`AnalyticTail`](@ref)
by default, or [`AdaptiveTail`](@ref)).
"""
function worm_moves(s::System; tail::AbstractTailDensity = AnalyticTail())
    is_open_time(s) && throw(ArgumentError("worm_moves is not supported for OpenTime systems; use canonical_moves(s) instead"))
    m, weight = default_window(s), local_weight(s)
    return (
        Displace(default_step(s)), Reshape(m; weight), OpenClose(default_gap(s); weight, tail),
        AdvanceRecede(m; weight), Swap(m; weight),
    )
end

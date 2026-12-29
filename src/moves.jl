"""
    AbstractMove

A Metropolis–Hastings update of a [`System`](@ref). Moves are passed to [`thermalise!`](@ref)
and [`measure!`](@ref) as a tuple, so selection is statically dispatched; a move is chosen
with probability proportional to its `weight`. Each move counts its attempts and acceptances. `Displace` and `Reshape` tune their size ([`move_size`](@ref))
towards a target acceptance window, and `OpenClose` its sector weight towards half of the
time in the G sector, during thermalisation; during measurement they are frozen.

The set of moves is closed: `Displace`, `MultiTryDisplace`, `EventChainDisplace`, `Reshape`,
`Permute`, `Wind` and the worm moves `OpenClose`, `AdvanceRecede` and `Swap` share the system's
scratch buffers and their detailed balance is tested against exact results, so `AbstractMove` is
not an extension point: the functions that tune a move are internal, and [`propose!`](@ref),
[`accept!`](@ref) and [`reject!`](@ref) are public to check a move, not to implement one. It is
public so that a user can name it in a signature. A move instance holds mutable counters and its
tuned size, so it belongs to one chain; give every system its own moves ([`canonical_moves`](@ref),
[`worm_moves`](@ref)).
"""
abstract type AbstractMove end

"""
    move_size(m::AbstractMove)

Current size of move `m`: the maximal displacement of [`Displace`](@ref), the maximal
window of [`Reshape`](@ref), the window of [`Permute`](@ref) and [`Swap`](@ref), the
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
driver there, which is the identity kernel: [`Permute`](@ref) and [`Wind`](@ref) act on closed
configurations only, [`AdvanceRecede`](@ref) and [`Swap`](@ref) on an open worm only, and
[`Displace`](@ref), [`Reshape`](@ref) and [`OpenClose`](@ref) in both sectors. It is a query
on the closed set of moves ([`AbstractMove`](@ref PathIntegralMonteCarlo.AbstractMove)), not an extension
point.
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

Propose `move` on `s` in the execution context `ctx` without deciding it. [`Displace`](@ref),
[`MultiTryDisplace`](@ref), [`Reshape`](@ref), [`Permute`](@ref), [`Swap`](@ref),
[`OpenClose`](@ref) and [`AdvanceRecede`](@ref) take any [`Lanes`](@ref), the host [`Solo`](@ref)
or the lanes of a workgroup, where the plan of the leading lane is the proposal and the plans of
the other lanes are placeholders; the other moves take `Solo` only, and a workgroup runs them by
its own kernels. The move draws from the generator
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
        L = box_side(s.cell)
        # bounds: anisotropic interactions require dim == 3 (checked by check_bead_terms)
        @inbounds begin
            g = bead_term_vec(
                s.interaction,
                min_image(a[1] + δ[1] - b[1], L),
                min_image(a[2] + δ[2] - b[2], L),
                min_image(a[3] + δ[3] - b[3], L),
            )
            g′ = bead_term_vec(
                s.interaction,
                min_image(a′[1] + δ[1] - b′[1], L),
                min_image(a′[2] + δ[2] - b′[2], L),
                min_image(a′[3] + δ[3] - b′[3], L),
            )
        end
        return slice_bead_pair_action(s, g, g′, j)
    end
    return slice_pair_action(s, link_geometry(s.interaction, a, a′, b, b′, δ, box_side(s.cell)), j)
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
function bead_terms!(s::System, window::AbstractMatrix{Float64}, j0::Int, m::Int, slot::Int)
    has_bead_terms(s.interaction) || return nothing
    terms, rr_buf = s.work.bead_terms, s.work.pair_rr
    n = s.work.nnear[]
    checkbounds(terms, 1:n, m + 1, slot)
    checkbounds(window, 1:s.dim, m + 1)
    # bounds: the checks above; check_bead_terms requires infinite interaction_range, so
    # mark_near! lists every particle 1:n in order
    if is_anisotropic(s.interaction)
        L = box_side(s.cell)
        # bounds: checkbounds above on terms and window; s.r has shape (3, M, capacity) with n ≤ capacity
        @inbounds for i in 1:(m + 1)
            j = mod1(j0 + i - 1, s.M)
            ax, ay, az = window[1, i], window[2, i], window[3, i]
            for q in 1:n
                dx = min_image(ax - s.r[1, j, q], L)
                dy = min_image(ay - s.r[2, j, q], L)
                dz = min_image(az - s.r[3, j, q], L)
                terms[q, i, slot] = bead_term_vec(s.interaction, dx, dy, dz)
            end
        end
    else
        # bounds: checkbounds above on terms and window; rr_buf has length ≥ capacity ≥ n
        @inbounds for i in 1:(m + 1)
            j = mod1(j0 + i - 1, s.M)
            a = view(window, :, i)
            slice_squared_distances!(rr_buf, a, s.r, j, s.cell, n)
            for q in 1:n
                terms[q, i, slot] = bead_term(s.interaction, rr_buf[q])
            end
        end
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
        i::Int, slot::Int, ::Val{BATCH} = Val(true), sink::F = no_sink,
    ) where {BATCH, F}
    total = 0.0
    trial, near = s.work.pair_trial, s.work.near
    n = s.work.nnear[]
    open = worm_open(s)
    cached = pair_cached(s)
    checkbounds(s.r, :, j, :)
    cached && checkbounds(trial, :, i, slot)
    checkbounds(near, 1:n)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, i + 1, slot)
    if BATCH && !has_bead_terms(s.interaction) && !vector_link(s.interaction) && j < s.M && s.dim <= 3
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
                link = link_reading(U, (rr, rr′, dd), rr, rr′)
                if exact && rr <= R2 && rr′ <= R2
                    link = link_reading(
                        U, joint_link(a, a′, view(s.r, :, j, q), view(s.r, :, j′, q), NoShift(), box_side(s.cell), R, rr, rr′, dd), rr, rr′,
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

# Direct pair-action sum of the present link leaving bead j of particle p against `s.work.near`,
# except `skip`, used when `!pair_cached(s)`.
function uncached_pair_sum(s::System, p::Int, j::Int, skip::Int, ::Val{BATCH} = Val(true)) where {BATCH}
    total = 0.0
    near = s.work.near
    n = s.work.nnear[]
    checkbounds(near, 1:n)
    checkbounds(s.r, :, j, p)
    link_present(s, p, j) || return 0.0
    p′, j′ = successor(s, p, j)
    a, a′ = view(s.r, :, j, p), view(s.r, :, j′, p′)
    open = worm_open(s)
    if BATCH && !has_bead_terms(s.interaction) && !vector_link(s.interaction) && j < s.M && s.dim <= 3 && n >= 4
        rr_buf, rr′_buf, dd_buf = s.work.pair_rr, s.work.pair_rr_next, s.work.pair_sep[1]
        U = s.interaction
        exact = is_exact_propagator(U)
        # bounds: mark_near! fills near[1:n] ⊆ 1:N ≤ size(s.r, 3); rr_buf, rr′_buf, dd_buf have length ≥ N
        @inbounds indexed_slice_pair_link_geometry!(rr_buf, rr′_buf, dd_buf, near, a, a′, s.r, j, s.cell, n, exact)
        R = interaction_range(U)
        R2 = R * R
        @inbounds for k in 1:n # bounds: indexed_slice_pair_link_geometry! checked 1:n; near ⊆ 1:N
            q = near[k]
            (q == p || q == skip || (open && !link_present(s, q, j))) && continue
            rr, rr′, dd = rr_buf[k], rr′_buf[k], dd_buf[k]
            link = link_reading(U, (rr, rr′, dd), rr, rr′)
            if exact && rr <= R2 && rr′ <= R2
                link = link_reading(
                    U, joint_link(a, a′, view(s.r, :, j, q), view(s.r, :, j′, q), NoShift(), box_side(s.cell), R, rr, rr′, dd), rr, rr′,
                )
            end
            total += slice_pair_action(s, link, j)
        end
        return total
    end
    @inbounds for k in 1:n # bounds: the checks above, and the near list holds particles of 1:N
        q = near[k]
        (q == p || q == skip || (open && !link_present(s, q, j))) && continue
        q′, _ = successor(s, q, j)
        total += pair_link(s, a, a′, view(s.r, :, j, q), view(s.r, :, j′, q′), j)
    end
    return total
end

"""
Pair action of the present link leaving bead j of particle p against the particles that
`mark_near!` listed for a window containing it, except `skip`, read from the cache (or
evaluated directly when `!pair_cached(s)`); links that are absent in the G sector are left
out. Every other entry is an exact zero.
"""
function cached_pair_sum(s::System, p::Int, j::Int, skip::Int, batch::Val{BATCH} = Val(true)) where {BATCH}
    if pair_cached(s)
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
    return uncached_pair_sum(s, p, j, skip, batch)
end

# Populate `s.work.near` for existing worldline `p` on a pruned system. The predecessor of the
# open worm head can span the gap (B1), so its bounding sphere is bypassed via `mark_all_present!`.
@inline function mark_worldline_near!(s::System, p::Int)
    if p == worm_head_predecessor(s)
        mark_all_present!(s)
    else
        mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
    end
    return nothing
end

# Host specialisation of `cached_window_action` for `pair_cached(s)` and `1 <= m * n <= MAX_PARTIALS`:
# fills `ctx.partials` along contiguous columns of `s.pairs` and halves in the exact `lane_sum` order.
function cached_window_item_action(ctx::Solo, s::System, p0::Int, j0::Int, m::Int, n::Int)
    partials, pairs = ctx.partials, s.pairs
    checkbounds(partials, 1:(m * n))
    checkbounds(pairs, 1:n, 1:n, 1:s.M)
    # bounds: checks above; chain_bead stays in 1:n × 1:M for i ∈ 1:m ≤ M
    @inbounds for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        offset = (i - 1) * n
        for q in 1:n
            partials[offset + q] = q == p ? 0.0 : pairs[q, p, j]
        end
    end
    return halve_partials!(partials, m * n)
end

"""
Cached pair action of the `m` present links of the chain starting at particle `p0`, slice
`j0`, against every particle, 1 ≤ m ≤ M so that the links lie on distinct slices, reduced
across the lanes of `ctx` in the fixed order of [`lane_sum`](@ref). A pair with an absent link
holds zero in the cache, so when `pair_cached(s)` holds the sum reads every entry of the
contiguous column without testing which links are present; otherwise it evaluates each present
link directly over the near particles.
"""
function cached_window_action(ctx::Lanes, s::System, p0::Int, j0::Int, m::Int)
    interacting(s.interaction) || return 0.0
    n = nparticles(s)
    n <= 1 && return 0.0
    checkbounds(s.r, :, j0, p0)
    1 <= m <= s.M || throw(ArgumentError("a chain of links needs 1 ≤ m ≤ M of them"))
    cached = pair_cached(s)
    by_item = cached && 1 <= m * n <= MAX_PARTIALS
    ctx isa Solo && by_item && return cached_window_item_action(ctx, s, p0, j0, m, n)
    cached && checkbounds(s.pairs, 1:n, 1:n, 1:s.M)
    # A window of 1 ≤ m ≤ M links from (p0, j0) spans at most two particles when uncached and
    # pruned: p0 on j0..M and s.next[p0] on 1..(j0 + m - 1 - M). Otherwise one segment covers all m.
    m1 = (!cached && pruned(s)) ? min(m, s.M - j0 + 1) : m
    nseg = m1 < m ? 2 : 1
    total = 0.0
    for seg in 1:nseg
        # bounds: p0 ∈ 1:N checked above on s.r
        p_seg, j_start, m_seg = seg == 1 ? (p0, j0, m1) : (@inbounds(s.next[p0]), 1, m - m1)
        if !cached && (seg == 1 || p_seg != p0)
            once(ctx) do
                pruned(s) ? mark_worldline_near!(s, p_seg) : mark_all!(s)
            end
        end
        nterms = by_item ? m_seg * n : m_seg
        total += lane_sum(ctx, nterms) do t
            if cached
                if by_item
                    i, q0 = divrem(t - 1, n)
                    i += 1
                    q_lo = q0 + 1
                    q_hi = q_lo
                else
                    i = t
                    q_lo = 1
                    q_hi = n
                end
                p, j = chain_bead(s, p_seg, j_start + i - 1)
                col = 0.0
                # bounds: checkbounds above on s.pairs; chain_bead stays in 1:n × 1:M
                @inbounds for q in q_lo:q_hi
                    q == p && continue
                    col += s.pairs[q, p, j]
                end
                col
            else
                p, j = chain_bead(s, p_seg, j_start + t - 1)
                uncached_pair_sum(s, p, j, 0, can_batch_geometry(ctx))
            end
        end
    end
    return total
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
function interior_potential_change!(pot::AbstractVector{Float64}, s::System, new::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int)
    ΔV = 0.0
    check_window(s, new, p0, j0, m)
    checkbounds(pot, m)
    @inbounds for i in 2:m # bounds: check_window, and pot holds m entries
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

@inline weighted_force_delta(s::System, j::Int, Δj::Float64) = s.action isa Chin ? force_weight(s, j) * Δj : Δj
@inline finish_force_delta(s::System, Δ::Float64) = s.action isa Chin ? -Δ : -force_weight(s) * Δ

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

function Displace(step::Real; weight::Real = 1.0)
    0 < step < Inf || throw(ArgumentError("step must be positive and finite, got $step"))
    return Displace(Ref(Float64(step)), selection_weight(weight), MoveStats())
end

move_size(m::Displace) = m.step[]
is_applicable(::Displace, ::Sector.T) = true

# Accumulate term `t` (`1 <= t`) into `partials[1:npartials]` in the exact reduction order of
# `lane_sum` (`npartials == min(total, MAX_PARTIALS)`). Returns `true` when `val == -Inf` so the
# caller can short-circuit to `-Inf`.
Base.@propagate_inbounds @inline function accumulate_partial!(partials::AbstractVector{Float64}, t::Int, npartials::Int, val::Float64)
    val == -Inf && return true
    if t <= npartials
        partials[t] = val
    else
        v = ((t - 1) & (npartials - 1)) + 1
        partials[v] += val
    end
    return false
end

# Evaluate the pair-action change along links j = 1:(M - 1) of displaced worldline c (particle p)
# against partner worldline b[:, :, cb] (particle q) using precomputed separations, writing
# `pair_trial[q, j, c]` (and `pair_trial[p, j, e]` when `e > 0`, for two members of the same cycle)
# and accumulating each link's delta into `partials` at `base + j`. Returns `false` on `-Inf`.
@inline function displace_worldline_links_dim!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int, e::Int,
        open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int, ::Val{D},
    ) where {D}
    w = s.work
    rr_buf = w.pair_rr
    sx, sy, sz = w.pair_sep
    M, L = s.M, box_side(s.cell)
    U = s.interaction
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N, c, e ∈ 1:ncycle
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        Δ = if present
            link = worldline_link_geometry(U, sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, j, L, Val(D))
            u = slice_pair_action(s, link, j)
            u == -Inf && return false
            w.pair_trial[q, j, c] = u
            e > 0 && (w.pair_trial[p, j, e] = u)
            u - s.pairs[q, p, j]
        else
            w.pair_trial[q, j, c] = 0.0
            e > 0 && (w.pair_trial[p, j, e] = 0.0)
            0.0
        end
        accumulate_partial!(partials, base + j, npartials, Δ) && return false
    end
    return true
end

function displace_worldline_links!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int, e::Int,
        open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int,
    )
    w = s.work
    sx, sy, sz = w.pair_sep
    worldline_separations!(sx, sy, sz, w.pair_rr, w.moved_cycle, c, b, cb, s.cell, s.M)
    s.dim == 3 && return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, partials, base, npartials, Val(3))
    s.dim == 2 && return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, partials, base, npartials, Val(2))
    return displace_worldline_links_dim!(s, b, c, cb, p, q, e, open, partials, base, npartials, Val(1))
end

@inline function displace_worldline_links_uncached_dim!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
        open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int, ::Val{D},
    ) where {D}
    w = s.work
    rr_buf = w.pair_rr
    sx, sy, sz = w.pair_sep
    u_new = w.pair_mutual
    M, L = s.M, box_side(s.cell)
    U = s.interaction
    worldline_separations!(sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N, c ∈ 1:ncycle
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        present || continue
        link = worldline_link_geometry(U, sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, j, L, Val(D))
        u = slice_pair_action(s, link, j)
        u == -Inf && return false
        u_new[j] = u
    end
    worldline_separations!(sx, sy, sz, rr_buf, s.r, p, s.r, q, s.cell, M)
    @inbounds for j in 1:(M - 1) # bounds: buffers filled over 1:M, p, q ∈ 1:N
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        Δ = if present
            link = worldline_link_geometry(U, sx, sy, sz, rr_buf, s.r, p, s.r, q, j, L, Val(D))
            u_new[j] - slice_pair_action(s, link, j)
        else
            0.0
        end
        accumulate_partial!(partials, base + j, npartials, Δ) && return false
    end
    return true
end

function displace_worldline_links_uncached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
        open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int,
    )
    s.dim == 3 && return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, partials, base, npartials, Val(3))
    s.dim == 2 && return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, partials, base, npartials, Val(2))
    return displace_worldline_links_uncached_dim!(s, b, c, cb, p, q, open, partials, base, npartials, Val(1))
end

# Evaluate all M pair-action links between cycle member `c` (particle `p`, successor `c′`)
# and partner `q` whose trial worldline sits at `(b, cb)` with slice-1 successor `(b, cb′)`,
# recording into `w.pair_trial` (and symmetrically into layer `e` when `e > 0`) and accumulating
# each link into `partials` at `base + j` in `lane_sum` order. Returns `false` on `-Inf`.
function displace_pair_cached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, e::Int, open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int,
    )
    w = s.work
    rr_buf = w.pair_rr
    M, dim = s.M, s.dim
    checkbounds(partials, 1:npartials)
    # bounds: partials checked above; c, c′, e ∈ 1:ncycle ≤ N, cb, cb′ in axes(b, 3), p, q ∈ 1:N, j ∈ 1:M under System shape invariant
    @inbounds if has_bead_terms(s.interaction)
        if is_anisotropic(s.interaction)
            g = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c), view(b, :, 1, cb), s.cell)
            for j in 1:(M - 1)
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, j + 1, c), view(b, :, j + 1, cb), s.cell)
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                Δ = if present
                    u = slice_bead_pair_action(s, g, g′, j)
                    u == -Inf && return false
                    w.pair_trial[q, j, c] = u
                    e > 0 && (w.pair_trial[p, j, e] = u)
                    u - s.pairs[q, p, j]
                else
                    w.pair_trial[q, j, c] = 0.0
                    e > 0 && (w.pair_trial[p, j, e] = 0.0)
                    0.0
                end
                g = g′
                accumulate_partial!(partials, base + j, npartials, Δ) && return false
            end
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            Δ = if present
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell)
                u = slice_bead_pair_action(s, g, g′, M)
                u == -Inf && return false
                w.pair_trial[q, M, c] = u
                e > 0 && (w.pair_trial[p, M, e] = u)
                u - s.pairs[q, p, M]
            else
                w.pair_trial[q, M, c] = 0.0
                e > 0 && (w.pair_trial[p, M, e] = 0.0)
                0.0
            end
            accumulate_partial!(partials, base + M, npartials, Δ) && return false
        else
            worldline_squared_distances!(rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
            g = bead_term(s.interaction, rr_buf[1])
            for j in 1:(M - 1)
                g′ = bead_term(s.interaction, rr_buf[j + 1])
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                Δ = if present
                    u = slice_bead_pair_action(s, g, g′, j)
                    u == -Inf && return false
                    w.pair_trial[q, j, c] = u
                    e > 0 && (w.pair_trial[p, j, e] = u)
                    u - s.pairs[q, p, j]
                else
                    w.pair_trial[q, j, c] = 0.0
                    e > 0 && (w.pair_trial[p, j, e] = 0.0)
                    0.0
                end
                g = g′
                accumulate_partial!(partials, base + j, npartials, Δ) && return false
            end
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            Δ = if present
                g′ = bead_term(s.interaction, squared_distance(view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell))
                u = slice_bead_pair_action(s, g, g′, M)
                u == -Inf && return false
                w.pair_trial[q, M, c] = u
                e > 0 && (w.pair_trial[p, M, e] = u)
                u - s.pairs[q, p, M]
            else
                w.pair_trial[q, M, c] = 0.0
                e > 0 && (w.pair_trial[p, M, e] = 0.0)
                0.0
            end
            accumulate_partial!(partials, base + M, npartials, Δ) && return false
        end
    elseif dim <= 3
        displace_worldline_links!(s, b, c, cb, p, q, e, open, partials, base, npartials) || return false
        present = !open || (link_present(s, p, M) && link_present(s, q, M))
        Δ = if present
            u = pair_link(
                s, view(w.moved_cycle, :, M, c), view(w.moved_cycle, :, 1, c′),
                view(b, :, M, cb), view(b, :, 1, cb′), M,
            )
            u == -Inf && return false
            w.pair_trial[q, M, c] = u
            e > 0 && (w.pair_trial[p, M, e] = u)
            u - s.pairs[q, p, M]
        else
            w.pair_trial[q, M, c] = 0.0
            e > 0 && (w.pair_trial[p, M, e] = 0.0)
            0.0
        end
        accumulate_partial!(partials, base + M, npartials, Δ) && return false
    else
        for j in 1:M
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            Δ = if present
                j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
                u = pair_link(
                    s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                    view(b, :, j, cb), view(b, :, j′, cbj′), j,
                )
                u == -Inf && return false
                w.pair_trial[q, j, c] = u
                e > 0 && (w.pair_trial[p, j, e] = u)
                u - s.pairs[q, p, j]
            else
                w.pair_trial[q, j, c] = 0.0
                e > 0 && (w.pair_trial[p, j, e] = 0.0)
                0.0
            end
            accumulate_partial!(partials, base + j, npartials, Δ) && return false
        end
    end
    return true
end

# Uncached analogue of `displace_pair_cached!`: computes `u(trial) - u(old)` directly without
# reading or writing `s.pairs` or `w.pair_trial`, accumulating each link into `partials` at
# `base + j` in `lane_sum` order. Returns `false` on `-Inf`.
function displace_pair_uncached!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, open::Bool, partials::AbstractVector{Float64}, base::Int, npartials::Int,
    )
    w = s.work
    rr_buf = w.pair_rr
    M, dim = s.M, s.dim
    checkbounds(partials, 1:npartials)
    # bounds: partials checked above; c, c′ ∈ 1:ncycle ≤ N, cb, cb′ in axes(b, 3), p, q ∈ 1:N, j ∈ 1:M under System shape invariant
    @inbounds if has_bead_terms(s.interaction)
        if is_anisotropic(s.interaction)
            g = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c), view(b, :, 1, cb), s.cell)
            g_old = bead_term_at(s.interaction, view(s.r, :, 1, p), view(s.r, :, 1, q), s.cell)
            for j in 1:(M - 1)
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, j + 1, c), view(b, :, j + 1, cb), s.cell)
                g_old′ = bead_term_at(s.interaction, view(s.r, :, j + 1, p), view(s.r, :, j + 1, q), s.cell)
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                Δ = if present
                    u = slice_bead_pair_action(s, g, g′, j)
                    u == -Inf && return false
                    u - slice_bead_pair_action(s, g_old, g_old′, j)
                else
                    0.0
                end
                g = g′
                g_old = g_old′
                accumulate_partial!(partials, base + j, npartials, Δ) && return false
            end
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            Δ = if present
                p′, q′ = s.next[p], s.next[q]
                g′ = bead_term_at(s.interaction, view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell)
                u = slice_bead_pair_action(s, g, g′, M)
                u == -Inf && return false
                g_old′ = bead_term_at(s.interaction, view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell)
                u - slice_bead_pair_action(s, g_old, g_old′, M)
            else
                0.0
            end
            accumulate_partial!(partials, base + M, npartials, Δ) && return false
        else
            rr_old = w.pair_sep[1]
            worldline_squared_distances!(rr_buf, w.moved_cycle, c, b, cb, s.cell, M)
            worldline_squared_distances!(rr_old, s.r, p, s.r, q, s.cell, M)
            g = bead_term(s.interaction, rr_buf[1])
            g_old = bead_term(s.interaction, rr_old[1])
            for j in 1:(M - 1)
                g′ = bead_term(s.interaction, rr_buf[j + 1])
                g_old′ = bead_term(s.interaction, rr_old[j + 1])
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                Δ = if present
                    u = slice_bead_pair_action(s, g, g′, j)
                    u == -Inf && return false
                    u - slice_bead_pair_action(s, g_old, g_old′, j)
                else
                    0.0
                end
                g = g′
                g_old = g_old′
                accumulate_partial!(partials, base + j, npartials, Δ) && return false
            end
            present = !open || (link_present(s, p, M) && link_present(s, q, M))
            Δ = if present
                p′, q′ = s.next[p], s.next[q]
                g′ = bead_term(s.interaction, squared_distance(view(w.moved_cycle, :, 1, c′), view(b, :, 1, cb′), s.cell))
                u = slice_bead_pair_action(s, g, g′, M)
                u == -Inf && return false
                g_old′ = bead_term(s.interaction, squared_distance(view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell))
                u - slice_bead_pair_action(s, g_old, g_old′, M)
            else
                0.0
            end
            accumulate_partial!(partials, base + M, npartials, Δ) && return false
        end
    elseif dim <= 3
        displace_worldline_links_uncached!(s, b, c, cb, p, q, open, partials, base, npartials) || return false
        present = !open || (link_present(s, p, M) && link_present(s, q, M))
        Δ = if present
            p′, q′ = s.next[p], s.next[q]
            u = pair_link(
                s, view(w.moved_cycle, :, M, c), view(w.moved_cycle, :, 1, c′),
                view(b, :, M, cb), view(b, :, 1, cb′), M,
            )
            u == -Inf && return false
            u - pair_link(
                s, view(s.r, :, M, p), view(s.r, :, 1, p′),
                view(s.r, :, M, q), view(s.r, :, 1, q′), M,
            )
        else
            0.0
        end
        accumulate_partial!(partials, base + M, npartials, Δ) && return false
    else
        for j in 1:M
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            Δ = if present
                j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
                p′, _ = successor(s, p, j)
                q′, _ = successor(s, q, j)
                u = pair_link(
                    s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                    view(b, :, j, cb), view(b, :, j′, cbj′), j,
                )
                u == -Inf && return false
                u - pair_link(
                    s, view(s.r, :, j, p), view(s.r, :, j′, p′),
                    view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                )
            else
                0.0
            end
            accumulate_partial!(partials, base + j, npartials, Δ) && return false
        end
    end
    return true
end

# the cycle that a displacement moves, held in `s.work.cycle` and flagged in `s.work.incycle`
struct CycleData
    ncycle::Int
end

# Single-link pair action for `Displace` on workgroup lanes, matching `displace_pair_cached!`
# and `displace_pair_uncached!` bit for bit (including `has_bead_terms`, `is_anisotropic`,
# `vector_link` and `s.cell::Box`).
@inline function displace_link_action(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int, j::Int,
    )
    moved = s.work.moved_cycle
    j′, cj′, cbj′ = j < s.M ? (j + 1, c, cb) : (1, c′, cb′)
    a, a′ = view(moved, :, j, c), view(moved, :, j′, cj′)
    bj, bj′ = view(b, :, j, cb), view(b, :, j′, cbj′)
    if has_bead_terms(s.interaction)
        g = bead_term_at(s.interaction, a, bj, s.cell)
        g′ = bead_term_at(s.interaction, a′, bj′, s.cell)
        return slice_bead_pair_action(s, g, g′, j)
    end
    return pair_link(s, a, a′, bj, bj′, j)
end

@inline function displace_old_link_action(s::System, p::Int, q::Int, j::Int)
    p′, j′ = successor(s, p, j)
    q′, _ = successor(s, q, j)
    a, a′ = view(s.r, :, j, p), view(s.r, :, j′, p′)
    b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
    if has_bead_terms(s.interaction)
        g = bead_term_at(s.interaction, a, b, s.cell)
        g′ = bead_term_at(s.interaction, a′, b′, s.cell)
        return slice_bead_pair_action(s, g, g′, j)
    end
    return pair_link(s, a, a′, b, b′, j)
end

# Serial fallback for uncoupled fourth-order actions (`TakahashiImada` / `Chin` with no pair
# potential), where `bead_potential` writes `s.work.gradient`.
function stage_displace_beads_serial!(s::System, ncycle::Int)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    logratio = 0.0
    # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, d ∈ 1:dim on System arrays
    @inbounds for c in 1:ncycle, j in 1:M
        p = w.cycle[c]
        for d in 1:dim
            w.moved_cycle[d, j, c] = wrap(s.r[d, j, p] + w.shift[d], cell, d)
        end
        v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
        w.pot_cycle[j, c] = v
        # an absent bead keeps its stale potential up to date but has no weight
        bead_present(s, p, j) && (logratio -= τ * (v - s.pot[j, p]))
    end
    return logratio
end

function stage_displace_cycle!(move::Displace, s::System, serial_beads::Bool)
    rng, w = s.rng, s.work
    p = rand_range(choice_stream(s), 1, nparticles(s))
    ncycle = collect_cycle!(w, s, p, true)
    step = move.step[]
    # bounds: d ∈ 1:s.dim on w.shift
    @inbounds for d in 1:s.dim
        w.shift[d] = step * (2 * uniform(rng) - 1)
    end
    δ = sqrt(sum_abs2(w.shift))
    lr = serial_beads ? stage_displace_beads_serial!(s, ncycle) : 0.0
    return ((ncycle,), (δ, lr))
end

function stage_displace_cycle_lanes!(ctx::Lanes, move::Displace, s::System, serial_beads::Bool)
    staged = once(ctx, ((0,), (0.0, 0.0))) do
        stage_displace_cycle!(move, s, serial_beads)
    end
    return (!serial_beads || interacting(s.interaction)) ? share(ctx, staged) : staged
end

# Shift all `ncycle * M` beads into `w.moved_cycle`, evaluate `bead_potential` into `w.pot_cycle`,
# and sum `-τ * (v - s.pot[j, p])` over present beads in the fixed `lane_sum` order. Used whenever
# `bead_potential` does not write `s.work.gradient` (`Primitive` or `coupled_forces(s)`).
function displace_beads_delta!(ctx::Solo, s::System, ncycle::Int)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    npartials = min(ncycle * M, MAX_PARTIALS)
    q = ctx.partials
    checkbounds(w.cycle, 1:ncycle)
    checkbounds(w.moved_cycle, 1:dim, 1:M, 1:ncycle)
    checkbounds(w.pot_cycle, 1:M, 1:ncycle)
    checkbounds(q, 1:npartials)
    t = 0
    # bounds: checks above, and w.cycle[1:ncycle] ⊆ 1:N under the System shape invariant
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        for j in 1:M
            t += 1
            for d in 1:dim
                w.moved_cycle[d, j, c] = wrap(s.r[d, j, p] + w.shift[d], cell, d)
            end
            v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
            w.pot_cycle[j, c] = v
            # an absent bead keeps its stale potential up to date but has no weight
            Δ = bead_present(s, p, j) ? -τ * (v - s.pot[j, p]) : 0.0
            accumulate_partial!(q, t, npartials, Δ) && return -Inf
        end
    end
    return halve_partials!(q, npartials)
end

function displace_beads_delta!(ctx::Lanes, s::System, ncycle::Int)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    checkbounds(w.cycle, 1:ncycle)
    checkbounds(w.moved_cycle, 1:dim, 1:M, 1:ncycle)
    checkbounds(w.pot_cycle, 1:M, 1:ncycle)
    return lane_sum(ctx, ncycle * M) do idx
        c, j = divrem(idx - 1, M)
        c += 1
        j += 1
        # bounds: checks above, and w.cycle[1:ncycle] ⊆ 1:N under the System shape invariant
        @inbounds begin
            p = w.cycle[c]
            for d in 1:dim
                w.moved_cycle[d, j, c] = wrap(s.r[d, j, p] + w.shift[d], cell, d)
            end
            v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
            w.pot_cycle[j, c] = v
            return bead_present(s, p, j) ? -τ * (v - s.pot[j, p]) : 0.0
        end
    end
end

function displace_force_delta!(ctx::Lanes, s::System, ncycle::Int, alive::Bool)
    return once(ctx, 0.0) do
        alive ? force_change_shifted(s, ncycle) : 0.0
    end
end

# Filter external partners `q ∉ cycle` within range of cycle member `c` (particle `p`). When
# `pair_cached(s)` holds, writes them into `w.partners[1:n_kept, c]` and sets `w.npartners[c]`
# for `commit_worldline_pairs!`. When uncached, `w.npartners` is unused by `commit!` and stores
# the `n_kept ≤ N - 1` partners of the current member without disturbing `w.near`'s identity
# invariant on unpruned systems. The open-worm head predecessor (`B1`) bypasses `CellList`.
function stage_displace_partners!(s::System, c::Int, δ::Float64)
    w = s.work
    @inbounds p = w.cycle[c] # bounds: c ∈ 1:ncycle ≤ N
    use_cells = cells_active(s) && p != worm_head_predecessor(s)
    if use_cells
        mark_within!(s, view(s.r, :, centre_slice(s), p), nextfloat(s.radius[p] + δ))
        n_raw = w.nnear[]
    else
        n_raw = nparticles(s)
    end
    cached = pair_cached(s)
    n_kept = 0
    # bounds: each partner q ∉ cycle is distinct so n_kept ≤ N - 1; w.partners is capacity × capacity
    # when cached, and w.npartners has length capacity
    @inbounds for k in 1:n_raw
        q = use_cells ? w.near[k] : k
        # a member of the cycle is shifted too and is evaluated in the intra-cycle loop; a particle
        # out of range before and after has exact-zero pair actions
        (w.incycle[q] || apart(s, p, q, δ)) && continue
        n_kept += 1
        if cached
            w.partners[n_kept, c] = q
        else
            w.npartners[n_kept] = q
        end
    end
    cached && (@inbounds w.npartners[c] = n_kept) # bounds: c ∈ 1:ncycle ≤ N
    return n_kept
end

function stage_displace_member!(ctx::Lanes, s::System, c::Int, δ::Float64, alive::Bool)
    n_kept_l1 = once(ctx, 0) do
        alive ? stage_displace_partners!(s, c, δ) : 0
    end
    (n_kept,), _ = share(ctx, ((n_kept_l1,), ()))
    return n_kept
end

# External pair-action delta for cycle member `c` (particle `p`, successor `c′`) against its
# `n_kept` filtered partners over all `M` slices. `Solo` uses the batched worldline loops into
# `ctx.partials`; a workgroup spreads the `n_kept * M` items across lanes in the exact same order.
function displace_external_pairs_delta!(
        ctx::Solo, s::System, c::Int, c′::Int, p::Int, n_kept::Int, open::Bool,
    )
    n_kept < 1 && return 0.0
    w = s.work
    M = s.M
    cached = pair_cached(s)
    npartials = min(n_kept * M, MAX_PARTIALS)
    partials = ctx.partials
    checkbounds(partials, 1:npartials)
    if cached
        checkbounds(w.partners, 1:n_kept, c)
    else
        checkbounds(w.npartners, 1:n_kept)
    end
    # bounds: checks above; partners/npartners hold 1:N, s.next holds 1:N
    @inbounds for k in 1:n_kept
        q = cached ? w.partners[k, c] : w.npartners[k]
        q′ = s.next[q]
        base = (k - 1) * M
        ok = if cached
            displace_pair_cached!(s, s.r, c, c′, q, q′, p, q, 0, open, partials, base, npartials)
        else
            displace_pair_uncached!(s, s.r, c, c′, q, q′, p, q, open, partials, base, npartials)
        end
        ok || return -Inf
    end
    return halve_partials!(partials, npartials)
end

function displace_external_pairs_delta!(
        ctx::Lanes, s::System, c::Int, c′::Int, p::Int, n_kept::Int, open::Bool,
    )
    n_kept < 1 && return 0.0
    w = s.work
    M = s.M
    cached = pair_cached(s)
    if cached
        checkbounds(w.partners, 1:n_kept, c)
        checkbounds(w.pair_trial, :, 1:M, c)
        checkbounds(s.pairs, :, p, 1:M)
    else
        checkbounds(w.npartners, 1:n_kept)
    end
    return lane_sum(ctx, n_kept * M) do t
        k, j = divrem(t - 1, M)
        k += 1
        j += 1
        # bounds: checks above; partner q ∈ 1:N, s.next[q] ∈ 1:N, moved_cycle is dim × M × capacity
        @inbounds begin
            q = cached ? w.partners[k, c] : w.npartners[k]
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            if !present
                cached && (w.pair_trial[q, j, c] = 0.0)
                return 0.0
            end
            q′ = s.next[q]
            u = displace_link_action(s, s.r, c, c′, q, q′, j)
            u == -Inf && return -Inf
            if cached
                w.pair_trial[q, j, c] = u
                return u - s.pairs[q, p, j]
            end
            return u - displace_old_link_action(s, p, q, j)
        end
    end
end

function share_alive(ctx::Lanes, alive::Bool)
    flag = once(ctx, 0) do
        alive ? 1 : 0
    end
    (res,), _ = share(ctx, ((flag,), ()))
    return res == 1
end

function register_intracycle_partners!(ctx::Lanes, s::System, c::Int, e::Int, p::Int, q::Int)
    once(ctx) do
        w = s.work
        # bounds: each pair (c, e) is visited once so partner counts stay ≤ N - 1
        @inbounds begin
            w.npartners[c] += 1
            w.partners[w.npartners[c], c] = q
            w.npartners[e] += 1
            w.partners[w.npartners[e], e] = p
        end
    end
    return nothing
end

# Intra-cycle pair-action delta between two shifted members `c < e` over all `M` slices.
function displace_intracycle_pair_delta!(
        ctx::Solo, s::System, c::Int, c′::Int, e::Int, e′::Int, p::Int, q::Int, open::Bool,
    )
    npartials = min(s.M, MAX_PARTIALS)
    partials = ctx.partials
    checkbounds(partials, 1:npartials)
    ok = if pair_cached(s)
        displace_pair_cached!(s, s.work.moved_cycle, c, c′, e, e′, p, q, e, open, partials, 0, npartials)
    else
        displace_pair_uncached!(s, s.work.moved_cycle, c, c′, e, e′, p, q, open, partials, 0, npartials)
    end
    ok || return -Inf
    return halve_partials!(partials, npartials)
end

function displace_intracycle_pair_delta!(
        ctx::Lanes, s::System, c::Int, c′::Int, e::Int, e′::Int, p::Int, q::Int, open::Bool,
    )
    w = s.work
    M = s.M
    cached = pair_cached(s)
    if cached
        checkbounds(w.pair_trial, q, 1:M, c)
        checkbounds(w.pair_trial, p, 1:M, e)
        checkbounds(s.pairs, q, p, 1:M)
    end
    return lane_sum(ctx, M) do j
        # bounds: checks above; c, c′, e, e′ ∈ 1:ncycle ≤ N, p, q ∈ 1:N, j ∈ 1:M under System shape invariant
        @inbounds begin
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            if !present
                if cached
                    w.pair_trial[q, j, c] = 0.0
                    w.pair_trial[p, j, e] = 0.0
                end
                return 0.0
            end
            u = displace_link_action(s, w.moved_cycle, c, c′, e, e′, j)
            u == -Inf && return -Inf
            if cached
                w.pair_trial[q, j, c] = u
                w.pair_trial[p, j, e] = u
                return u - s.pairs[q, p, j]
            end
            return u - displace_old_link_action(s, p, q, j)
        end
    end
end

function propose!(move::Displace, s::System, ctx::Lanes)
    nparticles(s) >= 1 || return refused(ctx, s, CycleData(0))   # an empty grand-canonical system has nothing to move
    w = s.work
    parallel_beads = s.action isa Primitive || coupled_forces(s)
    (ncycle,), (δ, logratio) = stage_displace_cycle_lanes!(ctx, move, s, !parallel_beads)

    if parallel_beads
        logratio = displace_beads_delta!(ctx, s, ncycle)
        if coupled_forces(s)
            Δ_force = displace_force_delta!(ctx, s, ncycle, logratio != -Inf)
            logratio = (logratio == -Inf || Δ_force == -Inf) ? -Inf : logratio + Δ_force
        end
    end

    if interacting(s.interaction)
        open = worm_open(s)
        cached = pair_cached(s)
        for c in 1:ncycle
            # bounds: c ∈ 1:ncycle ≤ N written by collect_cycle! before share
            @inbounds p = w.cycle[c]
            # the cycle was collected along the permutation, so bead 1 of its successor
            # s.next[p] is bead 1 of the next member
            c′ = c == ncycle ? 1 : c + 1
            n_kept = stage_displace_member!(ctx, s, c, δ, logratio != -Inf)
            if n_kept > 0
                Δ_ext = displace_external_pairs_delta!(ctx, s, c, c′, p, n_kept, open)
                logratio = (logratio == -Inf || Δ_ext == -Inf) ? -Inf : logratio + Δ_ext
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
        if ncycle > 1 && share_alive(ctx, logratio != -Inf)
            ε = shift_rounding(s, move.step[])
            for c in 1:(ncycle - 1), e in (c + 1):ncycle
                # bounds: c, e ∈ 1:ncycle ≤ N written by collect_cycle! before share
                @inbounds p, q = w.cycle[c], w.cycle[e]
                apart(s, p, q, ε) && continue
                c′, e′ = c + 1, e == ncycle ? 1 : e + 1
                cached && register_intracycle_partners!(ctx, s, c, e, p, q)
                Δ_ce = displace_intracycle_pair_delta!(ctx, s, c, c′, e, e′, p, q, open)
                logratio = (logratio == -Inf || Δ_ce == -Inf) ? -Inf : logratio + Δ_ce
            end
        end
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

function tune!(move::Displace, s::System)
    window_full(move.stats) || return nothing
    rate = window_rate!(move.stats)
    h = box_side(s.cell) / 2
    move.step[] = tuned_step(move.step[], rate, 1.0e-3 * h, h)
    return nothing
end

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
the workgroup evaluate each trial and reference proposal's external potential and pair action
in parallel through the lane primitives. Tuned towards 20 to 30 % acceptance ([`tuned_step`](@ref)),
with step ≤ L/2.
"""
struct MultiTryDisplace{F, S <: MoveStats} <: AbstractMove
    step::F       # a cell holding the current maximal displacement
    trials::Int   # number of trial proposals K >= 1
    weight::Float64
    stats::S
end

function MultiTryDisplace(step::Real; trials::Integer = 8, weight::Real = 1.0)
    0 < step < Inf || throw(ArgumentError("step must be positive and finite, got $step"))
    trials >= 1 || throw(ArgumentError("trials must be at least 1, got $trials"))
    return MultiTryDisplace(Ref(Float64(step)), Int(trials), selection_weight(weight), MoveStats())
end

move_size(m::MultiTryDisplace) = m.step[]
is_applicable(::MultiTryDisplace, ::Sector.T) = true

# Serial fallback for uncoupled fourth-order actions (`TakahashiImada` / `Chin` with no pair
# potential), where `bead_potential` writes `s.work.gradient`.
function stage_multitry_beads_serial!(s::System, ncycle::Int, from_chosen::Bool)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    chosen = view(w.old_a, :, 1)
    logratio = 0.0
    # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, d ∈ 1:dim on System arrays
    @inbounds for c in 1:ncycle, j in 1:M
        p = w.cycle[c]
        for d in 1:dim
            base = from_chosen ? wrap(s.r[d, j, p] + chosen[d], cell, d) : s.r[d, j, p]
            w.moved_cycle[d, j, c] = wrap(base + w.shift[d], cell, d)
        end
        v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
        bead_present(s, p, j) && (logratio -= τ * (v - s.pot[j, p]))
    end
    return logratio
end

# Shift all `ncycle * M` beads into `w.moved_cycle` (from `s.r`, or from `wrap(s.r + chosen)` when
# `from_chosen` holds) and sum `-τ * (bead_potential - s.pot)` over present beads in the fixed
# `lane_sum` order. Used whenever `bead_potential` does not write `s.work.gradient` (`Primitive`
# or `coupled_forces(s)`).
function multitry_beads_delta!(ctx::Solo, s::System, ncycle::Int, from_chosen::Bool)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    chosen = view(w.old_a, :, 1)
    npartials = min(ncycle * M, MAX_PARTIALS)
    q = ctx.partials
    checkbounds(w.cycle, 1:ncycle)
    checkbounds(w.moved_cycle, 1:dim, 1:M, 1:ncycle)
    checkbounds(q, 1:npartials)
    t = 0
    # bounds: checks above, and w.cycle[1:ncycle] ⊆ 1:N under the System shape invariant
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        for j in 1:M
            t += 1
            for d in 1:dim
                base = from_chosen ? wrap(s.r[d, j, p] + chosen[d], cell, d) : s.r[d, j, p]
                w.moved_cycle[d, j, c] = wrap(base + w.shift[d], cell, d)
            end
            v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
            Δ = bead_present(s, p, j) ? -τ * (v - s.pot[j, p]) : 0.0
            accumulate_partial!(q, t, npartials, Δ) && return -Inf
        end
    end
    return halve_partials!(q, npartials)
end

function multitry_beads_delta!(ctx::Lanes, s::System, ncycle::Int, from_chosen::Bool)
    w = s.work
    M, dim, cell, τ = s.M, s.dim, s.cell, s.τ
    chosen = view(w.old_a, :, 1)
    checkbounds(w.cycle, 1:ncycle)
    checkbounds(w.moved_cycle, 1:dim, 1:M, 1:ncycle)
    return lane_sum(ctx, ncycle * M) do idx
        c, j = divrem(idx - 1, M)
        c += 1
        j += 1
        # bounds: checks above, and w.cycle[1:ncycle] ⊆ 1:N under the System shape invariant
        @inbounds begin
            p = w.cycle[c]
            for d in 1:dim
                base = from_chosen ? wrap(s.r[d, j, p] + chosen[d], cell, d) : s.r[d, j, p]
                w.moved_cycle[d, j, c] = wrap(base + w.shift[d], cell, d)
            end
            v = bead_potential(s, view(w.moved_cycle, :, j, c), j)
            return bead_present(s, p, j) ? -τ * (v - s.pot[j, p]) : 0.0
        end
    end
end

function multitry_force_delta!(ctx::Lanes, s::System, ncycle::Int, alive::Bool)
    return once(ctx, 0.0) do
        if alive
            Δ = force_change_shifted(s, ncycle)
            finish_force_proposal!(s, false)
            Δ
        else
            0.0
        end
    end
end

# Evaluate Δ ln π(z) = ln π(z) - ln π(x) for the cycle `w.cycle[1:ncycle]` displaced by `w.shift`
# from x (when `from_chosen == false`) or from y_j = wrap(x + chosen, L) (when `from_chosen == true`),
# returning the log weight on the leading lane (0.0 on other lanes). Leaves `s` and `s.forces`
# unmodified; returns -Inf on any hard-core overlap.
function eval_multitry_displace_trial!(
        ctx::Lanes, s::System, ncycle::Int, from_chosen::Bool, δ_bound::Float64, step::Float64,
    )
    w = s.work
    parallel_beads = s.action isa Primitive || coupled_forces(s)
    logratio = if parallel_beads
        multitry_beads_delta!(ctx, s, ncycle, from_chosen)
    else
        once(ctx, 0.0) do
            stage_multitry_beads_serial!(s, ncycle, from_chosen)
        end
    end
    if coupled_forces(s)
        Δ_force = multitry_force_delta!(ctx, s, ncycle, logratio != -Inf)
        logratio = (logratio == -Inf || Δ_force == -Inf) ? -Inf : logratio + Δ_force
    end
    if interacting(s.interaction)
        open = worm_open(s)
        for c in 1:ncycle
            # bounds: c ∈ 1:ncycle ≤ N written by collect_cycle! before share
            @inbounds p = w.cycle[c]
            c′ = c == ncycle ? 1 : c + 1
            n_kept = stage_displace_member!(ctx, s, c, δ_bound, logratio != -Inf)
            if n_kept > 0
                Δ_ext = displace_external_pairs_delta!(ctx, s, c, c′, p, n_kept, open)
                logratio = (logratio == -Inf || Δ_ext == -Inf) ? -Inf : logratio + Δ_ext
            end
        end
        if ncycle > 1 && share_alive(ctx, logratio != -Inf)
            ε = from_chosen ? 2 * shift_rounding(s, step) : shift_rounding(s, step)
            for c in 1:(ncycle - 1), e in (c + 1):ncycle
                # bounds: c, e ∈ 1:ncycle ≤ N written by collect_cycle! before share
                @inbounds p, q = w.cycle[c], w.cycle[e]
                apart(s, p, q, ε) && continue
                c′, e′ = c + 1, e == ncycle ? 1 : e + 1
                Δ_ce = displace_intracycle_pair_delta!(ctx, s, c, c′, e, e′, p, q, open)
                logratio = (logratio == -Inf || Δ_ce == -Inf) ? -Inf : logratio + Δ_ce
            end
        end
    end
    return logratio
end

function stage_multitry_cycle_lanes!(ctx::Lanes, s::System)
    ncycle0 = once(ctx, 0) do
        p = rand_range(choice_stream(s), 1, nparticles(s))
        collect_cycle!(s.work, s, p, true)
    end
    (ncycle,), _ = share(ctx, ((ncycle0,), ()))
    return ncycle
end

function draw_multitry_forward_shift!(ctx::Lanes, s::System, step::Float64)
    vals = once(ctx, (0.0, 0.0)) do
        rng, w = s.rng, s.work
        # bounds: d ∈ 1:s.dim on w.shift
        @inbounds for d in 1:s.dim
            w.shift[d] = step * (2 * uniform(rng) - 1)
        end
        (uniform(rng), sqrt(sum_abs2(w.shift)))
    end
    _, shared = share(ctx, ((), vals))
    return shared
end

function update_multitry_reservoir!(
        ctx::Lanes, s::System, log_sum_y::Float64, δ_chosen::Float64,
        lw::Float64, u_sel::Float64, δ_bound::Float64,
    )
    vals = once(ctx, (-Inf, 0.0)) do
        if lw != -Inf
            first_finite = log_sum_y == -Inf
            ls = logaddexp_exact(log_sum_y, lw)
            δc = δ_chosen
            if first_finite || u_sel < exp(lw - ls)
                w = s.work
                # bounds: d ∈ 1:s.dim on w.old_a (dim × (M + 1)) and w.shift (dim)
                @inbounds for d in 1:s.dim
                    w.old_a[d, 1] = w.shift[d]
                end
                δc = δ_bound
            end
            (ls, δc)
        else
            (log_sum_y, δ_chosen)
        end
    end
    _, shared = share(ctx, ((), vals))
    return shared
end

function clear_cycle_lanes!(ctx::Lanes, w::Workspace, ncycle::Int)
    once(ctx) do
        clear_cycle!(w, ncycle)
    end
    return nothing
end

function draw_multitry_reverse_shift!(ctx::Lanes, s::System, step::Float64, δ_chosen::Float64)
    δ0 = once(ctx, 0.0) do
        rng, w = s.rng, s.work
        # bounds: d ∈ 1:s.dim on w.shift
        @inbounds for d in 1:s.dim
            w.shift[d] = step * (2 * uniform(rng) - 1)
        end
        δ_chosen + sqrt(sum_abs2(w.shift))
    end
    _, (δ_bound,) = share(ctx, ((), (δ0,)))
    return δ_bound
end

function accumulate_multitry_log_weight(ctx::Lanes, acc::Float64, lw::Float64)
    acc0 = once(ctx, 0.0) do
        logaddexp_exact(acc, lw)
    end
    _, (new_acc,) = share(ctx, ((), (acc0,)))
    return new_acc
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
        δ = sqrt(sum_abs2(chosen))
        open = worm_open(s)
        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, q ∈ 1:N on System arrays
        @inbounds for c in 1:ncycle
            p = w.cycle[c]
            c′ = c == ncycle ? 1 : c + 1
            n_kept = stage_displace_partners!(s, c, δ)
            for k in 1:n_kept
                q = w.partners[k, c]
                q′ = s.next[q]
                for j in 1:M
                    present = !open || (link_present(s, p, j) && link_present(s, q, j))
                    w.pair_trial[q, j, c] = present ? displace_link_action(s, s.r, c, c′, q, q′, j) : 0.0
                end
            end
        end
        if ncycle > 1
            ε = shift_rounding(s, step)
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
                    u = present ? displace_link_action(s, w.moved_cycle, c, c′, e, e′, j) : 0.0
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
    return nothing
end

release!(::MultiTryDisplace, s::System, plan::Plan{MultiTryData}) = clear_cycle!(s.work, plan.data.ncycle)

function propose!(move::MultiTryDisplace, s::System, ctx::Lanes)
    nparticles(s) >= 1 || return refused(ctx, s, MultiTryData(0, 0.0, -Inf, 0.0))
    # Uncoupled fourth-order actions with no pair interaction have no parallelizable bead, force
    # or pair work: run the whole proposal on the leading lane with zero workgroup barriers.
    if !(ctx isa Solo) && !(s.action isa Primitive || coupled_forces(s)) && !interacting(s.interaction)
        return once(ctx, refused(ctx, s, MultiTryData(0, 0.0, -Inf, 0.0))) do
            propose!(move, s, Solo(s))
        end
    end
    w = s.work
    ncycle = stage_multitry_cycle_lanes!(ctx, s)
    step = move.step[]
    K = move.trials

    # Step 1: draw K forward trials y_k = wrap(x + δ_k, L) and select y_j with probability
    # w(y_j) / Σ w(y_k) via exact online weighted reservoir sampling. Loop-carried trial scalars
    # are shared across lanes so workgroup barriers only see uniform state.
    log_sum_y = -Inf
    δ_chosen = 0.0
    for _ in 1:K
        u_sel, δ_bound = draw_multitry_forward_shift!(ctx, s, step)
        lw = eval_multitry_displace_trial!(ctx, s, ncycle, false, δ_bound, step)
        log_sum_y, δ_chosen = update_multitry_reservoir!(ctx, s, log_sum_y, δ_chosen, lw, u_sel, δ_bound)
    end
    if log_sum_y == -Inf
        clear_cycle_lanes!(ctx, w, ncycle)   # a refused plan has nothing to release
        return refused(ctx, s, MultiTryData(ncycle, step, -Inf, 0.0))
    end

    # Step 2: draw K - 1 reference points x_m* = wrap(y_j + δ_m*, L) around y_j, plus x_K* = x (lw = 0).
    log_sum_x = 0.0
    for _ in 1:(K - 1)
        δ_bound = draw_multitry_reverse_shift!(ctx, s, step, δ_chosen)
        lw_ref = eval_multitry_displace_trial!(ctx, s, ncycle, true, δ_bound, step)
        log_sum_x = accumulate_multitry_log_weight(ctx, log_sum_x, lw_ref)
    end

    # Step 3: y_j is accepted with probability min(1, Σ w(y_k) / Σ w(x_m*)).
    return Plan(ctx, s, MultiTryData(ncycle, step, log_sum_y, log_sum_x), log_sum_y - log_sum_x)
end

function tune!(move::MultiTryDisplace, s::System)
    window_full(move.stats) || return nothing
    rate = window_rate!(move.stats)
    h = box_side(s.cell) / 2
    move.step[] = tuned_step(move.step[], rate, 1.0e-3 * h, h)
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

function Reshape(
        slices::Integer;
        weight::Real = 1.0,
        target::Tuple{Real, Real} = (0.6, 0.8),
        scale::Real = 1.0,
    )
    slices >= 2 || throw(ArgumentError("a reshape window needs at least two links, got $slices"))
    lo, hi = Float64(target[1]), Float64(target[2])
    0.0 < lo <= hi < 1.0 ||
        throw(ArgumentError("target acceptance window must satisfy 0 < low <= high < 1, got $target"))
    sc = Float64(scale)
    1.0 <= sc < Inf || throw(ArgumentError("scale must be at least 1 and finite, got $scale"))
    return Reshape(Ref(Int(slices)), selection_weight(weight), lo, hi, sc, MoveStats())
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

# The change of the pair action of the bridge of a window of `m` links: `new - old` summed over the
# items `(i, k)`, link `i` of the window with the `k`-th particle `q` of the near list. An item is
# `pair_trial[q, i, 1]` less the cached `pairs[q, p, j]` of the bead `(p, j)` that the link replaces,
# and an exact zero for a particle that is skipped or whose link is absent. The terms of the sum are
# the items in the order `t = (i - 1) n + k` while there are at most `MAX_PARTIALS` of them, so that
# every item has a partial sum of its own and may run on a lane of its own; otherwise (and without
# the cache) a term is a link against all its partners. Shared by `Reshape` and `Swap`.
function window_pair_delta(ctx::Solo, s::System, p0::Int, j0::Int, m::Int, n::Int = s.work.nnear[])
    pair_cached(s) && 1 <= m * n <= MAX_PARTIALS && return window_pair_item_delta(ctx, s, p0, j0, m, n)
    new = s.work.bridge_a
    return lane_sum(ctx, m) do i
        p, j = chain_bead(s, p0, j0 + i - 1)
        u = pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1, Val(true))
        u == -Inf && return -Inf
        u - cached_pair_sum(s, p, j, 0, Val(true))
    end
end

# The host evaluates the actions of a link at once from the batched geometry and emits the items of
# the link as it stores them, into the partial sums of its context.
function window_pair_item_delta(ctx::Solo, s::System, p0::Int, j0::Int, m::Int, n::Int)
    new, q, pairs = s.work.bridge_a, ctx.partials, s.pairs
    check_window(s, new, p0, j0, m)
    checkbounds(q, 1:(m * n))
    for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        offset = (i - 1) * n
        # the closure holds the arrays and numbers that an item needs and not the system
        # bounds: checkbounds(q, 1:(m * n)) above gives offset + k ≤ m * n; pair_cached(s) fixes
        # pairs to capacity × capacity × M, qk ∈ 1:N from mark_near!, and check_window fixes (p, j)
        item(k, qk, u, present) = (@inbounds q[offset + k] = present ? u - pairs[qk, p, j] : 0.0; nothing)
        pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1, Val(true), item) == -Inf && return -Inf
    end
    return halve_partials!(q, m * n)
end

# Workgroup path: one `lane_sum` covers both the `m * n <= MAX_PARTIALS` item split and the
# per-link sum (`k_lo:k_hi` is a single element when `by_item` holds, or `1:n` otherwise), keeping
# one pair-evaluation loop and one pair of barriers in the kernel.
function window_pair_delta(ctx::Lanes, s::System, p0::Int, j0::Int, m::Int, n::Int = s.work.nnear[])
    n < 1 && return 0.0
    new, near, trial, pairs = s.work.bridge_a, s.work.near, s.work.pair_trial, s.pairs
    cached = pair_cached(s)
    by_item = cached && 1 <= m * n <= MAX_PARTIALS
    open = worm_open(s)
    check_window(s, new, p0, j0, m)
    checkbounds(near, 1:n)
    cached && checkbounds(trial, :, 1:m, 1)
    cached && checkbounds(pairs, 1:nparticles(s), 1:nparticles(s), 1:s.M)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, 1:(m + 1), 1)
    nterms = by_item ? m * n : m
    return lane_sum(ctx, nterms) do t
        if by_item
            i, k0 = divrem(t - 1, n)
            i += 1
            k_lo = k0 + 1
            k_hi = k_lo
        else
            i = t
            k_lo = 1
            k_hi = n
        end
        p, j = chain_bead(s, p0, j0 + i - 1)
        p′, j_old′ = successor(s, p, j)
        a_old, a_old′ = view(s.r, :, j, p), view(s.r, :, j_old′, p′)
        total_new = 0.0
        total_old = 0.0
        # bounds: check_window and checks above on near/trial/pairs/bead_terms; near holds 1:N,
        # r is dim × M × capacity, and p′, q′ ∈ 1:N
        @inbounds for k in k_lo:k_hi
            qk = near[k]
            if qk == p || (open && !link_present(s, qk, j))
                cached && (trial[qk, i, 1] = 0.0)
                continue
            end
            q′, j′ = successor(s, qk, j)
            b, b′ = view(s.r, :, j, qk), view(s.r, :, j′, q′)
            u = if has_bead_terms(s.interaction)
                slice_bead_pair_action(s, s.work.bead_terms[qk, i, 1], s.work.bead_terms[q′, i + 1, 1], j)
            else
                pair_link(s, view(new, :, i), view(new, :, i + 1), b, b′, j)
            end
            u == -Inf && return -Inf
            cached && (trial[qk, i, 1] = u)
            total_new += u
            total_old += cached ? pairs[qk, p, j] : pair_link(s, a_old, a_old′, b, b′, j)
        end
        total_new - total_old
    end
end

function propose!(move::Reshape, s::System, ctx::Lanes)
    nparticles(s) >= 1 || return refused(ctx, s, WindowData(0, 0, 0))   # an empty grand-canonical system has nothing to reshape
    w = s.work
    # the leading lane draws and stages what is serial: the window, its bridge, its potential and
    # the particles that the pair sum visits
    staged = once(ctx, ((0, 0, 0, 0), (0.0,))) do
        choice_rng = choice_stream(s)
        links = rand_range(choice_rng, 2, clamp(move.slices[], 2, s.M - 1))
        particle = rand_range(choice_rng, 1, nparticles(s))
        slice = rand_range(choice_rng, 1, s.M)
        if window_present(s, particle, slice, links)
            old, new = w.old_a, w.bridge_a
            gather_chain!(old, s, particle, slice, links)
            propose_bridge!(s, new, view(old, :, 1), view(old, :, links + 1), links)
            lr = interior_potential_change!(w.pot_a, s, new, particle, slice, links) + force_change_placed(s, new, particle, slice, 2:links)
            if interacting(s.interaction)
                mark_near!(s, view(old, :, 1), links, new, old)
                bead_terms!(s, new, slice, links, 1)
            end
            ((1, links, particle, slice), (lr,))
        else
            ((0, links, particle, slice), (0.0,))
        end
    end
    (present, m, p0, j0), (logratio,) = share(ctx, staged)
    present == 1 || return refused(ctx, s, WindowData(p0, j0, m))
    # each term owns its writes into `pair_trial[:, i, 1]`, so the lanes evaluate terms concurrently
    pairs = interacting(s.interaction) ? window_pair_delta(ctx, s, p0, j0, m) : 0.0
    return Plan(ctx, s, WindowData(p0, j0, m), logratio + pairs)
end

function commit!(::Reshape, s::System, plan::Plan{WindowData})
    (; p0, j0, m) = plan.data
    write_chain!(s, s.work.bridge_a, s.work.pot_a, p0, j0, m)
    commit_pairs!(s, p0, j0, m, 1, 0, 0, 1)
    return nothing
end

function tune!(move::Reshape, s::System)
    window_full(move.stats) || return nothing
    rate = window_rate!(move.stats)
    slices = move.slices[]
    if rate < move.target_low
        slices = move.scale > 1.0 ? min(slices - 1, floor(Int, slices / move.scale)) : slices - 1
    elseif rate > move.target_high
        slices = move.scale > 1.0 ? max(slices + 1, ceil(Int, slices * move.scale)) : slices + 1
    end
    move.slices[] = clamp(slices, 2, s.M - 1)
    return nothing
end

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

# Change of the pair action of the two exchanged bridges (`bridge_a`, `bridge_b`) against the
# near particles other than `pa` and `pb`. Follows the same split as `window_pair_delta`: one term
# per `(i, k)` item while `pair_cached(s)` and `1 <= m * n <= MAX_PARTIALS`, otherwise one term
# per link `i` via `lane_sum(ctx, m)`.
function permute_pairs(ctx::Lanes, s::System, n1::Int, n2::Int, j0::Int, m::Int, n::Int)
    pair_cached(s) && 1 <= m * n <= MAX_PARTIALS && return permute_item_sum(ctx, s, n1, n2, j0, m, n)
    newA, newB = s.work.bridge_a, s.work.bridge_b
    return lane_sum(ctx, m) do i
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        batch = can_batch_geometry(ctx)
        u_a = pair_sum_trial!(s, view(newA, :, i), view(newA, :, i + 1), j, pa, pb, i, 1, batch)
        u_a == -Inf && return -Inf
        u_b = pair_sum_trial!(s, view(newB, :, i), view(newB, :, i + 1), j, pa, pb, i, 2, batch)
        u_b == -Inf && return -Inf
        (u_a - cached_pair_sum(s, pa, j, pb, batch)) + (u_b - cached_pair_sum(s, pb, j, pa, batch))
    end
end

function permute_item_sum(ctx::Solo, s::System, n1::Int, n2::Int, j0::Int, m::Int, n::Int)
    newA, newB, q, pairs = s.work.bridge_a, s.work.bridge_b, ctx.partials, s.pairs
    check_window(s, newA, n1, j0, m)
    check_window(s, newB, n2, j0, m)
    checkbounds(q, 1:(m * n))
    for i in 1:m
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        offset = (i - 1) * n
        # bounds: checkbounds(q, 1:(m * n)) gives offset + k ≤ m * n; pair_cached(s) fixes
        # pairs to capacity × capacity × M, qk ∈ 1:N from mark_near!, and check_window fixes (pa, pb, j)
        item_a(k, qk, u, present) = (@inbounds q[offset + k] = present ? u - pairs[qk, pa, j] : 0.0; nothing)
        pair_sum_trial!(s, view(newA, :, i), view(newA, :, i + 1), j, pa, pb, i, 1, Val(true), item_a) == -Inf && return -Inf
        item_b(k, qk, u, present) = (@inbounds q[offset + k] += present ? u - pairs[qk, pb, j] : 0.0; nothing)
        pair_sum_trial!(s, view(newB, :, i), view(newB, :, i + 1), j, pa, pb, i, 2, Val(true), item_b) == -Inf && return -Inf
    end
    return halve_partials!(q, m * n)
end

function permute_item_sum(ctx::Lanes, s::System, n1::Int, n2::Int, j0::Int, m::Int, n::Int)
    newA, newB, near, trial = s.work.bridge_a, s.work.bridge_b, s.work.near, s.work.pair_trial
    check_window(s, newA, n1, j0, m)
    check_window(s, newB, n2, j0, m)
    checkbounds(near, 1:n)
    checkbounds(trial, :, 1:m, 1:2)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, 1:(m + 1), 1:2)
    return lane_sum(ctx, m * n) do t
        i, k = divrem(t - 1, n)
        i += 1
        k += 1
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        # bounds: check_window on newA/newB, checks above on near/trial/bead_terms, and the shapes
        # fixed by the constructor (near holds 1:N, r is dim × M × capacity, pairs is capacity × capacity × M)
        @inbounds begin
            qk = near[k]
            if qk == pa || qk == pb || (worm_open(s) && !link_present(s, qk, j))
                trial[qk, i, 1] = 0.0
                trial[qk, i, 2] = 0.0
                return 0.0
            end
            q′, j′ = successor(s, qk, j)
            if has_bead_terms(s.interaction)
                bt = s.work.bead_terms
                u_a = slice_bead_pair_action(s, bt[qk, i, 1], bt[q′, i + 1, 1], j)
                u_a == -Inf && return -Inf
                u_b = slice_bead_pair_action(s, bt[qk, i, 2], bt[q′, i + 1, 2], j)
                u_b == -Inf && return -Inf
            else
                bq, bq′ = view(s.r, :, j, qk), view(s.r, :, j′, q′)
                u_a = pair_link(s, view(newA, :, i), view(newA, :, i + 1), bq, bq′, j)
                u_a == -Inf && return -Inf
                u_b = pair_link(s, view(newB, :, i), view(newB, :, i + 1), bq, bq′, j)
                u_b == -Inf && return -Inf
            end
            trial[qk, i, 1] = u_a
            trial[qk, i, 2] = u_b
            return (u_a - s.pairs[qk, pa, j]) + (u_b - s.pairs[qk, pb, j])
        end
    end
end

function propose!(move::Permute, s::System, ctx::Lanes)
    nparticles(s) >= 2 || return refused(ctx, s, ExchangeData(0, 0, 0, 0, 0.0))
    w = s.work
    m = clamp(move.slices, 2, s.M - 1)
    t = m * s.τ
    R_partner = partner_cutoff(s, t, move.cutoff)

    # the partners are the particles whose end bead lies within R of x₁; n₁ is one of them or
    # the reverse move could not choose n₂, whose chain then ends at E₁ (docs/derivations.md §6.1)
    first_stage = once(ctx, ((0, 0, 0), ())) do
        choice_rng = choice_stream(s)
        p1 = rand_range(choice_rng, 1, nparticles(s))
        slice = rand_range(choice_rng, 1, s.M)
        jm1 = slice + m
        x1, E1 = view(s.r, :, slice, p1), chain_end(s, p1, jm1)
        if squared_distance(x1, E1, s.cell) <= R_partner * R_partner
            nc = collect_permute_candidates!(s, x1, E1, slice, jm1, t, R_partner)
            ((p1, slice, nc), ())
        else
            ((p1, slice, 0), ())
        end
    end
    (n1, j0, ncand), _ = share(ctx, first_stage)
    ncand == 0 && return refused(ctx, s, ExchangeData(n1, 0, j0, m, 0.0))

    maxw, total = lane_logsumexp!(ctx, w.logweights, ncand)
    jm = j0 + m
    second_stage = once(ctx, ((0,), (0.0,))) do
        p2 = @inbounds w.cycle[draw_categorical(s.rng, w.logweights, ncand, total)] # bounds: the draw ∈ 1:ncand ⊆ 1:capacity
        if p2 == n1
            ((p2,), (0.0,))
        else
            # Σ′(n₁): the exchange leaves the set of partners unchanged
            x1_rev, E1_rev, E2_rev = view(s.r, :, j0, n1), chain_end(s, n1, jm), chain_end(s, p2, jm)
            permute_reverse_weights!(s, x1_rev, E1_rev, E2_rev, n1, p2, j0, jm, t, ncand)
            ((p2,), (maxw + log(total),))
        end
    end
    (n2,), (logΣ,) = share(ctx, second_stage)
    n2 == n1 && return refused(ctx, s, ExchangeData(n1, n2, j0, m, 0.0))

    logΣ′ = lane_logsumexp(ctx, w.logweights, ncand)
    log_partners = once(ctx, 0.0) do
        logΣ - logΣ′
    end

    staged = once(ctx, ((0, 0), (0.0,))) do
        oldA, oldB = gather_chain!(w.old_a, s, n1, j0, m), gather_chain!(w.old_b, s, n2, j0, m)
        newA = propose_bridge!(s, w.bridge_a, view(oldA, :, 1), view(oldB, :, m + 1), m)
        newB = propose_bridge!(s, w.bridge_b, view(oldB, :, 1), view(oldA, :, m + 1), m)
        lr = log_partners + interior_potential_change!(w.pot_a, s, newA, n1, j0, m) +
            interior_potential_change!(w.pot_b, s, newB, n2, j0, m) +
            force_change_placed(s, newA, n1, newB, n2, j0, 2:m)
        ok = 1
        nn = 0
        if interacting(s.interaction)
            mark_near!(s, view(oldA, :, 1), m, newA, oldA, newB, oldB)
            bead_terms!(s, newA, j0, m, 1)
            bead_terms!(s, newB, j0, m, 2)
            nn = w.nnear[]
            cached = pair_cached(s)
            for i in 1:m
                pa, j = chain_bead(s, n1, j0 + i - 1)
                pb, _ = chain_bead(s, n2, j0 + i - 1)
                u_mut = pair_link(s, view(newA, :, i), view(newA, :, i + 1), view(newB, :, i), view(newB, :, i + 1), j)
                w.pair_mutual[i] = u_mut
                if u_mut == -Inf
                    lr = -Inf
                    ok = 0
                    break
                end
                old_mut = cached ? s.pairs[pb, pa, j] : link_action(s, pa, pb, j)
                lr += u_mut - old_mut
            end
        end
        ((ok, nn), (lr,))
    end
    if interacting(s.interaction)
        (mut_ok, nnear), (logratio,) = share(ctx, staged)
        if mut_ok == 1
            logratio += permute_pairs(ctx, s, n1, n2, j0, m, nnear)
        end
    else
        logratio = staged[2][1]
    end

    return Plan(ctx, s, ExchangeData(n1, n2, j0, m, log_partners), logratio)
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
    n >= 1 || return refused(ctx, s, WindData(0, 0))
    w = s.work
    choice_rng = choice_stream(s)
    α = s.dim == 1 ? 1 : rand_range(choice_rng, 1, s.dim)
    σ = rand(choice_rng, Bool) ? 1 : -1

    order = w.cycle
    next_new = w.npartners
    shifts = w.slice
    sort_by_coord!(order, s.r, α, n)

    L, dim, M = box_side(s.cell), s.dim, s.M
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
                if n == 1
                    shifts[d, p] = σ * L
                else
                    Δ = s.r[d, 1, q_next] - s.r[d, 1, q]
                    if σ == 1 && k == n
                        Δ += L
                    elseif σ == -1 && k == 1
                        Δ -= L
                    end
                    shifts[d, p] = Δ
                end
            else
                a = s.r[d, 1, q]
                b = s.r[d, 1, q_next]
                dfwd = min_image(b - a, L)
                drev = min_image(a - b, L)
                # Refuse the exact antipode |b - a| == L/2 symmetrically so forward and reverse match.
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
                moved[d, j, p] = wrap(s.r[d, j, p] + frac * shifts[d, p], L)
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
    end
    return nothing
end

"""
    OpenClose(slices; sector_weight = 1.0, weight = 1)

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
The tail is drawn from a density q(x) that the potential type chooses: in a
[`HarmonicTrap`](@ref) the Gaussian of the thermal cloud of one particle, wrapped into the box,
so that a small cloud in a large box does not waste the inserts; for every other potential
uniform in the box, q = L^{-d}. With N the particle number before an insert,

    insert: min(1, w e^{βμ} (4πλm̄τ)^(-d/2) / ((N + 1) q(x)) · exp(-τ ΣV + Σ ln ρ_pair))
    remove: the inverse ratio, with q, ΣV and Σ ln ρ_pair at the tail, beads and links removed,

so the G sector of N stored worldlines carries the weight e^{βμN} C. An insert into a system
at its capacity is refused.

In a confining potential keep m̄ at or below about three quarters of M. A worm that is short
of nearly a whole worldline is held by the potential of its few remaining beads only, so it
spreads far beyond the thermal cloud, where it cannot close.
"""
struct OpenClose{F <: AbstractArray{Float64}, L <: SectorLedger, B, S <: MoveStats} <: AbstractMove
    slices::Int
    weights::F       # 2 entries: OC_WEIGHT (sector_weight), OC_ESTIMATE (weight of last tuning window)
    ledger::L
    tuned::B         # a cell holding whether the weight had settled when thermalisation last ended
    weight::Float64
    stats::S
end

const OC_WEIGHT, OC_ESTIMATE = 1, 2

function OpenClose(slices::Integer; sector_weight::Real = 1.0, weight::Real = 1.0)
    slices >= 1 || throw(ArgumentError("a worm gap needs at least one link, got $slices"))
    0 < sector_weight < Inf || throw(ArgumentError("sector_weight must be positive and finite, got $sector_weight"))
    w = Float64(sector_weight)
    return OpenClose(Int(slices), [w, w], SectorLedger(), Ref(true), selection_weight(weight), MoveStats())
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

# After every window, the weight of the estimate from the last two epochs.
function tune!(move::OpenClose, s::System)
    l = move.ledger
    tally!(l, worm_open(s), move.weights[OC_WEIGHT])
    window_full(move.stats) || return nothing
    window_rate!(move.stats)
    next_window!(l)
    est = target_weight(sector_tally(l), move.weights[OC_WEIGHT])
    move.weights[OC_ESTIMATE] = est
    move.weights[OC_WEIGHT] = est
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

# Stage the near-particle list (including predecessors when a pruned window crosses slice M) and
# bead-term table for `m` proposed links in `window[:, 1:(m + 1)]` starting at slice `j0`. Returns
# the near-list length `nnear` (0 when non-interacting).
@inline function stage_window_pairs!(s::System, window::AbstractMatrix{Float64}, j0::Int, m::Int)
    interacting(s.interaction) || return 0
    mark_near!(s, view(window, :, 1), m, window)
    pruned(s) && j0 + m > s.M && include_near_predecessors!(s)
    bead_terms!(s, window, j0, m, 1)
    return s.work.nnear[]
end

# Pair action of `m` proposed links in `s.work.bridge_a[:, 1:(m + 1)]` against `s.work.near[1:n]`,
# stored in layer 1 of `pair_trial` for `commit_pairs!`. When `skip_self` is true, link `i` sits on
# `(p, j) = chain_bead(s, p0, j0 + i - 1)` and skips `p` (closing or advancing a worm); when false
# (inserting or advancing a new worldline), link `i` sits on `mod1(j0 + i - 1, M)` and skips none.
# Mirrors `window_pair_delta`: one term per `(i, k)` item while `pair_cached(s)` and
# `1 <= m * n <= MAX_PARTIALS`, otherwise one term per link `i` via `lane_sum(ctx, m)`.
function window_pair_action(
        ctx::Solo, s::System, p0::Int, j0::Int, m::Int, skip_self::Bool, n::Int = s.work.nnear[],
    )
    n < 1 && return 0.0
    pair_cached(s) && 1 <= m * n <= MAX_PARTIALS && return window_pair_item_action(ctx, s, p0, j0, m, skip_self, n)
    new = s.work.bridge_a
    return lane_sum(ctx, m) do i
        p, j = skip_self ? chain_bead(s, p0, j0 + i - 1) : (0, mod1(j0 + i - 1, s.M))
        pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1, Val(true))
    end
end

function window_pair_item_action(
        ctx::Solo, s::System, p0::Int, j0::Int, m::Int, skip_self::Bool, n::Int,
    )
    new, q = s.work.bridge_a, ctx.partials
    checkbounds(new, 1:s.dim, 1:(m + 1))
    checkbounds(q, 1:(m * n))
    skip_self && checkbounds(s.r, :, j0, p0)
    for i in 1:m
        p, j = skip_self ? chain_bead(s, p0, j0 + i - 1) : (0, mod1(j0 + i - 1, s.M))
        offset = (i - 1) * n
        # bounds: checkbounds(q, 1:(m * n)) above gives offset + k ≤ m * n
        item(k, _, u, present) = (@inbounds q[offset + k] = present ? u : 0.0; nothing)
        pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1, Val(true), item) == -Inf && return -Inf
    end
    return halve_partials!(q, m * n)
end

# Workgroup path: one `lane_sum` covers both the `m * n <= MAX_PARTIALS` item split and the
# per-link sum (`k_lo:k_hi` is a single element when `by_item` holds, or `1:n` otherwise).
function window_pair_action(
        ctx::Lanes, s::System, p0::Int, j0::Int, m::Int, skip_self::Bool, n::Int = s.work.nnear[],
    )
    n < 1 && return 0.0
    new, near, trial = s.work.bridge_a, s.work.near, s.work.pair_trial
    cached = pair_cached(s)
    by_item = cached && 1 <= m * n <= MAX_PARTIALS
    open = worm_open(s)
    checkbounds(new, 1:s.dim, 1:(m + 1))
    checkbounds(near, 1:n)
    cached && checkbounds(trial, :, 1:m, 1)
    skip_self && checkbounds(s.r, :, j0, p0)
    has_bead_terms(s.interaction) && checkbounds(s.work.bead_terms, :, 1:(m + 1), 1)
    nterms = by_item ? m * n : m
    return lane_sum(ctx, nterms) do t
        if by_item
            i, k0 = divrem(t - 1, n)
            i += 1
            k_lo = k0 + 1
            k_hi = k_lo
        else
            i = t
            k_lo = 1
            k_hi = n
        end
        p, j = skip_self ? chain_bead(s, p0, j0 + i - 1) : (0, mod1(j0 + i - 1, s.M))
        total = 0.0
        # bounds: checks above on new/near/trial/bead_terms and p0/j0; 1 ≤ m ≤ M, near holds 1:N,
        # r is dim × M × capacity, and q′ ∈ 1:N
        @inbounds for k in k_lo:k_hi
            qk = near[k]
            if qk == p || (open && !link_present(s, qk, j))
                cached && (trial[qk, i, 1] = 0.0)
                continue
            end
            q′, j′ = successor(s, qk, j)
            u = if has_bead_terms(s.interaction)
                slice_bead_pair_action(s, s.work.bead_terms[qk, i, 1], s.work.bead_terms[q′, i + 1, 1], j)
            else
                pair_link(s, view(new, :, i), view(new, :, i + 1), view(s.r, :, j, qk), view(s.r, :, j′, q′), j)
            end
            u == -Inf && return -Inf
            cached && (trial[qk, i, 1] = u)
            total += u
        end
        total
    end
end

# Broadcast tag for worm pair-action evaluation across `OpenClose` and `AdvanceRecede`:
# `WORM_PAIR_REFUSED` refuses the proposal, `WORM_PAIR_PLACED` adds `window_pair_action` on an
# existing chain (`skip_self = true`), `WORM_PAIR_REMOVED` subtracts `cached_window_action`, and
# `WORM_PAIR_NEW_WORLDLINE` adds `window_pair_action` for a new worldline (`skip_self = false`).
const WORM_PAIR_REFUSED, WORM_PAIR_PLACED, WORM_PAIR_REMOVED, WORM_PAIR_NEW_WORLDLINE = 0, 1, 2, 3

function worm_window_pairs(ctx::Lanes, s::System, kind::Int, p::Int, j::Int, m::Int, nnear::Int)
    interacting(s.interaction) || return 0.0
    kind == WORM_PAIR_REMOVED && return -cached_window_action(ctx, s, p, j, m)
    skip_self = s.ensemble isa GrandCanonical ? (kind == WORM_PAIR_PLACED) : true
    return window_pair_action(ctx, s, p, j, m, skip_self, nnear)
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

@inline function stage_open_close!(move::OpenClose, s::System, ::Canonical)
    return worm_open(s) ? stage_close!(move, s) : stage_open!(move, s)
end

# Grand canonical: open or insert in Z, close or remove in G, each with probability 1/2, so
# the selection of either pair cancels (docs/derivations.md §12.8).
@inline function stage_open_close!(move::OpenClose, s::System, ensemble::GrandCanonical)
    worldline = rand(s.rng, Bool)
    if worm_open(s)
        return worldline ? stage_remove!(move, s, ensemble) : stage_close!(move, s)
    end
    return worldline ? stage_insert!(move, s, ensemble) : stage_open!(move, s)
end

function propose!(move::OpenClose, s::System, ctx::Lanes)
    empty_data = OpenCloseData(OpenCloseUpdate.Open, 0, 0, 0, 0)
    data, staged = once(ctx, (empty_data, ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,)))) do
        stage_open_close!(move, s, s.ensemble)
    end
    (kind, p, j, m, nnear), (logratio,) = interacting(s.interaction) ? share(ctx, staged) : staged
    kind == WORM_PAIR_REFUSED && return refused(ctx, s, data)
    logratio += worm_window_pairs(ctx, s, kind, p, j, m, nnear)
    return Plan(ctx, s, data, logratio)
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

function stage_open!(move::OpenClose, s::System)
    # an empty grand-canonical system has no bead to open at
    nparticles(s) >= 1 || return OpenCloseData(OpenCloseUpdate.Open, 0, 0, 0, 0), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    mbar = largest_gap(move, s)
    rng, w = s.rng, s.work
    p = rand_range(rng, 1, nparticles(s))
    j = rand_range(rng, 1, s.M)
    g = rand_range(rng, 1, mbar)
    old = gather_chain!(w.old_a, s, p, j, g)
    logρ = free_log_propagator(s, view(old, :, 1), view(old, :, g + 1), g * s.τ)
    # inverse of the close ratio: removed beads and links leave the weight
    lr = -log_close_weight(s, move, mbar, g, logρ) + s.τ * cached_potential(s, p, j, 2:g) +
        force_change_removed(s, p, j, 2:g)
    return OpenCloseData(OpenCloseUpdate.Open, p, j, g, mbar), ((WORM_PAIR_REMOVED, p, j, g, 0), (lr,))
end

# The open worm owns its largest gap m̄, which also enters C; g ≤ m̄ holds by construction.
function stage_close!(move::OpenClose, s::System)
    p, j, g, mbar = worm_state(s)
    w = s.work
    ends = gather_chain!(w.old_a, s, p, j, g)   # columns 1 and g+1: head and tail
    new = propose_bridge!(s, w.bridge_a, view(ends, :, 1), view(ends, :, g + 1), g)
    logρ = free_log_propagator(s, view(new, :, 1), view(new, :, g + 1), g * s.τ)
    lr = log_close_weight(s, move, mbar, g, logρ) + new_potential!(w.pot_a, s, new, j, 2:g) +
        force_change_placed(s, new, p, j, 2:g)
    nn = stage_window_pairs!(s, new, j, g)
    return OpenCloseData(OpenCloseUpdate.Close, p, j, g, mbar), ((WORM_PAIR_PLACED, p, j, g, nn), (lr,))
end

"""
Density q on the box from which Insert draws the tail of a new worldline. Remove evaluates
the same q at the tail of the worldline it deletes, so q must be exact to sample and to
evaluate (docs/derivations.md §12.8). `tail_density` chooses it from the potential type.
"""
abstract type TailDensity end

"""Uniform in the box, q(x) = L^{-d}: for a potential that says nothing about where the particles are."""
struct UniformTail <: TailDensity end

"""
Gaussian of standard deviation σ in every coordinate about the origin, wrapped into the box:
q(x) = Π_a (2πσ²)^{-1/2} Σ_n e^{-(x_a + nL)²/2σ²}, sampled exactly by wrapping a normal draw.
"""
struct GaussianTail <: TailDensity
    σ::Float64
end

"""
Tail density of Insert in a system with the potential `V`. Uniform unless the potential type
knows its thermal cloud. In the harmonic trap it is the Gaussian of the one-particle cloud
(`cloud_size`), at most a box wide: for k ≤ 0 the cloud is infinite and the wrapped Gaussian
of width L is uniform to a relative 2e^{-2π²} per coordinate, its image sum still exact.
"""
tail_density(::AbstractPotential, ::System) = UniformTail()
tail_density(V::HarmonicTrap, s::System) = GaussianTail(min(cloud_size(V, s.λ, s.β), box_side(s.cell)))

"""Draw a tail position `x` from the density `q` on the box of side `L`."""
function draw_tail!(rng::AbstractRNG, x::AbstractVector{Float64}, ::UniformTail, L::Float64)
    for d in eachindex(x)
        x[d] = wrap(L * (uniform(rng) - 0.5), L)
    end
    return x
end

function draw_tail!(rng::AbstractRNG, x::AbstractVector{Float64}, q::GaussianTail, L::Float64)
    for d in eachindex(x)
        x[d] = wrap(q.σ * normal(rng), L)
    end
    return x
end

"""ln q(x) at a position `x` of the box of side `L`."""
log_tail_density(::UniformTail, x::AbstractVector{Float64}, L::Float64) = -length(x) * log(L)

# The images of each coordinate of the box point x carry the weight of the Gaussian on the
# whole line that wrapping folds onto x; σ ≤ L keeps them within the summed range.
function log_tail_density(q::GaussianTail, x::AbstractVector{Float64}, L::Float64)
    c = 1 / (2 * q.σ^2)
    rr, images = 0.0, 1.0
    for d in eachindex(x)
        rr += x[d]^2
        images *= 1 + image_weight(x[d], L, c)
    end
    return -0.5 * length(x) * log(2π * q.σ^2) - c * rr + log(images)
end

"""
ln[e^{βμ} C(n) M m̄ / q(x)] for a G sector of n stored worldlines whose tail `x` was drawn
from the density `q`: the insert acceptance factor before the potential and pair terms of
the new worldline, and minus the remove one (docs/derivations.md §12.8).
"""
log_insert_weight(s::System, move::OpenClose, mbar::Int, μ::Float64, n::Int, q::TailDensity, x::AbstractVector{Float64}) =
    s.β * μ + log_sector_constant(move, s, mbar, n) + log(s.M * mbar) - log_tail_density(q, x, box_side(s.cell))

# Insert (Z, N → G, N + 1): a worldline of its own with gap g uniform in 1..m̄, its tail x on
# a uniform slice drawn from the tail density q of the potential, and its M - g links a free
# walk from there. With the walk density cancelling the kinetic weight of the new links,
#     A = min(1, e^{βμ} C(N + 1) M m̄ / q(x) · e^{-τ ΣV_new + Σu_new}),
# which for the uniform q = L^{-d} carries L^d.
function stage_insert!(move::OpenClose, s::System, ensemble::GrandCanonical)
    # the sampled ensemble ends at the capacity
    nparticles(s) < capacity(s) || return OpenCloseData(OpenCloseUpdate.Insert, 0, 0, 0, 0), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    mbar = largest_gap(move, s)
    rng, w = s.rng, s.work
    jt = rand_range(rng, 1, s.M)
    g = rand_range(rng, 1, mbar)
    links = s.M - g
    walk = view(w.bridge_a, :, 1:(links + 1))
    q = tail_density(s.potential, s)
    tail = draw_tail!(rng, view(walk, :, 1), q, box_side(s.cell))
    free_walk!(rng, walk, s.cell, s.τ, s.λ)
    lr = log_insert_weight(s, move, mbar, chemical_potential(ensemble), nparticles(s) + 1, q, tail) +
        new_potential!(w.pot_a, s, w.bridge_a, jt, 1:(links + 1)) +
        force_change_inserted(s, w.bridge_a, jt, 1:(links + 1))
    nn = stage_window_pairs!(s, w.bridge_a, jt, links)
    return OpenCloseData(OpenCloseUpdate.Insert, 0, jt, g, mbar), ((WORM_PAIR_NEW_WORLDLINE, 0, jt, links, nn), (lr,))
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
function stage_remove!(move::OpenClose, s::System, ensemble::GrandCanonical)
    p, j, g, mbar = worm_state(s)
    # the open worldline spans other particles; bounds: p ∈ 1:N from worm_state
    @inbounds s.next[p] == p || return OpenCloseData(OpenCloseUpdate.Remove, p, j, g, mbar), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    links = s.M - g
    jt = mod1(j + g, s.M)
    tail = view(s.r, :, jt, p)
    lr = -log_insert_weight(s, move, mbar, chemical_potential(ensemble), nparticles(s), tail_density(s.potential, s), tail) +
        s.τ * cached_potential(s, p, jt, 1:(links + 1)) +
        force_change_removed(s, p, jt, 1:s.M)
    return OpenCloseData(OpenCloseUpdate.Remove, p, j, g, mbar), ((WORM_PAIR_REMOVED, p, jt, links, 0), (lr,))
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

@inline function stage_advance_recede!(move::AdvanceRecede, s::System, ::Canonical)
    rng = s.rng
    K = min(move.slices, worm_state(s).limit - 1)
    # a worm of one link can neither grow nor shrink
    K >= 1 || return WormStepData(WormStep.AdvanceHead), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    at_head, advance = rand(rng, Bool), rand(rng, Bool)
    return stage_step_worm!(s, at_head, advance, rand_range(rng, 1, K))
end

# Grand canonical: the step is k ∈ 1..K or a whole worldline, each with probability
# 1/(K + 1), which K depends on through m̄ only (docs/derivations.md §12.10).
@inline function stage_advance_recede!(move::AdvanceRecede, s::System, ensemble::GrandCanonical)
    rng = s.rng
    K = min(move.slices, worm_state(s).limit - 1)
    K >= 0 || return WormStepData(WormStep.AdvanceHead), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    at_head, advance = rand(rng, Bool), rand(rng, Bool)
    k = rand_range(rng, 1, K + 1)
    k <= K && return stage_step_worm!(s, at_head, advance, k)
    return advance ? stage_advance_worldline!(s, ensemble, at_head) : stage_recede_worldline!(s, ensemble, at_head)
end

@inline function stage_step_worm!(s::System, at_head::Bool, advance::Bool, k::Int)
    if at_head
        return advance ? stage_advance_worm!(s, k) : stage_recede_worm!(s, k)
    else
        return advance ? stage_advance_tail!(s, k) : stage_recede_tail!(s, k)
    end
end

function propose!(move::AdvanceRecede, s::System, ctx::Lanes)
    empty_data = WormStepData(WormStep.AdvanceHead)
    worm_open(s) || return refused(ctx, s, empty_data)
    data, staged = once(ctx, (empty_data, ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,)))) do
        stage_advance_recede!(move, s, s.ensemble)
    end
    (kind, p, j, m, nnear), (logratio,) = interacting(s.interaction) ? share(ctx, staged) : staged
    kind == WORM_PAIR_REFUSED && return refused(ctx, s, data)
    logratio += worm_window_pairs(ctx, s, kind, p, j, m, nnear)
    return Plan(ctx, s, data, logratio)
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
function stage_advance_worldline!(s::System, ensemble::GrandCanonical, at_head::Bool)
    update = at_head ? WormStep.AdvanceHeadWorldline : WormStep.AdvanceTailWorldline
    n = nparticles(s)
    # the sampled ensemble ends at the capacity
    n < capacity(s) || return WormStepData(update), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    M, w = s.M, s.work
    a, σ = worldline_start(s, at_head)
    # in chain order: the head and the M new beads after it, or the M new beads and the old tail
    walk = view(w.old_a, :, 1:(M + 1))
    pe, je = at_head ? (a, σ - 1) : chain_bead(s, a, σ)
    # bounds: d ∈ 1:s.dim on walk and s.r, (pe, je) ∈ 1:N × 1:M
    @inbounds for d in 1:s.dim
        walk[d, 1] = s.r[d, je, pe]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    # bounds: i ∈ 1:(M + 1), d ∈ 1:s.dim on bridge_a and walk
    @inbounds for i in 1:(M + 1), d in 1:s.dim
        w.bridge_a[d, i] = walk[d, at_head ? i : M + 2 - i]
    end
    new, j0 = at_head ? (2:(M + 1), σ - 1) : (1:M, σ)
    j_pair = mod1(j0, M)
    lr = s.β * chemical_potential(ensemble) + log(n / (n + 1)) +
        new_potential!(w.pot_a, s, w.bridge_a, j0, new) +
        force_change_inserted(s, w.bridge_a, j0, new)
    nn = stage_window_pairs!(s, w.bridge_a, j_pair, M)
    return WormStepData(update, a, σ, 0, 0, 0, 0), ((WORM_PAIR_NEW_WORLDLINE, 0, j_pair, M, nn), (lr,))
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
function stage_recede_worldline!(s::System, ensemble::GrandCanonical, at_head::Bool)
    p = worm_state(s).head
    update = at_head ? WormStep.RecedeHeadWorldline : WormStep.RecedeTailWorldline
    # bounds: p ∈ 1:N from worm_state
    @inbounds s.next[p] == p && return WormStepData(update), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    n = nparticles(s)
    if at_head
        # the new head is M links before the old one, on the same slice of the predecessor
        a, σ = predecessor(s, p), worm_state(s).slice + 1
    else
        a, σ = worldline_start(s, false)
    end
    p0, j0 = chain_bead(s, a, at_head ? σ - 1 : σ)   # first removed link
    lr = -s.β * chemical_potential(ensemble) + log(n / (n - 1)) +
        s.τ * cached_potential(s, a, σ, 1:s.M) +
        force_change_removed(s, a, σ, 1:s.M)
    return WormStepData(update, a, σ, 0, 0, 0, 0), ((WORM_PAIR_REMOVED, p0, j0, s.M, 0), (lr,))
end

@inline function commit_recede_worldline!(s::System, a::Int, σ::Int, at_head::Bool)
    excise_worldline!(s, a, σ)
    at_head && clear_links!(s, worm_state(s).head, worm_state(s).slice, 1)   # the link out of the new head
    return nothing
end

function stage_advance_worm!(s::System, k::Int)
    p, j, g = worm_state(s)
    k < g || return WormStepData(WormStep.AdvanceHead), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    w = s.work
    walk = view(w.bridge_a, :, 1:(k + 1))
    # bounds: d ∈ 1:s.dim on walk and s.r, (p, j) ∈ 1:N × 1:M from worm_state
    @inbounds for d in 1:s.dim
        walk[d, 1] = s.r[d, j, p]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    lr = new_potential!(w.pot_a, s, w.bridge_a, j, 2:(k + 1)) +
        force_change_placed(s, w.bridge_a, p, j, 2:(k + 1))
    nn = stage_window_pairs!(s, w.bridge_a, j, k)
    return WormStepData(WormStep.AdvanceHead, p, j, 0, 0, k, g), ((WORM_PAIR_PLACED, p, j, k, nn), (lr,))
end

@inline function commit_advance_worm!(s::System, p::Int, j::Int, k::Int, g::Int)
    w = s.work
    write_chain!(s, w.bridge_a, w.pot_a, p, j, k + 1)
    p′, j′ = chain_bead(s, p, j + k)
    set_worm!(s, p′, j′, g - k)
    commit_pairs!(s, p, j, k, 1, 0, 0, 1)
    return nothing
end

function stage_recede_worm!(s::System, k::Int)
    p, j, g, limit = worm_state(s)
    g + k <= limit || return WormStepData(WormStep.RecedeHead), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    # new head: k beads back along the chain, on the predecessor of p past slice 1
    p′, j′ = j > k ? (p, j - k) : (predecessor(s, p), j - k + s.M)
    lr = s.τ * cached_potential(s, p′, j′, 2:(k + 1)) + force_change_removed(s, p′, j′, 2:(k + 1))
    return WormStepData(WormStep.RecedeHead, p′, j′, 0, 0, k, g), ((WORM_PAIR_REMOVED, p′, j′, k, 0), (lr,))
end

# The tail grows backwards in imaginary time: the k absent beads before it are filled by a
# free walk that starts at the tail, and the head stays where it is.
function stage_advance_tail!(s::System, k::Int)
    p, j, g = worm_state(s)
    k < g || return WormStepData(WormStep.AdvanceTail), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    w = s.work
    walk = view(w.old_a, :, 1:(k + 1))
    pt, jt = chain_bead(s, p, j + g)
    # bounds: d ∈ 1:s.dim on walk and s.r, (pt, jt) ∈ 1:N × 1:M from chain_bead
    @inbounds for d in 1:s.dim
        walk[d, 1] = s.r[d, jt, pt]
    end
    free_walk!(s.rng, walk, s.cell, s.τ, s.λ)
    # in chain order: column 1 is the new tail, column k+1 the old one
    # bounds: i ∈ 1:(k + 1) ≤ M, d ∈ 1:s.dim on bridge_a and walk
    @inbounds for i in 1:(k + 1), d in 1:s.dim
        w.bridge_a[d, i] = walk[d, k + 2 - i]
    end
    p0, j0 = chain_bead(s, p, j + g - k)
    lr = new_potential!(w.pot_a, s, w.bridge_a, j0, 1:k) + force_change_placed(s, w.bridge_a, p0, j0, 1:k)
    nn = stage_window_pairs!(s, w.bridge_a, j0, k)
    return WormStepData(WormStep.AdvanceTail, p, j, p0, j0, k, g), ((WORM_PAIR_PLACED, p0, j0, k, nn), (lr,))
end

@inline function commit_advance_tail!(s::System, p::Int, j::Int, p0::Int, j0::Int, k::Int, g::Int)
    w = s.work
    write_chain!(s, w.bridge_a, w.pot_a, p0, j0, k, 1:k)
    set_worm!(s, p, j, g - k)
    commit_pairs!(s, p0, j0, k, 1, 0, 0, 1)
    return nothing
end

function stage_recede_tail!(s::System, k::Int)
    p, j, g, limit = worm_state(s)
    g + k <= limit || return WormStepData(WormStep.RecedeTail), ((WORM_PAIR_REFUSED, 0, 0, 0, 0), (0.0,))
    pt, jt = chain_bead(s, p, j + g)   # the tail and the k - 1 beads after it leave
    lr = s.τ * cached_potential(s, pt, jt, 1:k) + force_change_removed(s, pt, jt, 1:k)
    return WormStepData(WormStep.RecedeTail, p, j, pt, jt, k, g), ((WORM_PAIR_REMOVED, pt, jt, k, 0), (lr,))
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

function propose!(move::Swap, s::System, ctx::Lanes)
    nparticles(s) >= 2 || return refused(ctx, s, SwapData(0, 0, 0, 0, 0, 0.0))
    w = s.work
    m = clamp(move.slices, 1, s.M - 1)
    p, j, g = worm_state(s)
    jm, t = j + m, m * s.τ
    xh = view(s.r, :, j, p)

    # every particle other than the head's has a present path from slice j to its α (§12.3);
    # the candidates are those whose α lies within R of the head
    R_partner = partner_cutoff(s, t, move.cutoff)
    ncand0 = once(ctx, 0) do
        collect_partner_candidates!(s, xh, jm, t, R_partner, p, 0, 0)
    end
    (ncand,), _ = share(ctx, ((ncand0,), ()))
    ncand == 0 && return refused(ctx, s, SwapData(p, 0, j, m, g, 0.0))

    maxw, total = lane_logsumexp!(ctx, w.logweights, ncand)
    rev = once(ctx, ((0, 0), (0.0,))) do
        d_cand = @inbounds w.cycle[draw_categorical(s.rng, w.logweights, ncand, total)] # bounds: the draw ∈ 1:ncand ⊆ 1:capacity
        # the reverse chooses the old head, whose chain ends on α_d in the new configuration
        xδ, Eα = view(s.r, :, j, d_cand), chain_end(s, d_cand, jm)
        if squared_distance(xδ, Eα, s.cell) <= R_partner * R_partner
            # Σ′ around the new head δ, with the old head in slot 1
            @inbounds w.logweights[1] = free_log_propagator(s, xδ, Eα, t) # bounds: capacity ≥ N ≥ 2
            nc = collect_partner_candidates!(s, xδ, jm, t, R_partner, d_cand, p, 1)
            ((d_cand, nc), (maxw + log(total),))
        else
            ((0, 0), (0.0,))
        end
    end
    (d, ncand′), (logΣ,) = share(ctx, rev)
    d == 0 && return refused(ctx, s, SwapData(p, 0, j, m, g, 0.0))

    logΣ′ = lane_logsumexp(ctx, w.logweights, ncand′)
    log_partners = once(ctx, 0.0) do
        logΣ - logΣ′
    end

    staged = once(ctx, ((0,), (0.0,))) do
        old = gather_chain!(w.old_a, s, d, j, m)
        new = propose_bridge!(s, w.bridge_a, xh, view(old, :, m + 1), m)
        lr = log_partners + interior_potential_change!(w.pot_a, s, new, d, j, m) +
            force_change_placed(s, new, d, j, 2:m)
        nn = 0
        if interacting(s.interaction)
            mark_near!(s, view(old, :, 1), m, new, old)
            bead_terms!(s, new, j, m, 1)
            nn = w.nnear[]
        end
        ((nn,), (lr,))
    end
    if interacting(s.interaction)
        (nnear,), (logratio,) = share(ctx, staged)
        logratio += window_pair_delta(ctx, s, d, j, m, nnear)
    else
        logratio = staged[2][1]
    end

    return Plan(ctx, s, SwapData(p, d, j, m, g, log_partners), logratio)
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
# Default move sets. Thermalisation tunes the sizes, so the starting values only need the
# right order of magnitude: a thermal wavelength and a quarter of the worldline.

default_step(s::System) = clamp(sqrt(2 * s.λ * s.β), 1.0e-3 * (box_side(s.cell) / 2), box_side(s.cell) / 2)
default_window(s::System) = default_window(s.M)

# Largest worm gap: half the worldline in a confining potential, where a worm short of most of
# its worldline spreads beyond the thermal cloud and cannot close, and the whole worldline but
# one link otherwise, which closes faster on the measured lattices (docs/derivations.md §12.4).
default_gap(s::System) = is_confining(s.potential) ? s.M ÷ 2 : s.M - 1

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
    return (Displace(default_step(s)), Reshape(m; weight), Permute(m; weight))
end

"""
    worm_moves(s::System) -> (Displace, Reshape, OpenClose, AdvanceRecede, Swap)

A fresh set for the worm algorithm with sizes and weights taken from `s` as in
[`canonical_moves`](@ref): permutations are sampled by [`Swap`](@ref) in the G sector, which
[`OpenClose`](@ref) enters and leaves. The largest gap of the worm is half the worldline in a
[`is_confining`](@ref PathIntegralMonteCarlo.is_confining) potential and M - 1 links otherwise.
"""
function worm_moves(s::System)
    m, weight = default_window(s), local_weight(s)
    return (
        Displace(default_step(s)), Reshape(m; weight), OpenClose(default_gap(s); weight),
        AdvanceRecede(m; weight), Swap(m; weight),
    )
end

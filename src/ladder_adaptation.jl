# The statistics, the diagnostics and the schedule adaptation that every tempering ladder shares
# (Syed et al., J. R. Stat. Soc. B 84, 321 (2022), arXiv:1905.02939; docs/derivations.md §21;
# docs/architecture/decisions/0143-adaptive-tempering.md). The host ladder (`Tempering`) and the
# batched device ladder (`TemperingBatch`) record their swaps through `record_swap!`, read the same
# diagnostics, and adapt through the same `thermalise_adapting!` and `adapt_ladder!`. What differs is
# only how a rung is rebuilt at a new coordinate (`rebuilt_rungs`) and how a stage of local moves and
# swaps runs. Nothing here knows which coordinate of the Hamiltonian the ladder runs along.

"""
A tempering ladder: [`Tempering`](@ref) or [`TemperingBatch`](@ref). The diagnostics
[`swap_rates`](@ref), [`rejection_rates`](@ref), [`communication_barrier`](@ref), [`round_trips`](@ref),
[`round_trip_rate`](@ref), [`replica_round_trips`](@ref) and [`ladder_points`](@ref) are defined for it.
"""
abstract type AbstractLadder end

# ---------------------------------------------------------------------------------------------
# Statistics of the swaps of one ladder, or of L ladders side by side, since construction or the last
# move of the points. Column l of every matrix belongs to ladder l; K rungs, K - 1 adjacent pairs.
struct SwapStatistics{I <: AbstractMatrix{Int}, P <: AbstractMatrix{Float64}}
    attempts::I       # (K - 1) × L: swaps proposed on each adjacent pair
    accepts::I        # (K - 1) × L: swaps accepted
    probability::P    # (K - 1) × L: Σ min(1, e^Δ) over the attempts
    direction::I      # K × L: label of the configuration on each rung, +1 up from rung 1, -1 down from rung K, 0 unlabelled
    walker::I         # K × L: which configuration sits on each rung
    trips::I          # K × L: completed round trips 1 -> K -> 1 of each configuration
end

function SwapStatistics(K::Int, L::Int)
    st = SwapStatistics(
        zeros(Int, K - 1, L), zeros(Int, K - 1, L), zeros(Float64, K - 1, L),
        zeros(Int, K, L), zeros(Int, K, L), zeros(Int, K, L),
    )
    return reset_statistics!(st)
end

Base.copy(st::SwapStatistics) = SwapStatistics(copy(st.attempts), copy(st.accepts), copy(st.probability), copy(st.direction), copy(st.walker), copy(st.trips))

function Base.copyto!(dst::SwapStatistics, src::SwapStatistics)
    copyto!(dst.attempts, src.attempts)
    copyto!(dst.accepts, src.accepts)
    copyto!(dst.probability, src.probability)
    copyto!(dst.direction, src.direction)
    copyto!(dst.walker, src.walker)
    copyto!(dst.trips, src.trips)
    return dst
end

# Zero the counts and restart the labels, the configurations being named by the rung they occupy:
# the statistics describe the ladder as it is now. A configuration in the middle of a trip when the
# points move is not credited with the trip on the new ladder.
function reset_statistics!(st::SwapStatistics)
    fill!(st.attempts, 0)
    fill!(st.accepts, 0)
    fill!(st.probability, 0.0)
    fill!(st.trips, 0)
    fill!(st.direction, 0)
    st.direction[1, :] .= 1
    for l in axes(st.walker, 2), k in axes(st.walker, 1)
        st.walker[k, l] = k
    end
    return st
end

# The probability min(1, e^Δ) with which a swap of log ratio Δ is accepted.
@inline acceptance_probability(Δ::Float64) = Δ >= 0 ? 1.0 : exp(Δ)

# The one record of a swap proposed on pair (k, k + 1) of ladder l, with acceptance probability
# `probability`: the attempt, and for an accepted swap the exchange of the labels and of the
# configurations' names, and the round trip of a configuration that reaches rung 1 on its way down.
# Disjoint pairs of a DEO round touch disjoint entries, so the device kernels call it without atomics.
@inline function record_swap!(st::SwapStatistics, l::Int, k::Int, probability::Float64, accepted::Bool)
    st.attempts[k, l] += 1
    st.probability[k, l] += probability
    accepted || return nothing
    st.accepts[k, l] += 1
    K = size(st.direction, 1)
    d1, d2 = st.direction[k, l], st.direction[k + 1, l]
    w1, w2 = st.walker[k, l], st.walker[k + 1, l]
    st.direction[k, l], st.direction[k + 1, l] = d2, d1
    st.walker[k, l], st.walker[k + 1, l] = w2, w1
    if k == 1
        d2 == -1 && (st.trips[w2, l] += 1)
        st.direction[1, l] = 1
    end
    if k + 1 == K && d1 == 1
        st.direction[K, l] = -1
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Diagnostics, pooled over the ladders of a batch. `swap_statistics(o)` and `swap_rounds(o)` are the
# two accessors a ladder type provides.

pooled(m::AbstractMatrix) = vec(sum(m; dims = 2))

"""
    swap_rounds(ladder) -> Int

The number of swap rounds the diagnostics of `ladder` cover: since construction, or since the last
move of the points of an adapted ladder.
"""
swap_rounds(o::AbstractLadder) = o.rounds

"""
    swap_attempts(ladder) -> Vector{Int}

The swaps proposed on each of the `K - 1` adjacent pairs (pooled over the ladders of a batch), over
the same period as [`swap_rounds`](@ref). A DEO round proposes the pairs of one parity.
"""
swap_attempts(o::AbstractLadder) = pooled(o.stats.attempts)

"""
    swap_rates(ladder) -> Vector{Float64}

Fraction of the proposed swaps that were accepted on each of the `K - 1` adjacent pairs (pooled
over the ladders of a batch), since construction or since the last move of the points of an adapted
ladder, or `0.0` for a pair with no attempts yet.
"""
function swap_rates(o::AbstractLadder)
    attempts, accepts = pooled(o.stats.attempts), pooled(o.stats.accepts)
    return [attempts[i] == 0 ? 0.0 : accepts[i] / attempts[i] for i in eachindex(attempts)]
end

"""
    rejection_rates(ladder) -> Vector{Float64}

Mean rejection probability `1 - E[min(1, e^Δ)]` of the `K - 1` adjacent pairs (pooled over the
ladders of a batch): the average of the Metropolis acceptance probability over the swap attempts of
the ladder as it is now (Syed et al., J. R. Stat. Soc. B 84, 321 (2022)). Its variance is lower than
that of `1 - swap_rates(ladder)`, which counts the accepted swaps. Throws an `ArgumentError` for a
pair that has had no attempt.
"""
function rejection_rates(o::AbstractLadder)
    probability, attempts = pooled(o.stats.probability), pooled(o.stats.attempts)
    r = similar(probability)
    for i in eachindex(r)
        attempts[i] > 0 || throw(ArgumentError("pair $i has had no swap attempt: run more swap rounds"))
        r[i] = 1 - probability[i] / attempts[i]
    end
    return r
end

"""
    communication_barrier(ladder) -> Float64

The estimate `Λ = Σ_i r_i` of the global communication barrier of the ladder, the sum of its
[`rejection_rates`](@ref). A ladder of equal rejection rates minimises it for a given number of
replicas. The round trip rate of the DEO schedule is `1 / (2 + 2Λ)` for many replicas when the
rung at one end draws independent samples between swap rounds
([`predicted_round_trip_rate`](@ref)).
"""
communication_barrier(o::AbstractLadder) = sum(rejection_rates(o))

"""
    predicted_round_trip_rate(ladder) -> Float64

The DEO round trip rate `1 / (2 + 2 Σ_i r_i / (1 - r_i))` per swap round (and ladder) implied by the
measured [`rejection_rates`](@ref) (Syed et al., arXiv:1905.02939, Prop. 2). It holds when local
exploration decorrelates fully between swap rounds; where it does not, the measured
[`round_trip_rate`](@ref) falls short of it.
"""
function predicted_round_trip_rate(o::AbstractLadder)
    s = 0.0
    for r in rejection_rates(o)
        s += r / (1 - r)
    end
    return 1 / (2 + 2s)
end

"""
    round_trips(ladder) -> Int

Number of completed `1 -> K -> 1` round trips of configurations across the ladder (summed over the
ladders of a batch), over the period of [`swap_rounds`](@ref).
"""
round_trips(o::AbstractLadder) = sum(o.stats.trips)

"""
    round_trip_rate(ladder) -> Float64

Round trips per swap round (and ladder), `round_trips(ladder) / (swap_rounds * ladders)`, over the
period of [`swap_rounds`](@ref); `0.0` before the first swap round.
"""
round_trip_rate(o::AbstractLadder) = swap_rounds(o) == 0 ? 0.0 : round_trips(o) / (swap_rounds(o) * size(o.stats.trips, 2))

"""
    replica_round_trips(ladder)

Completed round trips of each configuration that travels the ladder, over the period of
[`swap_rounds`](@ref). Configuration `w` is the one that sat on rung `w` when the period began. A
`Tempering` returns the `K` counts as a vector, a [`TemperingBatch`](@ref) a `K × ladders` matrix. A
ladder with a bottleneck leaves some entries at zero.
"""
replica_round_trips(o::AbstractLadder) = copy(o.stats.trips)

# ---------------------------------------------------------------------------------------------
# The schedule

"""
    adapted_ladder(points, rejection) -> Vector{Float64}

The ladder `x_1, ..., x_K` moved so that the rejection rates of its adjacent pairs become equal,
given the measured `rejection` rates `r_1, ..., r_{K-1}` of the pairs `(x_i, x_{i+1})`
(docs/derivations.md §21). The cumulative barrier `Λ_k = Σ_{i<k} r_i` is interpolated linearly
through the points `(Λ_k, x_k)`, and the new points are the values `x(kΛ_K/(K - 1))` of the inverse
cumulative barrier at equal steps of it (Syed et al., arXiv:1905.02939, Algorithm 2). The end
points stay and the order of the points is kept, so the map is the same for an increasing and a
decreasing ladder. The interpolation is linear in the coordinate that is passed: a ladder in β and
the same ladder passed as log β give different iterates with the same fixed point, the ladder of
equal rejection rates. `points` must be finite and strictly monotone and `rejection` in `[0, 1]`;
otherwise an `ArgumentError`.
"""
function adapted_ladder(points::AbstractVector{Float64}, rejection::AbstractVector{Float64})
    K = length(points)
    K >= 2 || throw(ArgumentError("a ladder needs at least 2 points, got $K"))
    check_points(points)
    length(rejection) == K - 1 || throw(ArgumentError("need $(K - 1) rejection rates for $K rungs, got $(length(rejection))"))
    all(r -> 0 <= r <= 1, rejection) || throw(ArgumentError("rejection rates must lie in [0, 1]"))
    Λ = zeros(K)
    for i in 1:(K - 1)
        Λ[i + 1] = Λ[i] + rejection[i]
    end
    new = copy(points)
    Λ[end] > 0 || return new
    seg = 1
    for k in 2:(K - 1)
        target = (k - 1) * Λ[end] / (K - 1)
        while seg < K - 1 && Λ[seg + 1] < target
            seg += 1
        end
        # Λ[seg] <= target <= Λ[seg + 1]; a segment of zero rejection holds no target strictly
        # inside it, so the division below is by a positive width.
        width = Λ[seg + 1] - Λ[seg]
        w = width > 0 ? (target - Λ[seg]) / width : 0.0
        new[k] = points[seg] + w * (points[seg + 1] - points[seg])
    end
    return new
end

function check_points(points::AbstractVector{Float64})
    all(isfinite, points) || throw(ArgumentError("the ladder coordinates must be finite"))
    (issorted(points; lt = <) || issorted(points; lt = >)) && allunique(points) ||
        throw(ArgumentError("the ladder coordinates must be strictly monotone"))
    return nothing
end

# What a rebuilt rung keeps of the rung it replaces, the same rule on every ladder: the
# configuration (with its caches rebuilt under the new Hamiltonian by `copy_configuration!`), the
# state of the generator and the sampling interval. The tuned move sizes belong to the ladder's
# move tuples, which a rebuild does not touch.
function carry_over!(new::System, old::System)
    copy_configuration!(new, old)
    set_rng_state!(new, old.rng.s0, old.rng.s1, old.rng.s2, old.rng.s3, old.rng.s4)
    set_state_interval!(new.state, state_interval(old.state))
    return new
end

# `adapt` stages of doubling length fill half of the swap rounds; each ends by moving the points,
# and the other half runs on the final ladder, so the statistics left in the ladder are those of the
# ladder that `measure!` freezes. Stage lengths are in whole swap rounds.
function adaptation_stages(steps::Int, swap_every::Int, adapt::Int)
    rounds = steps ÷ swap_every
    base = (rounds ÷ 2) ÷ (2^adapt - 1)
    base >= 2 || throw(ArgumentError("steps = $steps leaves fewer than 2 swap rounds in the first adaptation stage: use at least $(4 * (2^adapt - 1) * swap_every) steps for adapt = $adapt"))
    return [base * 2^(k - 1) * swap_every for k in 1:adapt]
end

# The one stage loop of both ladders: `run_stage(n)` runs `n` steps of local moves and swaps with step
# tuning on (the ladder's own thermalisation), and `adapt_ladder!` follows each of the first `adapt`.
function thermalise_adapting!(run_stage::F, o::AbstractLadder, steps::Int, swap_every::Int, adapt::Int) where {F}
    check_adaptable(o)
    stages = adaptation_stages(steps, swap_every, adapt)
    for stage in stages
        run_stage(stage)
        adapt_ladder!(o)
    end
    return run_stage(steps - sum(stages))
end

"""
    adapt_ladder!(ladder)

Move the interior points of `ladder` to the ladder of equal rejection rates measured since the last
move ([`adapted_ladder`](@ref) of its [`rejection_rates`](@ref)), rebuild the rungs at the new
coordinates, and restart the statistics of [`swap_rounds`](@ref). A rebuilt rung keeps the
configuration, the generator state and the sampling interval of the rung it replaces, and the
ladder's tuned move sizes. All rungs are built and checked before any is installed, so a failure
leaves the ladder as it was. This is the step that `thermalise!(ladder; adapt)` takes after each of
its stages; it throws an `ArgumentError` for a ladder without coordinates and after
[`measure!`](@ref) has run, because the points are frozen for a measurement
(docs/derivations.md §21).
"""
function adapt_ladder!(o::AbstractLadder)
    check_adaptable(o)
    points = ladder_points(o)
    new = adapted_ladder(points, rejection_rates(o))
    rungs = rebuilt_rungs(o, new)
    install_rungs!(o, rungs, new)
    reset_statistics!(o.stats)
    o.rounds = 0
    return nothing
end

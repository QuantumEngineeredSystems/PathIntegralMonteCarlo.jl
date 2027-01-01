# Second Renyi entanglement entropy S_2(A) = -ln Tr(ρ_A^2) by the swap of two replicas
# (Herdman, Inglis, Roy, Melko and Del Maestro, PRL 113, 187201 / PRE 90, 013308 (2014);
# docs/derivations.md §58; docs/architecture/decisions/0185-renyi-entanglement-entropy-replica-swap.md).

# ---------------------------------------------------------------------------------------------
# Spatial regions and subsystem partitions

"""
    in_region(region::AbstractSpatialRegion, x::AbstractVector{Float64}, cell::Box) -> Bool

Return whether position `x` lies inside `region` within simulation cell `cell`. Implement it for an
[`AbstractSpatialRegion`](@ref PathIntegralMonteCarlo.AbstractSpatialRegion) of your own.
"""
function in_region end

"""
    HalfSpace(axis = 1; position = 0.0, above = true)

Half-space `{x : x[axis] >= position}`, or `{x : x[axis] < position}` with `above = false`, along `axis` in `1:3`,
for use with [`SpatialPartition`](@ref). An edge outside `[-L/2, L/2)` on a periodic axis is refused.
"""
struct HalfSpace <: AbstractSpatialRegion
    axis::Int
    position::Float64
    above::Bool
    function HalfSpace(axis::Integer = 1; position::Real = 0.0, above::Bool = true)
        1 <= axis <= 3 || throw(ArgumentError("HalfSpace axis must be in 1:3, got $axis"))
        isfinite(position) || throw(ArgumentError("HalfSpace position must be finite, got $position"))
        return new(axis, position, above)
    end
end

@inline in_region(r::HalfSpace, x::AbstractVector{Float64}, ::Box) = r.above == (x[r.axis] >= r.position)

"""
    BoxRegion(lower, upper)

Axis-aligned rectangular region `lower[d] <= x[d] < upper[d]` for `d = 1:dim` (`1 <= dim <= 3`),
for use with [`SpatialPartition`](@ref). Throws an `ArgumentError` unless the edges are finite with
`lower[d] < upper[d]`. Edges outside `[-L/2, L/2]` on a periodic axis are refused.
"""
struct BoxRegion <: AbstractSpatialRegion
    dim::Int
    lower::NTuple{3, Float64}
    upper::NTuple{3, Float64}
    function BoxRegion(lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real})
        d = length(lower)
        1 <= d <= 3 || throw(ArgumentError("BoxRegion dimension must be in 1:3, got $d"))
        length(upper) == d || throw(ArgumentError("BoxRegion lower and upper must have the same length, got $d and $(length(upper))"))
        lo = ntuple(i -> i <= d ? Float64(lower[i]) : -Inf, Val(3))
        hi = ntuple(i -> i <= d ? Float64(upper[i]) : Inf, Val(3))
        for i in 1:d
            isfinite(lo[i]) && isfinite(hi[i]) && lo[i] < hi[i] ||
                throw(ArgumentError("BoxRegion requires finite lower[i] < upper[i] on axis $i, got [$(lo[i]), $(hi[i]))"))
        end
        return new(d, lo, hi)
    end
end

@inline in_region(r::BoxRegion, x::AbstractVector{Float64}, ::Box) = all(d -> r.lower[d] <= x[d] < r.upper[d], 1:r.dim)
@inline function in_region(sh::Shell, x::AbstractVector{Float64}, cell::Box)
    r2 = squared_distance(x, sh.centre, cell)
    return sh.rmin * sh.rmin <= r2 < sh.rmax * sh.rmax
end

# These throw or return true. Beads are stored in [-L/2, L/2) on a periodic axis, so an edge beyond the cell would cut the region off there.
check_edge(x::Float64, cell::Box, d::Int) =
    2 * abs(x) <= box_length(cell, d) ||
    throw(ArgumentError("a region edge at $x lies outside the periodic cell [-L/2, L/2) of axis $d, L = $(box_length(cell, d))"))
check_region_dimension(fits::Bool, cell::Box) =
    fits || throw(ArgumentError("the region does not fit a system of dimension $(cell.dim)"))
check_region(r::HalfSpace, cell::Box) = check_region_dimension(r.axis <= cell.dim, cell) && check_edge(r.position, cell, r.axis)
check_region(r::BoxRegion, cell::Box) = check_region_dimension(r.dim == cell.dim, cell) &&
    all(d -> check_edge(r.lower[d], cell, d) && check_edge(r.upper[d], cell, d), 1:r.dim)
check_region(sh::Shell, cell::Box) = check_region_dimension(length(sh.centre) == cell.dim, cell)
check_region(::AbstractSpatialRegion, ::Box) = true

"""
    AbstractPartition

The subsystem `A` of [`SwapEstimator`](@ref) and [`RenyiSwap`](@ref): a [`ParticlePartition`](@ref) or a
[`SpatialPartition`](@ref).
"""
abstract type AbstractPartition end

"""
    ParticlePartition(n)

Particle-index bipartition placing particles `1:n` in subsystem `A` and `(n + 1):N` in
complement `B`. `n == 0` is the empty subsystem (`S_2 = 0`); `n == N` on [`PeriodicTime`](@ref)
measures the finite-temperature thermal second Renyi entropy `S_2(all, β) = -ln(Z_{2M}(2β) / Z_M(β)^2)`.
"""
struct ParticlePartition <: AbstractPartition
    count::Int
    function ParticlePartition(n::Integer)
        n >= 0 || throw(ArgumentError("ParticlePartition count must be non-negative, got $n"))
        return new(Int(n))
    end
end

"""
    SpatialPartition(region::AbstractSpatialRegion)

Spatial bipartition with the particles whose bead on the swap slice lies inside `region` in subsystem `A`:
[`HalfSpace`](@ref), [`BoxRegion`](@ref), [`Shell`](@ref), or a custom
[`AbstractSpatialRegion`](@ref PathIntegralMonteCarlo.AbstractSpatialRegion).
"""
struct SpatialPartition{R <: AbstractSpatialRegion} <: AbstractPartition
    region::R
end

Base.:(==)(a::SpatialPartition, b::SpatialPartition) = a.region == b.region
Base.hash(a::SpatialPartition, h::UInt) = hash(a.region, hash(SpatialPartition, h))

# Whether particle `p`, whose bead on the swap slice is at `x`, is in the subsystem.
@inline in_subsystem(part::ParticlePartition, p::Int, ::AbstractVector{Float64}, ::Box) = p <= part.count
@inline in_subsystem(part::SpatialPartition, ::Int, x::AbstractVector{Float64}, cell::Box) = may_swap(part, x, cell)

# ---------------------------------------------------------------------------------------------
# The two replicas of a swap: refusals, pairing and scratch

# The slices whose beads the swap reads, the swap slice first. On OpenTime they are the right half of
# the worldline, of which only the middle slice matters when the swap leaves the weight unchanged.
function swap_slices(s::System)
    is_open_time(s) || return 1:2
    changes_weight = interacting(s.interaction) || !is_factorisable(s.time.trial)
    return middle_slice(s.M):(changes_weight ? s.M : middle_slice(s.M))
end

@inline is_factorisable(::ConstantTrial) = true
@inline is_factorisable(::GaussianTrial) = true
@inline is_factorisable(::AbstractTrialWavefunction) = false

function check_partition(part::ParticlePartition, s::System)
    fixed_particle_number(s) || throw(ArgumentError("ParticlePartition requires the Canonical ensemble"))
    return part.count <= nparticles(s) || throw(ArgumentError("ParticlePartition count $(part.count) exceeds particle count $(nparticles(s))"))
end
check_partition(part::SpatialPartition, s::System) = check_region(part.region, s.cell)

function check_swap_setup(s::System, part::AbstractPartition)
    if is_open_time(s)
        isodd(s.M) || throw(ArgumentError("the swap on OpenTime needs an odd bead count M, so that both halves project for β/2, got M = $(s.M)"))
        s.action isa Chin && s.M % 4 != 1 &&
            throw(ArgumentError("the swap on OpenTime with Chin needs M = 4k + 1, so that each half is a product of whole Chin steps, got M = $(s.M)"))
    end
    return check_partition(part, s)
end

swap_setup(s::System) = (s.dim, s.M, s.β, s.cell, s.λ, s.action, fixed_particle_number(s), ensemble_μ(s.ensemble))

function check_swap_pair(s1::System, s2::System, part::AbstractPartition)
    swap_setup(s1) == swap_setup(s2) && same_hamiltonian(s1, s2) ||
        throw(ArgumentError("the replicas must share dimension, bead count, box, λ, β, Hamiltonian, action, time boundary and ensemble"))
    fixed_particle_number(s1) && nparticles(s1) != nparticles(s2) &&
        throw(ArgumentError("canonical replicas must have the same particle count, got $(nparticles(s1)) and $(nparticles(s2))"))
    return check_swap_setup(s1, part)
end

check_closed_pair(s1::System, s2::System) =
    sector(s1) == Sector.Z && sector(s2) == Sector.Z || throw(ArgumentError("the swap needs both replicas in Sector.Z"))

check_swap_support(s::System) = has_impenetrable_core(s.interaction) &&
    throw(ArgumentError("an impenetrable core is refused: swapped configurations with an overlap unswapped are never proposed, and Z_A / Z_0 would come out low"))

function check_sampled_pair(s1::System, s2::System, part::AbstractPartition)
    check_swap_pair(s1, s2, part)
    s1.seed != s2.seed || throw(ArgumentError("the two replicas must be independent, but both have the seed $(rng_seed(s1))"))
    return check_swap_support(s1)
end

# The bijection between the swapped particles of the two replicas.
mutable struct SwapPairing
    const partners::NTuple{2, Vector{Int}}   # of each particle of replica 1 and 2 in the other one, 0 if it is not swapped
    const members::Vector{Int}               # the `count` swapped particles of replica 1
    count::Int
end
SwapPairing(cap::Int) = SwapPairing((zeros(Int, cap), zeros(Int, cap)), zeros(Int, cap), 0)

function next_member(part::AbstractPartition, s::System, p::Int)
    js = first(swap_slices(s))
    for q in (p + 1):nparticles(s)
        in_subsystem(part, q, view(s.r, :, js, q), s.cell) && return q
    end
    return 0
end

# Pair the particles of `part` in the order of their labels. Returns whether the replicas hold equally many.
function fill_pairing!(P::SwapPairing, part::AbstractPartition, s1::System, s2::System)
    foreach(v -> fill!(v, 0), P.partners)
    P.count = p = q = 0
    while true
        p, q = next_member(part, s1, p), next_member(part, s2, q)
        (p == 0 || q == 0) && return p == q
        insert_pair!(P, p, q)
    end
    return
end

# Swap particle `p` of replica 1 with particle `q` of replica 2.
function insert_pair!(P::SwapPairing, p::Int, q::Int)
    P.partners[1][p], P.partners[2][q] = q, p
    P.members[P.count += 1] = p
    return nothing
end

# Undo the swap of the pair at `i` in the list of members.
function remove_pair!(P::SwapPairing, i::Int)
    p = P.members[i]
    q = P.partners[1][p]
    P.partners[1][p] = P.partners[2][q] = 0
    P.members[i] = P.members[P.count]
    P.count -= 1
    return nothing
end

# The beads of both replicas on `slices`, the swap slice first, dim × capacity × slice, as they are and as the swap
# leaves them. The swap exchanges the beads of `slices` whole with `halves`, and those of the swap slice as the
# start of its link otherwise (docs/derivations.md §58.1 and §58.2).
struct SwapScratch
    own::NTuple{2, Array{Float64, 3}}
    swapped::NTuple{2, Array{Float64, 3}}
    slices::UnitRange{Int}
    halves::Bool
end
function SwapScratch(s::System, slices::UnitRange{Int} = swap_slices(s), halves::Bool = is_open_time(s))
    beads() = zeros(s.dim, capacity(s), length(slices))
    return SwapScratch((beads(), beads()), (beads(), beads()), slices, halves)
end

# ---------------------------------------------------------------------------------------------
# The log weight ratio of the swap at finite M (docs/derivations.md §58), allocation-free

function load_slices!(x::Array{Float64, 3}, s::System, js::UnitRange{Int})
    for k in eachindex(js), p in 1:nparticles(s), d in 1:s.dim
        x[d, p, k] = s.r[d, js[k], p]
    end
    return nothing
end

function reconnect!(y::Array{Float64, 3}, x::Array{Float64, 3}, x_other::Array{Float64, 3}, partner::Vector{Int}, s::System, halves::Bool)
    for k in axes(x, 3), p in 1:nparticles(s)
        q = halves || k == 1 ? partner[p] : 0
        for d in 1:s.dim
            y[d, p, k] = q > 0 ? x_other[d, q, k] : x[d, p, k]
        end
    end
    return nothing
end

# Σ_p |F_p|² of the beads `x[:, :, k]`, evaluated in the trial slice of `s`
function slice_force_sum!(s::System, x::Array{Float64, 3}, k::Int)
    n = nparticles(s)
    s.work.present[1:n] .= true
    for p in 1:n, d in 1:s.dim
        s.work.trial[d, p] = x[d, p, k]
    end
    n < capacity(s) && (s.work.present[n + 1] = false)
    return trial_force_sum(s)
end

# ln of the weight of the links and slices that the swap changes in one replica, with the beads `y` over that with `x`.
function replica_log_ratio!(s::System, y::Array{Float64, 3}, x::Array{Float64, 3}, partner::Vector{Int}, js::UnitRange{Int}, halves::Bool)
    n, Δ = nparticles(s), 0.0
    for k in 1:(length(js) - 1), p in 1:n
        swapped = partner[p] > 0
        yp, yp′, xp, xp′ = view(y, :, p, k), view(y, :, p, k + 1), view(x, :, p, k), view(x, :, p, k + 1)
        # links that change replica whole cancel between the two
        if swapped && !halves
            Δ += torus_log_propagator(yp, yp′, s.cell, s.λ, s.τ) - torus_log_propagator(xp, xp′, s.cell, s.λ, s.τ)
        end
        interacting(s.interaction) || continue
        for q in (p + 1):n
            other = partner[q] > 0
            (halves ? swapped != other : swapped || other) || continue
            u = pair_link(s, yp, yp′, view(y, :, q, k), view(y, :, q, k + 1), js[k])
            u == -Inf && return -Inf
            Δ += u - pair_link(s, xp, xp′, view(x, :, q, k), view(x, :, q, k + 1), js[k])
        end
    end
    if coupled_forces(s)
        for k in 1:(halves ? length(js) : 1)
            # half of the force term of the swap slice belongs to the link before it, which is not swapped
            w = force_weight(s, js[k]) * (k == 1 ? 0.5 : 1.0)
            w == 0.0 || (Δ -= w * (slice_force_sum!(s, y, k) - slice_force_sum!(s, x, k)))
        end
    end
    return halves ? Δ + swapped_trial_change(s.time, s, y, x) : Δ
end

swapped_trial_change(::PeriodicTime, ::System, ::Array{Float64, 3}, ::Array{Float64, 3}) = 0.0
function swapped_trial_change(time::OpenTime, s::System, y::Array{Float64, 3}, x::Array{Float64, 3})
    is_factorisable(time.trial) && return 0.0
    k, n = size(x, 3), nparticles(s)
    lt = log_trial(time.trial, view(y, :, 1:n, k), s.cell)
    return lt == -Inf ? -Inf : lt - log_trial(time.trial, view(x, :, 1:n, k), s.cell)
end

# The log ratio of the swap `P` for the beads loaded in `sc.own`.
function loaded_log_swap!(sc::SwapScratch, P::SwapPairing, s1::System, s2::System)
    reconnect!(sc.swapped[1], sc.own[1], sc.own[2], P.partners[1], s1, sc.halves)
    reconnect!(sc.swapped[2], sc.own[2], sc.own[1], P.partners[2], s2, sc.halves)
    Δ = replica_log_ratio!(s1, sc.swapped[1], sc.own[1], P.partners[1], sc.slices, sc.halves)
    return Δ == -Inf ? -Inf : Δ + replica_log_ratio!(s2, sc.swapped[2], sc.own[2], P.partners[2], sc.slices, sc.halves)
end

function current_log_swap!(sc::SwapScratch, P::SwapPairing, s1::System, s2::System)
    P.count == 0 && return 0.0
    load_slices!(sc.own[1], s1, sc.slices)
    load_slices!(sc.own[2], s2, sc.slices)
    return loaded_log_swap!(sc, P, s1, s2)
end

"""
    swap_log_weight(s1::System, s2::System, partition::AbstractPartition) -> Float64

Finite-`M` log weight ratio `ln(W_swapped / (W(s1) W(s2)))` for swapping the subsystem `partition` between two closed
replicas of one setup (docs/derivations.md §58). Returns `-Inf` when the particle counts in the region of a
[`SpatialPartition`](@ref) differ at the swap slice, or when the swapped configuration has zero weight.

On [`OpenTime`](@ref) (odd `M`) the right halves of the worldlines change replica, which cancels all kinetic links; on
[`PeriodicTime`](@ref) the start of link `1 -> 2` does, and the closing link `M -> 1` with its permutation stays.

`S_2` converges as τ² under [`Primitive`](@ref) and as τ⁴ under [`Chin`](@ref), whose middle slice on
`OpenTime` must be odd (`M = 4k + 1`). Under [`TakahashiImada`](@ref), fourth order for traces alone, it
converges as τ², since the cut reads the density matrix, except for `ParticlePartition(N)` on
`PeriodicTime`, where the ratio `Z(2β) / Z(β)²` holds traces only and the order is four.
"""
function swap_log_weight(s1::System, s2::System, partition::AbstractPartition)
    check_swap_pair(s1, s2, partition)
    check_closed_pair(s1, s2)
    P = SwapPairing(max(capacity(s1), capacity(s2)))
    fill_pairing!(P, partition, s1, s2) || return -Inf
    larger = capacity(s1) >= capacity(s2) ? s1 : s2
    return current_log_swap!(SwapScratch(larger), P, s1, s2)
end

pair_chain_label(s1::System, s2::System) = ChainLabel(foldl(mix_hash, (s1.seed..., s2.seed...); init = UInt64(0)), hamiltonian_hash(s1))

# S_2 = -ln(purity), with the purity Σ_i `factors[i]` R_i of the ratios R of `acc`. Where leaving out one block or chain
# leaves no sample of one kind, the jackknife has no value there: the error is that of the delta method and
# `plateau` is false.
function entropy_estimate(acc::HistogramAccumulator, factors::Vector{Float64})
    if any(i -> factors[i] > 0 && jackknife_count_supported(acc, i), eachindex(factors)) && jackknife_denom_supported(acc, 1)
        p = jackknife(R -> dot(factors, R), acc)
        S = jackknife(R -> -log(dot(factors, R)), acc)
        return (; S.mean, S.error, purity = p.mean, purity_error = p.error, S.slow_excess, S.chains, S.plateau)
    end
    sum(acc.denominators) > 0 ||
        return (mean = -Inf, error = Inf, purity = Inf, purity_error = Inf, slow_excess = 0.0, chains = 0, plateau = false)
    p = estimate(acc)
    purity = dot(factors, p.mean)
    purity_error = purity > 0 ? sum(f * e for (f, e) in zip(factors, p.error) if f > 0) : Inf
    return (; mean = -log(purity), error = purity_error / purity, purity, purity_error, p.slow_excess, p.chains, plateau = false)
end

"""
    SwapEstimator(s::System, partition::AbstractPartition; stream = 0)

Direct estimator of the second Renyi entanglement entropy `S_2(A) = -ln ⟨SWAP_A⟩` over two independent
replicas `(s1, s2)` of the setup of `s` (docs/derivations.md §58). Each sample is
`exp(swap_log_weight(s1, s2, partition))`, and [`estimate`](@ref) returns `S_2(A)` and the purity `Tr(ρ_A^2)` with
jackknife errors. On [`OpenTime`](@ref) the samples of a product state are 1 without variance. For strong
interactions, large `S_2`, or [`PeriodicTime`](@ref) at small `τ`, where the variance diverges, use [`RenyiSwap`](@ref).

Record samples with [`record_swap!`](@ref PathIntegralMonteCarlo.record_swap!)`(est, s1, s2)` or drive two
independent chains with [`measure!`](@ref)`(s1, moves1, s2, moves2, est; steps, every = 10)`.
"""
struct SwapEstimator{P <: AbstractPartition}
    partition::P
    acc::OwnHistogramAccumulator
    pairing::SwapPairing
    scratch::SwapScratch
end
derived_fields(::Type{<:SwapEstimator}) = (:pairing, :scratch)

function SwapEstimator(s::System, partition::AbstractPartition; stream::Integer = 0)
    check_swap_setup(s, partition)
    check_swap_support(s)
    return SwapEstimator(partition, HistogramAccumulator(1; denominators = 1, stream), SwapPairing(capacity(s)), SwapScratch(s))
end

sample_count(est::SwapEstimator) = length(est.acc)
estimate(est::SwapEstimator) = entropy_estimate(est.acc, [1.0])

function check_estimated_pair(est::SwapEstimator, s1::System, s2::System)
    check_sampled_pair(s1, s2, est.partition)
    dim, cap, _ = size(est.scratch.own[1])
    s1.dim == dim && swap_slices(s1) == est.scratch.slices && max(capacity(s1), capacity(s2)) <= cap ||
        throw(ArgumentError("the SwapEstimator was built for dimension $dim, at most $cap particles, or another bead count or interaction"))
    return nothing
end

function record_swap_unchecked!(est::SwapEstimator, s1::System, s2::System)
    w = fill_pairing!(est.pairing, est.partition, s1, s2) ? exp(current_log_swap!(est.scratch, est.pairing, s1, s2)) : 0.0
    add_numerator!(est.acc, 1, w)
    add_denominator!(est.acc, 1, 1.0)
    end_sample!(est.acc)
    return w
end

"""
    record_swap!(est::SwapEstimator, s1::System, s2::System) -> Float64

Record `exp(swap_log_weight(s1, s2, est.partition))` in `est` and return it, without allocating. Throws an
`ArgumentError` unless `s1` and `s2` are closed, match each other and `est`, and have different seeds.
"""
function record_swap!(est::SwapEstimator, s1::System, s2::System)
    check_estimated_pair(est, s1, s2)
    check_closed_pair(s1, s2)
    return record_swap_unchecked!(est, s1, s2)
end

"""
    measure!(s1::System, moves1::Tuple, s2::System, moves2::Tuple, est::SwapEstimator; steps, every = 10)

Advance two replicas of one setup and different seeds by `steps` moves each, with frozen move sizes, and record `est`
every `every` steps at which both are closed ([`Sector.Z`](@ref Sector)). Returns `nothing`.
"""
function measure!(
        s1::System, moves1::Tuple, s2::System, moves2::Tuple, est::SwapEstimator; steps::Integer, every::Integer = 10,
    )
    steps >= 0 && every >= 1 || throw(ArgumentError("steps must be non-negative and every positive"))
    check_estimated_pair(est, s1, s2)
    c1, c2 = check_measure(s1, moves1, ()), check_measure(s2, moves2, ())
    select_stream!(est.acc, pair_chain_label(s1, s2))
    foreach(fit_cells!, (s1, s2))
    for step in 1:Int(steps)
        advance!(s1, moves1, c1, false)
        advance!(s2, moves2, c2, false)
        step % every == 0 && sector(s1) == Sector.Z && sector(s2) == Sector.Z && record_swap_unchecked!(est, s1, s2)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Sampler of two replicas with any number of swapped pairs (docs/derivations.md §58.3)

# What a run counts beside its samples: the swaps tried and accepted, at m + 1 how often a counted sample with m pairs was
# reached anew from m = 0, and at K + 1 the samples at m = 0.
struct SwapCounts <: SampleStore
    swaps::Vector{Int}
    arrivals::Vector{Int}
    unswapped::Vector{Int}
end
counted(c::SwapCounts) = (c.swaps, c.arrivals, c.unswapped)
empty_like(c::SwapCounts) = SwapCounts(map(zero, counted(c))...)
check_pool(::SwapCounts, ::SwapCounts) = nothing
add_pool!(dest::SwapCounts, src::SwapCounts) = (foreach((sum, count) -> sum .+= count, counted(dest), counted(src)); dest)
write_samples(io::IO, c::SwapCounts) = foreach(counts -> write_array(io, counts), counted(c))
function read_samples!(io::IO, c::SwapCounts)
    all(counts -> all(>=(0), read_array!(io, counts)), counted(c)) && c.swaps[1] >= c.swaps[2] || throw(ArgumentError("the state holds invalid swap counts"))
    return c
end

"""
    RenyiSwap(s::System, moves::Tuple, partition::AbstractPartition; log_weights, seed)
    RenyiSwap(s1::System, s2::System, moves1::Tuple, moves2::Tuple, partition::AbstractPartition; log_weights)

Sampler of the second Renyi entanglement entropy `S_2(A) = -ln Tr(ρ_A²)` in an ensemble of two replicas in which
any number `m` of pairs of particles is swapped, one pair at a time (docs/derivations.md §58.3). The samples with
the whole of `A` swapped over those with `m = 0`, each divided by its weight, give the purity, with finite variance
at any `τ` and smooth interaction. A run for `ParticlePartition(n)` holds `S_2` of every `ParticlePartition(j)`,
`j ≤ n`. The cost grows steeply with the number of particles in the region of a [`SpatialPartition`](@ref), few tens.

The ensemble is [`Canonical`](@ref), the boundary [`OpenTime`](@ref) (odd `M`) or [`PeriodicTime`](@ref), and the
moves are among [`Displace`](@ref), [`Reshape`](@ref), [`EndReshape`](@ref), [`Permute`](@ref) and [`Wind`](@ref).
Interactions with an impenetrable core are refused: swapped configurations without an overlap may have one unswapped.

The first form copies `s` into two replicas whose seeds derive from `seed`, by default that of `s`. The second copies
two replicas of different seeds, with their generators, and their moves. The arguments do not move. `log_weights` is the
table of [`swap_log_weights`](@ref), by default a guess that [`thermalise!`](@ref) tunes.

Drive with [`thermalise!`](@ref)`(rs; steps, swap_every = 1, tune_weights = true)` and
[`measure!`](@ref)`(rs; steps, every = 1, swap_every = 1)`, and read with [`estimate`](@ref). [`save_state`](@ref)
stores the whole sampler, and [`load_state!`](@ref) into one built the same way continues it bit for bit. Runs of the
same weights and partition are combined with [`pool!`](@ref PathIntegralMonteCarlo.pool!).
"""
mutable struct RenyiSwap{S <: System, M <: Tuple, P <: AbstractPartition, R <: Reshape}
    const systems::NTuple{2, S}
    const moves::NTuple{2, M}
    const partition::P
    const window::R                 # the move that writes the windows of the swap moves
    const pairing::SwapPairing
    log_swap::Float64               # log weight ratio of the current swap
    const log_weights::Matrix{Float64}   # ln w(m, K) at [m + 1, K + 1]
    const counts::SwapCounts
    const reached::Vector{Bool}     # at m + 1: whether that happened since the last sample at m = 0
    const acc::OwnHistogramAccumulator   # numerator m + 1 counts the samples with the subsystem of m pairs swapped whole
    const scratch::SwapScratch
end

function RenyiSwap(
        s::System, moves::Tuple, partition::AbstractPartition;
        log_weights::AbstractMatrix{<:Real} = guessed_log_weights(partition, nparticles(s)), seed::Integer = rng_seed(s),
    )
    systems = (reseeded(s, replica_seed(seed, 1)), reseeded(s, replica_seed(seed, 2)))
    return couple_replicas(systems, (duplicate(moves), duplicate(moves)), partition, log_weights)
end

function RenyiSwap(
        s1::S, s2::System, moves1::M, moves2::Tuple, partition::AbstractPartition;
        log_weights::AbstractMatrix{<:Real} = guessed_log_weights(partition, nparticles(s1)),
    ) where {S <: System, M <: Tuple}
    s2 isa S && moves2 isa M ||
        throw(ArgumentError("the two replicas of a RenyiSwap must be systems of one type with moves of one type"))
    return couple_replicas((owned_copy(s1), owned_copy(s2)), (duplicate(moves1), duplicate(moves2)), partition, log_weights)
end

function owned_copy(s::System)
    copy_s = reseeded(s, rng_seed(s))
    copy!(copy_s.rng, s.rng)
    return copy_s
end

# The sampler of two replicas and their moves, which nothing else holds.
function couple_replicas(systems::NTuple{2, System}, moves::NTuple{2, Tuple}, partition::AbstractPartition, log_weights::AbstractMatrix{<:Real})
    s1, s2 = systems
    check_sampled_pair(s1, s2, partition)
    check_closed_pair(s1, s2)
    fixed_particle_number(s1) || throw(ArgumentError("RenyiSwap requires the Canonical ensemble"))
    for (s, m) in zip(systems, moves)
        all(m -> m isa Displace || m isa Reshape || m isa EndReshape || m isa Permute || m isa Wind, m) ||
            throw(ArgumentError("RenyiSwap supports the moves Displace, Reshape, EndReshape, Permute and Wind"))
        check_thermalise(s, m)
    end
    n = nparticles(s1)
    pairs = largest_swap(partition, n)
    pairs >= 1 || throw(ArgumentError("the subsystem of a RenyiSwap must not be empty"))
    size(log_weights) == (pairs + 1, 2n + 1) && all(isfinite, log_weights) ||
        throw(ArgumentError("log_weights must be a finite $(pairs + 1) × $(2n + 1) matrix"))
    cut = first(swap_slices(s1))
    return RenyiSwap(
        systems, moves, partition, Reshape(2), SwapPairing(capacity(s1)), 0.0, Matrix{Float64}(log_weights),
        SwapCounts(zeros(Int, 2), zeros(Int, pairs + 1), zeros(Int, 2n + 1)), fill(false, pairs + 1),
        HistogramAccumulator(pairs + 1; denominators = 1, stream = pair_chain_label(s1, s2).stream), SwapScratch(s1, cut:(cut + 1), false),
    )
end

largest_swap(part::ParticlePartition, ::Int) = part.count
largest_swap(::SpatialPartition, n::Int) = n

# Which particles may be swapped, how many of a slice `x` may, and whether `m` swapped pairs of `K` such
# particles in both replicas are the whole subsystem.
@inline may_swap(::ParticlePartition, ::AbstractVector{Float64}, ::Box) = true
@inline may_swap(part::SpatialPartition, x::AbstractVector{Float64}, cell::Box) = in_region(part.region, x, cell)
occupation(part::AbstractPartition, x::AbstractMatrix{Float64}, s::System) = count(p -> may_swap(part, view(x, :, p), s.cell), 1:nparticles(s))
occupation(::ParticlePartition, ::AbstractMatrix{Float64}, s::System) = nparticles(s)
is_whole(::ParticlePartition, ::Int, ::Int) = true
is_whole(::SpatialPartition, m::Int, K::Int) = K == 2m
# Whether `m` pairs and `K` occur together for `n` particles.
can_hold(::ParticlePartition, ::Int, K::Int, n::Int) = K == 2n
can_hold(::SpatialPartition, m::Int, K::Int, ::Int) = K >= 2m

swap_slice_beads(rs::RenyiSwap, rep::Int) = view(rs.systems[rep].r, :, first(rs.scratch.slices), :)
occupation(rs::RenyiSwap) = sum(rep -> occupation(rs.partition, swap_slice_beads(rs, rep), rs.systems[rep]), 1:2)

# ln of the number of ways to swap `m` pairs of `n` particles of each replica
log_swaps(n::Int, m::Int) = sum(i -> 2 * log(n - i + 1) - log(i), 1:m; init = 0.0)

# ln w for samples that spread over `m` as the number of ways to swap them, at the `K` that can hold `m` pairs
guessed_log_weights(part::AbstractPartition, n::Int) =
    [2m <= K ? -log_swaps(K ÷ 2, m) : 0.0 for m in 0:largest_swap(part, n), K in 0:(2n)]

"""
    swap_log_weights(rs::RenyiSwap) -> Matrix{Float64}

The logarithms of the weights `w(m, K)` of `m` swapped pairs when the two replicas hold `K` particles that may be
swapped, at `[m + 1, K + 1]`: `K` counts the particles in the region of a [`SpatialPartition`](@ref), and
is `2N` for a [`ParticlePartition`](@ref). Samplers built with the keyword `log_weights` from those of another and
thermalised with `tune_weights = false` can be pooled with it.
"""
swap_log_weights(rs::RenyiSwap) = copy(rs.log_weights)

sample_count(rs::RenyiSwap) = length(rs.acc)
acceptance_rate(rs::RenyiSwap) = attempts(rs) == 0 ? 0.0 : rs.counts.swaps[2] / attempts(rs)
attempts(rs::RenyiSwap) = rs.counts.swaps[1]

# Whether the swapped particles of replica `rep` may be swapped at the beads `x` of the swap slice.
swapped_may_swap(rs::RenyiSwap, rep::Int, x::AbstractMatrix{Float64}) =
    all(p -> rs.pairing.partners[rep][p] == 0 || may_swap(rs.partition, view(x, :, p), rs.systems[rep].cell), 1:nparticles(rs.systems[rep]))

function valid_pairing(rs::RenyiSwap)
    P, n = rs.pairing, nparticles(rs.systems[1])
    0 <= P.count <= largest_swap(rs.partition, n) && allunique(view(P.members, 1:P.count)) || return false
    all(p -> 1 <= p <= n && 1 <= P.partners[1][p] <= n && P.partners[2][P.partners[1][p]] == p, view(P.members, 1:P.count)) || return false
    return all(partner -> count(!iszero, partner) == P.count, P.partners) && all(rep -> swapped_may_swap(rs, rep, swap_slice_beads(rs, rep)), 1:2)
end

function check_invariants(rs::RenyiSwap)
    all(check_invariants, rs.systems) && valid_pairing(rs) || return false
    expected = current_log_swap!(rs.scratch, rs.pairing, rs.systems...)
    return isapprox(rs.log_swap, expected; atol = 1.0e-11 * max(1.0, abs(expected)))
end

# Load the slices of the swap of replica `rep` as `plan` proposes them; returns whether it changes them.
function load_proposed!(rs::RenyiSwap, rep::Int, move::AbstractMove, plan::Plan)
    x, changed = rs.scratch.own[rep], false
    load_slices!(x, rs.systems[rep], rs.scratch.slices)
    for (k, j) in enumerate(rs.scratch.slices)
        changed |= place_proposed!(view(x, :, :, k), move, rs.systems[rep], plan, j)
    end
    return changed
end

# The log ratio of the current swap with replica `rep` as `plan` proposes it, and the change of ln w: -Inf when the
# proposal takes a swapped particle to where it may not be swapped.
function proposed_log_swap!(rs::RenyiSwap, rep::Int, move::AbstractMove, plan::Plan)
    load_proposed!(rs, rep, move, plan) || return rs.log_swap, 0.0
    x, m = view(rs.scratch.own[rep], :, :, 1), rs.pairing.count
    swapped_may_swap(rs, rep, x) || return -Inf, 0.0
    K′ = occupation(rs.partition, x, rs.systems[rep]) + occupation(rs.partition, swap_slice_beads(rs, 3 - rep), rs.systems[3 - rep])
    Δlog_w = rs.log_weights[m + 1, K′ + 1] - rs.log_weights[m + 1, occupation(rs) + 1]
    m == 0 && return 0.0, Δlog_w
    load_slices!(rs.scratch.own[3 - rep], rs.systems[3 - rep], rs.scratch.slices)
    return loaded_log_swap!(rs.scratch, rs.pairing, rs.systems...), Δlog_w
end

# One Metropolis test on the move, the swap and ln w.
function decide!(rs::RenyiSwap, rep::Int, move::AbstractMove, plan::Plan)
    s = rs.systems[rep]
    log_swap, Δlog_w = plan.logratio == -Inf ? (-Inf, 0.0) : proposed_log_swap!(rs, rep, move, plan)
    metropolis(s.rng, plan.logratio + (log_swap - rs.log_swap) + Δlog_w) || return (reject_staged!(move, s, plan); false)
    accept_staged!(move, s, plan)
    rs.log_swap = log_swap
    return true
end

function step_replica!(rs::RenyiSwap, rep::Int, move::AbstractMove, tune::Bool)
    s = rs.systems[rep]
    # without a swapped pair a replica moves alone, unless the weight depends on where its particles are
    rs.pairing.count == 0 && rs.partition isa ParticlePartition && return step!(move, s, tune, Solo(s))
    is_applicable(move, sector(s)) || return nothing
    plan = propose!(move, s, Solo(s))
    record!(move.stats, plan.possible && decide!(rs, rep, move, plan))
    tune && tune!(move, s)
    return nothing
end

@inline select_replica_step!(::RenyiSwap, ::Int, ::Tuple{}, ::Tuple{}, ::Float64, ::Bool) = nothing
@inline function select_replica_step!(rs::RenyiSwap, rep::Int, moves::Tuple, cumulative::Tuple, u::Float64, tune::Bool)
    u <= first(cumulative) || length(moves) == 1 ? step_replica!(rs, rep, first(moves), tune) :
        select_replica_step!(rs, rep, Base.tail(moves), Base.tail(cumulative), u, tune)
    return nothing
end

# ln of the free propagators of the links a₂ → b₁ and a₁ → b₂ over those of a₁ → b₁ and a₂ → b₂, for a time t.
@inline exchange_kinetic(s::System, a1, b1, a2, b2, t::Float64) =
    torus_log_propagator(a2, b1, s.cell, s.λ, t) + torus_log_propagator(a1, b2, s.cell, s.λ, t) -
    torus_log_propagator(a1, b1, s.cell, s.λ, t) - torus_log_propagator(a2, b2, s.cell, s.λ, t)

# The same for particle `p` of replica 1 and `q` of replica 2 between the swap slice and `l` links later.
function pair_kinetic(rs::RenyiSwap, p::Int, q::Int, l::Int)
    (s1, s2), j = rs.systems, first(rs.scratch.slices)
    bead(s, j, p) = view(s.r, :, j, p)
    return exchange_kinetic(s1, bead(s1, j, p), bead(s1, j + l, p), bead(s2, j, q), bead(s2, j + l, q), l * s1.τ)
end

# List the particles of replica `rep` that may be swapped and are not in `candidates`; returns their number.
function list_free!(candidates::AbstractVector{Int}, rs::RenyiSwap, rep::Int)
    n, x, partner = 0, swap_slice_beads(rs, rep), rs.pairing.partners[rep]
    for p in 1:nparticles(rs.systems[rep])
        partner[p] == 0 && may_swap(rs.partition, view(x, :, p), rs.systems[rep].cell) && (candidates[n += 1] = p)
    end
    return n
end

# List the free particles q of replica 2 with their weights ω_pq; returns their number, Σ ω and ln Ω_p, where Σ ω is
# that of the weights relative to the largest.
function weigh_partners!(rs::RenyiSwap, p::Int, l::Int)
    w = rs.systems[2].work
    n = list_free!(w.cycle, rs, 2)
    for k in 1:n
        w.logweights[k] = pair_kinetic(rs, p, w.cycle[k], l)
    end
    largest, total = lane_logsumexp!(Solo(rs.systems[2]), w.logweights, n)
    return n, total, largest + log(total)
end

# Stage the window of `l` links of particle `p` from the swap slice as a free bridge from `start` to its own end.
# Returns the plan, which holds the change of the potential, force and pair terms in its own replica.
function stage_window!(s::System, p::Int, j::Int, l::Int, start::AbstractVector{Float64})
    own, new = gather_chain!(s.work.old_a, s, p, j, l), s.work.bridge_a
    propose_bridge!(s, new, start, view(own, :, l + 1), l)
    for d in 1:s.dim
        new[d, 1] = own[d, 1]
    end
    logratio = interior_potential_change!(s.work.pot_a, s, new, p, j, l) + force_change_placed(s, new, p, j, 2:l)
    return Plan(Solo(s), s, WindowData(p, j, l), logratio + single_window_full_pairs!(s, p, j, l))
end

# Swap one more pair or one less, and redraw the `l` links after the swap slice of its two particles: p uniform among
# the free particles of replica 1, q with probability ω_pq / Ω_p, and the reverse a swapped pair drawn uniformly.
#   A(m → m + 1) = min(1, X),  A(m + 1 → m) = min(1, 1 / X),
#   X = w(m + 1, K) / w(m, K) · |U₁| Ω_p / (m + 1) · exp(change of the potential, force and pair terms),
# with the free particles U₁ and Ω_p of the smaller swap.
function attempt_swap_change!(rs::RenyiSwap)
    rs.counts.swaps[1] += 1
    (s1, s2), P, j = rs.systems, rs.pairing, first(rs.scratch.slices)
    rng, l = s1.rng, rand_range(s1.rng, min(2, s1.M - j), s1.M - j)
    inserts, old_log_swap = rand_range(rng, 1, 2) == 1, rs.log_swap
    if inserts
        P.count < size(rs.log_weights, 1) - 1 || return nothing
        free = list_free!(s1.work.cycle, rs, 1)
        free == 0 && return nothing
        p = s1.work.cycle[rand_range(rng, 1, free)]
        candidates, total, logΩ = weigh_partners!(rs, p, l)
        candidates == 0 && return nothing
        q = s2.work.cycle[draw_categorical(rng, s2.work.logweights, candidates, total)]
    else
        P.count > 0 || return nothing
        i = rand_range(rng, 1, P.count)
        p, q = P.members[i], P.partners[1][P.members[i]]
        old_log_swap -= pair_kinetic(rs, p, q, 1)   # the free links cancel against the proposal
        remove_pair!(P, i)
        free = list_free!(s1.work.cycle, rs, 1)
        _, _, logΩ = weigh_partners!(rs, p, l)
    end
    m, K = P.count, occupation(rs)   # m + 1 pairs in the larger swap
    logX = rs.log_weights[m + 2, K + 1] - rs.log_weights[m + 1, K + 1] + log(free) + logΩ - log(m + 1)
    inserts && insert_pair!(P, p, q)
    bead1, bead2 = view(s1.r, :, j, p), view(s2.r, :, j, q)
    plan1 = stage_window!(s1, p, j, l, inserts ? bead2 : bead1)
    plan2 = stage_window!(s2, q, j, l, inserts ? bead1 : bead2)
    load_proposed!(rs, 1, rs.window, plan1)
    load_proposed!(rs, 2, rs.window, plan2)
    log_swap = P.count == 0 ? 0.0 : loaded_log_swap!(rs.scratch, P, s1, s2)
    new_log_swap = log_swap
    if inserts
        x1, x2 = rs.scratch.own
        new_log_swap -= exchange_kinetic(s1, view(x1, :, p, 1), view(x1, :, p, 2), view(x2, :, q, 1), view(x2, :, q, 2), s1.τ)
    end
    if metropolis(rng, plan1.logratio + plan2.logratio + (new_log_swap - old_log_swap) + (inserts ? logX : -logX))
        accept_staged!(rs.window, s1, plan1)
        accept_staged!(rs.window, s2, plan2)
        rs.log_swap = log_swap
        rs.counts.swaps[2] += 1
    else
        reject_staged!(rs.window, s1, plan1)
        reject_staged!(rs.window, s2, plan2)
        inserts ? remove_pair!(P, P.count) : insert_pair!(P, p, q)
    end
    foreach(refit_cells!, rs.systems)
    return nothing
end

function sweep_replicas!(rs::RenyiSwap, cumulative::NTuple{2, Tuple}, swap::Bool, tune::Bool)
    for rep in 1:2
        s = rs.systems[rep]
        select_replica_step!(rs, rep, rs.moves[rep], cumulative[rep], uniform(s.choices), tune)
        refit_cells!(s)
    end
    swap && attempt_swap_change!(rs)
    return nothing
end

function begin_run!(rs::RenyiSwap)
    foreach(fit_cells!, rs.systems)
    rs.log_swap = current_log_swap!(rs.scratch, rs.pairing, rs.systems...)
    return nothing
end

# The share of the time that the tuning aims at for every (m, K): the same for every m, and for every K that can hold it.
function target_shares(rs::RenyiSwap)
    rows, n = size(rs.log_weights, 1), nparticles(rs.systems[1])
    possible = [can_hold(rs.partition, m, K, n) for m in 0:(rows - 1), K in 0:(2n)]
    return possible ./ (rows .* sum(possible; dims = 2))
end

# Divide the time between the m in proportion to the part of the purity from samples with m pairs or more, all of which
# the chain reaches through m, and at least 5 % of it at m = 0. The weights, tuned to `shares`, follow.
function allocate_time!(rs::RenyiSwap, shares::Matrix{Float64})
    rows = axes(shares, 1)
    c = purity_factors(rs, rs.partition) .* [sum(K -> is_whole(rs.partition, m - 1, K - 1) * shares[m, K], axes(shares, 2)) for m in rows]
    time = [max(sum(@view c[m:end]) / sum(c), 0.05) for m in rows]
    scale = time ./ (sum(time) .* sum(shares; dims = 2))
    rs.log_weights .+= (shares .> 0) .* log.(scale)
    shares .*= scale
    return nothing
end

"""
    thermalise!(rs::RenyiSwap; steps, swap_every = 1, tune_weights = true)

Thermalise `rs` for `steps` local moves per replica, with an attempt to swap a pair more or less every
`swap_every` steps, tuning the move sizes. With `tune_weights = true` the first 80 % of the steps also tune
[`swap_log_weights`](@ref), for a share of the time at every number of swapped pairs, which an `ArgumentError` refuses
once `rs` holds samples of its weights. Both are frozen on exit. Returns `nothing`.
"""
function thermalise!(rs::RenyiSwap; steps::Integer, swap_every::Integer = 1, tune_weights::Bool = true)
    steps >= 0 && swap_every >= 1 || throw(ArgumentError("steps must be non-negative and swap_every positive"))
    tune_weights && sample_count(rs) > 0 &&
        throw(ArgumentError("rs holds samples of its weights, which tuning would change: use tune_weights = false or a new RenyiSwap"))
    cumulative = map(check_thermalise, rs.systems, rs.moves)
    foreach(resume_all!, rs.moves)
    begin_run!(rs)
    stop = tune_weights ? 4 * Int(steps) ÷ 5 : 0
    shares = target_shares(rs)
    cells = count(>(0), shares)
    for step in 1:Int(steps)
        step == stop ÷ 2 && allocate_time!(rs, shares)
        swap = step % swap_every == 0
        sweep_replicas!(rs, cumulative, swap, true)
        swap && step <= stop || continue
        # lower the weight of the visited (m, K) and raise all by their share
        gain = min(0.1, cells * swap_every / step)
        rs.log_weights .+= gain .* shares
        rs.log_weights[rs.pairing.count + 1, occupation(rs) + 1] -= gain
    end
    foreach(settle_all!, rs.moves)
    fill!(rs.counts.swaps, 0)
    return nothing
end

function record_swap_state!(rs::RenyiSwap)
    m, K = rs.pairing.count, occupation(rs)
    # every m is left at m = 0, and the empty subsystem m = 0 itself when K > 0
    m == 0 && fill!(view(rs.reached, (K == 0 ? 2 : 1):length(rs.reached)), false)
    if is_whole(rs.partition, m, K)
        add_numerator!(rs.acc, m + 1, 1.0)
        rs.reached[m + 1] || (rs.counts.arrivals[m + 1] += 1)
        rs.reached[m + 1] = true
    end
    m == 0 && (rs.counts.unswapped[K + 1] += 1)
    add_denominator!(rs.acc, 1, m == 0 ? exp(-rs.log_weights[1, K + 1]) : 0.0)
    end_sample!(rs.acc)
    return nothing
end

"""
    measure!(rs::RenyiSwap; steps, every = 1, swap_every = 1)

Sample `rs` for `steps` local moves per replica with frozen move sizes and weights, attempting to swap a pair more or
less every `swap_every` steps and recording the swap every `every` steps. Returns `nothing`.
"""
function measure!(rs::RenyiSwap; steps::Integer, every::Integer = 1, swap_every::Integer = 1)
    steps >= 0 && every >= 1 && swap_every >= 1 ||
        throw(ArgumentError("steps must be non-negative, every and swap_every positive"))
    cumulative = map((s, m) -> check_measure(s, m, ()), rs.systems, rs.moves)
    select_stream!(rs.acc, pair_chain_label(rs.systems...))
    begin_run!(rs)
    for step in 1:Int(steps)
        sweep_replicas!(rs, cumulative, step % swap_every == 0, false)
        step % every == 0 && record_swap_state!(rs)
    end
    return nothing
end

# What a sample with `m` swapped pairs counts for the purity of `part`, at m + 1.
function purity_factors(rs::RenyiSwap, part::ParticlePartition)
    rs.partition isa ParticlePartition && 1 <= part.count <= rs.partition.count ||
        throw(ArgumentError("the run holds the entropies of its own partition and of smaller ParticlePartitions, not that of $(part.count) particles"))
    n, j = nparticles(rs.systems[1]), part.count
    return [m == j ? exp(-rs.log_weights[m + 1, 2n + 1] - log_swaps(n, m)) : 0.0 for m in 0:rs.partition.count]
end
function purity_factors(rs::RenyiSwap, part::SpatialPartition)
    part == rs.partition || throw(ArgumentError("the run holds the entropy of its own region only"))
    return [exp(-rs.log_weights[m + 1, 2m + 1] - sum(log, 1:m; init = 0.0)) for m in 0:nparticles(rs.systems[1])]
end

const MIN_ROUND_TRIPS = 100

# Whether the `terms` of a sum were seen without a gap among the `possible` ones, up to ends that are the last possible
# ones or carry less than the relative `error`.
function is_covered(terms::Vector{Float64}, possible::AbstractVector{Bool}, error::Float64)
    seen = findall(>(0), terms)
    isempty(seen) && return false
    is_end(i, last_possible) = i == last_possible || terms[i] <= error * sum(terms)
    return all(i -> terms[i] > 0 || !possible[i], first(seen):last(seen)) &&
        is_end(first(seen), findfirst(possible)) && is_end(last(seen), findlast(possible))
end

"""
    estimate(rs::RenyiSwap, partition = the partition of rs) -> (; mean, error, purity, purity_error, slow_excess, chains, plateau, round_trips, swap_rate)

The entropy `S_2` and the purity of `partition`, which for a run of `ParticlePartition(n)` may be any
`ParticlePartition(j)` with `1 ≤ j ≤ n`, with jackknife errors. `round_trips` is an upper estimate of the independent passages
from no swapped pair to the samples that count. The estimate is converged only if `plateau` is `true`: the tests
of the blocked error pass, there are at least $MIN_ROUND_TRIPS round trips, the error is not below what they
allow, and the numbers of swapped pairs, and of particles in the region without swaps, were seen without a gap up to ends
that carry less than the error. The error can still be somewhat too small: χ²/n was 1.29 ± 0.09 over 238 converged runs of
4 ideal bosons in half a periodic box, an error 12 % too small. Compare independent seeds where that matters.
"""
function estimate(rs::RenyiSwap, partition::AbstractPartition = rs.partition)
    factors, n = purity_factors(rs, partition), nparticles(rs.systems[1])
    e = entropy_estimate(rs.acc, factors)
    parts = factors .* vec(sum(rs.acc.numerators; dims = 2))
    unswapped = rs.counts.unswapped .* exp.(-rs.log_weights[1, :])
    round_trips = sum(parts) > 0 ? sum(parts)^2 / sum(c^2 / v for (c, v) in zip(parts, rs.counts.arrivals) if c > 0) : 0.0
    covered = is_covered(parts, factors .> 0, e.error) && parts[findfirst(>(0), factors)] > 0 &&
        is_covered(unswapped, [can_hold(rs.partition, 0, K, n) for K in 0:(2n)], e.error)
    # round_trips estimates the independent passages from above, so the relative error lies above 1/√round_trips. The
    # jackknife error over 32 to 63 blocks scatters by 13 to 9 % about it, and 0.7 is about three of these below.
    plateau = e.plateau && covered && round_trips >= MIN_ROUND_TRIPS && e.purity_error * sqrt(round_trips) >= 0.7 * e.purity
    return (; e..., plateau, round_trips, swap_rate = acceptance_rate(rs))
end

# The samples of a run and the settings that they belong to, which pooling and state files treat as an observable.
samples(rs::RenyiSwap) = (; rs.partition, rs.log_weights, rs.counts, rs.acc)
check_pool(dest::RenyiSwap, src::RenyiSwap) = check_pool(samples(dest), samples(src))
add_pool!(dest::RenyiSwap, src::RenyiSwap) = (add_pool!(samples(dest), samples(src)); dest)

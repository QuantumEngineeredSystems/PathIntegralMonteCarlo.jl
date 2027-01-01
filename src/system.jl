"""The concrete type of `Ref(0)`, a mutable cell of one `Int`."""
const IntRef = typeof(Ref(0))

"""The concrete type of `Ref(0.0)`, a mutable cell of one `Float64`."""
const FloatRef = typeof(Ref(0.0))
# Default memory budget (bytes) for the dense N x N x M pair-action cache `System.pairs`.
# Above this threshold `System` defaults to `cache_pairs = false` so memory stays O(N M).
const PAIR_CACHE_MAX_BYTES = 2_097_152

# Upper bound on the number of cells of a `CellList` (512 KiB of Ints).
const MAX_CELLS = 65_536

"""
    CellPath

How the queries of a [`System`](@ref) choose between the cell list and the scan over all worldlines:
`Auto` decides each query by its cost ([`cell_window`](@ref PathIntegralMonteCarlo.cell_window)),
`Cells` reads the cells whenever they are ready, and `Scan` never reads them. The answer of a query is
the same in all three; only the time differs, which is what a test uses to pin either path.
"""
@enumx CellPath Auto Cells Scan

"""
    QueryKind

The kinds of query counted by [`query_paths`](@ref): the near list of a move (`Near`), the partner
candidates of `Permute` and `Swap` (`Partner`), the partner search of `EventChainDisplace` (`Slab`),
and the worldline-pair sweep of `PairDistance` and `PairCorrelation` (`Pairs`).
"""
@enumx QueryKind Near Partner Slab Pairs

"""
Periodic cell list over worldline centre beads for short-range interactions (`pruned(s)` in 1
to 3 dimensions), owned by one [`System`](@ref). Empty (`ncells == 0`) when pruning is
inactive, `dim > 3`, or fewer than four cells fit per axis.

Every cell owns the same number of slots, `length(label) ÷ length(occupancy)`. Slot k of cell
`idx` sits at position `(idx - 1) * slots + k`, and the slots `1:occupancy[idx]` hold the label,
the centre bead (`dim` consecutive entries of `centre`) and the worldline bound of the
worldlines in that cell, so a query reads contiguous memory. A worldline that changes cell is
swap-removed and appended, and its centre and bound are patched in place on every write, both
in O(1).

A cell that is full when a worldline enters it does not truncate: the worldline is counted in
`spilled`, `cells_ready` is false, and every query takes the exact scan, so every answer stays
exact at the moment it is given. `fit_cells!` gives the cells room for the fullest one, and is
called where a run begins and between its chunks, never inside a step; after each step of a loop that
steps the system, `refit_cells!` stores again the spilled worldlines whose cell has room. The array types are
parameters so that a chain of a batch holds views into the batch's storage; a view cannot grow,
and a batch is built with the slots of its fullest replica.
"""
struct CellList{Z <: AbstractArray{Int}, F <: AbstractArray{Float64}, R, O}
    ncells::NTuple{3, Int}       # cells per axis: (0, 0, 0) when inactive; 1 beyond dim
    inv_cell::NTuple{3, Float64} # ncells[d] / span[d] (0.0 when inactive or beyond dim)
    half::NTuple{3, Float64}     # half-span of the grid on each axis (L_d / 2 periodic, R_grid open)
    occupancy::Z           # prod(ncells): worldlines stored in each cell
    label::Z               # prod(ncells) * slots: the worldline in each slot
    centre::F              # dim * prod(ncells) * slots: centre bead of the worldline in each slot
    radius::F              # prod(ncells) * slots: worldline bound of the worldline in each slot
    cell_radius::F         # prod(ncells): largest bound among the worldlines stored in each cell, 0 when empty
    cell::Z                # capacity: 1-based linear cell index of particle p, 0 if absent
    slot::Z                # capacity: slot position of p within its cell, 0 if absent or spilled
    max_radius::R          # 0-d cell (Ref(0.0) or view): exact maximum of s.radius[1:N]
    spilled::O             # 0-d cell (Ref(0) or view): worldlines whose cell was full, not stored
    freed::O               # 0-d cell (Ref(0) or view): 1 when a stored worldline left its cell since the last refit, so that a spilled one may fit
    pinned::Bool           # the slots were set by the user and `fit_cells!` does not change them
    paths::Z               # 2 * length(QueryKind): queries answered by the scan and by the cells, per kind
    path::CellPath.T       # the choice of path of the queries
end

# Expected number of cells over their slots in a uniform gas that the default slots allow.
const OVERFULL_CELLS = 1.0e-3

"""
    default_slots(n::Int, cells::Int) -> Int

Slots per cell of the cell list for `n ≥ 1` worldlines in `cells` cells: the least `s` with
`cells * P(X > s) ≤ 10⁻³` for a Poisson count `X` of mean `n / cells`. This union bound over the cells makes
the expected number of overfull cells of a uniform gas at most 10⁻³ whatever the number of cells; a rule per
cell (mean plus four standard deviations plus two) leaves 0.016 overfull cells per configuration at the
contact gas with N = 4096 (7225 cells) and 0.67 at N = 65536 (65536 cells). `System(...; cell_slots)` sets the
count instead.
"""
function default_slots(n::Int, cells::Int)
    mean = n / cells
    logp = -mean
    cdf = exp(logp)
    k = 0
    while cells * (1 - cdf) > OVERFULL_CELLS
        k += 1
        logp += log(mean) - log(k)
        cdf += exp(logp)
    end
    return k
end

# The slots after a rebuild that found `need` worldlines in one cell: half again.
grown_slots(need::Int) = need + need ÷ 2 + 1

# Half-width of the clamped open-axis cell grid in units of the single-particle cloud size.
# Particles beyond ±OPEN_GRID_SIGMAS * σ_cloud clamp safely into edge bins 0 and ncells[d] - 1.
const OPEN_GRID_SIGMAS = 6.0

function empty_cells()
    return CellList(
        (0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        Int[], Int[], Float64[], Float64[], Float64[], Int[], Int[],
        Ref(0.0), Ref(0), Ref(0), false, zeros(Int, 2 * length(instances(QueryKind.T))), CellPath.Auto,
    )
end

function CellList(
        cell::Box, n::Int, is_pruned::Bool, rcut::Float64, λ::Float64, β::Float64,
        σ_cloud::Float64, slots::Int, path::CellPath.T,
    )
    dim = cell.dim
    (!is_pruned || !(1 <= dim <= 3) || n < 1) && return empty_cells()
    (!is_all_periodic(cell) && !(0 < σ_cloud < Inf)) && return empty_cells()
    cell_width = max(rcut, sqrt(2 * λ * β))
    budget = min(MAX_CELLS, 4 * n)
    open_span = 2.0 * OPEN_GRID_SIGMAS * σ_cloud
    s1 = isfinite(cell.length[1]) ? cell.length[1] : open_span
    s2 = dim >= 2 ? (isfinite(cell.length[2]) ? cell.length[2] : open_span) : 0.0
    s3 = dim == 3 ? (isfinite(cell.length[3]) ? cell.length[3] : open_span) : 0.0
    if is_cubic(cell)
        L = cell.length[1]
        max_by_count = floor(Int, budget^(1 / dim))
        nc = min(floor(Int, L / cell_width), max_by_count)
        nc < 4 && return empty_cells()
        ncells = (nc, dim >= 2 ? nc : 1, dim == 3 ? nc : 1)
    else
        r1 = max(1, floor(Int, s1 / cell_width))
        r2 = dim >= 2 ? max(1, floor(Int, s2 / cell_width)) : 1
        r3 = dim == 3 ? max(1, floor(Int, s3 / cell_width)) : 1
        if Float64(r1) * Float64(r2) * Float64(r3) > budget
            scale = (budget / (Float64(r1) * Float64(r2) * Float64(r3)))^(1 / dim)
            r1 = max(1, floor(Int, r1 * scale))
            r2 = dim >= 2 ? max(1, floor(Int, r2 * scale)) : 1
            r3 = dim == 3 ? max(1, floor(Int, r3 * scale)) : 1
            while Float64(r1) * Float64(r2) * Float64(r3) > budget
                if r1 >= r2 && r1 >= r3 && r1 > 1
                    r1 -= 1
                elseif r2 >= r3 && r2 > 1
                    r2 -= 1
                elseif r3 > 1
                    r3 -= 1
                else
                    break
                end
            end
        end
        max(r1, r2, r3) < 4 && return empty_cells()
        ncells = (r1, r2, r3)
    end
    cells = ncells[1] * ncells[2] * ncells[3]
    inv_cell = (
        ncells[1] / s1,
        dim >= 2 ? ncells[2] / s2 : 0.0,
        dim == 3 ? ncells[3] / s3 : 0.0,
    )
    half = (0.5 * s1, 0.5 * s2, 0.5 * s3)
    nslots = cells * (slots > 0 ? slots : default_slots(n, cells))
    return CellList(
        ncells, inv_cell, half,
        zeros(Int, cells), zeros(Int, nslots), zeros(dim * nslots), zeros(nslots), zeros(cells),
        zeros(Int, n), zeros(Int, n), Ref(0.0), Ref(0), Ref(0), slots > 0, zeros(Int, 2 * length(instances(QueryKind.T))), path,
    )
end

# Whether `a` and `b` divide space into the same cells with the same slots, so that the arrays of one serve the other.
same_grid(a::CellList, b::CellList) = a.ncells == b.ncells && a.half == b.half && length(a.label) == length(b.label)

"""Slots per cell of `cl`."""
@inline function cell_slots(cl::CellList)
    nc = length(cl.occupancy)
    nc <= 0 && return 0
    return unsafe_trunc(Int, Float64(length(cl.label)) / Float64(nc))
end

"""
Scratch buffers owned by one [`System`](@ref); never shared between systems or tasks. N in
the sizes below is the number of stored worldlines, the capacity of a grand-canonical system.
The array types are parameters so that a chain of a batch of chains holds views into the
batch's storage.
"""
struct Workspace{
        F1 <: AbstractVector{Float64}, F2 <: AbstractMatrix{Float64}, F3 <: AbstractArray{Float64, 3},
        B <: AbstractVector{Bool}, Z <: AbstractVector{Int}, Z2 <: AbstractMatrix{Int}, C,
    }
    bridge_a::F2      # dim × (M + 1): proposed chain A (Reshape, Permute, a whole worldline of AdvanceRecede)
    bridge_b::F2      # dim × M: proposed chain B (Permute)
    old_a::F2         # dim × (M + 1): current chain A, or a walk before it is put in chain order
    old_b::F2         # dim × M: current chain B
    shift::F1         # dim: centre-of-mass displacement
    point::F1         # dim: one shifted bead
    logweights::F1    # N: permutation weights
    incycle::B        # N: membership of the moved permutation cycle
    cycle::Z          # N: particles of the moved cycle (Displace), or the partners of Permute and Swap within their cutoff
    pot_a::F1         # M + 1: external potential along proposed chain A
    pot_b::F1         # M: external potential along proposed chain B
    moved_cycle::F3   # dim × M × N: beads of the shifted cycle, wrapped into the box
    pot_cycle::F2     # M × N: external potential of the shifted cycle
    near::Z           # N + 1: particles that may interact with the moved window, ascending, see mark_near!; the spare entry is written by the branch-free append of the cell queries
    nnear::C          # a cell holding the number of them, the first nnear entries of near
    proposals::C      # a cell counting the plans that propose! has staged and accept! and reject! have finished, see Plan
    partners::Z2      # N × N: column c lists the partners of cycle member c that Displace evaluated
    npartners::Z      # N: the length of each column of partners
    pair_trial::F3    # N × M × N: pair action of proposed links (see commit_pairs!)
    pair_mutual::F1   # M: pair action between two proposed windows
    pair_rr::F1       # max(N, M): squared separations across partners or slices
    pair_rr_next::F1  # N: squared separations on the next slice in pair_sum_trial!
    pair_sep::NTuple{3, F1} # three max(N, M) vectors: minimum-image components for dim ≤ 3
    bead_terms::F3    # N × (M + 1) × 2, or empty: bead term of each window bead against the beads of its slice (see bead_terms!)
    gradient::F1      # dim: ∇V at one bead
    slice::F2         # dim × N: the beads of one slice as an observable reads them
    hessian::F2       # dim × dim: Hessian of V at one bead
    trial::F2         # dim × N, or empty without coupled forces: the beads of one slice as a proposal leaves them (see load_slice!)
    present::B        # N, or empty: which beads of that slice are present
    forces::F2        # dim × N, or empty: the total force on each of them
    lane_partials::F1 # MAX_PARTIALS: the partial sums of `lane_sum` on the host
end

"""
The total force of every present bead of every slice and its sum of squares, for the
Takahashi-Imada action with a pair potential (docs/derivations.md §17), owned by one
[`System`](@ref), with array types as parameters like [`Workspace`](@ref). Empty without coupled forces. A stale slice is recomputed from its positions
by `load_forces!` before use. A proposal keeps candidate forces separately and copies them
here only after acceptance, so rejection leaves the cache unchanged. Incremental updates
accumulate rounding error, which `check_invariants` allows for when comparing a committed
slice with a recomputation.
"""
struct ForceCache{F1 <: AbstractVector{Float64}, F3 <: AbstractArray{Float64, 3}, B <: AbstractVector{Bool}}
    forces::F3          # dim × M × capacity, or empty: force on each bead, zero if absent
    sums::F1            # M, or empty: Σ_p |F_p|² of the slice
    stale::B            # M, or empty
    proposal_forces::F3 # dim × M × capacity, or empty: candidate forces
    proposal_sums::F1   # M, or empty: candidate force sums
    proposed::B         # M, or empty: slices with a candidate
    scales::F1          # M, or empty: largest force term that entered the slice by an update since its last recompute
    proposal_scales::F1 # M, or empty: the same for the candidates
    running::F1         # 1, or empty: the same for the loaded slice, as `move_bead!` updates it
end

# Rounding allowed in a committed force, relative to the largest sum of the magnitudes of the
# terms that make up one bead's force on its slice (`force_term_scale`), or to the largest term
# that an update added to it or took from it since the slice was last recomputed (`scales`): a
# term that has left the slice leaves its rounding behind, also where no term remains.
const FORCE_CACHE_RTOL = 1.0e-12

ForceCache(dim::Int, M::Int, N::Int, coupled::Bool) =
    coupled ?
    ForceCache(zeros(dim, M, N), zeros(M), fill(true, M), zeros(dim, M, N), zeros(M), fill(false, M), zeros(M), zeros(M), zeros(1)) :
    ForceCache(zeros(0, 0, 0), zeros(0), fill(true, 0), zeros(0, 0, 0), zeros(0), fill(false, 0), zeros(0), zeros(0), zeros(0))

# The near list starts as the identity: a system that does not prune keeps it, and only the
# count changes (see mark_near!).
Workspace(dim::Int, M::Int, N::Int, cached::Bool, beaded::Bool, coupled::Bool) = Workspace(
    zeros(dim, M + 1), zeros(dim, M), zeros(dim, M + 1), zeros(dim, M), zeros(dim), zeros(dim),
    zeros(N), fill(false, N), zeros(Int, N), zeros(M + 1), zeros(M), zeros(dim, M, N), zeros(M, N), collect(1:(N + 1)), Ref(N), Ref(0),
    cached ? zeros(Int, N, N) : zeros(Int, 0, 0), zeros(Int, N),
    cached ? zeros(N, M, N) : zeros(0, 0, 0), zeros(M),
    zeros(max(N, M)), zeros(N), (zeros(max(N, M)), zeros(max(N, M)), zeros(max(N, M))),
    beaded ? zeros(N, M + 1, 2) : zeros(0, 0, 0),
    zeros(dim), zeros(dim, N), zeros(dim, dim),
    zeros(dim, coupled ? N : 0), fill(true, coupled ? N : 0), zeros(dim, coupled ? N : 0),
    zeros(MAX_PARTIALS),
)

"""
    Sector

Sector of the extended configuration space of the worm algorithm: `Sector.Z` holds the
closed configurations of the partition function, `Sector.G` those with one open worldline
(a worm). See [`sector`](@ref) and [`OpenClose`](@ref).
"""
@enumx Sector Z G

"""
    AbstractEnsemble

The statistical ensemble of a [`System`](@ref): [`Canonical`](@ref) or
[`GrandCanonical`](@ref). The set is closed; [`OpenClose`](@ref) samples each.
`AbstractEnsemble` is public so that a user can name it in a signature, not as an extension
point.
"""
abstract type AbstractEnsemble end

"""
    Canonical()

The canonical ensemble: the particle number N of the [`System`](@ref) is fixed. The default.
"""
struct Canonical <: AbstractEnsemble end

"""
    GrandCanonical(μ; capacity)

The grand-canonical ensemble at chemical potential `μ` (an energy, in the units of the
potential): the particle number N of the [`System`](@ref) varies, and a configuration of N
particles carries the weight e^{βμN} on top of that of the canonical ensemble. A
[`System`](@ref) takes its own copy of `μ`, which only [`tune_chemical_potential!`](@ref)
changes and [`chemical_potential`](@ref) reads; [`measure!`](@ref) never changes it.
[`OpenClose`](@ref) samples it by inserting and removing whole worldlines beside opening and
closing them, so a grand-canonical system is thermalised with it ([`thermalise!`](@ref)
throws otherwise), and [`AdvanceRecede`](@ref) also grows or shrinks the open worldline by a
whole worldline inside its exchange cycle. N stays in 0..`capacity`, the number of worldlines the system stores:
the sampled ensemble is the grand-canonical one restricted to N ≤ capacity, exact for that
restriction, and a capacity well above the largest N the run visits makes the restriction
immaterial ([`ParticleNumber`](@ref) shows how far the run reached). The estimators per
particle or per pair ([`PairDistance`](@ref), [`PermutationCycles`](@ref),
[`WindingSuperfluidFraction`](@ref)) take here the ratio of the ensemble averages of their
numerator and of their N-dependent denominator, rather than the mean of the per-sample
ratios; one built for this ensemble fits only a grand-canonical system, and [`measure!`](@ref)
throws an `ArgumentError` for one built for the canonical ensemble.
"""
struct GrandCanonical{V <: AbstractVector{Float64}} <: AbstractEnsemble
    μ::V # 1-element vector owned by one System, written by `tune_chemical_potential!` only
    capacity::Int
    GrandCanonical(μ::V, capacity::Int) where {V <: AbstractVector{Float64}} = new{V}(μ, capacity)
    function GrandCanonical(μ::Real; capacity::Integer)
        isfinite(μ) || throw(ArgumentError("μ must be finite, got $μ"))
        capacity >= 1 || throw(ArgumentError("capacity must be at least one particle, got $capacity"))
        return new{Vector{Float64}}(Float64[Float64(μ)], Int(capacity))
    end
end

own(e::Canonical) = e
own(e::GrandCanonical) = GrandCanonical(chemical_potential(e); capacity = e.capacity)

"""Number of worldlines the system stores: N itself in the canonical ensemble."""
stored_particles(::Canonical, N::Int) = N
stored_particles(e::GrandCanonical, N::Int) = e.capacity

function check_particle_number(::Canonical, N::Integer)
    N >= 1 || throw(ArgumentError("need at least one particle, got N = $N"))
    return nothing
end
function check_particle_number(e::GrandCanonical, N::Integer)
    0 <= N <= e.capacity || throw(ArgumentError("the initial N = $N must lie in 0..capacity = $(e.capacity)"))
    return nothing
end

# The integer state of a configuration, held in one array (`System.state`) so that a chain
# of a batch holds it as a view: the number of particles present and the open worldline of
# the worm algorithm. In the G sector (gap > 0) the head is bead `slice` of particle `head`;
# the `gap` links that follow it along the chain, and the `gap - 1` beads between them, are
# absent, so the tail is the bead `gap` links after the head. Their storage keeps stale
# positions and potentials. `gap == 0` is the Z sector. The G sector holds the worms with
# `gap ≤ limit`, the largest gap of the move that opened the worm, and `limit < M`, so the
# absent links lie on distinct slices.
#
# The observers of a configuration draw from streams of their own (`sample!`): the observable at position p of the
# tuple from the Philox stream `OBSERVER_STREAMS | p` of the observer key, from block `base` on, at every sample
# time. `position` is the position being observed, `next` the counter of its stream, `stop` the largest block
# reached in the sample, and `base` moves to `stop` when the sample ends, so every position draws blocks no earlier
# sample drew, whatever the order and the number of the observables. Between samples `stop == base`. A system of
# its own derives its observer key from its seed; a chain of a batch holds the key of its system.
const COUNT, HEAD, SLICE, GAP, LIMIT, INTERVAL = 1, 2, 3, 4, 5, 6
const OBSERVER_KEY, OBSERVER_BASE, OBSERVER_NEXT, OBSERVER_STOP, OBSERVER_POSITION = 7, 8, 9, 10, 11
const STATE_ENTRIES = 11

# The integer state of a `System` of its own: a mutable struct so its fields have their own
# alias class and stay in registers across stores to the system's arrays. A chain of a batch
# holds the same entries as a view into an integer array.
mutable struct IntegerState
    count::Int
    head::Int
    slice::Int
    gap::Int
    limit::Int
    interval::Int
    observer_base::UInt64
    observer_next::UInt64
    observer_stop::UInt64
    observer_position::Int
end
IntegerState(N::Int, interval::Int = 1) = IntegerState(N, 0, 0, 0, 0, interval, UInt64(0), UInt64(0), UInt64(0), 0)

@inline state_count(w::IntegerState) = w.count
@inline state_head(w::IntegerState) = w.head
@inline state_slice(w::IntegerState) = w.slice
@inline state_gap(w::IntegerState) = w.gap
@inline state_limit(w::IntegerState) = w.limit
@inline state_interval(w::IntegerState) = w.interval
@inline set_state_count!(w::IntegerState, n::Int) = (w.count = n)
@inline set_state_head!(w::IntegerState, h::Int) = (w.head = h)
@inline function set_state_worm!(w::IntegerState, head::Int, slice::Int, gap::Int, limit::Int)
    w.head, w.slice, w.gap, w.limit = head, slice, gap, limit
    return nothing
end
@inline set_state_interval!(w::IntegerState, k::Int) = (w.interval = k)
@inline observer_base(w::IntegerState) = w.observer_base
@inline observer_next(w::IntegerState) = w.observer_next
@inline observer_stop(w::IntegerState) = w.observer_stop
@inline set_observer_base!(w::IntegerState, n::UInt64) = (w.observer_base = n)
@inline set_observer_next!(w::IntegerState, n::UInt64) = (w.observer_next = n)
@inline set_observer_stop!(w::IntegerState, n::UInt64) = (w.observer_stop = n)
@inline observer_position(w::IntegerState) = w.observer_position
@inline set_observer_position!(w::IntegerState, p::Int) = (w.observer_position = p)
# A system of its own keeps no key: it is a function of its seed.
@inline set_observer_key!(::IntegerState, ::UInt64) = nothing
check_state(::IntegerState) = nothing

# bounds: a state vector has STATE_ENTRIES entries (enforced by check_state and Chains)
@inline state_count(w::AbstractVector{Int}) = @inbounds w[COUNT]
@inline state_head(w::AbstractVector{Int}) = @inbounds w[HEAD]
@inline state_slice(w::AbstractVector{Int}) = @inbounds w[SLICE]
@inline state_gap(w::AbstractVector{Int}) = @inbounds w[GAP]
@inline state_limit(w::AbstractVector{Int}) = @inbounds w[LIMIT]
@inline state_interval(w::AbstractVector{Int}) = @inbounds w[INTERVAL]
@inline set_state_count!(w::AbstractVector{Int}, n::Int) = (@inbounds w[COUNT] = n)
@inline set_state_head!(w::AbstractVector{Int}, h::Int) = (@inbounds w[HEAD] = h)
@inline function set_state_worm!(w::AbstractVector{Int}, head::Int, slice::Int, gap::Int, limit::Int)
    @inbounds w[HEAD], w[SLICE], w[GAP], w[LIMIT] = head, slice, gap, limit
    return nothing
end
@inline set_state_interval!(w::AbstractVector{Int}, k::Int) = (@inbounds w[INTERVAL] = k)
@inline observer_base(w::AbstractVector{Int}) = reinterpret(UInt64, @inbounds w[OBSERVER_BASE])
@inline observer_next(w::AbstractVector{Int}) = reinterpret(UInt64, @inbounds w[OBSERVER_NEXT])
@inline observer_stop(w::AbstractVector{Int}) = reinterpret(UInt64, @inbounds w[OBSERVER_STOP])
@inline set_observer_base!(w::AbstractVector{Int}, n::UInt64) = (@inbounds w[OBSERVER_BASE] = reinterpret(Int, n))
@inline set_observer_next!(w::AbstractVector{Int}, n::UInt64) = (@inbounds w[OBSERVER_NEXT] = reinterpret(Int, n))
@inline set_observer_stop!(w::AbstractVector{Int}, n::UInt64) = (@inbounds w[OBSERVER_STOP] = reinterpret(Int, n))
@inline set_observer_key!(w::AbstractVector{Int}, k::UInt64) = (@inbounds w[OBSERVER_KEY] = reinterpret(Int, k))
@inline observer_position(w::AbstractVector{Int}) = @inbounds w[OBSERVER_POSITION]
@inline set_observer_position!(w::AbstractVector{Int}, p::Int) = (@inbounds w[OBSERVER_POSITION] = p)
function check_state(w::AbstractVector{Int})
    length(w) == STATE_ENTRIES || error("the state vector does not hold $STATE_ENTRIES entries")
    return nothing
end

# The integer state of `src` in `dst`, the observer counter included. Its one caller, `copy_system!`, copies between a
# replica and its own chain of a batch (into the batch, back to the replica, and back after `anneal!`, whose
# resampling moves positions between chains, not their states), so the counter goes on in the streams of the one key
# it counts. Copying it to a system of another key would make that system draw again blocks it may have drawn.
function copy_state!(dst, src)
    set_state_count!(dst, state_count(src))
    set_state_worm!(dst, state_head(src), state_slice(src), state_gap(src), state_limit(src))
    set_state_interval!(dst, state_interval(src))
    set_observer_base!(dst, observer_base(src))
    set_observer_stop!(dst, observer_stop(src))
    return dst
end

# The counter cell of the stream of the observable being observed (`observer_next`), as a `PhiloxStream` reads it.
struct ObserverCounter{W}
    state::W
end
@inline Base.getindex(c::ObserverCounter) = observer_next(c.state)
@inline Base.setindex!(c::ObserverCounter, n::UInt64) = (set_observer_next!(c.state, n); c)

# The label of the stream of the observable being observed (`observer_position`), as a `PhiloxStream` reads it.
struct ObserverLabel{W}
    state::W
end
@inline stream_label(l::ObserverLabel) = OBSERVER_STREAMS | UInt64(observer_position(l.state))
PhiloxStream(key::UInt64, label::ObserverLabel, counter::ObserverCounter) = PhiloxStream{typeof(counter), typeof(label)}(key, label, counter)

# Sentinel for batched device `System` views that do not own a host thermalisation probe.
struct NoProbe end

"""
    System(potential, interaction = NoInteraction(); N, β, cell, M or τ, λ = 0.5,
           action = Primitive(), ensemble = Canonical(), time = PeriodicTime(), seed, initial_extent, cache_pairs, cell_slots = 0, cell_path = CellPath.Auto)

`N` bosons, each a closed imaginary-time worldline of `M` beads at inverse temperature `β`
(or an open worldline of `M` beads and `M - 1` links over projection time `β = (M - 1) τ`
when `time = `[`OpenTime`](@ref)`(trial)` for zero-temperature PIGS), in the simulation cell
`cell::`[`Box`](@ref) (periodic cubic or rectangular cells in `1 <= dim <= 3`,
coordinates in `[-L_d/2, L_d/2)` per axis `d`). `λ = ħ²/2m` sets the kinetic scale, and
`action` the factorisation of one time step: [`Primitive`](@ref), with an error of order τ²,
[`TakahashiImada`](@ref) or [`Chin`](@ref), of order τ⁴. `ensemble` is [`Canonical`](@ref), with N fixed, or
[`GrandCanonical`](@ref), where N is the initial particle number, 0 allowed, and varies up to
the capacity (refused on [`OpenTime`](@ref)). `time` is [`PeriodicTime`](@ref)`()` by default
or [`OpenTime`](@ref)`(trial)` with a concrete [`AbstractTrialWavefunction`](@ref PathIntegralMonteCarlo.AbstractTrialWavefunction). `L` must be at least √(160λβ)/64, about an eighteenth of the thermal wavelength
√(4πλβ), so that the periodic images of a free path over β are summed completely, and for an
exact propagator ([`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)) at least 8√(2λτ), so
that the images its pair links leave out weigh below e⁻⁸ per link. In one dimension, for a
core of radius a ([`HardRodInteraction`](@ref)`(a)`, or [`PairPotentialInteraction`](@ref)
with a [`HardCorePotential`](@ref)`(a)` or another core), the same bound holds for L - 2a,
the free length of a pair beside its core, where the image of the far face weighs below
e⁻¹⁶ per link. `L` must be a
whole multiple of the
[`periods`](@ref PathIntegralMonteCarlo.periods) of the potential. Give exactly one of the
bead count `M` and the time step `τ`: they are tied by τ = β/M (or τ = β/(M - 1) on
[`OpenTime`](@ref)), and `τ` must divide `β`.
Bead `j` of particle `p` is the column `positions(s)[:, j, p]`; bead `M` of `p` links to bead
1 of particle `permutation(s)[p]` (see [`permutation`](@ref)). The initial configuration
is the identity permutation with free closed paths started at uniform random points in
[-initial_extent, initial_extent)^dim. An interaction with a core (a pair link of zero
weight, such as a bead inside a hard sphere) instead starts every worldline straight, at one
uniform random point, and redraws a worldline that has a pair link of zero weight. In one
dimension, when the interaction forbids crossing ([`HardRodInteraction`](@ref)), the straight
worldlines start in order at spacing 2 initial_extent/N. A start that keeps a
pair link of zero weight, such as ordered worldlines closer than a finite core, throws an
`ArgumentError`. By
default `initial_extent` is three thermal cloud sizes of the potential
([`cloud_size`](@ref PathIntegralMonteCarlo.cloud_size)) and the whole box for a potential that does not
confine. `cell_slots` sets the room of each cell of the neighbour cell list (finite-range interactions in one to
three dimensions): `0` plans it from the mean occupancy and lets `thermalise!`, `measure!` and
`to_sector!` give the cells room when one fills (ADR 0127); a positive count pins it, which bounds the
memory of the list. A cell that fills beyond its slots is not an error either way: the queries scan
while `spilled_worldlines` is positive, and answer exactly the same. `cell_path` ([`CellPath`](@ref
PathIntegralMonteCarlo.CellPath)) pins the choice between cells and scan of every query, which a
test uses to compare the two; `query_paths` reports how the queries were answered. Every move makes the
same chain on every path, [`EventChainDisplace`](@ref) included, whose budgets are keyed by candidate
(ADR 0153).
A compact start matters for a trap in a large
box: particles placed on opposite sides are close through the periodic boundary, and a pair
potential that grows with distance can hold them there. For two particles in
`HarmonicTrap(k)` with `HarmonicInteraction(κ)` this is a local minimum of the potential energy
when κ > k/2, κkL²/(2(k + 2κ)) above the minimum at the centre for every box axis the pair
spans through the boundary. Started from `initial_extent = L/2` (two bosons, k = 1, κ = 2,
λ = 1/2, β = 1, M = 12, [`canonical_moves`](@ref)), 13 of 48 chains at L = 200 and 10 at
L = 50 were still in such a state after 250 000 steps, one at L = 32 spent part of its run
in it, and none at L = 16 did; at κ = k/2 and L = 200 none did. All random numbers come from the system's own `Xoshiro` seeded with
`seed`, any integer representable as an `Int128` (a fresh random seed by default,
returned by [`rng_seed`](@ref)), so every run can be reproduced. `cache_pairs` controls whether
the dense N x N x M pair-action table is allocated (by default `true` for interacting systems
whose table fits within 2 MiB, and `false` otherwise, evaluating pair links on the fly in
O(N M) memory). A new system is in
[`Sector.Z`](@ref Sector); the worm moves ([`OpenClose`](@ref)) take it into the G sector.
"""
struct System{
        P <: AbstractPotential, I <: AbstractInteraction, A <: AbstractAction, E <: AbstractEnsemble,
        T <: AbstractTimeBoundary,
        F1 <: AbstractVector{Float64}, F2 <: AbstractMatrix{Float64}, F3 <: AbstractArray{Float64, 3},
        Z <: AbstractVector{Int}, S, G <: AbstractRNG, H <: AbstractRNG, PR, W <: Workspace, K <: ForceCache,
        CL <: CellList,
    }
    dim::Int
    M::Int
    β::Float64
    τ::Float64
    cell::Box
    λ::Float64
    potential::P
    interaction::I
    action::A
    ensemble::E
    time::T
    # The arrays below are sized for the stored particles (`stored_particles`), N in the
    # canonical ensemble and the capacity in the grand-canonical one; particles 1..N are present.
    # Their types are parameters: a `System` of its own holds arrays, a chain of a batch
    # holds views into the batch's storage.
    r::F3            # dim × M × capacity
    pot::F2          # M × capacity: bead_potential at every bead, kept in step with r by every move
    radius::F1       # capacity: worldline bound, see refresh_bounds!
    pairs::F3        # capacity × capacity × M: pair action of link j of p against link j of q, see commit_pairs!
    next::Z          # capacity: the permutation on 1..N
    prev::Z          # capacity: inverse permutation on 1..N (prev[next[p]] == p)
    # STATE_ENTRIES: the particle count, written by insert_worldline! and remove_worldline!
    # only, the worm, written by set_worm! only, and the sampling interval (see COUNT)
    state::S
    seed::NTuple{2, UInt64}
    rng::G
    # The generator of the state-independent choices of the moves: which move, which window,
    # which particle of a fixed N. A system of its own draws them from `rng` itself; the chains
    # of a batch share one stream of them, so that they take the same branches side by side.
    choices::H
    probe::PR        # the energy thermalise! samples to set the interval, emptied on every call
    work::W
    force_cache::K
    cells::CL
end

# The bead count from exactly one of M and τ; 0 stands for "not given". The inputs are any
# Real, so the return type is declared: the array shapes below depend on it.
function bead_count(β::Real, M::Integer, τ::Real, time::AbstractTimeBoundary)::Int
    (M == 0) != (τ == 0) || throw(ArgumentError("give exactly one of the bead count M and the time step τ"))
    M == 0 || return Int(M)
    0 < τ < Inf || throw(ArgumentError("τ must be positive and finite, got $τ"))
    links = round(Int, Float64(β) / Float64(τ))
    isapprox(links * τ, β; rtol = 1.0e-8) || throw(ArgumentError("τ = $τ does not divide β = $β into whole time steps"))
    return time isa OpenTime ? links + 1 : links
end

# The box is periodic, so a potential that repeats along the axes must repeat across each
# periodic axis: L_d a whole multiple of each period to a relative 10⁻⁸, or the boundary is a seam in V.
function check_box(V::AbstractPotential, cell::Box)
    dim = cell.dim
    p = periods(V)
    isempty(p) || length(p) == dim || throw(ArgumentError("periods(V) must have one entry per axis or none, got $(length(p)) for dim = $dim"))
    for d in eachindex(p)
        Ld = cell.length[d]
        isfinite(Ld) || continue
        p[d] == 0 && continue
        isfinite(p[d]) || throw(ArgumentError("the potential has no period along axis $d, so every periodic box cuts it with a seam"))
        k = round(Ld / p[d])
        k >= 1 && abs(Ld - k * p[d]) <= 1.0e-8 * Ld && continue
        throw(ArgumentError("the box length L = $Ld along axis $d is not a whole multiple of the period $(p[d]) of the potential, so the periodic box cuts it with a seam; $(max(k, 1) * p[d]) fits"))
    end
    return nothing
end

# Smallest box side, in units of √σ with σ = 2λτ, for a pair propagator: the images its
# reading of a link leaves out (`link_geometry`) weigh below exp(-L²/(8σ)) = e⁻⁸ per link
# there. The energy of two hard-core bosons on a ring is 1.4·10⁻⁴ low at 8√σ, 0.019 at 6√σ
# and 0.49 at 4√σ. That of two contact bosons in two dimensions is 6 to 20 times closer
# from 6√σ on, which would lower their bound by about √σ only, so one bound serves every
# dimension; with a core of any size in two and three dimensions the bias at 8√σ is at most
# 2·10⁻⁵ of the energy (docs/derivations.md §18, §20).
const PAIR_PROPAGATOR_BOX = 8

# An exact propagator needs every periodic axis length at least PAIR_PROPAGATOR_BOX √σ. On the
# line a core of radius a takes 2a from the ring on which the relative coordinate of a pair moves,
# and the image of the far face of the core is one the reading of a pair link leaves out, so the
# free length L - 2a needs the same bound. In two and three dimensions the measured bias at
# L = 8√σ does not grow with the core, so the bound on L alone holds there (docs/derivations.md §20).
function check_pair_box(U::AbstractInteraction, cell::Box, τ::Float64, λ::Float64)
    interacting(U) && is_exact_propagator(U) || return nothing
    L = min_periodic_length(cell)
    isfinite(L) || return nothing
    Lmin = PAIR_PROPAGATOR_BOX * sqrt(2λ * τ)
    L >= Lmin || throw(ArgumentError("the box length L = $L is too small for a pair propagator at τ = $τ: L must be at least $(PAIR_PROPAGATOR_BOX)√(2λτ) = $Lmin, where the images its pair links leave out weigh below e⁻⁸ per link"))
    Lfree = cell.dim == 1 ? L - 2core_radius(U) : L
    Lfree >= Lmin || throw(ArgumentError("the free length $Lfree that the box leaves a pair beside its core is too small at τ = $τ: it must be at least $(PAIR_PROPAGATOR_BOX)√(2λτ) = $Lmin, where the image of the far face of the core weighs below e⁻¹⁶ per link"))
    return nothing
end

# The bead terms of a window are tabulated against every particle, so an interaction that
# declares them is a primitive pair potential of infinite range (see `has_bead_terms`).
function check_bead_terms(U::AbstractInteraction, dim::Int)
    if is_anisotropic(U)
        # Primitive anisotropic terms read bead terms from the 3D separation vector; exact
        # anisotropic pair propagators evaluate vector links in 2D or 3D without bead terms.
        term_all(t -> !is_anisotropic(t) || is_exact_propagator(t) || has_bead_terms(t), interaction_terms(U)) ||
            throw(ArgumentError("a primitive anisotropic interaction must declare has_bead_terms(U) = true"))
        if has_primitive_anisotropic(U)
            dim == 3 || throw(ArgumentError("a primitive anisotropic interaction needs dim = 3, got $dim"))
        else
            (dim == 2 || dim == 3) || throw(ArgumentError("an anisotropic pair propagator needs dim = 2 or 3, got $dim"))
        end
    end
    has_bead_terms(U) || return nothing
    is_exact_propagator(U) && throw(ArgumentError("an exact pair propagator has no bead terms: its link action does not separate"))
    isfinite(interaction_range(U)) && throw(ArgumentError("an interaction with bead terms must have an infinite interaction_range"))
    return nothing
end
function default_cache_pairs(
        interaction::AbstractInteraction, ensemble::AbstractEnsemble, N::Integer, β::Real, M::Integer, τ::Real,
        time::AbstractTimeBoundary,
    )
    interacting(interaction) || return false
    n = stored_particles(ensemble, Int(N))
    beads = M != 0 ? Int(M) : (0 < τ < Inf && 0 < β < Inf ? (round(Int, Float64(β) / Float64(τ)) + (time isa OpenTime ? 1 : 0)) : 0)
    n > 0 && beads > 0 || return false
    return Int64(n) * Int64(n) <= PAIR_CACHE_MAX_BYTES ÷ (8 * Int64(beads))
end

function System(
        potential::AbstractPotential, interaction::AbstractInteraction = NoInteraction();
        N::Integer, β::Real, cell::Box, M::Integer = 0, τ::Real = 0.0, λ::Real = 0.5,
        action::AbstractAction = Primitive(), ensemble::AbstractEnsemble = Canonical(),
        time::AbstractTimeBoundary = PeriodicTime(),
        seed::Integer = rand(RandomDevice(), UInt64),
        initial_extent::Real = min(min_periodic_half(cell), 3 * cloud_size(potential, Float64(λ), Float64(β))),
        cache_pairs::Bool = default_cache_pairs(interaction, ensemble, N, β, M, τ, time),
        cell_slots::Integer = 0, cell_path::CellPath.T = CellPath.Auto,
    )
    dim, beads, β, step, λ, U = check_system(potential, interaction, action, ensemble, time, N, seed, cell, β, M, τ, λ, initial_extent, cell_slots)
    n = stored_particles(ensemble, Int(N))
    coupled = coupled_forces(action, U)
    b = system_buffers(
        dim, beads, n, Int(N), β, cell, λ, Int128(seed), interacting(U) && cache_pairs, has_bead_terms(U), coupled,
        interacting(U) && isfinite(interaction_range(U)), interaction_range(U), cloud_size(potential, λ, β),
        Int(cell_slots), cell_path,
    )
    s = System(
        dim, beads, β, step, cell, λ, potential, U, action, own(ensemble), time, b.r, b.pot, b.radius, b.pairs, b.next, b.prev,
        b.state, b.seed, b.rng, b.rng, b.probe, b.work, b.force_cache, b.cells,
    )
    initialise_paths!(s, Float64(initial_extent))
    return s
end

# Every open axis of `cell` requires confinement so particles cannot escape to infinity, and a
# finite `cloud_size` for initialisation, open-axis cell grids, and tail proposals.
function check_open_axes(V::AbstractPotential, cell::Box, λ::Float64, β::Float64)
    is_all_periodic(cell) && return nothing
    for d in 1:(cell.dim)
        is_periodic(cell, d) && continue
        is_confining(V, d) ||
            throw(ArgumentError("axis $d is Open() in $cell, which requires a confining potential along that axis (is_confining(V, $d) is false)"))
    end
    σ = cloud_size(V, λ, β)
    0 < σ < Inf ||
        throw(ArgumentError("an open axis in $cell requires a positive finite cloud_size(V, λ, β), got $σ"))
    return nothing
end

# The pairs of `n` particles with the harmonic coupling κ give their relative motion the spring constant k + nκ in
# a trap k. On an open axis an attractive κ < 0 must leave it positive, or the partition function diverges.
function check_harmonic_coupling(V::AbstractPotential, U::AbstractInteraction, cell::Box, n::Int)
    κ = sum_terms(harmonic_coupling, U)
    (is_all_periodic(cell) || n < 2 || κ >= 0) && return nothing
    trap_strength(V) + n * κ > 0 ||
        throw(ArgumentError("an attractive HarmonicInteraction (κ = $κ) on an open axis needs a HarmonicTrap(k) with k + Nκ > 0 up to N = $n, got $cell"))
    return nothing
end
trap_strength(::AbstractPotential) = 0.0
trap_strength(V::HarmonicTrap) = V.k

# The checks of the `System` constructor, which `system_facts` makes too: the plain values, the
# potential in the box, the interaction prepared at the time step and checked against the box, the
# action with them. Returns the plain values and the prepared interaction.
function check_system(
        potential::AbstractPotential, interaction::AbstractInteraction, action::AbstractAction, ensemble::AbstractEnsemble,
        time::AbstractTimeBoundary,
        N::Integer, seed::Integer, cell::Box, β::Real, M::Integer, τ::Real, λ::Real, initial_extent::Real, cell_slots::Integer,
    )
    cell_slots >= 0 || throw(ArgumentError("cell_slots must not be negative, got $cell_slots"))
    cell_slots <= typemax(Int) || throw(ArgumentError("cell_slots must fit in an Int, got $cell_slots"))
    time isa OpenTime && !(ensemble isa Canonical) &&
        throw(ArgumentError("OpenTime requires the Canonical ensemble (fixed particle number); got $(typeof(ensemble).name.name)"))
    check_particle_number(ensemble, N)
    dim, β, λ = cell.dim, Float64(β), Float64(λ)
    beads, step = check_box_and_beads(cell, β, λ, Int(M), Float64(τ), seed, time)
    check_dimension(potential, dim)
    check_open_axes(potential, cell, λ, β)
    ext = Float64(initial_extent)
    0 < ext < Inf && ext <= min_periodic_half(cell) || throw(ArgumentError("initial_extent must be finite and lie in (0, L/2]"))
    check_box(potential, cell)
    U = prepare_interaction(interaction, dim, step, λ, cell)
    needs_fixed_particle_number(U) && !(ensemble isa Canonical) &&
        throw(ArgumentError("a Coulomb interaction on a slab needs the Canonical ensemble: without a sheet of the opposite charge the energy falls faster than linearly in the particle number, so no chemical potential bounds the grand-canonical sum over N"))
    check_pair_box(U, cell, step, λ)
    check_harmonic_coupling(potential, U, cell, stored_particles(ensemble, Int(N)))
    # A finite range describes a pair through its minimum image, which is unique only below L_d/2 on every periodic axis.
    reach = potential_range(U)
    Lmin = min_periodic_length(cell)
    isfinite(reach) && 2reach >= Lmin &&
        throw(ArgumentError("the interaction range $reach must be below half the shortest periodic cell length, L/2 = $(Lmin / 2)"))
    check_action(action, potential, U, beads, ensemble, time)
    check_bead_terms(U, dim)
    return dim, beads, β, step, λ, U
end

"""
    system_facts(potential, interaction = NoInteraction(); N, β, cell, M, τ, λ, action, ensemble, time, seed,
        initial_extent, cache_pairs, cell_slots, cell_path) -> SystemFacts

The checks of the [`System`](@ref) constructor with the same arguments, without building the system:
throws the `ArgumentError` that the constructor throws for a combination it refuses, and otherwise
returns the [`SystemFacts`](@ref) of the system it would build, in the closed sector. The constructor
makes these checks through the same function before it allocates. `cache_pairs` and `cell_path` are
accepted so that the keywords of a call to `System` validate unchanged; they are not checked. Placing
the worldlines is not part of it: a start that cannot be placed is refused only by the constructor.
"""
function system_facts(
        potential::AbstractPotential, interaction::AbstractInteraction = NoInteraction();
        N::Integer, β::Real, cell::Box, M::Integer = 0, τ::Real = 0.0, λ::Real = 0.5,
        action::AbstractAction = Primitive(), ensemble::AbstractEnsemble = Canonical(),
        time::AbstractTimeBoundary = PeriodicTime(),
        seed::Integer = 0,
        initial_extent::Real = min(min_periodic_half(cell), 3 * cloud_size(potential, Float64(λ), Float64(β))),
        cache_pairs::Bool = false, cell_slots::Integer = 0, cell_path::CellPath.T = CellPath.Auto,
    )
    dim, beads, β, step, λ, U = check_system(potential, interaction, action, ensemble, time, N, seed, cell, β, M, τ, λ, initial_extent, cell_slots)
    return SystemFacts(
        potential, U, action, time, dim, beads, β, step, cell, λ, stored_particles(ensemble, Int(N)), ensemble isa Canonical,
        ensemble isa Canonical ? 0.0 : chemical_potential(ensemble), Sector.Z, 0,
    )
end

# The checks of the plain values of the `System` constructor, and the bead count and time
# step they give. Not inlined, as `system_buffers`: the constructor is compiled for every
# potential, interaction, action and ensemble, and these parts of it once.
@noinline function check_box_and_beads(
        cell::Box, β::Float64, λ::Float64, M::Int, τ::Float64, seed::Integer, time::AbstractTimeBoundary,
    )
    0 < β < Inf && 0 < λ < Inf || throw(ArgumentError("β and λ must be positive and finite"))
    beads = bead_count(β, M, τ, time)
    beads >= 3 || throw(ArgumentError("need at least three beads per worldline, got M = $beads"))
    typemin(Int128) <= seed <= typemax(Int128) || throw(ArgumentError("seed must fit in an Int128"))
    # The image sums stop at MAX_IMAGES box lengths, where the Gaussian exp(-x²/4λt) of a
    # segment must have vanished: its relative weight there is exp(-IMAGES_VANISH) at the
    # bound. The longest segment any image sum spans is the closed loop of M links, t = β,
    # that starts every worldline; the windows and gaps of the moves span at most M - 1.
    Lmin = min_periodic_length(cell)
    (MAX_IMAGES * Lmin)^2 >= 4 * IMAGES_VANISH * λ * β ||
        throw(ArgumentError("the box length L = $Lmin is too small for β = $β: L must be at least $(sqrt(4 * IMAGES_VANISH * λ * β) / MAX_IMAGES), so that a free path over β reaches no further than $MAX_IMAGES box lengths"))
    return beads, β / link_count(time, beads)
end

# The arrays, generator and caches of a new `System` of `n` stored worldlines of which `N` are present.
@noinline function system_buffers(
        dim::Int, beads::Int, n::Int, N::Int, β::Float64, cell::Box, λ::Float64, seed::Int128, cached::Bool, beaded::Bool,
        coupled::Bool, is_pruned::Bool, range::Float64, σ_cloud::Float64, cell_slots::Int, cell_path::CellPath.T,
    )
    return (
        r = zeros(dim, beads, n), pot = zeros(beads, n), radius = zeros(n), pairs = cached ? zeros(n, n, beads) : zeros(0, 0, 0),
        next = collect(1:n), prev = collect(1:n), state = IntegerState(N, sweep_steps(N, beads)), seed = seed_words(seed),
        rng = Xoshiro(seed), probe = BinningAccumulator(), work = Workspace(dim, beads, n, cached, beaded, coupled),
        force_cache = ForceCache(dim, beads, n, coupled), cells = CellList(cell, n, is_pruned, range, λ, β, σ_cloud, cell_slots, cell_path),
    )
end

default_window(M::Int) = clamp(M ÷ 4, 2, M - 1)

# Steps in which the default window moves propose every bead of N worldlines of M beads once
# on average: the cost of one sample of an observable that reads the whole configuration,
# which evaluates every bead's terms once as a sweep does.
sweep_steps(N::Int, M::Int) = max(1, N * M ÷ default_window(M))

"""
ln of the free propagator over several links, ρ₀(x, y; t) on the torus up to normalisation
(see `torus_log_propagator`): the weight of all the paths a bridge from x to y can take.
"""
@inline free_log_propagator(s::System, x::AbstractVector{Float64}, y::AbstractVector{Float64}, t::Float64) =
    torus_log_propagator(x, y, s.cell, s.λ, t)

# Deep copy of immutable-setup / mutable-buffer structures for independent replicas.
duplicate(x::AbstractPotential) = x
duplicate(x::AbstractInteraction) = x
duplicate(x::AbstractAction) = x
duplicate(x::AbstractTimeBoundary) = x
duplicate(x::AbstractEnsemble) = own(x)
duplicate(x::Xoshiro) = copy(x)
duplicate(x::AbstractArray) = isbitstype(eltype(x)) ? copy(x) : map(duplicate, x)
duplicate(x::Tuple) = map(duplicate, x)
@generated function duplicate(x::T) where {T}
    isbitstype(T) && return :x
    return :($T($((:(duplicate(getfield(x, $i))) for i in 1:fieldcount(T))...)))
end

# The system `s` with the generator of `seed`, sharing nothing mutable with it.
function reseeded(s::System, seed::Int128)
    rng = Xoshiro(seed)
    state = duplicate(s.state)
    set_observer_base!(state, UInt64(0))
    set_observer_next!(state, UInt64(0))
    set_observer_stop!(state, UInt64(0))
    return System(
        s.dim, s.M, s.β, s.τ, s.cell, s.λ, s.potential, s.interaction, s.action, own(s.ensemble), s.time,
        duplicate(s.r), duplicate(s.pot), duplicate(s.radius), duplicate(s.pairs), duplicate(s.next), duplicate(s.prev), state,
        seed_words(seed), rng, rng, BinningAccumulator(), duplicate(s.work), duplicate(s.force_cache), duplicate(s.cells),
    )
end

# The system `s` copied at inverse temperature `β` with a fresh `Xoshiro(seed)` and rebuilt caches.
function reseeded(s::System, β::Float64, seed::Int128)
    τ = β / link_count(s)
    U = τ == s.τ ? s.interaction : prepare_interaction(s.interaction, s.dim, τ, s.λ, s.cell)
    rng = Xoshiro(seed)
    state = duplicate(s.state)
    set_observer_base!(state, UInt64(0))
    set_observer_next!(state, UInt64(0))
    set_observer_stop!(state, UInt64(0))
    copy_s = System(
        s.dim, s.M, β, τ, s.cell, s.λ, s.potential, U, s.action, own(s.ensemble), s.time,
        duplicate(s.r), zero(s.pot), duplicate(s.radius), zero(s.pairs), duplicate(s.next), duplicate(s.prev), state,
        seed_words(seed), rng, rng, BinningAccumulator(), duplicate(s.work), ForceCache(s.dim, s.M, capacity(s), coupled_forces(s)),
        CellList(s.cell, capacity(s), pruned(s), interaction_range(U), s.λ, β, cloud_size(s.potential, s.λ, β), cells_active(s) && s.cells.pinned ? cell_slots(s.cells) : 0, s.cells.path),
    )
    refresh_caches!(copy_s)
    return copy_s
end

"""
    generator(s::System) -> AbstractRNG

The random number generator of `s`. A move draws from it; inside `observe!` it is the observer stream of the
chain and of the position of the observable in its tuple, from which an observable that draws takes its numbers.
"""
generator(s::System) = s.rng

# The key of the observer streams of `s` (`sample!`): a function of the seed for a system of its own, the key its
# system handed to a chain of a batch (`copy_system!`).
@inline observer_key(s::System) = observer_key(s.state, s.seed)
@inline observer_key(::IntegerState, seed::NTuple{2, UInt64}) = observer_key(seed)
# bounds: w has STATE_ENTRIES >= OBSERVER_KEY entries by the System shape invariant
@inline observer_key(w::AbstractVector{Int}, ::NTuple{2, UInt64}) = reinterpret(UInt64, @inbounds w[OBSERVER_KEY])
# SplitMix64 of the seed words, apart from the replica seeds (`replica_seed`) by the first word of the mix.
@inline observer_key(seed::NTuple{2, UInt64}) = splitmix64(splitmix64(splitmix64(OBSERVER_STREAMS ⊻ seed[1]) ⊻ seed[2]))

# The view of `s` that its observables see (`sample!`): its random numbers come from the observer stream of the
# position being observed. One view serves every sample of a loop, since the position and the counter are cells of
# the integer state.
@inline observing(s::System) = with_rng(s, PhiloxStream(observer_key(s), ObserverLabel(s.state), ObserverCounter(s.state)))

# A `System` view sharing the mutable arrays of `s`, drawing its random numbers from `rng`.
function with_rng(s::System, rng::AbstractRNG)
    return System(
        s.dim, s.M, s.β, s.τ, s.cell, s.λ, s.potential, s.interaction, s.action, s.ensemble, s.time,
        s.r, s.pot, s.radius, s.pairs, s.next, s.prev, s.state, s.seed, rng, s.choices, s.probe, s.work, s.force_cache, s.cells,
    )
end

# A `System` view sharing the mutable arrays and RNG of `s` at inverse temperature `β`, time step `τ`,
# and prepared interaction `interaction` (of the same concrete type as `s.interaction`).
function with_stage(s::System, β::Float64, τ::Float64, interaction)
    return System(
        s.dim, s.M, β, τ, s.cell, s.λ, s.potential, interaction, s.action, s.ensemble, s.time,
        s.r, s.pot, s.radius, s.pairs, s.next, s.prev, s.state, s.seed, s.rng, s.choices, s.probe, s.work, s.force_cache, s.cells,
    )
end

# A `System` view sharing the mutable arrays and RNG of `s` at inverse temperature `β` and time step `τ`.
with_temperature(s::System, β::Float64, τ::Float64) = with_stage(s, β, τ, s.interaction)

"""
The values of a [`System`](@ref) that the constructors of the observables and the checks of
`thermalise!` and `measure!` read before their loop: its shape, its sector, and the traits of
its potential, interaction and action, evaluated once. The boundary code takes these plain
values instead of the `System`, so that it is compiled once and not again for every `System`
type; `SystemFacts(s)` is the one method of it that is specialised on the type of `s`, and the
methods on the facts are not inlined into the one-line methods of the `System` that call them
(docs/architecture/decisions/0146-boundary-facts.md). The types are kept for the messages only.
`SystemFacts(s)` runs at every `thermalise!` and `measure!` call, so each fact is a field or a
trait of constant cost; a fact that needs a loop is stored where its source is built.

Every observable constructor has a method that takes the facts in place of the system, with the
same arguments (and the accumulator of [`per_particle_accumulator`](@ref) where the type of the
observable depends on the ensemble), and `check_thermalise` takes them too: with the facts of
[`system_facts`](@ref) a combination is validated without building the system.
"""
struct SystemFacts
    dim::Int
    M::Int
    β::Float64
    τ::Float64
    cell::Box
    λ::Float64
    capacity::Int
    canonical::Bool
    μ::Float64
    sector::Sector.T
    worm_limit::Int                 # the largest gap of the open worm, 0 in Sector.Z
    potential_type::DataType
    no_potential::Bool              # NoPotential: a translation-invariant box
    confining::Bool
    confining_axes::NTuple{3, Bool} # per-axis confinement is_confining(V, d) for d = 1..dim (false beyond dim)
    cloud_size::Float64
    potential_gradient::Bool
    potential_hessian::Bool
    rotation_invariant::Bool
    potential_parameter_derivative::Bool
    # The traits of the interaction as a whole. For an InteractionSum each reduces over the terms as its trait
    # does (src/interaction_sum.jl), and each check reads it with that meaning: "any" for interacting,
    # exact_propagator, anisotropic and coupled_forces; "all" for bead_terms, virial, centroid_virial_gradient and
    # event_chain; the gradient and the Hessian of every pair-potential term of an isotropic sum; the largest
    # term for pair_cutoff and virial_boundary_jump.
    interaction_type::DataType
    interacting::Bool               # some term interacts
    exact_propagator::Bool          # some term is an exact propagator
    anisotropic::Bool               # some term is anisotropic
    interaction_gradient::Bool      # isotropic, and every pair-potential term has pair_gradient
    interaction_hessian::Bool       # isotropic, and every pair-potential term has pair_hessian
    vector_hessian::Bool            # anisotropic, and every pair-potential term has its Hessian tensor
    bead_terms::Bool                # every term has bead terms
    virial::Bool                    # every term has a pair virial (has_virial)
    centroid_virial_gradient::Bool  # every term has the gradient of the centroid virial
    pair_cutoff::Float64            # the largest cutoff of the terms
    virial_boundary_jump::Float64   # the largest weighted jump of a pair table at its outer cutoff
    box_moving_core_bounded::Bool   # no hard core moves with box scaling L → sL above MOVING_CORE_LIMIT
    cell_scaling::Bool              # every anisotropic term has known homogeneous scaling in (r, L)
    pair_action_scaling::Bool       # every exact propagator term has pair_action_gradients or pair_action_virial
    pressure_potential_gradient::Bool  # every isotropic pair-potential term has pair_gradient
    pressure_force_hessian::Bool    # every isotropic pair-potential term has pair_hessian (for coupled-force Pressure)
    pair_action_second_derivative::Bool # every term supports SpecificHeat (∂²_τ u for exact, linear in τ for primitive)
    pressure_virial_boundary_jump::Float64 # largest cutoff jump among terms without CutoffMode.TailCorrected
    # The derivative facts of the parameters of the interaction, one bit each (`term_facts`): bit 0 for
    # Parameter.Interaction, bit k for Parameter.InteractionTerm(k), read with `selected`.
    interaction_terms::Int          # the number of terms, 1 for an interaction that is not a sum
    interaction_parameter_derivative::UInt64
    vector_force_parameter_derivative::UInt64   # isotropic, or the derivative of the vector gradient
    pair_action_mixed_derivative::UInt64
    pair_virial_parameter_derivative::UInt64
    centroid_virial_parameter_derivative::UInt64
    scaled_away_core::UInt64        # a ScaledInteraction at scale 0 of an interaction (or sum) with a hard core
    moving_core_bounded::UInt64     # no hard core moves with the parameter at a/√(2λτ) above MOVING_CORE_LIMIT
    correlator_variance_finite::UInt64          # second-order parameter-derivative correlators have finite variance
    interaction_potential_terms::UInt64         # differentiated interaction has slice-local pair-potential terms
    interaction_exact_propagator_terms::UInt64  # differentiated interaction has link-local exact-propagator terms
    event_chain_potential::Bool     # event_chain_supported by the external potential
    event_chain::Bool               # event_chain_supported by every term
    action_type::DataType
    primitive::Bool
    coupled_forces::Bool            # a fourth-order action and some term that is a pair potential
    open_time::Bool                 # OpenTime (PIGS) rather than PeriodicTime (finite-T PIMC)
    has_hard_core::Bool             # has_impenetrable_core(U)
    trial_boundary::TrialBoundary.T # periodic boundary regularity of ψ_T for MixedEnergy
end

# Not inlined: the methods of the System that call it stay one call long, and this one is
# compiled once for each type of system.
@noinline SystemFacts(s::System) = SystemFacts(
    s.potential, s.interaction, s.action, s.time, s.dim, s.M, s.β, s.τ, s.cell, s.λ, capacity(s), fixed_particle_number(s),
    fixed_particle_number(s) ? 0.0 : chemical_potential(s), sector(s), state_limit(s.state),
)

# The facts from the components and the plain values: the traits are evaluated here only.
function SystemFacts(
        V::AbstractPotential, U::AbstractInteraction, A::AbstractAction, TB::AbstractTimeBoundary, dim::Int, M::Int, β::Float64, τ::Float64, cell::Box,
        λ::Float64, capacity::Int, canonical::Bool, μ::Float64, sector::Sector.T, worm_limit::Int,
    )
    confining = is_confining(V)
    cs = cloud_size(V, λ, β)
    return SystemFacts(
        dim, M, β, τ, cell, λ, capacity, canonical, μ, sector, worm_limit,
        typeof(V), V isa NoPotential, confining,
        (is_confining(V, 1), dim >= 2 && is_confining(V, 2), dim == 3 && is_confining(V, 3)),
        cs, has_gradient(V), has_hessian(V),
        is_rotation_invariant(V), has_parameter_derivative(V),
        typeof(U), interacting(U), is_exact_propagator(U), is_anisotropic(U), has_gradient(U), has_hessian(U), has_vector_hessian(U),
        has_bead_terms(U), has_virial(U), has_centroid_virial_gradient(U), pair_cutoff(U), virial_boundary_jump(U),
        box_moving_core_ratio(U) <= MOVING_CORE_LIMIT,
        term_all(t -> !is_anisotropic(t) || is_exact_propagator(t) || has_cell_scaling(t), interaction_terms(U)),
        term_all(t -> !is_exact_propagator(t) || !interacting(t) || has_pair_action_gradients(t) || has_pair_action_virial(t), interaction_terms(U)),
        term_all(t -> is_exact_propagator(t) || is_anisotropic(t) || has_gradient(t) || has_tail_gradient(t), interaction_terms(U)),
        term_all(t -> is_exact_propagator(t) || is_anisotropic(t) || has_hessian(t), interaction_terms(U)),
        term_all(t -> !is_exact_propagator(t) || !interacting(t) || has_pair_action_second_derivative(t), interaction_terms(U)),
        term_max(t -> has_tail_correction(t) ? 0.0 : virial_boundary_jump(t), interaction_terms(U)),
        length(interaction_terms(U)), term_facts(has_parameter_derivative, U),
        term_facts(t -> !has_primitive_anisotropic(t) || has_vector_gradient_parameter_derivative(t), U),
        term_facts(has_pair_action_mixed_derivative, U), term_facts(has_pair_virial_parameter_derivative, U),
        term_facts(has_centroid_virial_parameter_derivative, U), term_facts(scaled_away_core, U),
        term_facts(t -> moving_core_ratio(t) <= MOVING_CORE_LIMIT, U),
        term_facts(has_finite_correlator_variance, U),
        term_facts(has_potential_terms, U),
        term_facts(has_exact_propagator_terms, U),
        event_chain_supported(V),
        event_chain_supported(U),
        typeof(A), A isa Primitive, coupled_forces(A, U),
        TB isa OpenTime, has_impenetrable_core(U), trial_boundary_status(TB, cell, confining, cs),
    )
end

# The trait `f` of `U` in bit 0 and of its term k (`interaction_terms`) in bit k, for the parameters of the interaction.
function term_facts(f::F, U::AbstractInteraction) where {F}
    terms = interaction_terms(U)
    length(terms) < 64 || throw(ArgumentError("an interaction of $(length(terms)) terms has more than the 63 that the facts of its parameters hold"))
    return term_bits(f, terms, 1, UInt64(f(U)))
end
term_bits(f::F, ::Tuple{}, ::Int, bits::UInt64) where {F} = bits
term_bits(f::F, t::Tuple, k::Int, bits::UInt64) where {F} = term_bits(f, Base.tail(t), k + 1, bits | UInt64(f(first(t))) << k)

# whether the fact of the parameter `term` (0 for the whole interaction) holds
selected(bits::UInt64, term::Int) = (bits >> term) & 0x01 == 0x01

# bounds: `state` has STATE_ENTRIES entries (shape invariant below), and COUNT and GAP lie in
# 1:STATE_ENTRIES
"""
    nparticles(s::System) -> Int

Number of particles N in the current configuration: fixed in the [`Canonical`](@ref)
ensemble, and in 0..capacity in the [`GrandCanonical`](@ref) one, where it changes as
[`OpenClose`](@ref) inserts and removes worldlines and [`AdvanceRecede`](@ref) advances and
recedes the worm by whole worldlines.
"""
nparticles(s::System) = state_count(s.state)

"""Number of worldlines `s` stores, the largest particle number it can hold."""
capacity(s::System) = size(s.r, 3)

"""
    chemical_potential(s)

The chemical potential μ of a [`GrandCanonical`](@ref) system `s`, the value its moves use
now. It changes only in [`tune_chemical_potential!`](@ref). Throws an `ArgumentError` for a
[`Canonical`](@ref) system, which has none.
"""
chemical_potential(s::System) = chemical_potential(s.ensemble)
# bounds: GrandCanonical stores μ in a 1-element vector fixed by its constructor
@inline chemical_potential(e::GrandCanonical) = @inbounds e.μ[1]
chemical_potential(::Canonical) = throw(ArgumentError("a canonical system has no chemical potential"))

# bounds: GrandCanonical stores μ in a 1-element vector fixed by its constructor
@inline set_chemical_potential!(s::System, μ::Float64) = (@inbounds s.ensemble.μ[1] = μ; nothing)

"""Whether the particle number of `s` is fixed: the canonical ensemble."""
fixed_particle_number(s::System) = s.ensemble isa Canonical

"""Whether `s` has open imaginary-time paths ([`OpenTime`](@ref), PIGS)."""
@inline is_open_time(s::System) = s.time isa OpenTime

@inline link_count(s::System) = link_count(s.time, s.M)

# Single-particle trial wavefunction log-ratio on slice `j` when particle `p` moves to `x_new`.
@inline log_trial_diff(::PeriodicTime, ::System, ::Int, ::Int, ::AbstractVector{Float64}) = 0.0
@inline function log_trial_diff(tb::OpenTime, s::System, j::Int, p::Int, x_new::AbstractVector{Float64})
    n = nparticles(s)
    return log_trial_diff(tb.trial, view(s.r, :, j, 1:n), p, x_new, s.cell, view(s.work.slice, :, 1:n))
end
@inline log_trial_diff(s::System, j::Int, p::Int, x_new::AbstractVector{Float64}) = log_trial_diff(s.time, s, j, p, x_new)

@inline function local_energy_slice(s::System, j::Int)
    n = nparticles(s)
    R = view(s.r, :, j, 1:n)
    g = view(s.work.slice, :, 1:n)
    return local_energy_with_buffer!(g, s.time.trial, s.potential, s.interaction, R, s.cell, s.λ, s.τ)
end

function local_energy(s::System, j::Integer)
    is_open_time(s) || throw(ArgumentError("local_energy(s, j) requires an OpenTime system"))
    1 <= j <= s.M || throw(ArgumentError("slice index j must lie in 1:$(s.M), got $j"))
    check_pointwise_pair_potential(s.interaction, s.cell, "local_energy")
    return local_energy_slice(s, Int(j))
end

"""Number of beads M per worldline."""
nslices(s::System) = s.M

"""Imaginary time step τ = β/M (or τ = β/(M - 1) on [`OpenTime`](@ref))."""
timestep(s::System) = s.τ

"""
    cell(s::System) -> Box

The simulation [`Box`](@ref) of `s`.
"""
cell(s::System) = s.cell

seed_words(seed::Int128) = (reinterpret(UInt128, seed) % UInt64, (reinterpret(UInt128, seed) >> 64) % UInt64)
seed_value(words::NTuple{2, UInt64}) = reinterpret(Int128, UInt128(words[1]) | (UInt128(words[2]) << 64))

"""Seed of the random number generator of `s`; `System(...; seed = rng_seed(s))` repeats the run."""
rng_seed(s::System) = seed_value(s.seed)

# The chain label of the samples of `s` in an accumulator (see `BinningAccumulator`): a hash of its seed, odd and so
# never the stream 0 of the samples added by hand, which `measure!` takes over. This identifies which chain a sample
# belongs to in an accumulator; `stream_label(::ObserverLabel)` and `OBSERVER_KEY` are separate and key the Philox
# stream the observables draw random numbers from.
chain_label(s::System) = (h = splitmix64(splitmix64(s.seed[1]) ⊻ s.seed[2]); reinterpret(Int128, (UInt128(h) << 64) | (splitmix64(h) | 1)))

"""
    sector(s::System) -> Sector.T

`Sector.Z` when every worldline is closed, `Sector.G` while a worm is open. Observables of
closed configurations are measured in the Z sector only, the G-sector estimators in both (see
[`measure!`](@ref)); in the G sector the beads of the worm's gap hold stale positions.
"""
sector(s::System) = state_gap(s.state) == 0 ? Sector.Z : Sector.G

worm_open(s::System) = state_gap(s.state) > 0

"""The open worldline of `s` as `(; head, slice, gap, limit)`, all zero in the Z sector (see `COUNT`)."""
worm_state(s::System) = (head = state_head(s.state), slice = state_slice(s.state), gap = state_gap(s.state), limit = state_limit(s.state))

"""
    worm_gap(s::System) -> Int

Number of links missing from the open worldline: the head is `worm_gap(s)` links before the
tail along the chain, and the `worm_gap(s) - 1` beads between them are absent. It lies in
1..m̄ in [`Sector.G`](@ref Sector), with m̄ the largest gap of the [`OpenClose`](@ref) that
opened the worm, and is 0 in `Sector.Z`.
"""
worm_gap(s::System) = state_gap(s.state)

"""
    worm_head(s::System) -> @NamedTuple{particle::Int, slice::Int}

The head of the open worldline in [`Sector.G`](@ref Sector): its position is
`positions(s)[:, slice, particle]`, and its outgoing link is the first absent one. Throws an
`ArgumentError` in `Sector.Z`, where every worldline is closed.
"""
function worm_head(s::System)
    worm_open(s) || throw(ArgumentError("the worm head is defined in Sector.G only"))
    return (particle = state_head(s.state), slice = state_slice(s.state))
end

"""
    worm_tail(s::System) -> @NamedTuple{particle::Int, slice::Int}

The tail of the open worldline in [`Sector.G`](@ref Sector), the bead [`worm_gap`](@ref)
links after the head along the chain: its position is `positions(s)[:, slice, particle]`, and
its incoming link is the last absent one. It lies on the head's particle or, past slice M, on
the particle that follows it in the permutation. Throws an `ArgumentError` in `Sector.Z`.
"""
function worm_tail(s::System)
    worm_open(s) || throw(ArgumentError("the worm tail is defined in Sector.G only"))
    head, slice, gap = worm_state(s)
    j = slice + gap
    return j <= s.M ? (particle = head, slice = j) : (particle = s.next[head], slice = j - s.M)
end

"""
The potential term of the action at one bead, which enters the weight as exp(-τ·): V(x) for
[`Primitive`](@ref), W(x) = V(x) + (τ²λ/12)|∇V(x)|² for [`TakahashiImada`](@ref) and
c V + d τ²λ|∇V|² for [`Chin`](@ref), whose weights depend on the parity of the slice `j` of the
bead. Every move evaluates the potential through this function, and the cache `pot` holds its
values.
Where the forces are coupled (`coupled_forces`) the squared gradient is not a term per bead:
this is V(x), and the slices carry the rest (`force_sum`).
"""
Base.@propagate_inbounds bead_potential(s::System, x::AbstractVector{Float64}, j::Int) =
    scale_endpoint(s.time, j, s.M, bead_potential(s.action, s, x, j))
Base.@propagate_inbounds bead_potential(::Primitive, s::System, x::AbstractVector{Float64}, ::Int) =
    potential(s.potential, x) + interaction_self_energy(s.interaction)
function bead_potential(::TakahashiImada, s::System, x::AbstractVector{Float64}, ::Int)
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return potential(s.potential, x) + v_self
    v = potential_and_gradient!(s.work.gradient, s.potential, x)
    return v + v_self + s.τ^2 * s.λ / 12 * sum_abs2(s.work.gradient)
end
function bead_potential(a::Chin, s::System, x::AbstractVector{Float64}, j::Int)
    c, d = slice_weights(a, j)
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return c * (potential(s.potential, x) + v_self)
    v = potential_and_gradient!(s.work.gradient, s.potential, x)
    return c * (v + v_self) + d * s.τ^2 * s.λ * sum_abs2(s.work.gradient)
end

function bead_potential_at(::TakahashiImada, s::System, x::AbstractVector{Float64}, j::Int, τ::Float64)
    v = potential_and_gradient!(s.work.gradient, s.potential, x)
    val = v + interaction_self_energy(s.interaction) + τ^2 * s.λ / 12 * sum_abs2(s.work.gradient)
    return scale_endpoint(s.time, j, s.M, val)
end
function bead_potential_at(a::Chin, s::System, x::AbstractVector{Float64}, j::Int, τ::Float64)
    c, d = slice_weights(a, j)
    v = potential_and_gradient!(s.work.gradient, s.potential, x)
    val = c * (v + interaction_self_energy(s.interaction)) + d * τ^2 * s.λ * sum_abs2(s.work.gradient)
    return scale_endpoint(s.time, j, s.M, val)
end

"""
Whether the link from bead `j` of particle `q` to its successor is present. In the G sector
the links at chain positions slice .. slice + gap - 1 from the head are absent; as gap < M
they lie on the head's particle and, past slice M, on its successor. On [`OpenTime`](@ref)
links `1..(M - 1)` are present and link `M` is absent.
"""
@inline link_present(s::System, q::Int, j::Int) = link_present(s.time, s, q, j)
@inline link_present(::OpenTime, s::System, ::Int, j::Int) = j < s.M
function link_present(::PeriodicTime, s::System, q::Int, j::Int)
    gap = state_gap(s.state)
    gap == 0 && return true
    head, slice = state_head(s.state), state_slice(s.state)
    last = slice + gap - 1
    q == head && slice <= j <= last && return false
    return !(last > s.M && q == s.next[head] && j <= last - s.M)
end

"""
Whether bead `j` of particle `q` is present: in the G sector the g - 1 beads between the head
and the tail are absent, which are the beads whose outgoing link is absent, except the head.
On [`OpenTime`](@ref) all `M` beads are present.
"""
@inline bead_present(s::System, q::Int, j::Int) = bead_present(s.time, s, q, j)
@inline bead_present(::OpenTime, ::System, ::Int, ::Int) = true
@inline bead_present(::PeriodicTime, s::System, q::Int, j::Int) =
    link_present(s, q, j) || (q == state_head(s.state) && j == state_slice(s.state))

# ---------------------------------------------------------------------------------------------
# The force term of the Takahashi-Imada action with a pair potential (docs/derivations.md
# §17): slice j carries exp(-τ (τ²λ/12) Σ_p |F_p|²) over its present beads, with the total
# force F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q) from the present beads q of the same slice. It
# is a function of the whole slice. The system caches the forces and their sum per slice
# (`ForceCache`); a move loads a slice with `load_forces!`, edits its beads with `move_bead!`,
# and saves the candidate force state for an acceptance-time commit, all in O(N) pair gradients.

coupled_forces(s::System) = coupled_forces(s.action, s.interaction)

"""The factor of the force sum on slice `j` in the action: ln π holds -Σ_j `force_weight(s, j)` Σ_p |F_p|²."""
force_weight_at(::TakahashiImada, τ::Float64, λ::Float64, ::Int) = τ^3 * λ / 12
force_weight_at(a::Chin, τ::Float64, λ::Float64, j::Int) = last(slice_weights(a, j)) * τ^3 * λ
@inline force_weight_at(a::AbstractAction, ::PeriodicTime, τ::Float64, λ::Float64, j::Int, ::Int) =
    force_weight_at(a, τ, λ, j)
@inline force_weight_at(a::AbstractAction, tb::OpenTime, τ::Float64, λ::Float64, j::Int, M::Int) =
    endpoint_factor(tb, j, M) * force_weight_at(a, τ, λ, j)
@inline force_weight(s::System, j::Int) = force_weight_at(s.action, s.time, s.τ, s.λ, j, s.M)
@inline force_weight(s::System) = s.τ^3 * s.λ / 12

"""
Pair action of a link leaving slice `j` with the reading `link` of [`link_geometry`](@ref PathIntegralMonteCarlo.link_geometry)
(squared separations `rr`, `rr′` and squared relative displacement `dd`, which each term of a sum
takes in its own convention, `term_link`): for [`Chin`](@ref) with a primitive pair potential the ends carry
the slice weights c_j and c_{j+1}, -τ/2 (c_j U(r) + c_{j+1} U(r′)); every other combination
calls [`pair_action`](@ref PathIntegralMonteCarlo.pair_action) directly.
"""
@inline slice_pair_action_at(s::System, link::Tuple, τ::Float64, j::Int) = slice_pair_action_at(s, s.interaction, link, τ, j)
# the same for the interaction `U` in place of that of `s`, on the reading of `s`'s interaction (the base of a derivative)
@inline function slice_pair_action_at(s::System, U::AbstractInteraction, link::Tuple, τ::Float64, j::Int)
    return sum_terms(t -> term_link_action(s, t, link, τ, j), U)
end
# one term on the reading of the interaction, in its own convention (`term_link`); an anisotropic term of a `vector_link`
# sum from the bead terms of the separation vectors of the two ends that the reading carries
@inline term_link_action(s::System, t::AbstractInteraction, link::Tuple, τ::Float64, j::Int) =
    slice_term_pair_action(s, t, term_link(t, link)..., τ, j)
@inline function term_link_action(s::System, t::AbstractInteraction, link::NTuple{11, Float64}, τ::Float64, j::Int)
    if is_anisotropic(t)
        if is_exact_propagator(t)
            return pair_action_vec(t, link[6], link[7], link[8], link[9], link[10], link[11], τ, s.λ)
        end
        if has_exact_anisotropic(s.interaction)
            g = bead_term_vec(t, min_image(link[6], s.cell, 1), min_image(link[7], s.cell, 2), min_image(link[8], s.cell, 3))
            g′ = bead_term_vec(t, min_image(link[9], s.cell, 1), min_image(link[10], s.cell, 2), min_image(link[11], s.cell, 3))
        else
            g = bead_term_vec(t, link[6], link[7], link[8])
            g′ = bead_term_vec(t, link[9], link[10], link[11])
        end
        if s.action isa Chin && coupled_forces(s.action, t)
            c1, _ = slice_weights(s.action, j)
            c2, _ = slice_weights(s.action, j + 1)
            return 0.5 * (c1 * bead_pair_action(t, g, g, τ) + c2 * bead_pair_action(t, g′, g′, τ))
        end
        return bead_pair_action(t, g, g′, τ)
    end
    return slice_term_pair_action(s, t, term_link(t, link)..., τ, j)
end
@inline slice_pair_action_at(s::System, rr::Float64, rr′::Float64, dd::Float64, τ::Float64, j::Int) =
    slice_pair_action_at(s, (rr, rr′, dd), τ, j)
# one term: the weights apply to a pair potential, whose force term couples the slice, and not to an exact propagator
@inline function slice_term_pair_action(s::System, U::AbstractInteraction, rr::Float64, rr′::Float64, dd::Float64, τ::Float64, j::Int)
    if s.action isa Chin && coupled_forces(s.action, U)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        u1 = pair_action(U, rr, rr, 0.0, τ, s.λ)
        u2 = pair_action(U, rr′, rr′, 0.0, τ, s.λ)
        return 0.5 * (c1 * u1 + c2 * u2)
    end
    return pair_action(U, rr, rr′, dd, τ, s.λ)
end
@inline slice_pair_action(s::System, link::Tuple, j::Int) = slice_pair_action_at(s, link, s.τ, j)
@inline slice_pair_action(s::System, rr::Float64, rr′::Float64, dd::Float64, j::Int) =
    slice_pair_action_at(s, (rr, rr′, dd), s.τ, j)

"""∂/∂τ of [`slice_pair_action`](@ref) for [`ThermodynamicEnergy`](@ref)."""
@inline slice_pair_action_derivative(s::System, link::Tuple, j::Int) = slice_pair_action_derivative(s, s.interaction, link, j)
@inline function slice_pair_action_derivative(s::System, U::AbstractInteraction, link::Tuple, j::Int)
    return sum_terms(t -> term_link_action_derivative(s, t, link, j), U)
end
@inline term_link_action_derivative(s::System, t::AbstractInteraction, link::Tuple, j::Int) =
    slice_term_pair_action_derivative(s, t, term_link(t, link)..., j)
@inline function term_link_action_derivative(s::System, t::AbstractInteraction, link::NTuple{11, Float64}, j::Int)
    if is_anisotropic(t)
        if is_exact_propagator(t)
            return pair_action_derivative_vec(t, link[6], link[7], link[8], link[9], link[10], link[11], s.τ, s.λ)
        end
        if has_exact_anisotropic(s.interaction)
            g = bead_term_vec(t, min_image(link[6], s.cell, 1), min_image(link[7], s.cell, 2), min_image(link[8], s.cell, 3))
            g′ = bead_term_vec(t, min_image(link[9], s.cell, 1), min_image(link[10], s.cell, 2), min_image(link[11], s.cell, 3))
        else
            g = bead_term_vec(t, link[6], link[7], link[8])
            g′ = bead_term_vec(t, link[9], link[10], link[11])
        end
        if s.action isa Chin && coupled_forces(s.action, t)
            c1, _ = slice_weights(s.action, j)
            c2, _ = slice_weights(s.action, j + 1)
            return 0.5 * (c1 * bead_pair_action_derivative(t, g, g, s.τ) + c2 * bead_pair_action_derivative(t, g′, g′, s.τ))
        end
        return bead_pair_action_derivative(t, g, g′, s.τ)
    end
    return slice_term_pair_action_derivative(s, t, term_link(t, link)..., j)
end
@inline slice_pair_action_derivative(s::System, rr::Float64, rr′::Float64, dd::Float64, j::Int) =
    slice_pair_action_derivative(s, (rr, rr′, dd), j)
@inline function slice_term_pair_action_derivative(s::System, U::AbstractInteraction, rr::Float64, rr′::Float64, dd::Float64, j::Int)
    if s.action isa Chin && coupled_forces(s.action, U)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        du1 = pair_action_derivative(U, rr, rr, 0.0, s.τ, s.λ)
        du2 = pair_action_derivative(U, rr′, rr′, 0.0, s.τ, s.λ)
        return 0.5 * (c1 * du1 + c2 * du2)
    end
    return pair_action_derivative(U, rr, rr′, dd, s.τ, s.λ)
end

@inline function slice_bead_pair_action_at(s::System, U::AbstractInteraction, g::Float64, g′::Float64, τ::Float64, j::Int)
    if s.action isa Chin && coupled_forces(s.action, U)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        return 0.5 * (
            c1 * bead_pair_action(U, g, g, τ) +
                c2 * bead_pair_action(U, g′, g′, τ)
        )
    end
    return bead_pair_action(U, g, g′, τ)
end
@inline slice_bead_pair_action_at(s::System, g::Float64, g′::Float64, τ::Float64, j::Int) =
    slice_bead_pair_action_at(s, s.interaction, g, g′, τ, j)
@inline slice_bead_pair_action(s::System, g::Float64, g′::Float64, j::Int) =
    slice_bead_pair_action_at(s, g, g′, s.τ, j)

@inline function slice_bead_pair_action_derivative(s::System, g::Float64, g′::Float64, j::Int)
    if s.action isa Chin && coupled_forces(s)
        c1, _ = slice_weights(s.action, j)
        c2, _ = slice_weights(s.action, j + 1)
        return 0.5 * (
            c1 * bead_pair_action_derivative(s.interaction, g, g, s.τ) +
                c2 * bead_pair_action_derivative(s.interaction, g′, g′, s.τ)
        )
    end
    return bead_pair_action_derivative(s.interaction, g, g′, s.τ)
end

"""
Number of particles a trial slice can hold: those present and the one a worldline insertion
adds, which takes the label N + 1.
"""
trial_particles(s::System) = min(nparticles(s) + 1, capacity(s))

"""
Copy the beads of slice `j` and which of them are present into the trial slice
(`work.trial`, `work.present`). An absent bead keeps its stale position there and exerts no
force; so does the label N + 1, which no particle holds yet.
"""
function load_slice!(s::System, j::Int)
    checkbounds(s.r, :, j, :)
    x, present = s.work.trial, s.work.present
    n = nparticles(s)
    @inbounds for p in 1:n # bounds: the check above and the System shape invariant
        present[p] = bead_present(s, p, j)
        for d in 1:s.dim
            x[d, p] = s.r[d, j, p]
        end
    end
    n < capacity(s) && (present[n + 1] = false)
    return nothing
end

"""
Write the total force on every present bead of the trial slice to `work.forces` and return
that array: column p holds ∇V(x_p) + Σ_q ∇U(x_p - x_q) over the present q ≠ p, the
separation taken at its minimum image. Columns of absent beads are not written.
"""
function slice_forces!(s::System)
    x, present, F, g = s.work.trial, s.work.present, s.work.forces, s.work.gradient
    n = trial_particles(s)
    # bounds: here and below p, q ∈ 1:n ⊆ 1:capacity, d ∈ 1:dim, and the three buffers are
    # dim × capacity, capacity and dim × capacity by the System shape invariant
    @inbounds for p in 1:n
        present[p] || continue
        potential_and_gradient!(g, s.potential, view(x, :, p))
        for d in 1:s.dim
            F[d, p] = g[d]
        end
    end
    # bounds: p, q ∈ 1:n ≤ capacity, d ∈ 1:s.dim on x, present, F, g by the System shape invariant
    @inbounds for p in 1:(n - 1)
        present[p] || continue
        for q in (p + 1):n
            present[q] || continue
            Δv = Separation(view(x, :, p), view(x, :, q), s.cell)
            h = pair_gradient_vec(s.interaction, Δv, squared_norm(Δv))
            for d in 1:s.dim
                f = gradient_component(h, Δv, d)
                F[d, p] += f
                F[d, q] -= f
            end
        end
    end
    return F
end

"""Σ_p |F_p|² over the present beads of the trial slice."""
function trial_force_sum(s::System)
    F, present = slice_forces!(s), s.work.present
    total = 0.0
    @inbounds for p in 1:trial_particles(s) # bounds: see slice_forces!
        present[p] || continue
        for d in 1:s.dim
            total += F[d, p]^2
        end
    end
    return total
end

"""
Mark slice `j`, or every slice, of the force cache as stale while its configuration changes.
An accepted proposal clears the marks for the slices whose candidate forces it commits.
"""
function invalidate_forces!(s::System, j::Int)
    coupled_forces(s) || return nothing
    s.force_cache.stale[j] = true
    return nothing
end
function invalidate_forces!(s::System)
    coupled_forces(s) || return nothing
    fill!(s.force_cache.stale, true)
    return nothing
end

"""
Load slice `j` into the trial slice (`load_slice!`) together with the total force on each of
its beads, `work.forces`, from the cache (recomputed first if the slice is stale), and return
Σ_p |F_p|² over its present beads.
"""
function load_forces!(s::System, j::Int)
    c = s.force_cache
    load_slice!(s, j)
    n = trial_particles(s)
    if c.stale[j]
        total = trial_force_sum(s)
        F, present = s.work.forces, s.work.present
        # bounds: j ∈ 1:M is checked by load_slice!, p ∈ 1:n ⊆ 1:capacity, d ∈ 1:dim, and
        # c.forces is dim × M × capacity by the constructor; work.forces and work.present are
        # dim × capacity and capacity
        @inbounds for p in 1:n, d in 1:s.dim
            present[p] || (F[d, p] = 0.0)
            c.forces[d, j, p] = F[d, p]
        end
        c.sums[j] = total
        c.stale[j] = false
        c.scales[j] = 0.0
    else
        F = s.work.forces
        @inbounds for p in 1:n, d in 1:s.dim # bounds: as above, and work.forces is dim × capacity
            F[d, p] = c.forces[d, j, p]
        end
    end
    c.running[1] = c.scales[j]
    return c.sums[j]
end

"""
Save the current trial force slice as a proposal candidate. Its sum is recomputed from the
updated force vectors in the same order as `trial_force_sum`.
"""
function propose_forces!(s::System, j::Int)
    c, F, present = s.force_cache, s.work.forces, s.work.present
    n = trial_particles(s)
    total = 0.0
    checkbounds(c.proposal_forces, :, j, :)
    # bounds: j by the check above; p ∈ 1:capacity, d ∈ 1:dim, and work.forces and
    # work.present are dim × capacity and capacity by the System shape invariant
    @inbounds for p in 1:capacity(s), d in 1:s.dim
        is_present = p <= n && present[p]
        f = is_present ? F[d, p] : 0.0
        c.proposal_forces[d, j, p] = f
        is_present && (total += f^2)
    end
    c.proposal_sums[j] = total
    c.proposal_scales[j] = c.running[1]
    c.proposed[j] = true
    return nothing
end

"""
Commit or discard every candidate force slice. This is called after all accepted position,
permutation and worm updates, so the committed columns correspond to the stored configuration.
"""
function finish_force_proposal!(s::System, accepted::Bool)
    coupled_forces(s) || return nothing
    c = s.force_cache
    for j in eachindex(c.proposed)
        c.proposed[j] || continue
        if accepted
            # bounds: proposed slices have candidates in every force-cache column
            @inbounds for p in 1:capacity(s), d in 1:s.dim
                c.forces[d, j, p] = c.proposal_forces[d, j, p]
            end
            c.sums[j] = c.proposal_sums[j]
            c.scales[j] = c.proposal_scales[j]
            c.stale[j] = false
        end
        c.proposed[j] = false
    end
    return nothing
end

"""
Exchange the force-cache columns of particles `p` and `q` on slice `j`, including staged
proposal forces when the proposal has changed that slice. The force sum and stale state are
unchanged by relabelling.
"""
function exchange_force_columns!(s::System, j::Int, p::Int, q::Int)
    coupled_forces(s) || return nothing
    c = s.force_cache
    checkbounds(c.forces, :, j, p)
    checkbounds(c.forces, :, j, q)
    # bounds: the checks above, and proposal_forces has the shape of forces by the constructor
    @inbounds for d in 1:s.dim
        c.forces[d, j, p], c.forces[d, j, q] = c.forces[d, j, q], c.forces[d, j, p]
        if c.proposed[j]
            c.proposal_forces[d, j, p], c.proposal_forces[d, j, q] =
                c.proposal_forces[d, j, q], c.proposal_forces[d, j, p]
        end
    end
    return nothing
end

function exchange_proposal_force_columns!(s::System, j::Int, p::Int, q::Int)
    coupled_forces(s) || return nothing
    c = s.force_cache
    c.proposed[j] || return nothing
    checkbounds(c.proposal_forces, :, j, p)
    checkbounds(c.proposal_forces, :, j, q)
    # bounds: the checks above
    @inbounds for d in 1:s.dim
        c.proposal_forces[d, j, p], c.proposal_forces[d, j, q] =
            c.proposal_forces[d, j, q], c.proposal_forces[d, j, p]
    end
    return nothing
end

"""Σ_p |F_p|² over the present beads of slice `j`, from the cache."""
function force_sum(s::System, j::Int)
    checkbounds(s.force_cache.stale, j)
    s.force_cache.stale[j] && return load_forces!(s, j)
    return s.force_cache.sums[j]
end

"""
Put particle `p` of the loaded slice (`load_forces!`) at `x`, present if `now`, and update
`work.forces` to the forces of the new slice in O(N) pair gradients: the force on every other
present bead changes by the pair gradient of the bead at its old position, taken away, and at
its new one, added, and the force on `p` is computed afresh. Returns the change of
Σ_q |F_q|² over the present beads. Calls follow each other for several beads of one slice.
"""
function move_bead!(s::System, p::Int, x::AbstractVector{Float64}, now::Bool)
    checkbounds(s.work.trial, 1:s.dim, p)
    checkbounds(x, 1:s.dim)
    xs, present, F, g = s.work.trial, s.work.present, s.work.forces, s.work.gradient
    n, cell, U, dim = trial_particles(s), s.cell, s.interaction, s.dim
    was = present[p]
    Δ = 0.0
    scale = s.force_cache.running[1]
    # bounds: p, q ∈ 1:n ⊆ 1:capacity, d ∈ 1:dim, and work.trial, work.present, work.forces and
    # work.gradient are dim × capacity, capacity, dim × capacity and dim by the System shape
    # invariant; x has dim entries by the check above
    if was
        @inbounds for d in 1:dim
            Δ -= F[d, p]^2
        end
    end
    now && potential_and_gradient!(g, s.potential, x)
    xp = view(xs, :, p)
    @inbounds for q in 1:n
        (q == p || !present[q]) && continue
        # the force on q from p is the pair gradient at x_q - x_p, the separation at its minimum image
        xq = view(xs, :, q)
        Δo, Δn = Separation(xq, xp, cell), Separation(xq, x, cell)
        ho = was ? pair_gradient_vec(U, Δo, squared_norm(Δo)) : zero_gradient(U)
        hn = now ? pair_gradient_vec(U, Δn, squared_norm(Δn)) : zero_gradient(U)
        for d in 1:dim
            Fold = F[d, q]
            fn, f_old = gradient_component(hn, Δn, d), gradient_component(ho, Δo, d)
            Fnew = Fold - f_old + fn
            scale = max(scale, abs(f_old), abs(fn))
            F[d, q] = Fnew
            Δ += Fnew^2 - Fold^2
            g[d] -= fn
        end
    end
    @inbounds for d in 1:dim
        xs[d, p] = x[d]
        F[d, p] = now ? g[d] : 0.0
        now && (Δ += g[d]^2)
    end
    present[p] = now
    s.force_cache.running[1] = scale
    return Δ
end

"""
Read-only `dim × M × N` view of the bead positions of a [`System`](@ref), over the N
particles present. Writing is not defined: the system caches the external potential and the
worldline bounds of every bead, and only its moves keep them consistent with the positions.
"""
struct Positions{S <: System} <: AbstractArray{Float64, 3}
    s::S
end

Base.size(x::Positions) = (x.s.dim, x.s.M, nparticles(x.s))
Base.IndexStyle(::Type{<:Positions}) = IndexLinear()
# particles 1..N are the first dim·M·N entries of the column-major storage; the storage
# beyond them belongs to absent particles, so the index is checked against the view
Base.@propagate_inbounds function Base.getindex(x::Positions, i::Int)
    @boundscheck checkbounds(x, i)
    return @inbounds x.s.r[i]
end

"""
The position array itself. Writing to it bypasses the system's caches and leaves a
configuration that [`PathIntegralMonteCarlo.check_invariants`](@ref) rejects; it exists for such tests. The
view does not report that it shares memory with this array, so do not write the array in a
broadcast that also reads the view. In the [`GrandCanonical`](@ref) ensemble it holds the
storage of every worldline up to the capacity, of which the first N are present.
"""
Base.parent(x::Positions) = x.s.r

"""
    positions(s::System) -> AbstractArray{Float64, 3}

Bead positions as a read-only `dim × M × N` array, without copying: bead `j` of particle `p`
is `positions(s)[:, j, p]`, and the array follows the system as it is updated, its size too
when N changes in the [`GrandCanonical`](@ref) ensemble. Copy it to keep a snapshot.
"""
positions(s::System) = Positions(s)

"""
Read-only view of the permutation of a [`System`](@ref), the counterpart of
[`positions`](@ref) for the links that close the worldlines. Writing is not defined: the
system caches the pair action of every link, and only its moves keep it consistent with the
permutation.
"""
struct Permutation{S <: System} <: AbstractVector{Int}
    s::S
end

Base.size(P::Permutation) = (nparticles(P.s),)
Base.IndexStyle(::Type{<:Permutation}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(P::Permutation, i::Int)
    @boundscheck checkbounds(P, i)   # entries beyond N belong to absent particles
    return @inbounds P.s.next[i]
end

"""
    permutation(s::System) -> AbstractVector{Int}

The permutation that closes the worldlines, as a read-only vector of length N without
copying: bead M of particle `p` links to bead 1 of particle `permutation(s)[p]`, so the
cycles of the permutation are the exchange cycles of the configuration. It is a bijection of
1:N at all times and follows the system as it is updated; copy it to keep a snapshot.

In [`Sector.G`](@ref Sector) it keeps the order of the beads along the open worldline: the
worm's absent links are counted along it, and the link from bead M of `p` is absent when it
lies in the worm's gap. The gap is shorter than M, so that link can only be the one of the
particle that holds the worm's head. Observables of closed configurations are measured in
`Sector.Z`, where every link is present.
"""
permutation(s::System) = Permutation(s)

Base.@propagate_inbounds successor(s::System, p::Int, j::Int) = j < s.M ? (p, j + 1) : (s.next[p], 1)

"""The particle whose bead M links to bead 1 of particle `p`."""
function predecessor(s::System, p::Int)
    1 <= p <= nparticles(s) || throw(ArgumentError("particle has no predecessor"))
    return @inbounds s.prev[p] # bounds: checked above, 1:N ⊆ 1:capacity
end

"""Particle and slice holding chain position `j` (which may exceed `M`) of the chain starting at particle `p`."""
Base.@propagate_inbounds chain_bead(s::System, p::Int, j::Int) = j <= s.M ? (p, j) : (s.next[p], j - s.M)

# Draws of one initial worldline before a placement is declared impossible.
const PLACEMENT_ATTEMPTS = 10_000

function initialise_paths!(s::System, extent::Float64)
    place_paths!(s, extent)
    for p in 1:nparticles(s)
        for j in 1:s.M
            s.pot[j, p] = bead_potential(s, view(s.r, :, j, p), j)
        end
        refresh_bounds!(s, p)
    end
    if pair_cached(s)
        for j in 1:s.M, p in 1:nparticles(s), q in 1:nparticles(s)
            (p == q || !link_present(s, p, j) || !link_present(s, q, j)) || (s.pairs[q, p, j] = link_action(s, p, q, j))
        end
    end
    return s
end

# Places the worldlines one at a time, each checked against those placed before it, and
# throws if one has a pair link of zero weight. In one dimension, when the pair action gives
# a link through contact zero weight, every worldline is straight at one point, in order
# along the line, which no link of another crosses at any density, where free paths of a
# degenerate gas cross with certainty; a finite core can still make it fail. Otherwise, with
# a core, every worldline is straight at a uniform random point in the extent, redrawn until
# it fits: free paths of a degenerate gas are wider than the spacing and overlap a core of
# comparable size with certainty, straight ones only where their points do (docs/derivations.md
# §20). Without a core every worldline is a free closed path from a uniform random point.
function place_paths!(s::System, extent::Float64)
    ordered = forbids_crossing(s)
    core = has_core(s)
    soft = has_soft_core(s)
    straight = core || soft
    open_time = is_open_time(s)
    loop = zeros(s.dim, s.M + 1)
    for p in 1:nparticles(s)
        for attempt in 1:PLACEMENT_ATTEMPTS
            if ordered
                fill!(loop, -extent + (p - 0.5) * 2extent / nparticles(s))
            elseif open_time
                for d in 1:s.dim
                    loop[d, 1] = extent * (2 * uniform(s.rng) - 1)
                    loop[d, s.M] = straight ? loop[d, 1] : extent * (2 * uniform(s.rng) - 1)
                end
                straight ? (view(loop, :, 1:s.M) .= view(loop, :, 1)) : levy_bridge!(s.rng, view(loop, :, 1:s.M), s.cell, s.τ, s.λ)
            else
                for d in 1:s.dim
                    loop[d, 1] = extent * (2 * uniform(s.rng) - 1)
                    loop[d, s.M + 1] = loop[d, 1]
                end
                straight ? (loop .= view(loop, :, 1)) : levy_bridge!(s.rng, loop, s.cell, s.τ, s.λ)
            end
            s.r[:, :, p] .= @view loop[:, 1:s.M]
            trial_bad = open_time && !isfinite(endpoints_log_trial(s.time, s.r, p, s.cell))
            if trial_bad || (core && has_forbidden_link(s, loop, p))
                if ordered
                    if trial_bad
                        throw(ArgumentError("could not place $(nparticles(s)) worldlines in order at spacing 2 initial_extent/N, initial_extent = $extent, without zero trial wavefunction"))
                    end
                    # neighbours at the spacing of the ordered start touch a core: the length of a
                    # rod, 0 for points
                    a = core_radius(s.interaction)
                    rods = a > 0 ? "; rods of length $a fit only at a larger spacing, N a < 2 initial_extent" : ""
                    throw(ArgumentError("could not place $(nparticles(s)) worldlines in order at spacing 2 initial_extent/N, initial_extent = $extent, without a pair link of zero weight$rods"))
                end
                attempt == PLACEMENT_ATTEMPTS && throw(ArgumentError("could not place $(nparticles(s)) worldlines in the box without a pair link of zero weight or zero trial wavefunction"))
            elseif !soft || !has_soft_overlap(s, loop, p)
                break
            end
        end
    end
    return nothing
end

function contact_pair_action(s::System)
    U = s.interaction
    if is_anisotropic(U) && has_bead_terms(U)
        g = bead_term_vec(U, 0.0, 0.0, 0.0)
        return bead_pair_action(U, g, g, s.τ)
    end
    # a `vector_link` interaction or sum evaluates exact anisotropic terms at contact vectors,
    # primitive anisotropic terms via bead terms, and isotropic terms via scalar pair_action.
    vector_link(U) && return sum_terms(U) do t
        if is_anisotropic(t)
            is_exact_propagator(t) ? pair_action_vec(t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s.τ, s.λ) : contact_bead_action(t, s.τ)
        else
            pair_action(t, 0.0, 0.0, 0.0, s.τ, s.λ)
        end
    end
    return pair_action(U, 0.0, 0.0, 0.0, s.τ, s.λ)
end
@inline contact_bead_action(U::AbstractInteraction, τ::Float64) = (g = bead_term_vec(U, 0.0, 0.0, 0.0); bead_pair_action(U, g, g, τ))

# Whether some pair link has zero weight: a pair action that vanishes anywhere vanishes on the
# link resting at contact (`AbstractInteraction`), so without a core no link is checked.
has_core(s::System) = interacting(s.interaction) && contact_pair_action(s) == -Inf

# Whether the contact pair link underflows Float64 to zero weight without being a hard core
# (for instance a primitive Aziz potential, where V(0) = 5.9e6 K gives u(0) ~ -6e4). Placing
# free paths at random piles overlapping beads into the steep repulsive wall and traps worm
# closing for tens of thousands of steps. Straight worldlines drawn outside the wall
# (M * u >= SOFT_CORE_ACTION, i.e. exp(-β V) >= e^-25) start in the physical region; unlike a
# hard core, exhausting PLACEMENT_ATTEMPTS accepts the last draw because a finite potential
# always has positive weight.
const SOFT_CORE_ACTION = -25.0
has_soft_core(s::System) = interacting(s.interaction) && !has_core(s) && exp(contact_pair_action(s)) == 0.0

function has_soft_overlap(s::System, loop::Matrix{Float64}, p::Int)
    threshold = SOFT_CORE_ACTION / s.M
    R = pair_cutoff(s.interaction)
    R2 = isfinite(R) ? R * R : Inf
    a = view(loop, :, 1)
    for q in 1:(p - 1)
        b = view(s.r, :, 1, q)
        rr = squared_distance(a, b, s.cell)
        rr > R2 && continue
        pair_link(s, a, a, b, b, 1) < threshold && return true
    end
    return false
end

# Whether the interaction gives a link through contact zero weight in one dimension, a hard
# core of points or rods: the link from x = √σ to -√σ has pair action -Inf.
function forbids_crossing(s::System)
    s.dim == 1 && interacting(s.interaction) || return false
    σ = 2s.λ * s.τ
    return pair_action(s.interaction, σ, σ, 4σ, s.τ, s.λ) == -Inf
end

# Whether a link of the closed straight worldline `loop` has zero weight against a straight
# worldline placed before it, such as a bead inside a hard core. Because every placed worldline
# is straight when `has_core(s)` holds, all M links of a pair are identical (rr′ = rr, dd = 0).
function has_forbidden_link(s::System, loop::Matrix{Float64}, p::Int)
    R = interaction_range(s.interaction)
    R2 = isfinite(R) ? R * R : Inf
    a = view(loop, :, 1)
    for q in 1:(p - 1)
        b = view(s.r, :, 1, q)
        rr = squared_distance(a, b, s.cell)
        rr > R2 && continue
        pair_link(s, a, a, b, b, 1) == -Inf && return true
    end
    return false
end

# ---------------------------------------------------------------------------------------------
# Writes to the configuration. Moves change r, pot, radius and next only through these
# functions, each of which leaves the caches consistent with the positions.

"""Whether the dense N x N x M pair-action cache is allocated."""
pair_cached(s::System) = !isempty(s.pairs)

"""Whether the cell list over worldline centre beads is active."""
cells_active(s::System) = s.cells.ncells[1] > 0

"""
Whether the queries may read the cell list: it is active and holds every worldline, which
fails only after a cell was full (see `CellList`); the queries then scan instead.
"""
cells_ready(s::System) = cells_active(s) && s.cells.spilled[] == 0

"""
Whether pair pruning is active: the interaction has a finite range, so worldline bounds are
maintained and out-of-range particle pairs are skipped (see `pruning.jl`).
"""
pruned(s::System) = interacting(s.interaction) && isfinite(interaction_range(s.interaction))

"""Slice whose bead is the centre of each worldline's bound."""
centre_slice(s::System) = (s.M + 1) ÷ 2

"""Largest torus distance from a bead of worldline p to its centre bead."""
Base.@propagate_inbounds worldline_bound(s::System, p::Int) = max_distance(view(s.r, :, :, p), view(s.r, :, centre_slice(s), p), s.cell)

"""Recompute radius[p] and update the cell list when pruning is active."""
@noinline function refresh_bounds!(s::System, p::Int)
    pruned(s) || return nothing
    # bounds: p ∈ 1:capacity(s) and s.r is dim × M × capacity(s) by the System shape invariant
    old_r = @inbounds s.radius[p]
    r = @inbounds worldline_bound(s, p)
    @inbounds s.radius[p] = r
    if cells_active(s)
        if r > s.cells.max_radius[]
            s.cells.max_radius[] = r
        elseif old_r == s.cells.max_radius[] && r < old_r
            recompute_max_radius!(s)
        end
        cell_update!(s, p)
    end
    return nothing
end

# The System shape invariant, on which the @inbounds loops over a configuration rely. With
# n = capacity(s), the number of stored worldlines (N itself in the canonical ensemble): r is
# dim × M × n, pot is M × n, radius and next have n entries, and every Workspace array has the
# size its field comment states with N read as n, partners among them n × n. For an
# interacting system pairs is n × n × M and pair_trial n × M × n; otherwise both are empty
# and every use sits behind `interacting`; bead_terms is n × (M + 1) × 2 when the interaction
# has bead terms and empty otherwise. state has STATE_ENTRIES entries. The constructors (`System` and the
# chain of a batch) fix these sizes and nothing resizes them. The particle
# count satisfies 0 ≤ N ≤ n, and next restricted to 1:N is a permutation of 1:N, so a loop
# over p, q ∈ 1:N, or over next[p] for such p, stays inside every array.

"""
Check that a window of m links from bead j0 of particle p0 can be gathered into or written
from `buffer`: p0 ∈ 1:N, j0 ∈ 1:M and 1 ≤ m < M, so chain positions j0..j0+m lie on slices of
p0 and of next[p0] (see `chain_bead`), and `buffer` holds dim × (m + 1) beads.
"""
function check_window(s::System, buffer::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int)
    checkbounds(s.r, :, j0, p0)
    1 <= m < s.M || throw(ArgumentError("a window needs 1 ≤ m < M links"))
    checkbounds(buffer, 1:s.dim, m + 1)
    return nothing
end

"""
Write columns `cols` of `buffer` (and their potentials `pot`), by default the interior beads
2..m of a window of m links, to chain positions j0 + i - 1, i ∈ `cols`, of the chain starting
at particle `p0`, following the permutation across slice M.
"""
function write_chain!(
        s::System, buffer::AbstractMatrix{Float64}, pot::AbstractVector{Float64}, p0::Int, j0::Int, m::Int,
        cols::UnitRange{Int} = 2:m,
    )
    check_window(s, buffer, p0, j0, m)
    checkbounds(pot, cols)
    isempty(cols) || 1 <= first(cols) <= last(cols) <= m + 1 || throw(ArgumentError("the columns lie outside the window"))
    @inbounds for i in cols # bounds: check_window, cols ⊆ 1:(m + 1), and checkbounds(pot, cols)
        p, j = chain_bead(s, p0, j0 + i - 1)
        for d in 1:s.dim
            s.r[d, j, p] = buffer[d, i]
        end
        s.pot[j, p] = pot[i]
        invalidate_forces!(s, j)
    end
    refresh_bounds!(s, p0)
    s.next[p0] == p0 || refresh_bounds!(s, s.next[p0])
    return nothing
end

"""
Set the worm: head at bead `slice` of particle `head` with `gap` absent links out of at most
`limit`, or the Z sector for `gap = 0`. A move of an open worm keeps its limit. Moves write
bead positions before or after through `write_chain!` and `exchange_tails!`; this only
changes which links are present. The force proposal stages the resulting presence changes.
A move that makes links absent clears their pair actions with `clear_links!`.
"""
function set_worm!(s::System, head::Int, slice::Int, gap::Int, limit::Int = state_limit(s.state))
    0 <= gap <= limit < s.M || throw(ArgumentError("a worm gap needs 0 ≤ gap ≤ limit < M"))
    gap == 0 || checkbounds(s.r, :, slice, head)
    if gap == 0
        set_state_worm!(s.state, 0, 0, 0, 0)
    else
        set_state_worm!(s.state, head, slice, gap, limit)
    end
    return nothing
end

"""
Set the cached pair action of the `k` links of the chain from particle `p0`, slice `j0`,
which the move has just made absent, to zero against every particle. A pair with an absent
link holds zero, the value a link that becomes present again keeps against the particles
its move does not list as near (see `commit_pairs!`). An entry that holds zero already, out
of range or absent, is not written again; the cache is symmetric, so reading the contiguous
one of its two entries decides for both.
"""
function clear_links!(s::System, p0::Int, j0::Int, k::Int)
    pair_cached(s) || return nothing
    checkbounds(s.pairs, :, p0, j0)
    1 <= k < s.M || throw(ArgumentError("a cleared window needs 1 ≤ k < M links"))
    # bounds: the checks above; chain_bead stays in 1:N × 1:M and q ∈ 1:N
    @inbounds for i in 1:k
        p, j = chain_bead(s, p0, j0 + i - 1)
        for q in 1:nparticles(s)
            s.pairs[q, p, j] === 0.0 && continue
            s.pairs[q, p, j] = 0.0
            s.pairs[p, q, j] = 0.0
        end
    end
    return nothing
end

"""Replace the beads of worldline p by `beads` (dim × M, inside the box) and their potentials by `pot`."""
function move_worldline!(s::System, p::Int, beads::AbstractMatrix{Float64}, pot::AbstractVector{Float64})
    # copied by linear index, the order of both column-major blocks; copyto! of the views
    # would allocate when it cannot rule out aliasing
    r, V = view(s.r, :, :, p), view(s.pot, :, p)
    axes(beads) == axes(r) && axes(pot) == axes(V) || throw(DimensionMismatch("beads must be dim × M and pot of length M"))
    @inbounds for k in eachindex(r, beads) # bounds: eachindex checks that r and beads share their indices
        r[k] = beads[k]
    end
    @inbounds for j in eachindex(V, pot) # bounds: as above
        V[j] = pot[j]
    end
    refresh_bounds!(s, p)
    invalidate_forces!(s)
    return nothing
end

@inline function bead_term_at(U::AbstractInteraction, a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box)
    if is_anisotropic(U)
        # bounds: anisotropic interactions require dim == 3 (checked by check_bead_terms)
        @inbounds return bead_term_vec(
            U,
            min_image(a[1] - b[1], cell, 1),
            min_image(a[2] - b[2], cell, 2),
            min_image(a[3] - b[3], cell, 3),
        )
    end
    return bead_term(U, squared_distance(a, b, cell))
end

"""
Pair action of the link leaving bead j of particle p against the link leaving bead j of
particle q, from the stored positions: the value the pair cache holds for two present links.
"""
function link_action(s::System, p::Int, q::Int, j::Int)
    p′, j′ = successor(s, p, j)
    q′, _ = successor(s, q, j)
    if is_anisotropic(s.interaction) && has_bead_terms(s.interaction)
        g = bead_term_at(s.interaction, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
        g′ = bead_term_at(s.interaction, view(s.r, :, j′, p′), view(s.r, :, j′, q′), s.cell)
        return slice_bead_pair_action(s, g, g′, j)
    end
    link = link_geometry(
        s.interaction,
        view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
    )
    return slice_pair_action(s, link, j)
end

@inline function link_action_derivative(s::System, p::Int, q::Int, j::Int)
    p′, j′ = successor(s, p, j)
    q′, _ = successor(s, q, j)
    if is_anisotropic(s.interaction) && has_bead_terms(s.interaction)
        g = bead_term_at(s.interaction, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
        g′ = bead_term_at(s.interaction, view(s.r, :, j′, p′), view(s.r, :, j′, q′), s.cell)
        return slice_bead_pair_action_derivative(s, g, g′, j)
    end
    link = link_geometry(
        s.interaction,
        view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
    )
    return slice_pair_action_derivative(s, link, j)
end

"""
Store the pair action of the `m` links of the chain starting at particle `p0`, slice `j0`,
1 ≤ m ≤ M, so that they lie on distinct slices, from layer `slot` of the trial buffer, where
the move that proposed them left the action of window link i against the link of particle q on the same slice at `pair_trial[q, i, slot]`
(zero for a link it skipped) for every particle q of the near list (`mark_near!`). Only those
entries are written: the pair action against a particle off the list is an exact zero before
and after the move, out of range or with an absent link, and the cache holds that zero
already. Called after the beads are written, so the chain is followed through the new
permutation. `a` and `b` name two particles whose tails from slice `from` were exchanged after
the proposal was evaluated: on those rows their roles as partner q are swapped. Pass
`a = b = 0` when no tails were exchanged.
"""
function commit_pairs!(s::System, p0::Int, j0::Int, m::Int, slot::Int, a::Int, b::Int, from::Int)
    pair_cached(s) || return nothing
    checkbounds(s.pairs, :, p0, j0)
    1 <= m <= s.M || throw(ArgumentError("a chain of new links needs 1 ≤ m ≤ M of them"))
    checkbounds(s.work.pair_trial, :, m, slot)
    a == b == 0 || checkbounds(s.work.pair_trial, a, m, slot)
    a == b == 0 || checkbounds(s.work.pair_trial, b, m, slot)
    near = s.work.near
    checkbounds(near, 1:s.work.nnear[])
    # bounds: the checks above cover p0, j0, m, slot, the labels a and b and the near list,
    # which holds particles of 1:N; chain_bead stays in 1:N × 1:M, and q, source ∈ 1:N
    @inbounds for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        # past slice M the chain is on j = j0 + i - 1 - M < j0, below any `from` a move passes
        exchanged = j >= from && j0 + i - 1 <= s.M
        for k in 1:s.work.nnear[]
            source = near[k]
            q = exchanged ? (source == a ? b : (source == b ? a : source)) : source
            q == p && continue
            u = s.work.pair_trial[source, i, slot]
            s.pairs[q, p, j] = u
            s.pairs[p, q, j] = u
        end
    end
    return nothing
end

"""Store the pair action `pair_mutual[i]` between two windows written from the same slice."""
function commit_mutual_pairs!(s::System, n1::Int, n2::Int, j0::Int, m::Int)
    pair_cached(s) || return nothing
    checkbounds(s.pairs, n2, n1, j0)
    1 <= m < s.M || throw(ArgumentError("a window needs 1 ≤ m < M links"))
    @inbounds for i in 1:m # bounds: see commit_pairs!
        p, j = chain_bead(s, n1, j0 + i - 1)
        q, _ = chain_bead(s, n2, j0 + i - 1)
        s.pairs[q, p, j] = s.work.pair_mutual[i]
        s.pairs[p, q, j] = s.work.pair_mutual[i]
    end
    return nothing
end

"""
Store the pair action of every link of worldline p, cycle member `slot` of a `Displace`,
against the partners the move evaluated (column `slot` of `partners`: the other members of
its cycle and the particles near it) from layer `slot`. Every other particle is out of range
before and after the move, and the cache holds its exact zero already.
"""
function commit_worldline_pairs!(s::System, p::Int, slot::Int)
    pair_cached(s) || return nothing
    checkbounds(s.pairs, :, p, :)
    checkbounds(s.work.pair_trial, :, :, slot)
    checkbounds(s.work.partners, 1:s.work.npartners[slot], slot)
    # bounds: the checks above, and the partners are particles of 1:N
    @inbounds for k in 1:s.work.npartners[slot]
        q = s.work.partners[k, slot]
        for j in 1:s.M
            u = s.work.pair_trial[q, j, slot]
            s.pairs[q, p, j] = u
            s.pairs[p, q, j] = u
        end
    end
    return nothing
end

"""
Exchange the worldline tails of particles n1 and n2 from slice `from` to M (none if
from > M) and their successors in the permutation. The force-cache columns follow the
relabelled beads.
"""
function exchange_tails!(s::System, n1::Int, n2::Int, from::Int)
    checkbounds(s.r, :, from:s.M, n1)
    checkbounds(s.r, :, from:s.M, n2)
    if pair_cached(s) && from <= s.M
        # The links from slice `from` on change their particle label with their beads. A
        # particle apart from both worldlines holds an exact zero against each, so the swap
        # leaves it as it is. The test reads the bounds of the beads before the exchange.
        @inbounds for q in 1:nparticles(s) # bounds: pairs is capacity × capacity × M and q ∈ 1:N, and the two checks above
            (q == n1 || q == n2) && continue
            apart(s, n1, q, 0.0) && apart(s, n2, q, 0.0) && continue
            for j in from:s.M
                s.pairs[q, n1, j], s.pairs[q, n2, j] = s.pairs[q, n2, j], s.pairs[q, n1, j]
                s.pairs[n1, q, j], s.pairs[n2, q, j] = s.pairs[n2, q, j], s.pairs[n1, q, j]
            end
        end
    end
    @inbounds for j in from:s.M # bounds: the two checks above and the System shape invariant
        for d in 1:s.dim
            s.r[d, j, n1], s.r[d, j, n2] = s.r[d, j, n2], s.r[d, j, n1]
        end
        s.pot[j, n1], s.pot[j, n2] = s.pot[j, n2], s.pot[j, n1]
    end
    s1, s2 = s.next[n1], s.next[n2]
    s.next[n1], s.next[n2] = s2, s1
    s.prev[s2], s.prev[s1] = n1, n2
    # The cache follows the beads as their labels change. The caller commits force candidates
    # for any positions changed by the proposal.
    for j in from:s.M
        exchange_force_columns!(s, j, n1, n2)
    end
    refresh_bounds!(s, n1)
    refresh_bounds!(s, n2)
    return nothing
end

"""
Add particle N + 1 as an open worldline of its own (`next[N + 1] = N + 1`) whose `links + 1`
present beads, tail to head, are the columns of `walk` with potentials `pot`, the tail on
slice `jt`. The M - links - 1 absent beads after the head take the tail's position and
potential, stale but consistent. Its cached pair actions start at zero; the caller sets the
worm and commits the pair action of the new links against the particles it listed near them.
"""
function insert_worldline!(s::System, walk::AbstractMatrix{Float64}, pot::AbstractVector{Float64}, jt::Int, links::Int)
    p = nparticles(s) + 1
    p <= capacity(s) || throw(ArgumentError("the system is full: N is at its capacity"))
    1 <= links < s.M || throw(ArgumentError("an inserted worldline needs 1 ≤ links < M"))
    checkbounds(walk, 1:s.dim, links + 1)
    checkbounds(pot, links + 1)
    checkbounds(s.pot, jt, p)
    @inbounds for k in 1:s.M # bounds: the checks above, mod1 stays in 1:M, and column i ≤ links + 1
        i = k <= links + 1 ? k : 1
        j = mod1(jt + k - 1, s.M)
        for d in 1:s.dim
            s.r[d, j, p] = walk[d, i]
        end
        s.pot[j, p] = (k <= links + 1 || !(s.action isa Chin)) ? pot[i] : bead_potential(s, view(walk, :, 1), j)
    end
    if pair_cached(s)
        @inbounds for j in 1:s.M, q in 1:p # bounds: p ∈ 1:capacity (checked above), q ≤ p, j ∈ 1:M
            s.pairs[q, p, j] = 0.0
            s.pairs[p, q, j] = 0.0
        end
    end
    s.next[p] = p
    s.prev[p] = p
    set_state_count!(s.state, p)
    s.radius[p] = 0.0
    refresh_bounds!(s, p)
    return nothing
end

"""
Remove particle `p`, an open worldline of its own (`next[p] == p`), after the worm on it has
been closed with `set_worm!`. The last particle N takes its label (`relabel_last!`), so the
present particles stay 1..N - 1. Particle labels carry no weight (docs/derivations.md §12.8).
"""
function remove_worldline!(s::System, p::Int)
    1 <= p <= nparticles(s) || throw(ArgumentError("particle is not present"))
    s.next[p] == p || throw(ArgumentError("particle is not a worldline of its own"))
    worm_open(s) && throw(ArgumentError("the worm must be closed before its worldline is removed"))
    relabel_last!(s, p)
    return nothing
end

"""
Free the slot of particle `p`, which no particle links to any more, by moving the last
particle N into it: its beads, potentials, bound, pair actions, place in the permutation and
the worm head, if it is on N, take the label `p`, and N falls by one. The force-cache columns
follow the beads and the freed column is zeroed. Labels carry no weight (docs/derivations.md
§12.8), so the configuration is the same up to its labelling.
"""
function relabel_last!(s::System, p::Int)
    last = nparticles(s)
    1 <= p <= last || throw(ArgumentError("particle is not present"))
    s.next[p] = p   # unlinked: no particle points to p, and p must not be found as a predecessor
    s.prev[p] = p
    if p != last
        # bounds: p, last ∈ 1:N ⊆ 1:capacity, q ∈ 1:N and j ∈ 1:M under the System shape invariant
        @inbounds for j in 1:s.M
            for d in 1:s.dim
                s.r[d, j, p] = s.r[d, j, last]
            end
            s.pot[j, p] = s.pot[j, last]
        end
        if pair_cached(s)
            @inbounds for j in 1:s.M, q in 1:(last - 1) # bounds: see above
                q == p && continue
                s.pairs[q, p, j] = s.pairs[q, last, j]
                s.pairs[p, q, j] = s.pairs[last, q, j]
            end
        end
        if s.next[last] != last
            pr = s.prev[last]
            nx = s.next[last]
            s.next[pr] = p
            s.prev[p] = pr
            s.next[p] = nx
            s.prev[nx] = p
        end
        state_head(s.state) == last && set_state_head!(s.state, p)
    end
    s.next[last] = last
    s.prev[last] = last
    set_state_count!(s.state, last - 1)
    if pruned(s)
        old_p = s.radius[p]
        p != last && (s.radius[p] = s.radius[last])
        s.radius[last] = 0.0
        if cells_active(s)
            cell_relabel_last!(s, p, last)
            old_p == s.cells.max_radius[] && recompute_max_radius!(s)
        end
    end
    c = s.force_cache
    if coupled_forces(s)
        for j in 1:s.M
            p != last && exchange_force_columns!(s, j, p, last)
            # bounds: j ∈ 1:M, d ∈ 1:dim, and both force arrays are dim × M × capacity
            @inbounds for d in 1:s.dim
                c.forces[d, j, last] = 0.0
                c.proposal_forces[d, j, last] = 0.0
            end
        end
    end
    return nothing
end

"""
Insert a new particle q = N + 1 into the chain at chain position `σ` of particle `a`, with
2 ≤ σ ≤ M + 1: the `M` columns of `beads` (dim × M, inside the box) and their potentials `pot`
become the beads at chain positions σ..σ + M - 1, one per slice. Particle `a` keeps its beads
before slice σ and takes the first M - σ + 1 new ones; q takes the remaining σ - 1 new ones
and, from slice σ on, the beads, links, pair actions and successor that `a` had there, and `a`
links to q. The force-cache columns follow the beads from slice σ on. A worm head among the
beads that move to q moves with them; slice and gap stay.
Every other pair action of q starts at zero, as for an inserted worldline, and so do those of
the new links of `a`: the caller commits the pairs it evaluated for the M new links
(`commit_pairs!`), and every pair it did not list is an exact zero.
"""
function splice_worldline!(s::System, a::Int, σ::Int, beads::AbstractMatrix{Float64}, pot::AbstractVector{Float64})
    q = nparticles(s) + 1
    q <= capacity(s) || throw(ArgumentError("the system is full: N is at its capacity"))
    1 <= a < q || throw(ArgumentError("particle is not present"))
    2 <= σ <= s.M + 1 || throw(ArgumentError("a splice starts at a chain position in 2..M + 1"))
    axes(beads) == (1:s.dim, 1:s.M) && axes(pot) == (1:s.M,) || throw(DimensionMismatch("beads must be dim × M and pot of length M"))
    # bounds: a, q ∈ 1:capacity, j ∈ 1:M, columns i ∈ 1:M by the checks above and the System
    # shape invariant
    @inbounds for j in 1:s.M
        if j >= σ
            i = j - σ + 1
            for d in 1:s.dim
                s.r[d, j, q] = s.r[d, j, a]
                s.r[d, j, a] = beads[d, i]
            end
            s.pot[j, q] = s.pot[j, a]
            s.pot[j, a] = pot[i]
        else
            i = s.M - σ + 1 + j
            for d in 1:s.dim
                s.r[d, j, q] = beads[d, i]
            end
            s.pot[j, q] = pot[i]
        end
    end
    if pair_cached(s)
        # the links of `a` from slice σ on change their label to q with their beads, and the new
        # links of `a` there start at zero; every other link of q is new and starts at zero
        @inbounds for j in 1:s.M, x in 1:(q - 1) # bounds: see above
            moved = j >= σ && x != a
            s.pairs[x, q, j] = moved ? s.pairs[x, a, j] : 0.0
            s.pairs[q, x, j] = moved ? s.pairs[a, x, j] : 0.0
            if moved
                s.pairs[x, a, j] = 0.0
                s.pairs[a, x, j] = 0.0
            end
        end
    end
    nx = s.next[a]
    s.next[q] = nx
    s.prev[nx] = q
    s.next[a] = q
    s.prev[q] = a
    set_state_count!(s.state, q)
    s.radius[q] = 0.0
    for j in σ:s.M
        exchange_force_columns!(s, j, a, q)
    end
    state_gap(s.state) > 0 && state_head(s.state) == a && state_slice(s.state) >= σ && set_state_head!(s.state, q)
    refresh_bounds!(s, a)
    refresh_bounds!(s, q)
    return q
end

"""
Delete the M beads at chain positions `σ`..σ + M - 1 of particle `a`, with 2 ≤ σ ≤ M + 1,
the inverse of `splice_worldline!`. They span `a` from slice σ and b = next[a] ≠ a before it:
`a` takes the beads, links, pair actions and successor of b from slice σ on, a worm head on b
moves to `a` at the same slice, and b leaves (`relabel_last!`). The force-cache columns follow
the beads from slice σ on. Every deleted link must be present; the worm keeps its slice and
gap.
"""
function excise_worldline!(s::System, a::Int, σ::Int)
    1 <= a <= nparticles(s) || throw(ArgumentError("particle is not present"))
    2 <= σ <= s.M + 1 || throw(ArgumentError("an excision starts at a chain position in 2..M + 1"))
    b = s.next[a]
    b == a && throw(ArgumentError("particle is a worldline of its own, which leaves through remove_worldline!"))
    # bounds: a, b ∈ 1:N, j ∈ σ:M ⊆ 1:M and x ∈ 1:N under the System shape invariant
    @inbounds for j in σ:s.M
        for d in 1:s.dim
            s.r[d, j, a] = s.r[d, j, b]
        end
        s.pot[j, a] = s.pot[j, b]
    end
    if pair_cached(s)
        @inbounds for j in σ:s.M, x in 1:nparticles(s) # bounds: see above
            (x == a || x == b) && continue
            s.pairs[x, a, j] = s.pairs[x, b, j]
            s.pairs[a, x, j] = s.pairs[b, x, j]
        end
    end
    nx = s.next[b]
    s.next[a] = nx
    s.prev[nx] = a
    for j in σ:s.M
        exchange_force_columns!(s, j, a, b)
    end
    invalidate_forces!(s)
    state_gap(s.state) > 0 && state_head(s.state) == b && set_state_head!(s.state, a)
    refresh_bounds!(s, a)
    relabel_last!(s, b)
    return nothing
end

"""
Largest sum, over the present beads of the trial slice, of the magnitudes of the terms of one
bead's total force: the trap gradient and the magnitude of each pair gradient. The rounding
of a force updated term by term is a multiple of the machine epsilon of this scale, whatever the
size of the total.
"""
function force_term_scale(s::System)
    x, present, g = s.work.trial, s.work.present, s.work.gradient
    n = trial_particles(s)
    scale = 0.0
    for p in 1:n
        present[p] || continue
        potential_and_gradient!(g, s.potential, view(x, :, p))
        magnitude = sqrt(sum(abs2, g))
        for q in 1:n
            (q == p || !present[q]) && continue
            Δv = Separation(view(x, :, p), view(x, :, q), s.cell)
            h = pair_gradient_vec(s.interaction, Δv, squared_norm(Δv))
            magnitude += sqrt(sum(d -> gradient_component(h, Δv, d)^2, 1:s.dim))
        end
        scale = max(scale, magnitude)
    end
    return scale
end

# Rounding allowed in a cached bead potential or pair action, relative to the largest one of the configuration
# and, for a pair action, to the terms that a shifted cutoff cancels (`cutoff_action_scale`).
const SCALAR_CACHE_RTOL = 1.0e-12

# Cached scalar entries may originate on a device backend (OpenCL/CUDA/ROCm) whose libm
# transcendental functions differ by a few ULPs from host libm, and which may fuse a `muladd` that
# the host does not. An entry that is a small remainder of larger terms, such as a lattice potential
# near a node or a pair potential with a shifted force near its cutoff, carries the rounding of those
# terms, which `atol` allows for. Non-finite entries, and zero without `atol`, must match bit-for-bit.
@inline function cache_matches(cached::Float64, expected::Float64, atol::Float64 = 0.0)
    cached === expected && return true
    (isfinite(cached) && isfinite(expected)) || return false
    return abs(cached - expected) <= max(16 * eps(max(abs(cached), abs(expected))), atol)
end

# ---------------------------------------------------------------------------------------------
# Worldline bounds and cell-list ownership (mutations & invariants).

# The relative margin covers rounding in the bound; skipped terms must be exact zeros.
@inline range_threshold(s::System) = interaction_range(s.interaction) * (1 + 1.0e-9)
@inline beyond_range(s::System, gap::Float64) = gap > range_threshold(s)

@inline torus_distance(s::System, x::AbstractVector{Float64}, y::AbstractVector{Float64}) =
    sqrt(squared_distance(x, y, s.cell))

"""
Particle whose link M ends at an open worm head on slice 1 (distinct from itself), or `0`.
Because `worldline_bound` covers beads 1..M of each worldline and omits `(next[p], 1)`, while
the worm head's outgoing link 1 is absent, pruning must not skip this particle against
slice-1 neighbours.
"""
@inline function worm_head_predecessor(s::System)
    worm_open(s) && worm_state(s).slice == 1 || return 0
    h = worm_state(s).head
    # bounds: worm_open guarantees 1 <= h <= nparticles(s) <= capacity(s)
    ph = @inbounds s.prev[h]
    return ph == h ? 0 : ph
end

"""Whether worldlines p and q, with p displaced by at most `δ`, cannot interact."""
@inline function apart(s::System, p::Int, q::Int, δ::Float64)
    pruned(s) || return false   # an infinite range never prunes; skip the distance
    ph = worm_head_predecessor(s)
    ph != 0 && (p == ph || q == ph) && return false
    jc = centre_slice(s)
    gap = torus_distance(s, view(s.r, :, jc, p), view(s.r, :, jc, q)) - s.radius[p] - s.radius[q] - δ
    return beyond_range(s, gap)
end

"""
Whether worldlines p and q cannot interact, neither where p is nor with p shifted rigidly so that its
centre bead lies at `moved_centre`, for a shift whose rounding is at most `ε` (`shift_rounding`).
"""
@inline function apart_displaced(s::System, p::Int, moved_centre::AbstractVector{Float64}, q::Int, ε::Float64)
    apart(s, p, q, 0.0) || return false
    # bounds: p, q ∈ 1:nparticles(s) <= capacity(s)
    bounds = @inbounds s.radius[p] + s.radius[q]
    return beyond_range(s, torus_distance(s, moved_centre, view(s.r, :, centre_slice(s), q)) - bounds - ε)
end

@inline function cell_coord(x::Float64, halfL::Float64, inv_cell::Float64, ncells::Int)
    return clamped_floor((x + halfL) * inv_cell, 0, ncells - 1)
end

@inline function wrap_cell(c::Int, ncells::Int)
    c < 0 && return c + ncells
    c >= ncells && return c - ncells
    return c
end

Base.@propagate_inbounds @inline function cell_index(s::System, x::AbstractVector{Float64})
    cl = s.cells
    nx, ny, nz = cl.ncells
    invx, invy, invz = cl.inv_cell
    hx, hy, hz = cl.half
    @boundscheck checkbounds(x, 1:s.dim)
    # bounds: x has s.dim entries by the check above (or System shape invariant), and s.dim ∈ 1:3 whenever cells_active(s)
    @inbounds begin
        cx = cell_coord(x[1], hx, invx, nx)
        s.dim == 1 && return cx + 1
        cy = cell_coord(x[2], hy, invy, ny)
        s.dim == 2 && return cx + nx * cy + 1
        cz = cell_coord(x[3], hz, invz, nz)
        return cx + nx * (cy + ny * cz) + 1
    end
end

# Append worldline p, with the centre bead and bound it has now, to cell idx, or count it as
# spilled when the cell is full.
@inline function cell_insert!(s::System, p::Int, idx::Int)
    cl = s.cells
    jc = centre_slice(s)
    # bounds: idx ∈ 1:ncells^dim, p ∈ 1:capacity, and the slot k ≤ slots lies in the arrays of
    # ncells^dim * slots slots (dim entries per slot of centre)
    @inbounds begin
        cl.cell[p] = idx
        k = cl.occupancy[idx] + 1
        slots = cell_slots(cl)
        if k > slots
            cl.slot[p] = 0
            cl.spilled[] += 1
        else
            cl.occupancy[idx] = k
            cl.slot[p] = k
            g = (idx - 1) * slots + k
            cl.label[g] = p
            cl.radius[g] = s.radius[p]
            cl.cell_radius[idx] = max(cl.cell_radius[idx], s.radius[p])
            for d in 1:s.dim
                cl.centre[(g - 1) * s.dim + d] = s.r[d, jc, p]
            end
        end
    end
    return nothing
end

# The largest bound among the worldlines stored in cell idx.
@inline function refresh_cell_radius!(cl::CellList, idx::Int)
    # bounds: idx ∈ 1:ncells^dim and the slots (idx - 1) * slots + 1:occupancy[idx] are in the arrays
    @inbounds begin
        base = (idx - 1) * cell_slots(cl)
        m = 0.0
        for g in (base + 1):(base + cl.occupancy[idx])
            m = max(m, cl.radius[g])
        end
        cl.cell_radius[idx] = m
    end
    return nothing
end

# Remove worldline p from its cell: the last worldline of the cell takes its slot.
@inline function cell_remove!(s::System, p::Int)
    cl = s.cells
    # bounds: p ∈ 1:capacity, cl.cell[p] ∈ 0:ncells^dim, and the slots kept are in 1:slots
    @inbounds begin
        idx = cl.cell[p]
        idx == 0 && return nothing
        k = cl.slot[p]
        if k == 0
            cl.spilled[] -= 1
        else
            slots = cell_slots(cl)
            n = cl.occupancy[idx]
            leaving = cl.radius[(idx - 1) * slots + k]
            if k != n
                g, h = (idx - 1) * slots + k, (idx - 1) * slots + n
                q = cl.label[h]
                cl.label[g] = q
                cl.radius[g] = cl.radius[h]
                for d in 1:s.dim
                    cl.centre[(g - 1) * s.dim + d] = cl.centre[(h - 1) * s.dim + d]
                end
                cl.slot[q] = k
            end
            cl.occupancy[idx] = n - 1
            cl.freed[] = 1
            # the bound of the cell falls only when the worldline that left held it
            leaving >= cl.cell_radius[idx] && refresh_cell_radius!(cl, idx)
        end
        cl.cell[p] = 0
        cl.slot[p] = 0
    end
    return nothing
end

# Bring the cell list in step with a write of the centre bead or the bound of worldline p.
function cell_update!(s::System, p::Int)
    cl = s.cells
    jc = centre_slice(s)
    # bounds: s.r is dim × M × capacity(s) with jc ∈ 1:M, p ∈ 1:capacity(s)
    new_idx = @inbounds cell_index(s, view(s.r, :, jc, p))
    @inbounds if cl.cell[p] == new_idx # bounds: p ∈ 1:capacity
        k = cl.slot[p]
        if k != 0
            g = (new_idx - 1) * cell_slots(cl) + k
            # a write of other beads leaves the centre bead and the bound as they were: store what changed
            for d in 1:s.dim
                c = s.r[d, jc, p]
                cl.centre[(g - 1) * s.dim + d] !== c && (cl.centre[(g - 1) * s.dim + d] = c)
            end
            old, r = cl.radius[g], s.radius[p]
            if r !== old
                cl.radius[g] = r
                # the bound of the cell rises with the worldline, and falls only when it held the bound
                if r >= old
                    cl.cell_radius[new_idx] = max(cl.cell_radius[new_idx], r)
                elseif old >= cl.cell_radius[new_idx]
                    refresh_cell_radius!(cl, new_idx)
                end
            end
        end
        return nothing
    end
    cell_remove!(s, p)
    cell_insert!(s, p, new_idx)
    return nothing
end

# Particle `last` takes the label p after p has left: its slot, centre and bound stay as they are.
function cell_relabel_last!(s::System, p::Int, last::Int)
    cl = s.cells
    cell_remove!(s, p)
    if p != last
        # bounds: p, last ∈ 1:capacity, and the slot of last is in 1:slots
        @inbounds begin
            idx, k = cl.cell[last], cl.slot[last]
            if idx != 0 && k != 0
                cl.label[(idx - 1) * cell_slots(cl) + k] = p
            end
            cl.cell[p], cl.slot[p] = idx, k
            cl.cell[last], cl.slot[last] = 0, 0
        end
    end
    return nothing
end

function recompute_max_radius!(s::System)
    m = 0.0
    # bounds: 1:nparticles(s) ⊆ 1:capacity(s)
    @inbounds for q in 1:nparticles(s)
        m = max(m, s.radius[q])
    end
    s.cells.max_radius[] = m
    return nothing
end

function check_cells_invariants(s::System)
    cl = s.cells
    N = nparticles(s)
    jc = centre_slice(s)
    slots = cell_slots(cl)
    expected_max = N == 0 ? 0.0 : maximum(view(s.radius, 1:N))
    cl.max_radius[] === expected_max || error("cell list max_radius $(cl.max_radius[]) does not match maximum worldline bound $expected_max")
    stored = spilled = 0
    for p in 1:N
        idx = cell_index(s, view(s.r, :, jc, p))
        cl.cell[p] == idx || error("particle $p is in cell $(cl.cell[p]), expected $idx")
        k = cl.slot[p]
        if k == 0
            spilled += 1
        else
            1 <= k <= cl.occupancy[idx] || error("particle $p has slot $k outside the $(cl.occupancy[idx]) occupied slots of cell $idx")
            g = (idx - 1) * slots + k
            cl.label[g] == p || error("slot $k of cell $idx holds $(cl.label[g]), expected particle $p")
            cl.radius[g] === s.radius[p] || error("slot of particle $p holds a stale worldline bound")
            all(d -> cl.centre[(g - 1) * s.dim + d] === s.r[d, jc, p], 1:s.dim) || error("slot of particle $p holds a stale centre bead")
        end
    end
    for p in (N + 1):capacity(s)
        (cl.cell[p] == 0 && cl.slot[p] == 0) || error("unused particle slot $p has a stale cell entry")
    end
    for idx in eachindex(cl.occupancy)
        0 <= cl.occupancy[idx] <= slots || error("cell $idx holds $(cl.occupancy[idx]) worldlines in $slots slots")
        base = (idx - 1) * slots
        cl.cell_radius[idx] === maximum(view(cl.radius, (base + 1):(base + cl.occupancy[idx])); init = 0.0) ||
            error("cell $idx holds a stale largest worldline bound")
        stored += cl.occupancy[idx]
    end
    cl.spilled[] == spilled || error("cell list counts $(cl.spilled[]) spilled worldlines, expected $spilled")
    stored + spilled == N || error("cell list holds $stored stored and $spilled spilled worldlines, expected N = $N")
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Whole-configuration writers and canonical cache rebuilders (ADR 0005 single owner).

function swap_arrays!(a::AbstractArray{T}, b::AbstractArray{T}) where {T}
    @inbounds for i in eachindex(a, b) # bounds: eachindex checks matching axes
        a[i], b[i] = b[i], a[i]
    end
    return nothing
end

function refresh_potential!(s::System)
    n = nparticles(s)
    @inbounds for p in 1:n, j in 1:s.M # bounds: n <= capacity(s), pot is M × capacity(s)
        s.pot[j, p] = bead_potential(s, view(s.r, :, j, p), j)
    end
    return nothing
end

cells_growable(cl::CellList{<:Vector{Int}, <:Vector{Float64}}) = !cl.pinned
cells_growable(::CellList) = false

function grow_cells!(cl::CellList{<:Vector{Int}, <:Vector{Float64}}, dim::Int, slots::Int)
    nslots = length(cl.occupancy) * slots
    resize!(cl.label, nslots)
    resize!(cl.centre, dim * nslots)
    resize!(cl.radius, nslots)
    return nothing
end

"""
Rebuild the cell list from the centre beads and bounds in `s.r` and `s.radius`, with the
worldlines of every cell in ascending label order. A list whose arrays can grow (a system's, not
a chain's view of a batch) first counts the occupancy of each cell and takes room for the
fullest (`grown_slots`) when the slots do not suffice, so that no worldline is spilled.
"""
function rebuild_cells!(s::System)
    cl = s.cells
    n = nparticles(s)
    jc = centre_slice(s)
    fill!(cl.occupancy, 0)
    fill!(cl.cell_radius, 0.0)
    fill!(cl.cell, 0)
    fill!(cl.slot, 0)
    cl.spilled[] = 0
    if cells_growable(cl)
        need = 0
        @inbounds for p in 1:n # bounds: 1:n ⊆ 1:capacity, and cell_index ∈ 1:ncells^dim
            idx = cell_index(s, view(s.r, :, jc, p))
            c = cl.occupancy[idx] + 1
            cl.occupancy[idx] = c
            need = max(need, c)
        end
        fill!(cl.occupancy, 0)
        need > cell_slots(cl) && grow_cells!(cl, s.dim, grown_slots(need))
    end
    max_r = 0.0
    @inbounds for p in 1:n # bounds: 1:n ⊆ 1:capacity
        max_r = max(max_r, s.radius[p])
        cell_insert!(s, p, cell_index(s, view(s.r, :, jc, p)))
    end
    cl.max_radius[] = max_r
    return nothing
end

"""
    fit_cells!(s::System)

Give the cell list of `s` room for the fullest cell when a worldline was spilled since the last
fit, and place every worldline again. It does nothing when no worldline is spilled and for a
chain of a batch, whose arrays cannot grow. It allocates when it grows the arrays, so it is
called where a run begins and between its chunks (`thermalise!`, `measure!`, `to_sector!`, the
chunks of tempering and of the executors) and never inside a step; the queries are exact
meanwhile, through the scan.
"""
function fit_cells!(s::System)
    cl = s.cells
    cl.spilled[] != 0 && cells_growable(cl) && rebuild_cells!(s)
    return nothing
end

# Store again the worldlines that a step spilled, in the cell each one is in, when the cell has room:
# the moves of a chain free slots, and a spilled worldline does not enter the list by itself. It visits the
# worldlines in ascending label order and stops after the last spilled one. A spilled worldline fits only
# after a stored one left its cell (`freed`), so it costs nothing while none is spilled or none has left since
# the last visit, and a pass over the labels up to the last spilled one otherwise (a cell that is still full
# leaves its worldline spilled). It allocates nothing and does not grow the arrays: `fit_cells!`
# does, at the entry of a run. A stored worldline that a move takes to another cell is handled by that move.
function refit_cells!(s::System)
    cl = s.cells
    left = cl.spilled[]
    (left == 0 || cl.freed[] == 0) && return nothing
    cl.freed[] = 0
    slots = cell_slots(cl)
    for p in 1:nparticles(s)
        cl.slot[p] == 0 || continue
        idx = cl.cell[p]
        if cl.occupancy[idx] < slots
            cl.spilled[] -= 1
            cell_insert!(s, p, idx)
        end
        left -= 1
        left == 0 && break
    end
    return nothing
end

"""
    spilled_worldlines(s::System)

The number of worldlines that the cell list of `s` does not hold because their cell was full.
While it is positive the neighbour queries scan all worldlines instead of reading cells, which
gives the same answers at a cost that grows with the number of worldlines. The loops that step the system
store a spilled worldline again after the step in which its cell has room; the next `thermalise!`,
`measure!` or `to_sector!` gives the cells room for the fullest cell. It is zero when pair
pruning has no cell list.
"""
spilled_worldlines(s::System) = s.cells.spilled[]

function refresh_bounds_and_cells!(s::System)
    pruned(s) || return nothing
    @inbounds for p in 1:nparticles(s) # bounds: 1:n ⊆ 1:capacity
        s.radius[p] = worldline_bound(s, p)
    end
    cells_active(s) && rebuild_cells!(s)
    return nothing
end

function refresh_pairs!(s::System)
    pair_cached(s) || return nothing
    if s.interaction isa ScaledInteraction && s.interaction.scale == 0.0
        fill!(s.pairs, 0.0)
        return nothing
    end
    n = nparticles(s)
    cap = capacity(s)
    n < cap && fill!(s.pairs, 0.0)
    @inbounds for j in 1:s.M, p in 1:n # bounds: n <= capacity(s), pairs is capacity × capacity × M
        s.pairs[p, p, j] = 0.0
        lp = link_present(s, p, j)
        for q in (p + 1):n
            u = lp && link_present(s, q, j) ? link_action(s, p, q, j) : 0.0
            s.pairs[q, p, j] = u
            s.pairs[p, q, j] = u
        end
    end
    return nothing
end

# Single canonical cache rebuilder (GPU-safe positional form). Rebuilds `prev` from `next`,
# refreshes `pot`, `radius`/`cells`, and `pairs`, and invalidates `force_cache` (zeroing
# unused force columns and clearing `proposed`).
function refresh_caches!(s::System)
    n = nparticles(s)
    cap = capacity(s)
    @inbounds for p in 1:n # bounds: next[1:n] is a bijection on 1:n ≤ cap
        s.prev[s.next[p]] = p
    end
    @inbounds for p in (n + 1):cap # bounds: (n+1):cap ⊆ 1:cap
        s.prev[p] = p
    end
    refresh_potential!(s)
    refresh_bounds_and_cells!(s)
    refresh_pairs!(s)
    if coupled_forces(s)
        c = s.force_cache
        invalidate_forces!(s)
        fill!(c.forces, 0.0)
        fill!(c.proposed, false)
    end
    return s
end

function set_rng_state!(s::System, s0::UInt64, s1::UInt64, s2::UInt64, s3::UInt64, s4::UInt64)
    s.rng.s0 = s0
    s.rng.s1 = s1
    s.rng.s2 = s2
    s.rng.s3 = s3
    s.rng.s4 = s4
    return nothing
end

# Write validated particle count, permutation (`next`/`prev`), and worm metadata without
# touching positions or caches (used by MPI receive buffers and `load_configuration!`).
function set_topology!(
        s::System, next_src::AbstractVector{Int}, N::Int,
        head::Int, slice::Int, gap::Int, limit::Int,
    )
    cap = capacity(s)
    set_state_count!(s.state, N)
    set_worm!(s, head, slice, gap, limit)
    @inbounds for p in 1:N # bounds: N ≤ cap, next_src has at least N entries
        q = next_src[p]
        s.next[p] = q
        s.prev[q] = p
    end
    @inbounds for p in (N + 1):cap # bounds: (N+1):cap ⊆ 1:cap
        s.next[p] = p
        s.prev[p] = p
    end
    return s
end

# Host bulk loader for validated state-file configurations: installs topology and positions,
# zeroes unused slots `(N+1):capacity`, rebuilds all caches, and populates force slices.
function load_configuration!(
        s::System, r_src::AbstractArray{Float64, 3}, next_src::AbstractVector{Int},
        N::Int, head::Int, slice::Int, gap::Int, limit::Int,
    )
    set_topology!(s, next_src, N, head, slice, gap, limit)
    copyto!(view(s.r, :, :, 1:N), r_src)
    cap = capacity(s)
    @inbounds for p in (N + 1):cap # bounds: (N+1):cap ⊆ 1:cap
        s.radius[p] = 0.0
        for j in 1:s.M
            s.pot[j, p] = 0.0
            for d in 1:s.dim
                s.r[d, j, p] = 0.0
            end
        end
    end
    refresh_caches!(s)
    if coupled_forces(s)
        c = s.force_cache
        fill!(c.proposal_forces, 0.0)
        fill!(c.proposal_sums, 0.0)
        for j in 1:s.M
            load_forces!(s, j)
        end
    end
    return s
end

# Copy `src`'s configuration and derived caches into `dst` (matching Hamiltonians).
function copy_system!(dst::System, src::System)
    copyto!(dst.r, src.r)
    copyto!(dst.pot, src.pot)
    copyto!(dst.radius, src.radius)
    pair_cached(dst) && pair_cached(src) && copyto!(dst.pairs, src.pairs)
    copyto!(dst.next, src.next)
    copyto!(dst.prev, src.prev)
    copy_state!(dst.state, src.state)
    set_observer_key!(dst.state, observer_key(src))
    if cells_active(dst)
        if cells_active(src) && same_grid(dst.cells, src.cells)
            copyto!(dst.cells.occupancy, src.cells.occupancy)
            copyto!(dst.cells.label, src.cells.label)
            copyto!(dst.cells.centre, src.cells.centre)
            copyto!(dst.cells.radius, src.cells.radius)
            copyto!(dst.cells.cell_radius, src.cells.cell_radius)
            copyto!(dst.cells.cell, src.cells.cell)
            copyto!(dst.cells.slot, src.cells.slot)
            dst.cells.max_radius[] = src.cells.max_radius[]
            dst.cells.spilled[] = src.cells.spilled[]
            dst.cells.freed[] = 1
        else
            rebuild_cells!(dst)
        end
    end
    df, sf = dst.force_cache, src.force_cache
    copyto!(df.forces, sf.forces)
    copyto!(df.sums, sf.sums)
    copyto!(df.stale, sf.stale)
    copyto!(df.proposal_forces, sf.proposal_forces)
    copyto!(df.proposal_sums, sf.proposal_sums)
    copyto!(df.proposed, sf.proposed)
    copyto!(df.scales, sf.scales)
    copyto!(df.proposal_scales, sf.proposal_scales)
    return dst
end

"""
    copy_configuration!(dst::System, src::System) -> dst

Copy the configuration of `src` (positions, permutation, particle number and worm) into `dst`
and rebuild every cache of `dst` under its own Hamiltonian. The two systems may differ in
potential, interaction, action or parameters but not in dimension, bead count, capacity, cell or
ensemble kind, and a canonical pair needs the same particle number; otherwise an `ArgumentError`.
This is how the same configuration is evaluated at another parameter θ. The sampling interval
is tuned per system and stays with `dst`.
"""
function copy_configuration!(dst::System, src::System)
    dst.M == src.M && size(dst.r, 3) == size(src.r, 3) && dst.cell == src.cell ||
        throw(ArgumentError("the systems differ in dimension, bead count, capacity or cell"))
    is_open_time(dst) == is_open_time(src) ||
        throw(ArgumentError("an OpenTime system and a PeriodicTime system do not exchange configurations"))
    fixed_particle_number(dst) == fixed_particle_number(src) ||
        throw(ArgumentError("a canonical and a grand canonical system do not exchange configurations"))
    fixed_particle_number(dst) && nparticles(dst) != nparticles(src) &&
        throw(ArgumentError("a canonical system holds $(nparticles(dst)) particles, the configuration has $(nparticles(src))"))
    copyto!(dst.r, src.r)
    copyto!(dst.next, src.next)
    set_state_count!(dst.state, state_count(src.state))
    set_state_worm!(dst.state, state_head(src.state), state_slice(src.state), state_gap(src.state), state_limit(src.state))
    return refresh_caches!(dst)
end

function copy_configuration!(dst::System, r_src::AbstractArray{Float64, 3}, next_src::AbstractVector{Int})
    copyto!(dst.r, r_src)
    copyto!(dst.next, next_src)
    return refresh_caches!(dst)
end

# What a configuration exchange between `s_a` and `s_b` moves besides the configuration (positions,
# permutation, particle count and worm): a cache moves when both systems hold it and it means the same
# under both Hamiltonians, and the receiving system rebuilds every other cache (`settle_received!`).
# The observer key and counter do not move: they belong to the rung, its temperature slot and its seed,
# so the observables of a rung draw the blocks of its own streams one after another, whichever
# configuration it holds (the swap in memory, a TemperingBatch on a device and an MPI exchange alike).
struct MovedCaches
    potential::Bool   # the bead potentials: the same potential, action and τ
    bounds::Bool      # the worldline bounds: both systems prune
    cells::Bool       # the cell list: both prune and their cell lists have the same shape
    pairs::Bool       # the link pair actions: both cache them, the same interaction and τ
    forces::Bool      # the total forces: the same potential and interaction
end

function moved_caches(s_a::System, s_b::System, same_pot::Bool, same_int::Bool)
    bounds = pruned(s_a) && pruned(s_b)
    cells = bounds && cells_active(s_a) && cells_active(s_b) &&
        same_grid(s_a.cells, s_b.cells)
    pairs = pair_cached(s_a) && pair_cached(s_b) && same_int
    forces = coupled_forces(s_a) && same_pot && same_int
    return MovedCaches(same_pot, bounds, cells, pairs, forces)
end

# The scalars of the configuration and of the moved cell list that an exchange carries.
struct MovedScalars
    count::Int
    head::Int
    slice::Int
    gap::Int
    limit::Int
    max_radius::Float64
    spilled::Int
end

function moved_scalars(s::System)
    st = s.state
    return MovedScalars(
        state_count(st), state_head(st), state_slice(st), state_gap(st), state_limit(st),
        s.cells.max_radius[], s.cells.spilled[],
    )
end

# `f(a, b)` on every array pair that an exchange of `mv` moves between `s_a` and `s_b`, in one fixed
# order: the one list of what travels, for the swap in memory (`swap_arrays!`) and across MPI ranks.
@inline function foreach_moved_array(f::F, s_a::System, s_b::System, mv::MovedCaches) where {F}
    f(s_a.r, s_b.r)
    f(s_a.next, s_b.next)
    f(s_a.prev, s_b.prev)
    mv.potential && f(s_a.pot, s_b.pot)
    if mv.bounds
        f(s_a.radius, s_b.radius)
        if mv.cells
            ca, cb = s_a.cells, s_b.cells
            f(ca.occupancy, cb.occupancy)
            f(ca.label, cb.label)
            f(ca.centre, cb.centre)
            f(ca.radius, cb.radius)
            f(ca.cell_radius, cb.cell_radius)
            f(ca.cell, cb.cell)
            f(ca.slot, cb.slot)
        end
    end
    mv.pairs && f(s_a.pairs, s_b.pairs)
    if mv.forces
        f(s_a.force_cache.forces, s_b.force_cache.forces)
        f(s_a.force_cache.sums, s_b.force_cache.sums)
        f(s_a.force_cache.stale, s_b.force_cache.stale)
        f(s_a.force_cache.scales, s_b.force_cache.scales)
    end
    return nothing
end

# Finish the receiving side of an exchange: `s` holds the moved arrays of the other system, whose
# scalars are `x`, and rebuilds every cache that did not move. An open worm takes the largest gap
# `limit` of the receiving rung when it is positive.
function settle_received!(s::System, x::MovedScalars, limit::Int, mv::MovedCaches)
    set_state_count!(s.state, x.count)
    open = x.gap != 0
    set_state_worm!(s.state, open ? x.head : 0, open ? x.slice : 0, x.gap, open ? (limit > 0 ? limit : x.limit) : 0)
    mv.potential || refresh_potential!(s)
    if mv.bounds
        if mv.cells
            s.cells.max_radius[] = x.max_radius
            s.cells.spilled[] = x.spilled
            s.cells.freed[] = 1
        else
            cells_active(s) && rebuild_cells!(s)
        end
    else
        refresh_bounds_and_cells!(s)
    end
    mv.pairs || refresh_pairs!(s)
    if coupled_forces(s) && !mv.forces
        invalidate_forces!(s)
        fill!(s.force_cache.forces, 0.0)
        fill!(s.force_cache.proposed, false)
    end
    return nothing
end

# Canonical configuration exchange between `s_a` and `s_b` (GPU-safe positional form): the moved
# arrays change places, and each side settles with the scalars of the other, applying `limit_a` /
# `limit_b` to an open worm when positive.
function swap_configurations!(
        s_a::System, s_b::System,
        limit_a::Int = 0, limit_b::Int = 0, same_pot::Bool = false, same_int::Bool = false,
    )
    mv = moved_caches(s_a, s_b, same_pot, same_int)
    x_a, x_b = moved_scalars(s_a), moved_scalars(s_b)
    foreach_moved_array(swap_arrays!, s_a, s_b, mv)
    settle_received!(s_a, x_b, limit_a, mv)
    settle_received!(s_b, x_a, limit_b, mv)
    return nothing
end

# Pair-cache helpers and axis-aligned rigid cycle shift for `EventChainDisplace`.
function clear_particle_pairs!(s::System, p::Int, partners)
    @inbounds for q in partners # bounds: partners ⊆ 1:N, p ∈ 1:N, j ∈ 1:M
        q == p && continue
        for j in 1:s.M
            s.pairs[q, p, j] = 0.0
            s.pairs[p, q, j] = 0.0
        end
    end
    return nothing
end

function refresh_particle_pairs!(s::System, p::Int, partners)
    @inbounds for q in partners # bounds: partners ⊆ 1:N, p ∈ 1:N, j ∈ 1:M
        q == p && continue
        for j in 1:s.M
            u = link_action(s, p, q, j)
            s.pairs[q, p, j] = u
            s.pairs[p, q, j] = u
        end
    end
    return nothing
end

function shift_cycle_positions!(s::System, ncycle::Int, α::Int, delta::Float64)
    1 <= α <= s.dim || throw(BoundsError(s.r, (α, 1, 1)))
    w = s.work
    len = s.cell.length[α]
    fold = s.cell.fold[α]
    has_ext = !(s.potential isa NoPotential)
    @inbounds for c in 1:ncycle # bounds: w.cycle[1:ncycle] ⊆ 1:N, j ∈ 1:M, α ∈ 1:dim checked above
        p = w.cycle[c]
        for j in 1:s.M
            s.r[α, j, p] = wrap_axis(s.r[α, j, p] + delta, len, fold)
            has_ext && (s.pot[j, p] = bead_potential(s, view(s.r, :, j, p), j))
        end
    end
    @inbounds for c in 1:ncycle # bounds: w.cycle[1:ncycle] ⊆ 1:N
        refresh_bounds!(s, w.cycle[c])
    end
    invalidate_forces!(s)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Exact finite-M configuration log-weight evaluation (shared by tempering, annealing, and GPU).

present_links(s::System) = nparticles(s) * link_count(s) - worm_gap(s)
present_beads(s::System) = is_open_time(s) ? nparticles(s) * s.M : nparticles(s) * s.M - max(worm_gap(s) - 1, 0)

# Sum of action slice weights c_j over all present beads of `s` (O(1) closed, O(gap) open).
function present_slice_weight_sum(s::System)
    is_open_time(s) && return Float64(nparticles(s) * link_count(s))
    if !(s.action isa Chin)
        return Float64(present_beads(s))
    end
    total = Float64(nparticles(s) * s.M)
    gap = worm_gap(s)
    gap <= 1 && return total
    j = state_slice(s.state)
    for _ in 1:(gap - 1)
        j = j < s.M ? j + 1 : 1
        c, _ = slice_weights(s.action, j)
        total -= c
    end
    return total
end

# Whether the link arriving at bead `j` of particle `q` is present (in Sector.G, the link
# leaving its predecessor on slice j - 1, or slice M of prev[q]).
@inline function incoming_link_present(s::System, q::Int, j::Int)
    is_open_time(s) && return j > 1
    worm_gap(s) == 0 && return true
    if j == 1
        return link_present(s, @inbounds(s.prev[q]), s.M) # bounds: q ∈ 1:N ⊆ 1:capacity
    end
    return link_present(s, q, j - 1)
end

# Scalar-only equality for GPU-safe `same_potential` / `same_interaction`: avoids `===` on
# large isbits structs (such as GPU-adapted array-backed propagators and sums), which LLVM
# lowers to a runtime `memcmp` call forbidden on SPIR-V.
@inline same_model(a::T, b::T) where {T <: ContactPropagator} =
    a.source != UInt64(0) && a.source == b.source && a.virial_jump == b.virial_jump && same_model(a.grid, b.grid)
@inline same_model(a::T, b::T) where {T <: PairPotentialPropagator} =
    a.source != UInt64(0) && a.dim == b.dim && a.rmax == b.rmax && a.source == b.source &&
    a.virial_jump == b.virial_jump && a.tail_energy == b.tail_energy && a.tail_virial == b.tail_virial &&
    a.tail_volume == b.tail_volume && same_model(a.grid, b.grid)
@inline same_model(a::T, b::T) where {T <: AnisotropicPairPropagator} =
    a.source != UInt64(0) && a.dim == b.dim && a.λ == b.λ && a.core == b.core && a.rmax == b.rmax && a.source == b.source &&
    a.default_level == b.default_level && a.τ == b.τ && a.tail_energy == b.tail_energy && a.tail_virial == b.tail_virial &&
    a.tail_volume == b.tail_volume && a.virial_jump == b.virial_jump && a.taper == b.taper && a.n1 == b.n1 && a.n2 == b.n2
@inline same_model(a::T, b::T) where {T <: TabulatedPairPotential} =
    a.source != UInt64(0) && a.source == b.source && a.rmin == b.rmin && a.rmax == b.rmax && a.core == b.core
@inline same_model(a::T, b::T) where {T <: OpticalLattice} =
    a.source != UInt64(0) && a.depth == b.depth && a.nbeams == b.nbeams && a.paired == b.paired && a.source == b.source
@inline same_model(a::T, b::T) where {T <: StandingWaves} = a.source != UInt64(0) && a.source == b.source
@inline same_model(a::T, b::T) where {T <: BreakupShortRangePotential} =
    a.source != UInt64(0) && a.g == b.g && a.rcut == b.rcut && a.source == b.source
@inline same_model(a::T, b::T) where {T <: EwaldCoulomb} =
    a.source != UInt64(0) && a.g == b.g && a.L == b.L && a.source == b.source
@inline same_model(a::T, b::T) where {T <: EwaldDipolar} =
    a.source != UInt64(0) && a.D == b.D && a.L == b.L && a.source == b.source
@inline same_model(a::T, b::T) where {T <: ScaledInteraction} =
    a.scale == b.scale && same_model(a.interaction, b.interaction)
@inline same_model(::T, ::T) where {T <: AbstractArray} = false
@generated function same_model(a::T, b::T) where {T}
    (T <: Number || T <: Enum || isprimitivetype(T)) && return :(a == b)
    n = fieldcount(T)
    n == 0 && return :(true)
    expr = :(same_model(getfield(a, 1), getfield(b, 1)))
    for i in 2:n
        expr = :($expr && same_model(getfield(a, $i), getfield(b, $i)))
    end
    return expr
end
@inline same_model(::Any, ::Any) = false

# Whether the pair action of `U` is strictly linear in τ (u(r, r′; τ) = -τ/2 (U(r) + U(r′))
# and its Chin slice-weighted counterpart). Unknown user subtypes default to `false`.
pair_action_linear_in_tau(::AbstractInteraction) = false
pair_action_linear_in_tau(::NoInteraction) = true
pair_action_linear_in_tau(::HarmonicInteraction) = true
pair_action_linear_in_tau(::PrimitivePairInteraction) = true
pair_action_linear_in_tau(::EwaldCoulomb) = true
pair_action_linear_in_tau(::EwaldDipolar) = true
pair_action_linear_in_tau(S::ScaledInteraction) = pair_action_linear_in_tau(S.interaction)
pair_action_linear_in_tau(S::InteractionSum) = term_all(pair_action_linear_in_tau, S.terms)

# Whether `v_o(x) == α * v_s(x)` identically for all x, returned as `(ok::Bool, α::Float64)`.
function same_optical_beams(a::OpticalLattice, b::OpticalLattice)
    a.nbeams == b.nbeams && a.paired == b.paired && length(a.kx) == length(b.kx) || return false
    @inbounds for i in eachindex(a.kx) # bounds: lengths equal above and kx, ky share axes by constructor
        (a.kx[i] == b.kx[i] && a.ky[i] == b.ky[i]) || return false
    end
    return true
end

function potential_scale(a::P, b::P) where {P <: AbstractPotential}
    same_model(a, b) && return (true, 1.0)
    return (false, 0.0)
end
potential_scale(::AbstractPotential, ::AbstractPotential) = (false, 0.0)
potential_scale(::NoPotential, ::NoPotential) = (true, 1.0)
function potential_scale(a::HarmonicTrap, b::HarmonicTrap)
    a.k == b.k && return (true, 1.0)
    a.k != 0.0 && return (true, b.k / a.k)
    return (false, 0.0)
end
function potential_scale(a::OpticalLattice, b::OpticalLattice)
    same_model(a, b) && return (true, 1.0)
    a.depth != 0.0 && same_optical_beams(a, b) && return (true, b.depth / a.depth)
    return (false, 0.0)
end
function potential_scale(a::StandingWaves, b::StandingWaves)
    same_model(a, b) && return (true, 1.0)
    size(a.wavevectors) == size(b.wavevectors) || return (false, 0.0)
    @inbounds for idx in eachindex(a.wavevectors) # bounds: sizes checked equal above
        a.wavevectors[idx] == b.wavevectors[idx] || return (false, 0.0)
    end
    α = 0.0
    found = false
    @inbounds for k in eachindex(a.amplitudes) # bounds: amplitudes length matches wavevectors columns
        ak, bk = a.amplitudes[k], b.amplitudes[k]
        if ak == 0.0
            bk == 0.0 || return (false, 0.0)
        elseif !found
            α = bk / ak
            found = true
        else
            bk == α * ak || return (false, 0.0)
        end
    end
    return found ? (true, α) : (true, 1.0)
end

# Whether two Ewald sums differ in their coupling alone: `grid_source` hashes the cell, the splitting, both cutoffs,
# the breakup and, for dipoles, the axis and the core.
@inline same_ewald_grid(a::EwaldCoulomb, b::EwaldCoulomb) = a.grid_source == b.grid_source
@inline same_ewald_grid(a::EwaldDipolar, b::EwaldDipolar) = a.grid_source == b.grid_source

# Whether `u_o(link; τ_o) == α * u_s(link; τ_s)` for every finite-weight link of `u_s` with no
# new `-Inf` overlaps where `u_s` was finite. Returned as `(ok::Bool, α::Float64)`.
function pair_action_scale(u_s::U, τ_s::Float64, u_o::U, τ_o::Float64) where {U <: AbstractInteraction}
    if same_model(u_s, u_o)
        τ_s == τ_o && return (true, 1.0)
        pair_action_linear_in_tau(u_s) && return (true, τ_o / τ_s)
    end
    return (false, 0.0)
end
pair_action_scale(::AbstractInteraction, ::Float64, ::AbstractInteraction, ::Float64) = (false, 0.0)
pair_action_scale(::NoInteraction, ::Float64, ::NoInteraction, ::Float64) = (true, 1.0)
function pair_action_scale(u_s::HarmonicInteraction, τ_s::Float64, u_o::HarmonicInteraction, τ_o::Float64)
    u_s.κ == 0.0 && u_o.κ == 0.0 && return (true, 1.0)
    u_s.κ > 0.0 && return (true, (u_o.κ / u_s.κ) * (τ_o / τ_s))
    return (false, 0.0)
end
function pair_action_scale(u_s::EwaldCoulomb, τ_s::Float64, u_o::EwaldCoulomb, τ_o::Float64)
    u_s.g != 0.0 && same_ewald_grid(u_s, u_o) && return (true, (u_o.g / u_s.g) * (τ_o / τ_s))
    return (false, 0.0)
end
function pair_action_scale(u_s::EwaldDipolar, τ_s::Float64, u_o::EwaldDipolar, τ_o::Float64)
    u_s.D != 0.0 && same_ewald_grid(u_s, u_o) && return (true, (u_o.D / u_s.D) * (τ_o / τ_s))
    return (false, 0.0)
end
function pair_action_scale(u_s::ScaledInteraction, τ_s::Float64, u_o::ScaledInteraction, τ_o::Float64)
    α_s, α_o = u_s.scale, u_o.scale
    α_s == 0.0 && α_o == 0.0 && return (true, 1.0)
    α_s > 0.0 && α_o == 0.0 && return (true, 0.0)
    if α_s > 0.0 && α_o > 0.0
        ok, base_f = pair_action_scale(u_s.interaction, τ_s, u_o.interaction, τ_o)
        return ok ? (true, (α_o / α_s) * base_f) : (false, 0.0)
    end
    return (false, 0.0)
end
@inline function common_pair_scale(::Tuple{}, ::Tuple{}, ::Float64, ::Float64, has_f::Bool, f::Float64)
    return (has_f, f)
end
@inline function common_pair_scale(ts::Tuple, to::Tuple, τ_s::Float64, τ_o::Float64, has_f::Bool, f::Float64)
    ok, f1 = pair_action_scale(first(ts), τ_s, first(to), τ_o)
    ok || return (false, 0.0)
    if has_f && f1 != f
        return (false, 0.0)
    end
    return common_pair_scale(Base.tail(ts), Base.tail(to), τ_s, τ_o, true, f1)
end
function pair_action_scale(u_s::InteractionSum, τ_s::Float64, u_o::InteractionSum, τ_o::Float64)
    length(u_s.terms) == length(u_o.terms) || return (false, 0.0)
    return common_pair_scale(u_s.terms, u_o.terms, τ_s, τ_o, false, 0.0)
end

# Whether `∇U_o == α * ∇U_s` identically (used for O(M) force-action ratios when V == NoPotential).
function force_gradient_scale(u_s::U, u_o::U) where {U <: AbstractInteraction}
    same_model(u_s, u_o) && return (true, 1.0)
    return (false, 0.0)
end
force_gradient_scale(::AbstractInteraction, ::AbstractInteraction) = (false, 0.0)
function force_gradient_scale(u_s::HarmonicInteraction, u_o::HarmonicInteraction)
    u_s.κ == 0.0 && u_o.κ == 0.0 && return (true, 1.0)
    u_s.κ > 0.0 && return (true, u_o.κ / u_s.κ)
    return (false, 0.0)
end
function force_gradient_scale(u_s::EwaldCoulomb, u_o::EwaldCoulomb)
    u_s.g != 0.0 && same_ewald_grid(u_s, u_o) && return (true, u_o.g / u_s.g)
    return (false, 0.0)
end
function force_gradient_scale(u_s::EwaldDipolar, u_o::EwaldDipolar)
    u_s.D != 0.0 && same_ewald_grid(u_s, u_o) && return (true, u_o.D / u_s.D)
    return (false, 0.0)
end
function force_gradient_scale(u_s::ScaledInteraction, u_o::ScaledInteraction)
    α_s, α_o = u_s.scale, u_o.scale
    α_s == 0.0 && α_o == 0.0 && return (true, 1.0)
    α_s > 0.0 && α_o == 0.0 && return (true, 0.0)
    if α_s > 0.0 && α_o > 0.0
        ok, base_f = force_gradient_scale(u_s.interaction, u_o.interaction)
        return ok ? (true, (α_o / α_s) * base_f) : (false, 0.0)
    end
    return (false, 0.0)
end
@inline function common_force_scale(::Tuple{}, ::Tuple{}, has_f::Bool, f::Float64)
    return (has_f, f)
end
@inline function common_force_scale(ts::Tuple, to::Tuple, has_f::Bool, f::Float64)
    t_s, t_o = first(ts), first(to)
    if is_exact_propagator(t_s) && is_exact_propagator(t_o)
        return common_force_scale(Base.tail(ts), Base.tail(to), has_f, f)
    end
    ok, f1 = force_gradient_scale(t_s, t_o)
    ok || return (false, 0.0)
    if has_f && f1 != f
        return (false, 0.0)
    end
    return common_force_scale(Base.tail(ts), Base.tail(to), true, f1)
end
function force_gradient_scale(u_s::InteractionSum, u_o::InteractionSum)
    length(u_s.terms) == length(u_o.terms) || return (false, 0.0)
    return common_force_scale(u_s.terms, u_o.terms, false, 0.0)
end

# Total count of present pairs of links Σ_{j=1}^M n_j (n_j - 1) / 2 across all slices
# (M * N * (N - 1) / 2 in Sector.Z, with M - 1 links under OpenTime, and (M - g) * N(N-1)/2 + g * (N-1)(N-2)/2 with open worm gap g).
@inline function present_link_pairs(s::System)
    n = nparticles(s)
    n < 2 && return 0
    g = worm_gap(s)
    return (link_count(s) - g) * (n * (n - 1) ÷ 2) + g * ((n - 1) * (n - 2) ÷ 2)
end

same_potential(s_a::System, s_b::System) =
    s_a.τ == s_b.τ && same_model(s_a.potential, s_b.potential) && same_model(s_a.action, s_b.action) &&
    interaction_self_energy(s_a.interaction) == interaction_self_energy(s_b.interaction) &&
    interaction_tail_energy(s_a.interaction) == interaction_tail_energy(s_b.interaction) &&
    is_open_time(s_a) == is_open_time(s_b)
same_interaction(s_a::System, s_b::System) =
    s_a.τ == s_b.τ && same_model(s_a.interaction, s_b.interaction) && (s_a.action isa Chin) == (s_b.action isa Chin) &&
    is_open_time(s_a) == is_open_time(s_b)
same_hamiltonian(s_a::System, s_b::System) = same_potential(s_a, s_b) && same_interaction(s_a, s_b) && same_time(s_a.time, s_b.time)

function kinetic_log_weight(s_cfg::System, τ::Float64)
    total = 0.0
    n = nparticles(s_cfg)
    for p in 1:n, j in 1:s_cfg.M
        link_present(s_cfg, p, j) || continue
        p′, j′ = successor(s_cfg, p, j)
        total += torus_log_propagator(
            view(s_cfg.r, :, j, p), view(s_cfg.r, :, j′, p′), s_cfg.cell, s_cfg.λ, τ,
        )
    end
    return total
end

function cached_potential_sum(s::System)
    total = 0.0
    n = nparticles(s)
    @inbounds for p in 1:n, j in 1:s.M # bounds: n <= capacity(s), pot is M × capacity(s)
        bead_present(s, p, j) || continue
        total += s.pot[j, p]
    end
    return total
end

function cross_potential_sum(s_eval::System, s_cfg::System)
    total = 0.0
    n = nparticles(s_cfg)
    for p in 1:n, j in 1:s_cfg.M
        bead_present(s_cfg, p, j) || continue
        total += bead_potential(s_eval, view(s_cfg.r, :, j, p), j)
    end
    return total
end

# External-potential and self-energy contribution to `log_weight_ratio`: reuses `s.pot` when
# `s.pot` is linear in V + v_self (Primitive or coupled forces) and `V_o(x) = α V_s(x)`.
function potential_action_ratio(s::System, o::System)
    if same_model(s.action, o.action) && (s.action isa Primitive || (coupled_forces(s) && coupled_forces(o)))
        ok, α = potential_scale(s.potential, o.potential)
        if ok
            v_self_s = interaction_self_energy(s.interaction)
            v_self_o = interaction_self_energy(o.interaction)
            coeff = s.τ - o.τ * α
            Δ = coeff == 0.0 ? 0.0 : coeff * cached_potential_sum(s)
            dv = v_self_o - α * v_self_s
            dv != 0.0 && (Δ -= o.τ * dv * present_slice_weight_sum(s))
            return Δ
        end
    end
    return -o.τ * cross_potential_sum(o, s) + s.τ * cached_potential_sum(s)
end

function cached_pair_action_sum(s::System)
    pair_cached(s) || return cross_pair_action_sum(s, s)
    n = nparticles(s)
    n <= 1 && return 0.0
    if pruned(s)
        M = s.M
        return fold_pairs_within(s, interaction_range(s.interaction), 0.0) do acc, p, q
            s_pq = 0.0
            @inbounds for j in 1:M # bounds: pairs is capacity × capacity × M, p < q <= n
                s_pq += s.pairs[q, p, j]
            end
            acc + s_pq
        end
    end
    total = 0.0
    @inbounds for j in 1:s.M, p in 1:(n - 1), q in (p + 1):n # bounds: pairs is capacity × capacity × M
        total += s.pairs[q, p, j]
    end
    return total
end

# Single-pass bead-term evaluation for linear-in-τ interactions with `has_bead_terms(U)`:
# Σ_{present link pairs (p,q,j)} -τ/2 (c_j g_j + c_{j+1} g_{j+1}) = -τ Σ_j c_j Σ_{p<q} w_{pq,j} g_j
# with w = 1 closed and w = (out_present + in_present)/2 open. Evaluates each bead pair once.
function bead_term_pair_action_sum(s_eval::System, U::AbstractInteraction, s_cfg::System)
    n = nparticles(s_cfg)
    n <= 1 && return 0.0
    M, cell, τ = s_cfg.M, s_eval.cell, s_eval.τ
    chin = s_eval.action isa Chin && coupled_forces(s_eval.action, U)
    aniso = is_anisotropic(U)
    rcut = pair_cutoff(U)
    rcut2 = isfinite(rcut) ? rcut * rcut : Inf
    open = worm_open(s_cfg)
    total = 0.0
    for j in 1:M
        c_j = scale_endpoint(s_cfg.time, j, M, chin ? first(slice_weights(s_eval.action, j)) : 1.0)
        slice_sum = 0.0
        for p in 1:(n - 1)
            out_p = !open || link_present(s_cfg, p, j)
            in_p = !open || incoming_link_present(s_cfg, p, j)
            (out_p || in_p) || continue
            xp = view(s_cfg.r, :, j, p)
            for q in (p + 1):n
                w = if !open
                    1.0
                else
                    out_q = link_present(s_cfg, q, j)
                    in_q = incoming_link_present(s_cfg, q, j)
                    0.5 * ((out_p && out_q) + (in_p && in_q))
                end
                w == 0.0 && continue
                xq = view(s_cfg.r, :, j, q)
                g = if aniso
                    bead_term_at(U, xp, xq, cell)
                else
                    rr = squared_distance(xp, xq, cell)
                    rr > rcut2 && continue
                    bead_term(U, rr)
                end
                u_g = -τ * c_j * w * g
                u_g == -Inf && return -Inf
                slice_sum += w * g
            end
        end
        total -= τ * c_j * slice_sum
    end
    return total
end

# Pair action of all present links between particles `p` and `q` under `(s_eval, U)` on `s_cfg`.
@inline function pair_worldline_action(s_eval::System, U::AbstractInteraction, s_cfg::System, p::Int, q::Int)
    total = 0.0
    for j in 1:s_cfg.M
        (link_present(s_cfg, p, j) && link_present(s_cfg, q, j)) || continue
        p′, j′ = successor(s_cfg, p, j)
        q′, _ = successor(s_cfg, q, j)
        u = if is_anisotropic(U) && has_bead_terms(U)
            g = bead_term_at(U, view(s_cfg.r, :, j, p), view(s_cfg.r, :, j, q), s_eval.cell)
            g′ = bead_term_at(U, view(s_cfg.r, :, j′, p′), view(s_cfg.r, :, j′, q′), s_eval.cell)
            if s_eval.action isa Chin && coupled_forces(s_eval.action, U)
                c1, _ = slice_weights(s_eval.action, j)
                c2, _ = slice_weights(s_eval.action, j + 1)
                0.5 * (c1 * bead_pair_action(U, g, g, s_eval.τ) + c2 * bead_pair_action(U, g′, g′, s_eval.τ))
            else
                bead_pair_action(U, g, g′, s_eval.τ)
            end
        else
            link = link_geometry(
                U,
                view(s_cfg.r, :, j, p), view(s_cfg.r, :, j′, p′),
                view(s_cfg.r, :, j, q), view(s_cfg.r, :, j′, q′),
                NoShift(), s_eval.cell,
            )
            slice_pair_action_at(s_eval, U, link, s_eval.τ, j)
        end
        u == -Inf && return -Inf
        total += u
    end
    return total
end

function cross_pair_action_sum_term(s_eval::System, U::AbstractInteraction, s_cfg::System)
    interacting(U) || return 0.0
    if has_bead_terms(U) && pair_action_linear_in_tau(U) && !pruned(s_cfg)
        return bead_term_pair_action_sum(s_eval, U, s_cfg)
    end
    return fold_pairs_within(s_cfg, interaction_range(U), 0.0) do acc, p, q
        u = pair_worldline_action(s_eval, U, s_cfg, p, q)
        u == -Inf ? -Inf : acc + u
    end
end

cross_pair_action_sum(s_eval::System, s_cfg::System) =
    cross_pair_action_sum_term(s_eval, s_eval.interaction, s_cfg)

function cached_weighted_force_sum(s::System)
    total = 0.0
    for j in 1:s.M
        w = force_weight(s, j)
        w == 0.0 && continue
        total += w * force_sum(s, j)
    end
    return total
end

# Σ_p |F_p|² on slice `j` of `s_cfg` evaluated under the Hamiltonian of `s_eval`, using
# `s_eval.work` as scratch space. Handles any particle count n <= capacity(s_eval).
function cross_slice_force_sum(s_eval::System, s_cfg::System, j::Int)
    x, present, F, g = s_eval.work.trial, s_eval.work.present, s_eval.work.forces, s_eval.work.gradient
    n = nparticles(s_cfg)
    dim = s_eval.dim
    cell = s_eval.cell
    rcut = pair_cutoff(s_eval.interaction)
    rcut2 = isfinite(rcut) ? rcut * rcut : Inf
    @inbounds for p in 1:n # bounds: n <= capacity(s_cfg) == capacity(s_eval), j in 1:M, d in 1:dim
        present[p] = bead_present(s_cfg, p, j)
        for d in 1:dim
            x[d, p] = s_cfg.r[d, j, p]
        end
    end
    @inbounds for p in 1:n # bounds: n <= capacity(s_eval), g has length dim, F is dim × capacity(s_eval)
        present[p] || continue
        potential_and_gradient!(g, s_eval.potential, view(x, :, p))
        for d in 1:dim
            F[d, p] = g[d]
        end
    end
    if pruned(s_cfg) && isfinite(potential_range(s_eval.interaction))
        fold_pairs_within(s_cfg, potential_range(s_eval.interaction), 0.0) do _, p, q
            @inbounds if present[p] && present[q] # bounds: p < q <= n <= capacity(s_eval)
                Δv = Separation(view(x, :, p), view(x, :, q), cell)
                rr = squared_norm(Δv)
                if rr <= rcut2
                    h = pair_gradient_vec(s_eval.interaction, Δv, rr)
                    for d in 1:dim
                        f = gradient_component(h, Δv, d)
                        F[d, p] += f
                        F[d, q] -= f
                    end
                end
            end
            0.0
        end
    else
        @inbounds for p in 1:(n - 1) # bounds: p < q <= n <= capacity(s_eval), x and F are dim × capacity(s_eval)
            present[p] || continue
            for q in (p + 1):n
                present[q] || continue
                Δv = Separation(view(x, :, p), view(x, :, q), cell)
                rr = squared_norm(Δv)
                rr > rcut2 && continue
                h = pair_gradient_vec(s_eval.interaction, Δv, rr)
                for d in 1:dim
                    f = gradient_component(h, Δv, d)
                    F[d, p] += f
                    F[d, q] -= f
                end
            end
        end
    end
    total = 0.0
    @inbounds for p in 1:n # bounds: n <= capacity(s_eval), F is dim × capacity(s_eval)
        present[p] || continue
        for d in 1:dim
            total += F[d, p]^2
        end
    end
    return total
end

function cross_weighted_force_sum(s_eval::System, s_cfg::System)
    total = 0.0
    for j in 1:s_cfg.M
        w = force_weight(s_eval, j)
        w == 0.0 && continue
        total += w * cross_slice_force_sum(s_eval, s_cfg, j)
    end
    return total
end

# Coupled-force contribution -Σ_j w_o(j) Σ_p |F_o|² + Σ_j w_s(j) Σ_p |F_s|² to `log_weight_ratio`:
# - O(M) when V and U are unchanged (β or Chin.α ladder), or V == NoPotential and ∇U scales;
# - O(N M) when U is unchanged and only V changes (potential-depth ladder), adding ∇V_o - ∇V_s
#   to the cached total forces of `s`;
# - cell-list / cutoff restricted fallback when U changes.
function force_action_ratio(s::System, o::System)
    if same_model(s.potential, o.potential) && same_model(s.interaction, o.interaction)
        Δ = 0.0
        for j in 1:s.M
            dw = force_weight(o, j) - force_weight(s, j)
            dw == 0.0 && continue
            Δ -= dw * force_sum(s, j)
        end
        return Δ
    end
    if s.potential isa NoPotential && o.potential isa NoPotential
        ok, α = force_gradient_scale(s.interaction, o.interaction)
        if ok
            Δ = 0.0
            α2 = α * α
            for j in 1:s.M
                dw = α2 * force_weight(o, j) - force_weight(s, j)
                dw == 0.0 && continue
                Δ -= dw * force_sum(s, j)
            end
            return Δ
        end
    end
    if same_model(s.interaction, o.interaction)
        Δ = 0.0
        n, dim = nparticles(s), s.dim
        gs, go = s.work.gradient, o.work.gradient
        fc = s.force_cache.forces
        for j in 1:s.M
            w_o, w_s = force_weight(o, j), force_weight(s, j)
            (w_o == 0.0 && w_s == 0.0) && continue
            sum_s = force_sum(s, j) # ensures s.force_cache.forces[:, j, 1:n] is current
            sum_o = 0.0
            if w_o != 0.0
                @inbounds for p in 1:n # bounds: n <= capacity(s), fc is dim × M × capacity, gs/go have length dim
                    bead_present(s, p, j) || continue
                    x = view(s.r, :, j, p)
                    potential_and_gradient!(gs, s.potential, x)
                    potential_and_gradient!(go, o.potential, x)
                    for d in 1:dim
                        f = fc[d, j, p] + (go[d] - gs[d])
                        sum_o += f * f
                    end
                end
            end
            Δ += w_s * sum_s - w_o * sum_o
        end
        return Δ
    end
    return -cross_weighted_force_sum(o, s) + cached_weighted_force_sum(s)
end

# Fused single cell-list traversal for u_o(X_s) - u_s(X_s) when both ranges are finite.
function pair_action_diff_pruned(s::System, u_s::AbstractInteraction, o::System, u_o::AbstractInteraction)
    rmax = max(interaction_range(u_s), interaction_range(u_o))
    return fold_pairs_within(s, rmax, 0.0) do acc, p, q
        u_new = pair_worldline_action(o, u_o, s, p, q)
        u_new == -Inf && return -Inf
        u_old = pair_worldline_action(s, u_s, s, p, q)
        acc + (u_new - u_old)
    end
end

# Single term contribution u_{o_k}(X_s) - u_{s_k}(X_s) inside an `InteractionSum` decomposition.
function single_term_pair_ratio(s::System, t_s::AbstractInteraction, o::System, t_o::AbstractInteraction)
    same_weights = (s.action isa Chin) == (o.action isa Chin)
    if same_weights
        ok, factor = pair_action_scale(t_s, s.τ, t_o, o.τ)
        if ok
            factor == 1.0 && return 0.0
            return (factor - 1.0) * cross_pair_action_sum_term(s, t_s, s)
        end
    end
    if t_s isa ScaledInteraction && t_s.scale == 0.0
        t_o isa ScaledInteraction && t_o.scale == 0.0 && return 0.0
        return cross_pair_action_sum_term(o, t_o, s)
    end
    if pruned(s) && isfinite(interaction_range(t_s)) && isfinite(interaction_range(t_o))
        return pair_action_diff_pruned(s, t_s, o, t_o)
    end
    u_new = cross_pair_action_sum_term(o, t_o, s)
    u_new == -Inf && return -Inf
    return u_new - cross_pair_action_sum_term(s, t_s, s)
end

# Two-pass compile-time tuple recursion over `InteractionSum` terms: evaluate finite-range and
# hard-core terms first so a hard-core `-Inf` rejects before evaluating expensive long-range terms.
@inline is_short_or_core(t::AbstractInteraction) = isfinite(interaction_range(t)) || core_radius(t) > 0.0

@inline sum_pair_ratio_pass(::System, ::System, ::Tuple{}, ::Tuple{}, ::Bool) = 0.0
@inline function sum_pair_ratio_pass(s::System, o::System, ts::Tuple, to::Tuple, short_pass::Bool)
    t_s, t_o = first(ts), first(to)
    Δ1 = if is_short_or_core(t_o) == short_pass
        single_term_pair_ratio(s, t_s, o, t_o)
    else
        0.0
    end
    Δ1 == -Inf && return -Inf
    Δ_rest = sum_pair_ratio_pass(s, o, Base.tail(ts), Base.tail(to), short_pass)
    Δ_rest == -Inf && return -Inf
    return Δ1 + Δ_rest
end

# Pair-action contribution u_o(X_s) - u_s(X_s) of the configuration X of `s` to the swap log ratio
# (`log_weight_ratio`). Exploits cached-sum scaling (shared-base `ScaledInteraction`, linear-in-τ
# primitive/Ewald interactions, coupling ladders), term-by-term `InteractionSum` decomposition with
# delayed long-range evaluation, and cell-list-restricted cross sums for finite-range tables.
function pair_action_ratio(s::System, o::System)
    u_s, u_o = s.interaction, o.interaction
    same_weights = (s.action isa Chin) == (o.action isa Chin)
    if same_weights
        ok, factor = pair_action_scale(u_s, s.τ, u_o, o.τ)
        if ok
            factor == 1.0 && return 0.0
            return (factor - 1.0) * cached_pair_action_sum(s)
        end
    end
    if u_s isa ScaledInteraction && u_s.scale == 0.0
        u_o isa ScaledInteraction && u_o.scale == 0.0 && return 0.0
        return cross_pair_action_sum(o, s)
    end
    if u_s isa InteractionSum && u_o isa InteractionSum && length(u_s.terms) == length(u_o.terms)
        Δ_short = sum_pair_ratio_pass(s, o, u_s.terms, u_o.terms, true)
        Δ_short == -Inf && return -Inf
        Δ_long = sum_pair_ratio_pass(s, o, u_s.terms, u_o.terms, false)
        Δ_long == -Inf && return -Inf
        return Δ_short + Δ_long
    end
    if !pair_cached(s) && pruned(s) && isfinite(interaction_range(u_o))
        return pair_action_diff_pruned(s, u_s, o, u_o)
    end
    u = cross_pair_action_sum(o, s)
    u == -Inf && return -Inf
    return u - cached_pair_action_sum(s)
end

"""
    log_weight_ratio(s::System, τ_new::Real) -> Float64

The importance log-weight ratio ln[W(X; τ_new) / W(X; τ)] of the configuration X of `s` at
fixed bead count, for [`Primitive`](@ref), [`TakahashiImada`](@ref) and [`Chin`](@ref), from
the caches of `s`: the incremental form of `log_weight(s; τ = τ_new) - log_weight(s)`
([`log_weight`](@ref)), which it is checked against. It excludes the τ dependence of the
worm constant of an open worm.
The pair action is evaluated at `τ_new` by the interaction of `s`, which is prepared for the
τ of `s`. A tabulated pair propagator ([`ContactPropagator`](@ref PathIntegralMonteCarlo.ContactPropagator),
the table of a [`PairPotentialInteraction`](@ref)) holds one τ, so the ratio at another τ throws an
`ArgumentError` (the check of `prepare_interaction`), as does a `τ_new` that is not positive and finite.
"""
function log_weight_ratio(s::System, τ_new::Real)
    τ = Float64(τ_new)
    0 < τ < Inf || throw(ArgumentError("τ_new must be positive and finite, got $τ_new"))
    U_new = τ == s.τ ? s.interaction : prepare_interaction(s.interaction, s.dim, τ, s.λ, s.cell)
    return cached_log_weight_ratio(s, τ, true, U_new)
end

# The ratio of `log_weight_ratio` from the caches, without the checks of its boundary, so that it runs inside device
# kernels; `anneal!` and `Tempering` make those checks for every τ of their schedule before they call it. With
# `include_norm = false` it leaves out the normalisation of the links. Linear-in-τ interactions reuse the cached
# pair sum, and finite-range interactions restrict the sum through the cell list.
function cached_log_weight_ratio(s::System, τ_new::Float64, include_norm::Bool, U_new::AbstractInteraction = s.interaction)
    τ_old = s.τ
    τ_new == τ_old && return 0.0
    n = nparticles(s)
    M = s.M
    M_links = link_count(s)
    logw = include_norm ? 0.5 * s.dim * present_links(s) * log(τ_old / τ_new) : 0.0
    logw += M_links * (τ_new - τ_old) * ensemble_μ(s.ensemble) * n
    for p in 1:n, j in 1:M_links
        link_present(s, p, j) || continue
        p′, j′ = successor(s, p, j)
        x = view(s.r, :, j, p)
        y = view(s.r, :, j′, p′)
        logw += torus_log_propagator(x, y, s.cell, s.λ, τ_new) - torus_log_propagator(x, y, s.cell, s.λ, τ_old)
    end
    if s.action isa Primitive || coupled_forces(s)
        logw -= (τ_new - τ_old) * cached_potential_sum(s)
    else
        for p in 1:n, j in 1:M
            bead_present(s, p, j) || continue
            logw += τ_old * s.pot[j, p] - τ_new * bead_potential_at(s.action, s, view(s.r, :, j, p), j, τ_new)
        end
    end
    if interacting(s.interaction)
        u_tail_old = interaction_tail_energy(s.interaction)
        u_tail_new = interaction_tail_energy(U_new)
        (u_tail_old != 0.0 || u_tail_new != 0.0) && (logw -= (τ_new * u_tail_new - τ_old * u_tail_old) * present_link_pairs(s))
        U = s.interaction
        if pair_action_linear_in_tau(U) && U_new === U
            logw += (τ_new / τ_old - 1.0) * cached_pair_action_sum(s)
        else
            cached = pair_cached(s)
            Δ_pair = fold_pairs_within(s, max(interaction_range(U), interaction_range(U_new)), 0.0) do acc, p, q
                s_pq = 0.0
                for j in 1:M_links
                    (link_present(s, p, j) && link_present(s, q, j)) || continue
                    p′, j′ = successor(s, p, j)
                    q′, _ = successor(s, q, j)
                    u_new, u_old = if is_anisotropic(U) && has_bead_terms(U)
                        g = bead_term_at(U_new, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
                        g′ = bead_term_at(U_new, view(s.r, :, j′, p′), view(s.r, :, j′, q′), s.cell)
                        (
                            slice_bead_pair_action_at(s, g, g′, τ_new, j),
                            cached ? s.pairs[q, p, j] : slice_bead_pair_action_at(s, g, g′, τ_old, j),
                        )
                    else
                        link = link_geometry(
                            U_new,
                            view(s.r, :, j, p), view(s.r, :, j′, p′),
                            view(s.r, :, j, q), view(s.r, :, j′, q′),
                            NoShift(), s.cell,
                        )
                        (
                            slice_pair_action_at(s, U_new, link, τ_new, j),
                            cached ? s.pairs[q, p, j] : slice_pair_action_at(s, U, link, τ_old, j),
                        )
                    end
                    u_new == -Inf && return -Inf
                    s_pq += u_new - u_old
                end
                acc + s_pq
            end
            Δ_pair == -Inf && return -Inf
            logw += Δ_pair
        end
    end
    if coupled_forces(s)
        for j in 1:M
            dw = force_weight_at(s.action, s.time, τ_new, s.λ, j, M) - force_weight(s, j)
            dw == 0.0 && continue
            logw -= dw * force_sum(s, j)
        end
    end
    return logw
end

"""
    check_invariants(s::System) -> true

Verify the internal consistency of a configuration without changing it: every coordinate
lies in the box [-L/2, L/2), the
permutation is a bijection, the cached external potential of every bead agrees with its
recomputed value within device-libm rounding (16 ULPs, or 10⁻¹² of the largest finite cached
potential of the configuration; exact for non-finite values),
the cached forces of every slice not marked stale agree with
a recomputation within the rounding of their terms, no force proposal is left staged, the force columns
of unused particle slots are zero, the cached pair action of every pair of present links is
symmetric bit for bit and agrees with its recomputed value within 16 ULPs,
a pair with an absent link holds zero,
the worldline bounds used for pair pruning agree within 16 ULPs, and a
worm, if open, has a head inside the system and a gap of at most its limit, which is below M. Positions and potentials are
checked in the worm's gap too, where they are stale but consistent. Throws an `ErrorException` naming the first violation. Intended for tests and debugging.
"""
function check_invariants(s::System)
    for p in 1:capacity(s), j in 1:s.M, d in 1:s.dim
        in_cell(s.r[d, j, p], s.cell, d) || error("a bead lies outside the cell")
    end
    check_state(s.state)
    0 <= nparticles(s) <= capacity(s) || error("the particle number $(nparticles(s)) is not in 0:capacity")
    fixed_particle_number(s) && nparticles(s) != capacity(s) && error("a canonical system has lost or gained a particle")
    sort(view(s.next, 1:nparticles(s))) == 1:nparticles(s) || error("the permutation `next` is not a bijection")
    for p in 1:nparticles(s)
        s.prev[s.next[p]] == p || error("inverse permutation `prev` is inconsistent at particle $p")
        is_open_time(s) && s.next[p] != p && error("OpenTime configuration must keep identity permutation, got next[$p] = $(s.next[p])")
    end
    (; head, slice, gap, limit) = worm_state(s)
    0 <= gap <= limit < s.M || error("the worm gap $gap is not in 0:limit with limit $limit below M")
    is_open_time(s) && gap != 0 && error("OpenTime configuration cannot have an open worm")
    if is_open_time(s)
        n = nparticles(s)
        isfinite(log_trial(s.time.trial, view(s.r, :, 1, 1:n), s.cell)) || error("trial wavefunction is non-finite at slice 1")
        isfinite(log_trial(s.time.trial, view(s.r, :, s.M, 1:n), s.cell)) || error("trial wavefunction is non-finite at slice M")
    end
    if gap == 0
        head == slice == limit == 0 || error("a closed configuration records a worm head")
    else
        1 <= head <= nparticles(s) && 1 <= slice <= s.M || error("the worm head lies outside the system")
    end
    largest = maximum(v -> isfinite(v) ? abs(v) : 0.0, view(s.pot, :, 1:nparticles(s)); init = 0.0)
    for p in 1:nparticles(s), j in 1:s.M
        cache_matches(s.pot[j, p], bead_potential(s, view(s.r, :, j, p), j), SCALAR_CACHE_RTOL * largest) ||
            error("cached potential of bead $j of particle $p is stale")
    end
    if coupled_forces(s)
        c = s.force_cache
        any(c.proposed) && error("a force proposal was left staged")
        # The rounding of an incrementally updated slice is relative to the terms that passed
        # through it, not to its present value, so a slice whose own force scale is zero is
        # still held to the largest scale of the system.
        largest_scale = 0.0
        for j in 1:s.M
            load_slice!(s, j)
            largest_scale = max(largest_scale, force_term_scale(s))
        end
        for j in 1:s.M
            for p in (nparticles(s) + 1):capacity(s), d in 1:s.dim
                c.forces[d, j, p] === 0.0 || error("cached force of the unused particle slot $p on slice $j is not zero")
            end
            c.stale[j] && continue
            load_slice!(s, j)
            total = trial_force_sum(s)
            tolerance = FORCE_CACHE_RTOL * max(force_term_scale(s), largest_scale, c.scales[j])
            abs(c.sums[j] - total) <= 2 * sqrt(nparticles(s) * max(total, c.sums[j])) * tolerance ||
                error("cached force sum of slice $j is stale")
            for p in 1:nparticles(s), d in 1:s.dim
                abs(c.forces[d, j, p] - (s.work.present[p] ? s.work.forces[d, p] : 0.0)) <= tolerance ||
                    error("cached force on bead $j of particle $p is stale")
            end
        end
    end
    if pair_cached(s)
        live = view(s.pairs, 1:nparticles(s), 1:nparticles(s), :)
        largest_action = maximum(u -> isfinite(u) ? abs(u) : 0.0, live; init = 0.0)
        tolerance = SCALAR_CACHE_RTOL * max(largest_action, cutoff_action_scale(s.interaction, s.τ))
        for j in 1:s.M, p in 1:(nparticles(s) - 1), q in (p + 1):nparticles(s)
            expected = link_present(s, p, j) && link_present(s, q, j) ? link_action(s, p, q, j) : 0.0
            (s.pairs[q, p, j] === s.pairs[p, q, j] && cache_matches(s.pairs[q, p, j], expected, tolerance)) ||
                error("cached pair action of particles $p and $q on slice $j is stale")
        end
    end
    if pruned(s)
        for p in 1:nparticles(s)
            cache_matches(s.radius[p], worldline_bound(s, p)) || error("worldline bound of particle $p is stale")
        end
        if cells_active(s)
            check_cells_invariants(s)
        end
    end
    return true
end

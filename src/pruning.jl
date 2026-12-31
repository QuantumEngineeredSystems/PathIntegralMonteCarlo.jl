# Read-only pair-pruning queries over worldline bounds and the cell list.
# Worldline bounds (`refresh_bounds!`), `apart`, and `CellList` state mutations and invariants
# are owned by `system.jl`.

"""
Bound on the change of the torus distance between two beads that one common shift of at most
`step` per coordinate moves. `wrap(x + δ, L)` with |x| ≤ L/2 and |δ| ≤ step rounds each
coordinate by at most 1.5 units in the last place of L + step: half a unit for x + δ, half for
the period L k it subtracts (|L k| ≤ L + step, and the difference is then exact), half for
the period it may add back. The separation of two shifted beads changes by at most 3√dim of
them. The bound holds for every step `Displace` accepts, also before `tune!` clamps it to L/2.
On an open axis x + δ rounds once, and the largest coordinate of the `ncycle` members of the cycle
in `s.work.cycle` takes the place of L.
"""
function shift_rounding(s::System, step::Float64, ncycle::Int)
    cell = s.cell
    scale = max_periodic_length(cell)
    if !is_all_periodic(cell)
        jc = centre_slice(s)
        # bounds: w.cycle[1:ncycle] holds present particles, jc ∈ 1:M, d ∈ 1:dim
        @inbounds for c in 1:ncycle
            p = s.work.cycle[c]
            for d in 1:(s.dim)
                isfinite(cell.length[d]) || (scale = max(scale, abs(s.r[d, jc, p]) + s.radius[p]))
            end
        end
    end
    return 4 * sqrt(s.dim) * eps(scale + step)
end

"""Largest torus distance from `centre` to the first `m + 1` columns of `window`."""
window_radius(s::System, centre::AbstractVector{Float64}, m::Int, window::AbstractMatrix{Float64}) =
    max_distance(view(window, :, 1:(m + 1)), centre, s.cell)

# The windows a move marks: one (a regrown gap, or the links a worm removes), an old and a
# new one (Reshape, Swap), or two of each (Permute). A system that does not prune keeps the
# identity list and sets its length to N. The radius is computed after that check, so such a
# system does not measure its windows.
function mark_near!(s::System, centre::AbstractVector{Float64}, m::Int, a::AbstractMatrix{Float64})
    pruned(s) || return mark_all!(s)
    return mark_within!(s, centre, window_radius(s, centre, m, a))
end
function mark_near!(s::System, centre::AbstractVector{Float64}, m::Int, a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64})
    pruned(s) || return mark_all!(s)
    return mark_within!(s, centre, max(window_radius(s, centre, m, a), window_radius(s, centre, m, b)))
end
function mark_near!(
        s::System, centre::AbstractVector{Float64}, m::Int,
        a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}, c::AbstractMatrix{Float64}, d::AbstractMatrix{Float64},
    )
    pruned(s) || return mark_all!(s)
    R = max(window_radius(s, centre, m, a), window_radius(s, centre, m, b), window_radius(s, centre, m, c), window_radius(s, centre, m, d))
    return mark_within!(s, centre, R)
end

"""Every particle is near: `work.near` holds the identity when pairs are not pruned."""
function mark_all!(s::System)
    s.work.nnear[] = nparticles(s)
    return nothing
end

"""List every present particle 1:N in `s.work.near`, for callers on a pruned system."""
function mark_all_present!(s::System)
    N = nparticles(s)
    near = s.work.near
    # bounds: near has capacity(s) + 1 >= N entries by the System shape invariant
    @inbounds for q in 1:N
        near[q] = q
    end
    s.work.nnear[] = N
    return nothing
end

"""Ensure particle `p` appears in the ascending list `s.work.near[1:nnear[]]`."""
@inline function include_near!(s::System, p::Int)
    near = s.work.near
    n = s.work.nnear[]
    # bounds: near has capacity(s) + 1 entries, 0 <= n <= nparticles(s), 1 <= p <= nparticles(s)
    @inbounds begin
        i = 1
        while i <= n && near[i] < p
            i += 1
        end
        i <= n && near[i] == p && return nothing
        for k in n:-1:i
            near[k + 1] = near[k]
        end
        near[i] = p
        s.work.nnear[] = n + 1
    end
    return nothing
end

"""
Ensure `prev[r]` is in `s.work.near` for every `r` already listed with `prev[r] != r`.
Used for open-worm windows crossing slice M, where link M of `prev[r]` ends at `(r, 1)`.
"""
function include_near_predecessors!(s::System)
    near = s.work.near
    n0 = s.work.nnear[]
    # bounds: near[1:n0] ⊆ 1:N <= capacity(s); s.work.cycle has capacity(s) entries
    nadd = 0
    @inbounds for k in 1:n0
        r = near[k]
        pr = s.prev[r]
        if pr != r
            nadd += 1
            s.work.cycle[nadd] = pr
        end
    end
    @inbounds for k in 1:nadd
        include_near!(s, s.work.cycle[k])
    end
    return nothing
end

"""
List in `s.work.near`, in ascending order, the particles that may interact with a window of
beads that lies within distance `R` of `centre`, old and new positions included. Every pair
action that a move reads or writes for a particle outside the list is an exact zero, so the
moves sum over the list and `commit_pairs!` writes it alone: the sums keep the order and the
nonzero terms of a scan over all particles, and are bit-identical to it.
"""
@noinline function mark_within!(s::System, centre::AbstractVector{Float64}, R::Float64)
    N = nparticles(s)
    if N == 0
        s.work.nnear[] = 0
        return nothing
    end
    ks = query_window(s, centre, R + interaction_range(s.interaction) * (1 + 1.0e-9), QueryKind.Near)
    if ks[1] > 0
        mark_within_cells!(s, centre, R, ks)
    else
        jc = centre_slice(s)
        rr_buf = s.work.pair_rr
        # bounds: rr_buf has length capacity(s) >= N, centre has s.dim entries, s.r is dim × M × capacity(s)
        @inbounds slice_squared_distances!(rr_buf, centre, s.r, jc, s.cell, N)
        n = 0
        # bounds: q ∈ 1:N, rr_buf filled over 1:N, and n ≤ q, System shape invariant
        @inbounds for q in 1:N
            gap = sqrt(rr_buf[q]) - R - s.radius[q]
            beyond_range(s, gap) && continue
            n += 1
            s.work.near[n] = q
        end
        s.work.nnear[] = n
    end
    ph = worm_head_predecessor(s)
    ph != 0 && include_near!(s, ph)
    return nothing
end

"""
List in `s.work.near`, in ascending order, the particles that may interact with worldline `p` where
it is or where a rigid shift of length `δ` brings its centre bead, `moved_centre`, with `ε` the
`shift_rounding` of the shift. A shift that is short against the reach of the worldline is
one ball of radius `δ` more, and a longer one two balls, whose cost does not grow with the shift.
The list may hold more particles than `apart_displaced` keeps, never fewer.
"""
@inline function mark_displaced!(s::System, p::Int, moved_centre::AbstractVector{Float64}, δ::Float64, ε::Float64)
    centre = view(s.r, :, centre_slice(s), p)
    R = @inbounds s.radius[p] # bounds: p ∈ 1:nparticles(s) ≤ capacity(s)
    if δ > TWO_BALL_SHIFT * (R + interaction_range(s.interaction))
        mark_within_two!(s, centre, R, moved_centre, nextfloat(R + ε))
    else
        mark_within!(s, centre, nextfloat(R + δ + ε))
    end
    return nothing
end

# Shift, in units of the reach of a worldline, beyond which two balls cost less than one enlarged ball.
const TWO_BALL_SHIFT = 0.4

"""
List in `s.work.near`, in ascending order and each once, the particles that may interact with beads
within `R1` of `c1` or within `R2` of `c2`. One `QueryKind.Near` query.
"""
@noinline function mark_within_two!(
        s::System, c1::AbstractVector{Float64}, R1::Float64, c2::AbstractVector{Float64}, R2::Float64,
    )
    N = nparticles(s)
    if N == 0
        s.work.nnear[] = 0
        return nothing
    end
    threshold = range_threshold(s)
    ks1 = window_choice(s, c1, R1 + threshold, QueryKind.Near)
    ks2 = ks1[1] > 0 ? window_choice(s, c2, R2 + threshold, QueryKind.Near) : ks1
    used = ks2[1] > 0
    count_queries!(s.cells, QueryKind.Near, Int(used), Int(!used))
    if used
        mark_within_two_cells!(s, c1, R1, ks1, c2, R2, ks2)
    else
        jc = centre_slice(s)
        rr1, rr2 = s.work.pair_rr, s.work.pair_rr_next
        # bounds: rr1 and rr2 have at least capacity(s) >= N entries, c1 and c2 have s.dim, s.r is dim × M × capacity(s)
        @inbounds slice_squared_distances!(rr1, c1, s.r, jc, s.cell, N)
        @inbounds slice_squared_distances!(rr2, c2, s.r, jc, s.cell, N)
        n = 0
        # bounds: q ∈ 1:N, rr1 and rr2 filled over 1:N, and n ≤ q, System shape invariant
        @inbounds for q in 1:N
            rq = s.radius[q]
            beyond_range(s, sqrt(rr1[q]) - R1 - rq) && beyond_range(s, sqrt(rr2[q]) - R2 - rq) && continue
            n += 1
            s.work.near[n] = q
        end
        s.work.nnear[] = n
    end
    ph = worm_head_predecessor(s)
    ph != 0 && include_near!(s, ph)
    return nothing
end

"""
    near_worldlines(s::System, centre::AbstractVector{<:Real}; radius::Real = 0.0)

The labels, in ascending order, of the worldlines that may interact with a window of beads
within distance `radius` of `centre`, which has `s.dim` entries: those whose bound-padded
range reaches `radius`. Every pair action between such a window and a worldline outside the list
is an exact zero. It reads the cell list when it is ready and scans otherwise, with the same
answer (see [`cells_ready`](@ref)); every worldline is listed when pair pruning is off. The
result is a new vector, not a view of the buffers of `s`. Throws an `ArgumentError` for a
`centre` of the wrong length or a negative `radius`.
"""
function near_worldlines(s::System, centre::AbstractVector{<:Real}, ; radius::Real = 0.0)
    length(centre) == s.dim || throw(ArgumentError("centre has $(length(centre)) entries, the system has dimension $(s.dim)"))
    radius >= 0 || throw(ArgumentError("radius must be non-negative, got $radius"))
    x = wrapped_point(s, centre)
    pruned(s) ? mark_within!(s, x, Float64(radius)) : mark_all!(s)
    return s.work.near[1:s.work.nnear[]]
end

# ---------------------------------------------------------------------------------------------
# Read-only cell-list queries over worldline centre beads (1 to 3 dimensions).

# One slot of the near, slab and pair queries costs this many worldlines of the scan (one scan element
# is about 3 ns: a slot read is 7 ns measured), a cell test as much. The constants decide only which
# path answers a query, never the answer: `CellPath.Cells` and `CellPath.Scan` pin either.
const SLOT_COST = 2.0
const CELL_COST = 2.0

"""
    cell_window(s::System, point::AbstractVector{<:Real}, reach::Real; kind = QueryKind.Near) -> Int

The half-width, in cells, of the window of cells that a query at `point` (`s.dim` entries) of reach
`reach` visits, or `0` when the query takes the scan over all worldlines: the cells are not ready
([`cells_ready`](@ref)), the system pins the scan (`cell_path = CellPath.Scan`), or the scan is cheaper.
The reach is the distance from the point to a bead that can matter, without the bound of the
worldline. A window wider than the grid is the whole axis, each cell once. Every call is counted in
[`query_paths`](@ref) under `kind`, which selects the cost of a slot (`QueryKind.Partner`: a candidate that
reads the bead of its slice) and the rule of the slab of the event chain, below. Throws an `ArgumentError`
for a `point` of the wrong length or with a non-finite entry.

The decision is made per query from the structure alone, in units of one worldline of the scan: a cell
test costs 2, a slot read 2 (6 for a partner candidate). The cells are the window of the global
largest worldline bound; the slots are those counted in the window of the reach alone (a cell of
compact worldlines is rejected by its own bound before its slots are read), so a dense core of a
non-uniform system counts as it is (the count is skipped when four times the mean occupancy is still
cheaper than the scan). A `QueryKind.Slab` query takes the cells whenever they are ready and the
system has more than `CELL_COST * 3^dim` worldlines (with no more, every query scans): the walk of the event chain stops at
the first slab beyond the shrinking horizon of the search, which a cost count at the start cannot know. The
constants are calibrated on He-4 and affect only the speed: `cell_path = CellPath.Cells` or
`CellPath.Scan` of [`System`](@ref) pins either path and every query returns the same set.

A cell at offset `off` cells from the cell of `point` is at least `(off - 1)` cell widths `w` away
from it, so a window of `k = ⌊D / w⌋ + 1` cells holds every cell with a worldline bead within
`D = reach + max_radius` of `point`: `(off - 1) w ≥ k w > D` for `off > k`.
"""
function cell_window(
        s::System, point::AbstractVector{<:Real}, reach::Real; kind::QueryKind.T = QueryKind.Near,
    )
    length(point) == s.dim || throw(ArgumentError("the point must have one entry per dimension"))
    ks = query_window(s, wrapped_point(s, point), Float64(reach), kind)
    return ks[1] == 0 ? 0 : max(ks[1], ks[2], ks[3])
end

# The point in the box [-L_d/2, L_d/2): the cell of a point is read from its coordinates, and the box is
# periodic, so a query at any point answers for its image in the box.
function wrapped_point(s::System, x::AbstractVector{<:Real})
    out = Vector{Float64}(undef, s.dim)
    for (d, c) in enumerate(x)
        out[d] = wrap(finite_coordinate(c), s.cell, d)
    end
    return out
end

function finite_coordinate(c::Real)
    isfinite(c) || throw(ArgumentError("a point must have finite coordinates, got $c"))
    return Float64(c)
end

# Per-axis cell half-widths `(k1, k2, k3)` covering distance `D` on grid `cl` (0 beyond `dim`).
@inline function cell_halfwidths(cl::CellList, D::Float64, dim::Int)
    k1 = clamped_floor(D * cl.inv_cell[1] * (1 + 1.0e-9), 0, cl.ncells[1]) + 1
    k2 = dim >= 2 ? clamped_floor(D * cl.inv_cell[2] * (1 + 1.0e-9), 0, cl.ncells[2]) + 1 : 0
    k3 = dim == 3 ? clamped_floor(D * cl.inv_cell[3] * (1 + 1.0e-9), 0, cl.ncells[3]) + 1 : 0
    return (k1, k2, k3)
end

@inline function window_cell_count(ks::NTuple{3, Int}, nc::NTuple{3, Int}, dim::Int)
    c = min(2 * ks[1] + 1, nc[1])
    dim >= 2 && (c *= min(2 * ks[2] + 1, nc[2]))
    dim == 3 && (c *= min(2 * ks[3] + 1, nc[3]))
    return c
end

# The cell width along each axis, 0 beyond `dim`.
@inline cell_widths(cl::CellList) =
    (2 * cl.half[1] / cl.ncells[1], 2 * cl.half[2] / cl.ncells[2], 2 * cl.half[3] / cl.ncells[3])

# The rounding margin of a distance to a cell: 10⁻⁹ of the widest cell side.
@inline cell_pad(cl::CellList) = 1.0e-9 * max(cell_widths(cl)...)

# The decision of one query of the solvers, counted: `point` is a bead of the system or an image of
# one in the box, `reach` is Float64 (the public `cell_window` checks and wraps).
@inline function query_window(s::System, point::AbstractVector{Float64}, reach::Float64, kind::QueryKind.T)
    ks = window_choice(s, point, reach, kind)
    used = ks[1] > 0
    count_queries!(s.cells, kind, Int(used), Int(!used))
    return ks
end

@inline function window_choice(s::System, point::AbstractVector{Float64}, reach::Float64, kind::QueryKind.T)
    cl = s.cells
    cells_ready(s) && reach >= 0 && cl.path != CellPath.Scan || return (0, 0, 0)
    nc, N, dim = cl.ncells, nparticles(s), s.dim
    # the smallest window covers min(3, nc[d]) cells per axis: with no more worldlines than
    # CELL_COST times that count, the scan is at least as cheap
    min_cells = window_cell_count((1, 1, 1), nc, dim)
    cl.path != CellPath.Cells && N <= CELL_COST * min_cells && return (0, 0, 0)
    D = reach + cl.max_radius[]
    ks = cell_halfwidths(cl, D, dim)
    cl.path == CellPath.Cells && return ks
    # a slab walk stops at the first slab beyond its shrinking horizon, which a count at the start cannot know
    kind == QueryKind.Slab && return ks
    slot_cost = kind == QueryKind.Partner ? PARTNER_SLOT_COST : SLOT_COST
    mean_occ = N / length(cl.occupancy)
    ks0 = cell_halfwidths(cl, reach, dim)
    cost_cells = CELL_COST * window_cell_count(ks, nc, dim)
    # the mean occupancy first: it rules out the scans that no density contrast can save, and accepts
    # the windows that stay cheaper than the scan at four times the mean, without touching the grid
    mean_cost = cost_cells + slot_cost * window_cell_count(ks0, nc, dim) * mean_occ
    mean_cost < N || return (0, 0, 0)
    cost_cells + 4 * (mean_cost - cost_cells) < N && return ks
    occ = cl.occupancy
    slots = fold_neighbor_cells(s, point, ks0, 0) do acc, idx, dmin2, valD
        acc + @inbounds(occ[idx]) # bounds: idx ∈ 1:prod(ncells) from fold_neighbor_cells
    end
    return cost_cells + slot_cost * slots < N ? ks : (0, 0, 0)
end

# Add `cells` and `scan` answered queries of `kind` to the counts.
@inline function count_queries!(cl::CellList, kind::QueryKind.T, cells::Int, scan::Int)
    # bounds: paths has 2 entries per kind (see cell_window)
    @inbounds begin
        cl.paths[2 * Int(kind) + 1] += scan
        cl.paths[2 * Int(kind) + 2] += cells
    end
    return nothing
end

"""
    query_paths(s::System) -> NamedTuple

How the neighbour queries of `s` were answered since the last [`reset_query_paths!`](@ref): for each
kind of [`QueryKind`](@ref PathIntegralMonteCarlo.QueryKind) (`near`, `partner`, `slab`, `pairs`) the
number answered by the `cells` and by the `scan`. A system without a cell list, and a pair sweep that the
cells cannot serve, count every query as a scan. The queries of one system run on one thread (in a
workgroup kernel, on the first lane of its chain, which also writes the shared near list), so each count
has one writer and is exact. A [`Chains`](@ref) batch counts in its own storage, and a call on
[`Replicas`](@ref) adds the counts of each chain to those of its replica when it writes the chain back. A
low share of `cells` says that the queries of a run did not use the cell list, which the answer does
not show.
"""
function query_paths(s::System)
    p = s.cells.paths
    pair(kind) = (; cells = p[2 * Int(kind) + 2], scan = p[2 * Int(kind) + 1])
    return (;
        near = pair(QueryKind.Near), partner = pair(QueryKind.Partner),
        slab = pair(QueryKind.Slab), pairs = pair(QueryKind.Pairs),
    )
end

"""
    reset_query_paths!(s::System)

Set the counts of [`query_paths`](@ref) to zero.
"""
function reset_query_paths!(s::System)
    fill!(s.cells.paths, 0)
    return nothing
end

# Ciura's gaps of the shell sort, which ends with the insertion sort (gap 1).
const SORT_GAPS = (701, 301, 132, 57, 23, 10, 4, 1)

# Sort a[1:n] ascending in place, without allocation: a shell sort, which is the insertion sort of
# a short list and grows as n^1.3 where the insertion sort grows as n² (a near list of a few
# hundred worldlines). The result is the same sorted list of distinct labels, whatever the method.
Base.@propagate_inbounds @inline function sort_labels!(a::AbstractVector{Int}, n::Int)
    @boundscheck checkbounds(a, 1:n)
    for gap in SORT_GAPS
        gap < n || gap == 1 || continue
        @inbounds for i in (gap + 1):n # bounds: checkbounds above, and i - gap ≥ 1
            key = a[i]
            j = i
            while j > gap && a[j - gap] > key
                a[j] = a[j - gap]
                j -= gap
            end
            a[j] = key
        end
    end
    return nothing
end

# The arrays a cell visit reads and the near list it appends to, taken from the system once per
# query: read through `s` in every visit, the compiler reloads them after each store to `near`.
@inline cell_arrays(s::System) = (s.work.near, s.cells.occupancy, s.cells.label, s.cells.centre, s.cells.radius, s.cells.cell_radius)

@inline function visit_cell!(
        (near, occ, lab, cen, rad, cmax), idx::Int, dmin2::Float64, centre::AbstractVector{Float64}, R::Float64, threshold::Float64,
        pad::Float64, slots::Int, cell::Box, n::Int, ::Val{D},
    ) where {D}
    # bounds: idx ∈ 1:prod(ncells) (from wrap_cell), the slots (idx - 1) * slots + 1:occ[idx] are in
    # the slot arrays, centre has D entries, and each present particle is in at most one slot so
    # n ≤ N and the append at n + 1 ≤ N + 1 = length(near)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    @inbounds begin
        # no worldline of the cell can pass: its centre is at least `dmin` from `centre`, and its
        # bound at most the largest one of the cell (`pad` covers the rounding of cell borders)
        reach = R + threshold + cmax[idx] + pad
        dmin2 > reach * reach && return n
        base = (idx - 1) * slots
        if D == 3
            cx, cy, cz = centre[1], centre[2], centre[3]
            for g in (base + 1):(base + occ[idx])
                dx = min_image_axis(cx - cen[3g - 2], fx, invx)
                dy = min_image_axis(cy - cen[3g - 1], fy, invy)
                dz = min_image_axis(cz - cen[3g], fz, invz)
                gap = sqrt((dx * dx + dy * dy) + dz * dz) - R - rad[g]
                near[n + 1] = lab[g]
                n += !(gap > threshold)
            end
        elseif D == 2
            cx, cy = centre[1], centre[2]
            for g in (base + 1):(base + occ[idx])
                dx = min_image_axis(cx - cen[2g - 1], fx, invx)
                dy = min_image_axis(cy - cen[2g], fy, invy)
                gap = sqrt(dx * dx + dy * dy) - R - rad[g]
                near[n + 1] = lab[g]
                n += !(gap > threshold)
            end
        else
            cx = centre[1]
            for g in (base + 1):(base + occ[idx])
                dx = min_image_axis(cx - cen[g], fx, invx)
                gap = abs(dx) - R - rad[g]
                near[n + 1] = lab[g]
                n += !(gap > threshold)
            end
        end
    end
    return n
end

# The squared minimum-image distance between `x` and the centre bead of slot `g`.
@inline function slot_squared_distance(cen, g::Int, x::AbstractVector{Float64}, cell::Box, ::Val{D}) where {D}
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    @inbounds begin # bounds: g is a slot of the list, D entries of `cen` each, and x has D entries
        dx = min_image_axis(x[1] - cen[D * (g - 1) + 1], fx, invx)
        D == 1 && return dx * dx
        dy = min_image_axis(x[2] - cen[D * (g - 1) + 2], fy, invy)
        D == 2 && return dx * dx + dy * dy
        dz = min_image_axis(x[3] - cen[D * (g - 1) + 3], fz, invz)
        return (dx * dx + dy * dy) + dz * dz
    end
end

# `visit_cell!` for the ball `(c2, R2)`, leaving out the worldlines that the ball `(c1, R1)` listed.
@inline function visit_cell_excluding!(
        (near, occ, lab, cen, rad, cmax), idx::Int, dmin2::Float64,
        c1::AbstractVector{Float64}, R1::Float64, c2::AbstractVector{Float64}, R2::Float64,
        threshold::Float64, pad::Float64, slots::Int, cell::Box, n::Int, ::Val{D},
    ) where {D}
    # bounds: as in visit_cell!, and the two balls list no worldline twice, so n ≤ N
    @inbounds begin
        reach = R2 + threshold + cmax[idx] + pad
        dmin2 > reach * reach && return n
        base = (idx - 1) * slots
        for g in (base + 1):(base + occ[idx])
            r = rad[g]
            sqrt(slot_squared_distance(cen, g, c2, cell, Val(D))) - R2 - r > threshold && continue
            near[n + 1] = lab[g]
            n += sqrt(slot_squared_distance(cen, g, c1, cell, Val(D))) - R1 - r > threshold
        end
    end
    return n
end

# The cell coordinates cx0 - k to cx0 + k on an axis of nc cells, as two runs of consecutive
# coordinates (a, b) and (c, d), the second empty when the first does not wrap. On a periodic axis
# a window that covers the ring (2k + 1 >= nc) is all of it, each cell once; on an open axis the
# range is clamped to 0:(nc - 1) without wrapping across the ends.
@inline function x_runs(cx0::Int, k::Int, nc::Int, per::Bool)
    if !per
        return (max(0, cx0 - k), min(nc - 1, cx0 + k), 1, 0)
    end
    2k + 1 >= nc && return (0, nc - 1, 1, 0)
    lo, hi = cx0 - k, cx0 + k
    lo < 0 && return (0, hi, lo + nc, nc - 1)
    hi >= nc && return (lo, nc - 1, 0, hi - nc)
    return (lo, hi, 1, 0)
end

# The same on the other axes: raw coordinates lo:hi (wrapped by `wrap_cell` on periodic axes,
# already clamped to 0:(nc - 1) on open axes).
@inline function axis_span(c0::Int, k::Int, nc::Int, per::Bool)
    if !per
        return (max(0, c0 - k), min(nc - 1, c0 + k))
    end
    return 2k + 1 >= nc ? (0, nc - 1) : (c0 - k, c0 + k)
end

# Distances `(below, above)` from coordinate `x` of cell `c0`, on a grid of half-span `half` and cells of
# width `w`, to the two borders of that cell. The clamp absorbs the rounding of `x` at a border; on an open
# axis an edge cell reaches to infinity, and the clamp makes a point beyond the grid count as one at its
# end, which is closer to every other cell than the point is.
@inline function cell_offset(x::Float64, half::Float64, c0::Int, w::Float64)
    below = clamp((x + half) - c0 * w, 0.0, w)
    return below, w - below
end

# The smallest distance along one axis between a point of cell `c0`, `below` and `above` from its two
# borders, and any point of cell `c`, for `nc` cells of width `w`: the shorter way round a periodic axis
# (`per`), and the direct one on an open axis, where the border of an edge cell that faces the point is
# the closest part of it.
@inline function point_axis_gap(c::Int, c0::Int, nc::Int, w::Float64, below::Float64, above::Float64, per::Bool)
    c == c0 && return 0.0
    if per
        up = c > c0 ? c - c0 : c - c0 + nc
        return min((up - 1) * w + above, (nc - up - 1) * w + below)
    end
    return c > c0 ? (c - c0 - 1) * w + above : (c0 - c - 1) * w + below
end

# Fold `f(acc, idx, dmin2, Val(dim))` over the cells within `ks[d]` cells of the cell of `centre` in
# every direction (each cell once, however wide the window), row by row along x so that the cells of
# a run are consecutive in memory. `dmin2` is the squared distance from `centre` to the nearest point
# of the cell; planes and rows whose own part of it is above `max_d2` are left out.
Base.@propagate_inbounds @inline function fold_neighbor_cells(
        f::F, s::System, centre::AbstractVector{Float64}, ks::NTuple{3, Int}, init, max_d2::Float64 = Inf,
    ) where {F}
    cl = s.cells
    nx, ny, nz = cl.ncells
    invx, invy, invz = cl.inv_cell
    hx, hy, hz = cl.half
    wx_w, wy_w, wz_w = cell_widths(cl)
    px, py, pz = isfinite.(s.cell.length)
    acc = init
    @boundscheck checkbounds(centre, 1:s.dim)
    # bounds: centre has s.dim entries by checkbounds above, s.dim ∈ 1:3 when cells_active(s),
    # and the cell coordinates stay in 0:(nc[d] - 1): the runs of x_runs and the spans of axis_span
    # are inside 0:(nc[d] - 1) or wrapped into it once (|offset| < nc[d])
    @inbounds begin
        cx0 = cell_coord(centre[1], hx, invx, nx)
        ox = cell_offset(centre[1], hx, cx0, wx_w)
        a, b, c, d = x_runs(cx0, ks[1], nx, px)
        if s.dim == 1
            for wx in a:b
                gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                acc = f(acc, wx + 1, gx * gx, Val(1))
            end
            for wx in c:d
                gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                acc = f(acc, wx + 1, gx * gx, Val(1))
            end
            return acc
        end
        cy0 = cell_coord(centre[2], hy, invy, ny)
        oy = cell_offset(centre[2], hy, cy0, wy_w)
        ylo, yhi = axis_span(cy0, ks[2], ny, py)
        if s.dim == 2
            for uy in ylo:yhi
                wy = wrap_cell(uy, ny)
                gy = point_axis_gap(wy, cy0, ny, wy_w, oy..., py)
                gy * gy > max_d2 && continue
                base = nx * wy + 1
                for wx in a:b
                    gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                    acc = f(acc, wx + base, gx * gx + gy * gy, Val(2))
                end
                for wx in c:d
                    gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                    acc = f(acc, wx + base, gx * gx + gy * gy, Val(2))
                end
            end
            return acc
        end
        cz0 = cell_coord(centre[3], hz, invz, nz)
        oz = cell_offset(centre[3], hz, cz0, wz_w)
        zlo, zhi = axis_span(cz0, ks[3], nz, pz)
        for uz in zlo:zhi
            wz = wrap_cell(uz, nz)
            gz = point_axis_gap(wz, cz0, nz, wz_w, oz..., pz)
            gz * gz > max_d2 && continue
            for uy in ylo:yhi
                wy = wrap_cell(uy, ny)
                gy = point_axis_gap(wy, cy0, ny, wy_w, oy..., py)
                gyz = gy * gy + gz * gz
                gyz > max_d2 && continue
                base = nx * (wy + ny * wz) + 1
                for wx in a:b
                    gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                    acc = f(acc, wx + base, gx * gx + gyz, Val(3))
                end
                for wx in c:d
                    gx = point_axis_gap(wx, cx0, nx, wx_w, ox..., px)
                    acc = f(acc, wx + base, gx * gx + gyz, Val(3))
                end
            end
        end
    end
    return acc
end

function mark_within_cells!(s::System, centre::AbstractVector{Float64}, R::Float64, ks::NTuple{3, Int})
    checkbounds(centre, 1:s.dim)
    slots, threshold, arrays = cell_slots(s.cells), range_threshold(s), cell_arrays(s)
    pad = cell_pad(s.cells)
    max_reach = R + threshold + s.cells.max_radius[] + pad
    # bounds: centre checked above; s.work.near has capacity(s) + 1 >= n + 1 entries by System shape invariant
    n = @inbounds fold_neighbor_cells(s, centre, ks, 0, max_reach * max_reach) do acc, idx, dmin2, valD
        visit_cell!(arrays, idx, dmin2, centre, R, threshold, pad, slots, s.cell, acc, valD)
    end
    n > 1 && @inbounds sort_labels!(s.work.near, n) # bounds: n <= N < length(s.work.near)
    s.work.nnear[] = n
    return nothing
end

# The union of the balls `(c1, R1)` and `(c2, R2)`: the second pass leaves out what the first one listed, by
# the same test, so no label is listed twice and n ≤ N.
function mark_within_two_cells!(
        s::System, c1::AbstractVector{Float64}, R1::Float64, ks1::NTuple{3, Int},
        c2::AbstractVector{Float64}, R2::Float64, ks2::NTuple{3, Int},
    )
    checkbounds(c1, 1:s.dim)
    checkbounds(c2, 1:s.dim)
    slots, threshold, arrays = cell_slots(s.cells), range_threshold(s), cell_arrays(s)
    pad = cell_pad(s.cells)
    reach1 = R1 + threshold + s.cells.max_radius[] + pad
    reach2 = R2 + threshold + s.cells.max_radius[] + pad
    # bounds: c1 and c2 checked above; s.work.near has capacity(s) + 1 >= n + 1 entries by System shape invariant
    n1 = @inbounds fold_neighbor_cells(s, c1, ks1, 0, reach1 * reach1) do acc, idx, dmin2, valD
        visit_cell!(arrays, idx, dmin2, c1, R1, threshold, pad, slots, s.cell, acc, valD)
    end
    n = @inbounds fold_neighbor_cells(s, c2, ks2, n1, reach2 * reach2) do acc, idx, dmin2, valD
        visit_cell_excluding!(arrays, idx, dmin2, c1, R1, c2, R2, threshold, pad, slots, s.cell, acc, valD)
    end
    n > 1 && @inbounds sort_labels!(s.work.near, n) # bounds: n <= N < length(s.work.near)
    s.work.nnear[] = n
    return nothing
end

@inline function visit_pair_cell!(
        (near, occ, lab, cen, rad, cmax), idx::Int, dmin2::Float64, p::Int, centre::AbstractVector{Float64}, R_pad::Float64,
        pad::Float64, slots::Int, cell::Box, n::Int, ::Val{D},
    ) where {D}
    # bounds: as in visit_cell!
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    @inbounds begin
        reach = R_pad + cmax[idx] + pad
        dmin2 > reach * reach && return n
        base = (idx - 1) * slots
        if D == 3
            cx, cy, cz = centre[1], centre[2], centre[3]
            for g in (base + 1):(base + occ[idx])
                q = lab[g]
                dx = min_image_axis(cx - cen[3g - 2], fx, invx)
                dy = min_image_axis(cy - cen[3g - 1], fy, invy)
                dz = min_image_axis(cz - cen[3g], fz, invz)
                near[n + 1] = q
                n += (q > p) & (sqrt((dx * dx + dy * dy) + dz * dz) <= R_pad + rad[g])
            end
        elseif D == 2
            cx, cy = centre[1], centre[2]
            for g in (base + 1):(base + occ[idx])
                q = lab[g]
                dx = min_image_axis(cx - cen[2g - 1], fx, invx)
                dy = min_image_axis(cy - cen[2g], fy, invy)
                near[n + 1] = q
                n += (q > p) & (sqrt(dx * dx + dy * dy) <= R_pad + rad[g])
            end
        else
            cx = centre[1]
            for g in (base + 1):(base + occ[idx])
                q = lab[g]
                dx = min_image_axis(cx - cen[g], fx, invx)
                near[n + 1] = q
                n += (q > p) & (abs(dx) <= R_pad + rad[g])
            end
        end
    end
    return n
end

"""
Collect into `s.work.near[1:n]` every particle `q > p` whose worldline can have a bead within
torus distance `rmax` of a bead of particle `p` on any slice, returning `n`.
"""
function collect_pairs_within_cells!(s::System, p::Int, rmax::Float64, ks::NTuple{3, Int})
    slots, arrays = cell_slots(s.cells), cell_arrays(s)
    pad = cell_pad(s.cells)
    centre = view(s.r, :, centre_slice(s), p)
    R_pad = rmax * (1 + 1.0e-9) + @inbounds(s.radius[p]) # bounds: p ∈ 1:N
    max_reach = R_pad + s.cells.max_radius[] + pad
    return fold_neighbor_cells(s, centre, ks, 0, max_reach * max_reach) do acc, idx, dmin2, valD
        visit_pair_cell!(arrays, idx, dmin2, p, centre, R_pad, pad, slots, s.cell, acc, valD)
    end
end

# ---------------------------------------------------------------------------------------------
# Partner selection of Swap and Permute within a cutoff (ADR 0100, ADR 0122).

# Default cutoff radius in units of σ = √(2λt) for the partner selection of Swap and Permute:
# at 6σ the free propagator exp(-r²/(4λt)) = exp(-18) ≈ 1.5e-8.
const DEFAULT_PARTNER_CUTOFF = 6.0

# One slot of the partner query costs this many worldlines of its scan: the candidate reads the bead of
# the slice (a cache line of its own) and the survivors are sorted, where the scan is one contiguous
# sweep of the slice (He-4, N = 1024 and 2048: the cells lose below about 6).
const PARTNER_SLOT_COST = 6.0

@inline partner_cutoff(s::System, t::Float64, cutoff::Float64) = cutoff * sqrt(2 * s.λ * t)

# First stage of the partner query over one cell: append to `near` the particles whose bead on
# slice `α` is within the slack radius `R_slack` of `origin` by a minimum-image distance; the second
# stage decides them by `squared_distance`. The bead on α is within the bound of its worldline of
# the centre bead, so the worldlines whose centre is farther than `R_dist` plus their bound are
# left out without reading their beads, and a cell whose nearest point is farther than `R_dist`
# plus the largest bound of the cell is not read at all (`pad` covers the rounding of cell borders).
@inline function visit_partner_cell!(
        (near, occ, lab, r, cen, rad, cmax), idx::Int, dmin2::Float64, origin::AbstractVector{Float64}, α::Int,
        R_slack::Float64, R_dist::Float64, pad::Float64, slots::Int, cell::Box, n::Int, ::Val{D},
    ) where {D}
    # bounds: idx ∈ 1:prod(ncells) (from wrap_cell), the slots (idx - 1) * slots + 1:occ[idx] hold
    # particles in 1:N ⊆ 1:capacity, α ∈ 1:M, origin has D entries, and each present particle is
    # in at most one slot so n ≤ N and the append at n + 1 ≤ N + 1 = length(near)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    @inbounds begin
        reach = (R_dist + cmax[idx]) * (1 + 1.0e-9) + pad
        dmin2 > reach * reach && return n
        base = (idx - 1) * slots
        if D == 3
            ox, oy, oz = origin[1], origin[2], origin[3]
            for g in (base + 1):(base + occ[idx])
                cx = min_image_axis(ox - cen[3g - 2], fx, invx)
                cy = min_image_axis(oy - cen[3g - 1], fy, invy)
                cz = min_image_axis(oz - cen[3g], fz, invz)
                sqrt((cx * cx + cy * cy) + cz * cz) <= (R_dist + rad[g]) * (1 + 1.0e-9) + pad || continue
                q = lab[g]
                dx = min_image_axis(ox - r[1, α, q], fx, invx)
                dy = min_image_axis(oy - r[2, α, q], fy, invy)
                dz = min_image_axis(oz - r[3, α, q], fz, invz)
                near[n + 1] = q
                n += (dx * dx + dy * dy) + dz * dz <= R_slack
            end
        elseif D == 2
            ox, oy = origin[1], origin[2]
            for g in (base + 1):(base + occ[idx])
                cx = min_image_axis(ox - cen[2g - 1], fx, invx)
                cy = min_image_axis(oy - cen[2g], fy, invy)
                sqrt(cx * cx + cy * cy) <= (R_dist + rad[g]) * (1 + 1.0e-9) + pad || continue
                q = lab[g]
                dx = min_image_axis(ox - r[1, α, q], fx, invx)
                dy = min_image_axis(oy - r[2, α, q], fy, invy)
                near[n + 1] = q
                n += dx * dx + dy * dy <= R_slack
            end
        else
            ox = origin[1]
            for g in (base + 1):(base + occ[idx])
                abs(min_image_axis(ox - cen[g], fx, invx)) <= (R_dist + rad[g]) * (1 + 1.0e-9) + pad || continue
                q = lab[g]
                dx = min_image_axis(ox - r[1, α, q], fx, invx)
                near[n + 1] = q
                n += dx * dx <= R_slack
            end
        end
    end
    return n
end

# Second stage: decide the candidates `s.work.near[1:ncand]` by `squared_distance` and append the
# partners and their weights after the first `n0` entries of `s.work.cycle` and `s.work.logweights`.
function decide_partners!(
        s::System, origin::AbstractVector{Float64}, slice_α::Int, wrap_slice::Bool, t::Float64, R_sq::Float64,
        skip1::Int, skip2::Int, ncand::Int, n0::Int,
    )
    near, partner, logw = s.work.near, s.work.cycle, s.work.logweights
    n = n0
    # bounds: near[1:ncand] holds particles of 1:N ⊆ 1:capacity, slice_α ∈ 1:M, and n ≤ n0 + N - skips ≤ length(cycle), checked at the entry of collect_partner_candidates!
    @inbounds for i in 1:ncand
        q = near[i]
        k = wrap_slice ? s.prev[q] : q
        (k == skip1 || k == skip2) && continue
        xα = view(s.r, :, slice_α, q)
        squared_distance(origin, xα, s.cell) <= R_sq || continue
        n += 1
        partner[n] = k
        logw[n] = free_log_propagator(s, origin, xα, t)
    end
    return n
end

"""
Collect into `s.work.cycle[(n0 + 1):n]` and `s.work.logweights[(n0 + 1):n]` every particle
`k ∉ {skip1, skip2}` whose bead `α_k = chain_end(s, k, jm)` lies within torus distance `R_partner`
of `origin`, returning the new count `n`. The set is defined by `squared_distance` alone, so it
is the same whichever way it is found: through the cell list when the cells are ready
and the cost decision of the query takes the cells, and by a scan of the slice
otherwise. Both select the beads within a relative slack of 1e-9 in a first pass, which
`squared_distance` then decides; the cell path uses `s.work.near` for the candidates of the first
pass, so a move lists its near particles after its partners.
"""
function collect_partner_candidates!(
        s::System, origin::AbstractVector{Float64}, jm::Int, t::Float64, R_partner::Float64,
        skip1::Int, skip2::Int, n0::Int,
    )
    wrap_slice = jm > s.M
    slice_α = wrap_slice ? jm - s.M : jm
    R_sq = R_partner * R_partner
    checkbounds(origin, 1:s.dim)
    checkbounds(s.r, :, slice_α, :)
    N = nparticles(s)
    # at most N - (distinct skips) particles are listed after the first n0 entries
    (0 <= skip1 <= N && 0 <= skip2 <= N && 0 <= n0) || throw(ArgumentError("skips must lie in 0:N and n0 must not be negative"))
    nmax = n0 + N - (skip1 != 0) - (skip2 != 0 && skip2 != skip1)
    nmax <= min(length(s.work.cycle), length(s.work.logweights)) || throw(ArgumentError("the partners do not fit the buffers"))
    ks = query_window(s, origin, R_partner * (1 + 1.0e-9), QueryKind.Partner)
    if ks[1] > 0
        # `near` holds the candidates of the first stage: a move marks its near list after its
        # partners, so nothing reads it in between
        cl = s.cells
        slots = cell_slots(cl)
        slack, pad = R_sq * (1 + 1.0e-9), cell_pad(cl)
        R_dist = sqrt(slack)
        max_reach = (R_dist + cl.max_radius[]) * (1 + 1.0e-9) + pad
        arrays = (s.work.near, cl.occupancy, cl.label, s.r, cl.centre, cl.radius, cl.cell_radius)
        ncand = fold_neighbor_cells(s, origin, ks, 0, max_reach * max_reach) do acc, idx, dmin2, valD
            visit_partner_cell!(arrays, idx, dmin2, origin, slice_α, slack, R_dist, pad, slots, s.cell, acc, valD)
        end
        # the candidates in ascending label order, as the scan lists them: the partners, and the chain
        # that draws one, do not depend on which path the cost decision took
        ncand > 1 && sort_labels!(s.work.near, ncand)
        return decide_partners!(s, origin, slice_α, wrap_slice, t, R_sq, skip1, skip2, ncand, n0)
    end
    n = n0
    partner, logw, rr = s.work.cycle, s.work.logweights, s.work.pair_rr
    slice_squared_distances!(rr, origin, s.r, slice_α, s.cell, N)
    R_slack = R_sq * (1 + 1.0e-9)
    # bounds: q ∈ 1:N ⊆ 1:capacity with rr filled over 1:N, slice_α checked above, and n ≤ nmax ≤ length(cycle) checked above
    @inbounds for q in 1:N
        rr[q] <= R_slack || continue
        cand = wrap_slice ? s.prev[q] : q
        (cand == skip1 || cand == skip2) && continue
        xα = view(s.r, :, slice_α, q)
        squared_distance(origin, xα, s.cell) <= R_sq || continue
        n += 1
        partner[n] = cand
        logw[n] = free_log_propagator(s, origin, xα, t)
    end
    return n
end

"""
    partner_candidates(s::System, origin::AbstractVector{<:Real}; slice::Integer, time::Real, radius::Real, skip = ())

The particles `k ∉ skip` whose bead at `slice` lies within torus distance `radius` of `origin`
(`s.dim` entries), as `(; labels, logweights)` in the order found: `logweights[i]` is the log
free propagator of duration `time` from `origin` to that bead. `slice ∈ 1:s.M` reads the beads of
the slice itself and `slice ∈ (s.M + 1):(2 * s.M)` those of the predecessor chain
(`slice - s.M`), as the partners of `Permute` and `Swap` are chosen. `skip` holds up to two
labels. The set is the same whether it is found through the cell list or by the scan (see
[`cells_ready`](@ref)); the order is that of the particles `q` whose bead is read, ascending: the labels
for `slice ≤ s.M`, and for `slice > s.M` the labels `prev[q]` of their predecessors. The result is new vectors, not views of the
buffers of `s`. Throws an `ArgumentError` for an `origin` of the wrong length, a `slice`
outside `1:(2 * s.M)`, a negative `radius`, a `time` that is not positive, or a `skip` of
more than two labels outside `1:nparticles(s)`.
"""
function partner_candidates(
        s::System, origin::AbstractVector{<:Real}; slice::Integer, time::Real, radius::Real, skip = (),
    )
    length(origin) == s.dim || throw(ArgumentError("origin has $(length(origin)) entries, the system has dimension $(s.dim)"))
    1 <= slice <= 2 * s.M || throw(ArgumentError("slice must lie in 1:$(2 * s.M), got $slice"))
    radius >= 0 || throw(ArgumentError("radius must be non-negative, got $radius"))
    time > 0 || throw(ArgumentError("time must be positive, got $time"))
    length(skip) <= 2 || throw(ArgumentError("skip holds at most two labels, got $(length(skip))"))
    all(k -> 1 <= k <= nparticles(s), skip) || throw(ArgumentError("skip must hold labels in 1:$(nparticles(s)), got $skip"))
    skips = (get(skip, 1, 0), get(skip, 2, 0))
    n = collect_partner_candidates!(s, wrapped_point(s, origin), Int(slice), Float64(time), Float64(radius), skips[1], skips[2], 0)
    return (; labels = s.work.cycle[1:n], logweights = s.work.logweights[1:n])
end

"""
The partners of `Permute` around the bead `x1` of particle n₁ (ADR 0122, docs/derivations.md
§6.1): every particle k whose end bead `E_k = chain_end(s, k, jm)` lies within `R_partner` of
`x1`, in `s.work.cycle[1:n]`, with ln w(n₁, k) = ln ρ₀(x1, E_k; t) + ln ρ₀(x_k(j0), E1; t) in
`s.work.logweights[1:n]`. Returns `n`.
"""
function collect_permute_candidates!(
        s::System, x1::AbstractVector{Float64}, E1::AbstractVector{Float64}, j0::Int, jm::Int,
        t::Float64, R_partner::Float64,
    )
    checkbounds(s.r, :, j0, :)
    n = collect_partner_candidates!(s, x1, jm, t, R_partner, 0, 0, 0)
    partner, logw = s.work.cycle, s.work.logweights
    # bounds: the call above wrote partner[1:n] and logw[1:n] with labels in 1:N ⊆ 1:capacity, and
    # j0 is checked at entry
    @inbounds for i in 1:n
        logw[i] += free_log_propagator(s, view(s.r, :, j0, partner[i]), E1, t)
    end
    return n
end

"""
The weights of the reverse `Permute` over the same partners `s.work.cycle[1:n]`: after the
exchange the chain n₁ ends at `E2` and the chain n₂ at `E1`, so that
ln w′(n₁, k) = ln ρ₀(x1, E′_k; t) + ln ρ₀(x_k(j0), E2; t) goes to `s.work.logweights[1:n]`.
"""
function permute_reverse_weights!(
        s::System, x1::AbstractVector{Float64}, E1::AbstractVector{Float64}, E2::AbstractVector{Float64},
        n1::Int, n2::Int, j0::Int, jm::Int, t::Float64, n::Int,
    )
    partner, logw = s.work.cycle, s.work.logweights
    for i in 1:n
        k = partner[i]
        Ek = k == n1 ? E2 : (k == n2 ? E1 : chain_end(s, k, jm))
        logw[i] = free_log_propagator(s, x1, Ek, t) + free_log_propagator(s, view(s.r, :, j0, k), E2, t)
    end
    return nothing
end

"""
Fold `f(acc, p, q)` over all unordered particle pairs `1 ≤ p < q ≤ nparticles(s)` whose
worldlines may have a bead within torus distance `rmax` on any slice, stopping early if
`acc == -Inf`. Uses the cell list when `pruned(s)` and `isfinite(rmax)` and the cost model
chooses cells (sorted ascending so the fold order matches a scan), worldline-bound pruning
otherwise when `pruned(s) && isfinite(rmax)`, and all pairs when unpruned or infinite range.
"""
@inline function fold_pairs_within(f::F, s::System, rmax::Float64, init) where {F}
    acc = init
    n = nparticles(s)
    n <= 1 && return acc
    if pruned(s) && isfinite(rmax)
        jc = centre_slice(s)
        near = s.work.near
        rmax_pad = rmax * (1 + 1.0e-9)
        ph = worm_head_predecessor(s)
        if cells_active(s)
            # bounds: p ∈ 1:n ≤ capacity, near[1:ncand] ⊆ 1:n under System shape invariant
            @inbounds for p in 1:(n - 1)
                if p == ph
                    for q in (p + 1):n
                        acc = f(acc, p, q)
                        acc == -Inf && return -Inf
                    end
                    continue
                end
                centre = view(s.r, :, jc, p)
                rp = s.radius[p]
                R_pad = rmax_pad + rp
                ks = query_window(s, centre, R_pad, QueryKind.Pairs)
                if ks[1] > 0
                    ncand = collect_pairs_within_cells!(s, p, rmax, ks)
                    if ph > p
                        found = false
                        for i in 1:ncand
                            near[i] == ph && (found = true; break)
                        end
                        if !found
                            ncand += 1
                            near[ncand] = ph
                        end
                    end
                    ncand > 1 && sort_labels!(near, ncand)
                    for i in 1:ncand
                        acc = f(acc, p, near[i])
                        acc == -Inf && return -Inf
                    end
                else
                    for q in (p + 1):n
                        q == ph || torus_distance(s, centre, view(s.r, :, jc, q)) <= R_pad + s.radius[q] || continue
                        acc = f(acc, p, q)
                        acc == -Inf && return -Inf
                    end
                end
            end
        else
            # bounds: p, q ∈ 1:n ≤ capacity under System shape invariant
            @inbounds for p in 1:(n - 1)
                if p == ph
                    for q in (p + 1):n
                        acc = f(acc, p, q)
                        acc == -Inf && return -Inf
                    end
                    continue
                end
                centre = view(s.r, :, jc, p)
                R_pad = rmax_pad + s.radius[p]
                for q in (p + 1):n
                    q == ph || torus_distance(s, centre, view(s.r, :, jc, q)) <= R_pad + s.radius[q] || continue
                    acc = f(acc, p, q)
                    acc == -Inf && return -Inf
                end
            end
        end
    else
        # bounds: p, q ∈ 1:n ≤ capacity under System shape invariant
        @inbounds for p in 1:(n - 1), q in (p + 1):n
            acc = f(acc, p, q)
            acc == -Inf && return -Inf
        end
    end
    return acc
end

"""
Fold `f(acc, p, q)` over all unordered particle pairs `1 ≤ p < q ≤ nparticles(s)` whose
worldlines may interact, using the cell list when ready and `apart` pruning otherwise.
"""
@inline function fold_interacting_pairs(f::F, s::System, init) where {F}
    interacting(s.interaction) || return init
    acc = init
    n = nparticles(s)
    if cells_active(s)
        jc = centre_slice(s)
        near = s.work.near
        ph = worm_head_predecessor(s)
        # bounds: p ∈ 1:n ≤ capacity and near[1:nnear[]] ⊆ 1:n under the System shape invariant
        @inbounds for p in 1:(n - 1)
            if p == ph
                for q in (p + 1):n
                    acc = f(acc, p, q)
                end
                continue
            end
            mark_within!(s, view(s.r, :, jc, p), s.radius[p])
            for k in 1:s.work.nnear[]
                q = near[k]
                q > p || continue
                acc = f(acc, p, q)
            end
        end
    else
        # bounds: p, q ∈ 1:n ≤ capacity under the System shape invariant
        @inbounds for p in 1:(n - 1), q in (p + 1):n
            apart(s, p, q, 0.0) && continue
            acc = f(acc, p, q)
        end
    end
    return acc
end

@inline function foreach_interacting_pair(f::F, s::System) where {F}
    fold_interacting_pairs(s, nothing) do _, p, q
        f(p, q)
        nothing
    end
    return nothing
end

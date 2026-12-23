# EXPERIMENT (ADR 0127, decision 5 of ADR 0121): memory layout of the neighbour queries and of the
# slice passes, on real configurations and real queries. Nothing here is part of the package.
# It uses internals of PathIntegralMonteCarlo (`P.` below) and is not a public-API benchmark.
#
# Input: a thermalised state (benchmark/layout_experiment_prepare.jl) and the queries that the
# moves issue on it (benchmark/layout_experiment_record.jl).
#
#   julia --project=benchmark benchmark/layout_experiment.jl <contact|helium> <N> state=<file> queries=<file> \
#       [nq=4000] [reps=7] [sweep=0] [pollute=<KiB read between operations>]
#
# Layouts of the positions (dim = 3 below; label = particle label, slot = position in cell order):
#   P  production: r[d, j, label], worldline-major, label order
#   C  slice-major in label order: r[d, label, j]
#   B  worldline-major in cell order: r[d, j, slot]
#   E  slice-major in cell order: r[d, slot, j]
# Cell-ordered centre beads (variant A): a compact copy of the centre bead, the radius and the label of
# every worldline sorted by cell (counting sort, the cell width and cell index of `CellList`), with
# a cell-start index, so that the cells of one x-row are one contiguous range. The near list is
# collected in label order by an insertion sort (as `mark_within!`) or by a bitmap.
#
# Every kernel is checked against the production result (identical ascending near lists; the same
# partner sets) before it is timed.
using PathIntegralMonteCarlo
using Serialization

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

# ---------------------------------------------------------------------------------------------
# Layouts

function snapshot(s)
    N, dim, M, jc = nparticles(s), s.dim, s.M, P.centre_slice(s)
    cl = s.cells
    nc = cl.ncells
    nc >= 4 || error("the cell list is inactive")
    rWM = Array(s.r[:, :, 1:N])
    cellof = [P.cell_index(s, view(s.r, :, jc, p)) for p in 1:N]
    ncell = nc^dim
    start = zeros(Int, ncell + 1)
    for p in 1:N
        start[cellof[p] + 1] += 1
    end
    start[1] = 1
    for c in 1:ncell
        start[c + 1] += start[c]
    end
    fill_at = copy(start)
    lab = zeros(Int, N)
    for p in 1:N # stable: ascending label inside a cell
        lab[fill_at[cellof[p]]] = p
        fill_at[cellof[p]] += 1
    end
    slot = zeros(Int, N)
    for i in 1:N
        slot[lab[i]] = i
    end
    rB = rWM[:, :, lab]
    rE = permutedims(rB, (1, 3, 2))
    rSM = permutedims(rWM, (1, 3, 2))
    cx, cy = rB[1, jc, :], dim >= 2 ? rB[2, jc, :] : Float64[]
    cz = dim >= 3 ? rB[3, jc, :] : Float64[]
    return (;
        dim, M, N, jc, L = s.L, invL = inv(s.L), halfL = s.L / 2, range = P.interaction_range(s.interaction),
        thr = P.interaction_range(s.interaction) * (1 + 1.0e-9), maxrad = cl.max_radius[], nc, invc = cl.inv_cell, ncells_total = ncell,
        rWM, rSM, rB, rE, rSMv = PermutedDimsArray(rSM, (1, 3, 2)), rEv = PermutedDimsArray(rE, (1, 3, 2)),
        radius = s.radius[1:N], lab, slot, start, cx, cy, cz, cxyz = rB[:, jc, :], crad = s.radius[lab], prev = s.prev[1:N],
        cellof, λ = s.λ,
    )
end

# The compact arrays of variant A rebuilt from the live positions (the maintenance cost of a
# periodic rebuild): counting sort of the centre beads by cell.
function rebuild_compact!(S, cellcount, fill_at, lab, cx, cy, cz, crad, rWM, radius, cellof, start)
    N, dim, jc = S.N, S.dim, S.jc
    fill!(cellcount, 0)
    @inbounds for p in 1:N
        cellcount[cellof[p]] += 1
    end
    start[1] = 1
    @inbounds for c in eachindex(cellcount)
        start[c + 1] = start[c] + cellcount[c]
        fill_at[c] = start[c]
    end
    @inbounds for p in 1:N
        i = fill_at[cellof[p]]
        fill_at[cellof[p]] = i + 1
        lab[i] = p
        cx[i] = rWM[1, jc, p]
        dim >= 2 && (cy[i] = rWM[2, jc, p])
        dim >= 3 && (cz[i] = rWM[3, jc, p])
        crad[i] = radius[p]
    end
    return nothing
end

# Variant A2: the same compact arrays with a fixed number `cap` of slots per cell, so that a particle
# that changes cell is moved by a swap-remove and an append (O(1)), not by a re-sort. An empty slot
# holds radius -Inf, which no query keeps (gap = +Inf), so the x-run of a row is one contiguous range
# of (2k + 1) cap slots read without a count. `start` is the slot index of the first slot of each cell.
function slot_arrays(S, cap::Int)
    ncell = S.ncells_total
    cx, cy, cz = zeros(ncell * cap), zeros(ncell * cap), zeros(ncell * cap)
    crad, lab = fill(-Inf, ncell * cap), zeros(Int, ncell * cap)
    count = zeros(Int, ncell)
    pos = zeros(Int, S.N)
    for p in 1:S.N
        c = S.cellof[p]
        count[c] < cap || error("cell $c holds more than cap = $cap particles")
        count[c] += 1
        i = (c - 1) * cap + count[c]
        cx[i] = S.rWM[1, S.jc, p]
        S.dim >= 2 && (cy[i] = S.rWM[2, S.jc, p])
        S.dim >= 3 && (cz[i] = S.rWM[3, S.jc, p])
        crad[i] = S.radius[p]
        lab[i] = p
        pos[p] = i
    end
    start = collect(1:cap:(ncell * cap + 1))
    return merge(S, (; cx, cy, cz, crad, lab, start)), count, pos
end

# Slots per cell: the largest occupancy plus a margin, in multiples of 4
slot_cap(S) = (occ = zeros(Int, S.ncells_total); foreach(c -> occ[c] += 1, S.cellof); 4 * cld(maximum(occ) + 3, 4))

# A2 read through the per-cell counts instead of the sentinel: the cells of an x-run are visited
# one by one, each over its own `count` slots (contiguous memory, no pointer chase).
function near_cells_counts!(near, bits, S2, cnt, cap::Int, ::Val{D}, q::NTuple{3, Float64}, R::Float64, sortmode::Int) where {D}
    k = cell_reach(S2, R + S2.thr + S2.maxrad)
    k == 0 && return (-1, 0)
    qx, qy, qz = q
    visited = Ref(0)
    n = fold_rows(S2, Val(D), qx, qy, qz, k, 0) do n, i0, i1
        for c in ((i0 - 1) ÷ cap):((i1 - 1) ÷ cap)
            b = c * cap
            m = @inbounds cnt[c + 1] # bounds: c ∈ 0:(ncells^D - 1) by the row ranges
            visited[] += m
            n = range_near!(near, n, b + 1, b + m, Val(D), S2, qx, qy, qz, R)
        end
        n
    end
    sortmode == 1 ? P.insertion_sort!(near, n) : bitmap_sort!(near, n, bits)
    return (n, visited[])
end

# Move particle p to cell `b` (1-based): swap-remove from its cell, append to b. `x` is its new centre bead.
function slot_move!(S2, count, pos, cap::Int, p::Int, a::Int, b::Int, x, rad)
    i = pos[p]
    last = (a - 1) * cap + count[a]
    @inbounds begin # bounds: i, last ∈ slots of cell a, j ∈ slots of cell b with count[b] < cap
        if i != last
            S2.cx[i] = S2.cx[last]; S2.cy[i] = S2.cy[last]; S2.cz[i] = S2.cz[last]
            S2.crad[i] = S2.crad[last]; S2.lab[i] = S2.lab[last]
            pos[S2.lab[i]] = i
        end
        S2.crad[last] = -Inf
        count[a] -= 1
        count[b] += 1
        j = (b - 1) * cap + count[b]
        S2.cx[j] = x[1]; S2.cy[j] = x[2]; S2.cz[j] = x[3]
        S2.crad[j] = rad; S2.lab[j] = p
        pos[p] = j
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Near-list queries

# One contiguous range of cell-ordered slots: branch-free compress of the labels within reach.
@inline function range_near!(near, n::Int, i0::Int, i1::Int, ::Val{D}, S, qx, qy, qz, R) where {D}
    L, invL, thr = S.L, S.invL, S.thr
    cx, cy, cz, crad, lab = S.cx, S.cy, S.cz, S.crad, S.lab
    # bounds: i0:i1 ⊆ 1:N by the cell-start index, and n ≤ N so near[n + 1] exists (near has N + 8 entries)
    @inbounds for i in i0:i1
        dx = P.min_image_inv(qx - cx[i], L, invL)
        if D == 1
            rr = dx * dx
        elseif D == 2
            dy = P.min_image_inv(qy - cy[i], L, invL)
            rr = dx * dx + dy * dy
        else
            dy = P.min_image_inv(qy - cy[i], L, invL)
            dz = P.min_image_inv(qz - cz[i], L, invL)
            rr = (dx * dx + dy * dy) + dz * dz
        end
        gap = sqrt(rr) - R - crad[i]
        near[n + 1] = lab[i]
        n += !(gap > thr)
    end
    return n
end

# Same, over the interleaved centre beads cxyz[d, i].
@inline function range_near_aos!(near, n::Int, i0::Int, i1::Int, ::Val{D}, S, qx, qy, qz, R) where {D}
    L, invL, thr = S.L, S.invL, S.thr
    xyz, crad, lab = S.cxyz, S.crad, S.lab
    # bounds: as range_near!, and xyz has dim rows
    @inbounds for i in i0:i1
        dx = P.min_image_inv(qx - xyz[1, i], L, invL)
        if D == 2
            dy = P.min_image_inv(qy - xyz[2, i], L, invL)
            rr = dx * dx + dy * dy
        else
            dy = P.min_image_inv(qy - xyz[2, i], L, invL)
            dz = P.min_image_inv(qz - xyz[3, i], L, invL)
            rr = (dx * dx + dy * dy) + dz * dz
        end
        gap = sqrt(rr) - R - crad[i]
        near[n + 1] = lab[i]
        n += !(gap > thr)
    end
    return n
end

# The reach of a query as `mark_within!` computes it; 0 when the cell path does not apply.
@inline function cell_reach(S, D::Float64)
    D * S.invc < S.nc / 2 || return 0
    k = floor(Int, D * S.invc * (1 + 1.0e-9)) + 1
    return 2k + 1 < S.nc ? k : 0
end

# Visit the cell rows of the box of reach k around (qx, qy, qz) and fold range function `rng` over
# their slot ranges. The x-run of a row is one range (two when it wraps).
@inline function fold_rows(rng::F, S, ::Val{D}, qx, qy, qz, k, n) where {F, D}
    nc, invc, halfL, start = S.nc, S.invc, S.halfL, S.start
    cx0 = P.cell_coord(qx, halfL, invc, nc)
    cy0 = D >= 2 ? P.cell_coord(qy, halfL, invc, nc) : 0
    cz0 = D >= 3 ? P.cell_coord(qz, halfL, invc, nc) : 0
    lo, hi = cx0 - k, cx0 + k
    for dz in (D == 3 ? (-k:k) : (0:0))
        wz = P.wrap_cell(cz0 + dz, nc)
        for dy in (D >= 2 ? (-k:k) : (0:0))
            wy = P.wrap_cell(cy0 + dy, nc)
            base = nc * (wy + nc * wz)
            if lo < 0
                # bounds: the cell indices below are in 0:(nc^D - 1), start has nc^D + 1 entries
                n = @inbounds rng(n, start[base + lo + nc + 1], start[base + nc + 1] - 1)
                n = @inbounds rng(n, start[base + 1], start[base + hi + 2] - 1)
            elseif hi >= nc
                n = @inbounds rng(n, start[base + lo + 1], start[base + nc + 1] - 1)
                n = @inbounds rng(n, start[base + 1], start[base + hi - nc + 2] - 1)
            else
                n = @inbounds rng(n, start[base + lo + 1], start[base + hi + 2] - 1)
            end
        end
    end
    return n
end

@inline function bitmap_sort!(near, n::Int, bits)
    n <= 1 && return nothing
    wmin, wmax = typemax(Int), 0
    # bounds: near[1:n] ⊆ 1:N and bits has cld(N, 64) words
    @inbounds for i in 1:n
        q = near[i] - 1
        w = (q >> 6) + 1
        bits[w] |= UInt64(1) << (q & 63)
        wmin = min(wmin, w)
        wmax = max(wmax, w)
    end
    m = 0
    @inbounds for w in wmin:wmax
        x = bits[w]
        bits[w] = 0
        while x != 0
            m += 1
            near[m] = ((w - 1) << 6) + trailing_zeros(x) + 1
            x &= x - 1
        end
    end
    return nothing
end

# Variant A: the cell-ordered compact centre beads. `sortmode` 1: insertion sort, 2: bitmap.
# Returns (n, visited); n = -1 where the query does not take the cell path.
function near_cells!(near, bits, S, ::Val{D}, q::NTuple{3, Float64}, R::Float64, sortmode::Int, aos::Bool) where {D}
    k = cell_reach(S, R + S.thr + S.maxrad)
    k == 0 && return (-1, 0)
    qx, qy, qz = q
    visited = Ref(0)
    n = if aos
        fold_rows(S, Val(D), qx, qy, qz, k, 0) do n, i0, i1
            visited[] += i1 - i0 + 1
            range_near_aos!(near, n, i0, i1, Val(D), S, qx, qy, qz, R)
        end
    else
        fold_rows(S, Val(D), qx, qy, qz, k, 0) do n, i0, i1
            visited[] += i1 - i0 + 1
            range_near!(near, n, i0, i1, Val(D), S, qx, qy, qz, R)
        end
    end
    sortmode == 1 ? P.insertion_sort!(near, n) : bitmap_sort!(near, n, bits)
    return (n, visited[])
end

# The scan of `mark_within!` over the centre slice, on any 3-array with indexing r[d, j, q]
# (the production array, or a permuted view of a slice-major one).
function near_scan!(near, rr, cen, r3, S, R::Float64)
    N = S.N
    P.slice_squared_distances!(rr, cen, r3, S.jc, S.L, N, S.dim)
    n = 0
    # bounds: q ∈ 1:N, rr filled over 1:N, n ≤ q, near has N + 8 entries
    @inbounds for q in 1:N
        gap = sqrt(rr[q]) - R - S.radius[q]
        near[n + 1] = q
        n += !(gap > S.thr)
    end
    return n
end

# ---------------------------------------------------------------------------------------------
# Slice passes: the link geometry of one window against a near list, as `pair_sum_trial!`

function window_pass!(rr, rr2, dd, idx, n, r3, a, a2, j0, m, S)
    for j in j0:(j0 + m - 1)
        P.indexed_slice_pair_link_geometry!(rr, rr2, dd, idx, a, a2, r3, j, S.L, n, S.dim, false)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Partner queries of Permute: the particles whose bead on slice α lies within R_partner of `origin`

abstract type Lay end
struct WML <: Lay end   # P: r[d, α, label]
struct WMB <: Lay end   # B: r[d, α, slot]
struct SME <: Lay end   # E: r[d, slot, α]
struct SML <: Lay end   # C: r[d, label, α]
@inline bead(::WML, S, d, i, q, α) = @inbounds S.rWM[d, α, q]
@inline bead(::WMB, S, d, i, q, α) = @inbounds S.rB[d, α, i]
@inline bead(::SME, S, d, i, q, α) = @inbounds S.rE[d, i, α]
@inline bead(::SML, S, d, i, q, α) = @inbounds S.rSM[d, q, α]

# Cell-box candidates: a branch-free pass over the cell-ordered slot ranges selects the slots whose
# bead on slice α is within the slackened radius (the vectorised pre-filter of `collect_partner_candidates!`)
@inline function range_partner!(cand, n::Int, i0::Int, i1::Int, lay::Lay, ::Val{D}, S, α, ox, oy, oz, R_slack) where {D}
    L, invL, lab = S.L, S.invL, S.lab
    # bounds: i0:i1 ⊆ 1:N, n ≤ N and cand has N + 8 entries
    @inbounds for i in i0:i1
        q = lab[i]
        dx = P.min_image_inv(ox - bead(lay, S, 1, i, q, α), L, invL)
        if D == 2
            dy = P.min_image_inv(oy - bead(lay, S, 2, i, q, α), L, invL)
            rr = dx * dx + dy * dy
        else
            dy = P.min_image_inv(oy - bead(lay, S, 2, i, q, α), L, invL)
            dz = P.min_image_inv(oz - bead(lay, S, 3, i, q, α), L, invL)
            rr = (dx * dx + dy * dy) + dz * dz
        end
        cand[n + 1] = i
        n += rr <= R_slack
    end
    return n
end

# Decide the candidates exactly as `collect_partner_candidates!` does (squared_distance, free propagator)
function finish_partners!(partner, logw, cand, nc_, lay::Lay, S, α, wrap_slice, origin, tmp, R_sq, t)
    n = 0
    @inbounds for c in 1:nc_ # bounds: cand[1:nc_] ⊆ 1:N slots written by the pass
        i = cand[c]
        q = S.lab[i]
        for d in 1:S.dim
            tmp[d] = bead(lay, S, d, i, q, α)
        end
        P.squared_distance(origin, tmp, S.L) <= R_sq || continue
        n += 1
        partner[n] = wrap_slice ? S.prev[q] : q
        logw[n] = torus_log(origin, tmp, S, t)
    end
    return n
end

@inline torus_log(x, y, S, t) = P.torus_log_propagator(x, y, S.L, S.λ, t)

function partner_cells!(partner, logw, cand, tmp, lay::Lay, S, ::Val{D}, origin::Vector{Float64}, jm::Int, t::Float64, R::Float64) where {D}
    wrap_slice = jm > S.M
    α = wrap_slice ? jm - S.M : jm
    R_sq = R * R
    R_slack = R_sq * (1 + 1.0e-9)
    k = cell_reach(S, R * (1 + 1.0e-9) + S.maxrad)
    k == 0 && return -1
    ox, oy, oz = origin[1], D >= 2 ? origin[2] : 0.0, D >= 3 ? origin[3] : 0.0
    nc_ = fold_rows(S, Val(D), ox, oy, oz, k, 0) do n, i0, i1
        range_partner!(cand, n, i0, i1, lay, Val(D), S, α, ox, oy, oz, R_slack)
    end
    return finish_partners!(partner, logw, cand, nc_, lay, S, α, wrap_slice, origin, tmp, R_sq, t)
end

# Untimed: candidates a query would read if each cell were skipped when its distance from the query
# exceeds R + range + the largest radius of the worldlines inside it (a per-cell bound, instead of the
# global maximum radius that pads every query).
function cell_bounds(S)
    ncell = S.ncells_total
    cmax = fill(-Inf, ncell)
    ccount = zeros(Int, ncell)
    for c in 1:ncell
        for i in S.start[c]:(S.start[c + 1] - 1)
            cmax[c] = max(cmax[c], S.crad[i])
            ccount[c] += 1
        end
    end
    return cmax, ccount
end

function visited_cellbound(S, cmax, ccount, ::Val{D}, q::NTuple{3, Float64}, R::Float64) where {D}
    k = cell_reach(S, R + S.thr + S.maxrad)
    k == 0 && return -1
    nc, w, L = S.nc, 1 / S.invc, S.L
    axis(v, c) = minimum(s -> max(0.0, (c * w - L / 2) - (v + s), (v + s) - ((c + 1) * w - L / 2)), (-L, 0.0, L))
    cx0 = P.cell_coord(q[1], S.halfL, S.invc, nc)
    cy0 = D >= 2 ? P.cell_coord(q[2], S.halfL, S.invc, nc) : 0
    cz0 = D >= 3 ? P.cell_coord(q[3], S.halfL, S.invc, nc) : 0
    tot = 0
    for dz in (D == 3 ? (-k:k) : (0:0)), dy in (D >= 2 ? (-k:k) : (0:0)), dx in -k:k
        wx, wy, wz = P.wrap_cell(cx0 + dx, nc), P.wrap_cell(cy0 + dy, nc), P.wrap_cell(cz0 + dz, nc)
        c = wx + nc * (wy + nc * wz) + 1
        ccount[c] == 0 && continue
        d2 = axis(q[1], wx)^2 + (D >= 2 ? axis(q[2], wy)^2 : 0.0) + (D >= 3 ? axis(q[3], wz)^2 : 0.0)
        sqrt(d2) <= R + S.thr + cmax[c] && (tot += ccount[c])
    end
    return tot
end

# The partner query of A2 through the per-cell counts (see near_cells_counts!)
function partner_cells_counts!(partner, logw, cand, tmp, lay::Lay, S2, cnt, cap::Int, ::Val{D}, origin::Vector{Float64}, jm::Int, t::Float64, R::Float64) where {D}
    wrap_slice = jm > S2.M
    α = wrap_slice ? jm - S2.M : jm
    R_sq = R * R
    R_slack = R_sq * (1 + 1.0e-9)
    k = cell_reach(S2, R * (1 + 1.0e-9) + S2.maxrad)
    k == 0 && return -1
    ox, oy, oz = origin[1], D >= 2 ? origin[2] : 0.0, D >= 3 ? origin[3] : 0.0
    nc_ = fold_rows(S2, Val(D), ox, oy, oz, k, 0) do n, i0, i1
        for c in ((i0 - 1) ÷ cap):((i1 - 1) ÷ cap)
            b = c * cap
            m = @inbounds cnt[c + 1] # bounds: c ∈ 0:(ncells^D - 1) by the row ranges
            n = range_partner!(cand, n, b + 1, b + m, lay, Val(D), S2, α, ox, oy, oz, R_slack)
        end
        n
    end
    return finish_partners!(partner, logw, cand, nc_, lay, S2, α, wrap_slice, origin, tmp, R_sq, t)
end

# The scan of one slice over all particles: slice-major label order (C) through a permuted view
function partner_scan!(partner, logw, rr, tmp, r3, S, origin::Vector{Float64}, jm::Int, t::Float64, R::Float64)
    wrap_slice = jm > S.M
    α = wrap_slice ? jm - S.M : jm
    R_sq = R * R
    R_slack = R_sq * (1 + 1.0e-9)
    P.slice_squared_distances!(rr, origin, r3, α, S.L, S.N, S.dim)
    n = 0
    @inbounds for q in 1:S.N # bounds: rr filled over 1:N
        rr[q] <= R_slack || continue
        for d in 1:S.dim
            tmp[d] = r3[d, α, q]
        end
        P.squared_distance(origin, tmp, S.L) <= R_sq || continue
        n += 1
        partner[n] = wrap_slice ? S.prev[q] : q
        logw[n] = torus_log(origin, tmp, S, t)
    end
    return n
end

# ---------------------------------------------------------------------------------------------
# Harness

# Optional cache pollution between operations (`pollute=<KiB>`): one read per line of a buffer of that
# size, after every operation, so that the L1/L2 (and, for a large buffer, part of the L3) do not hold
# the data of the previous query, as in the sweep, where the other work of a move runs in between.
# The time of the pollution alone is measured in the same repetition and subtracted.
const POLLUTION = Ref(Float64[])
const SINK = Ref(0.0)

function pollute!(buf::Vector{Float64})
    acc = 0.0
    @inbounds for k in 1:8:length(buf) # bounds: k ≤ length(buf)
        acc += buf[k]
    end
    SINK[] += acc
    return nothing
end

function repeats(f::F, nq::Int, reps::Int) where {F}
    buf = POLLUTION[]
    for i in 1:min(nq, 200)
        f(i)
    end
    ts = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        for i in 1:nq
            f(i)
            isempty(buf) || pollute!(buf)
        end
        t = time_ns() - t0
        if !isempty(buf)
            t0 = time_ns()
            for i in 1:nq
                pollute!(buf)
            end
            t -= time_ns() - t0
        end
        push!(ts, t / 1.0e3 / nq)
    end
    return ts
end

const ROWS = Ref(0)
function report(workload, N, group, variant, ts, base)
    m = median(ts)
    println("row\t", workload, "\t", N, "\t", group, "\t", variant, "\t", round(m; sigdigits = 4), "\t", round(minimum(ts); sigdigits = 4), "\t", round(maximum(ts); sigdigits = 4), "\t", base === nothing ? "" : string(round(median(base) / m; sigdigits = 3)))
    flush(stdout)
    return nothing
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    nqmax, reps = parse(Int, get(kv, "nq", "4000")), parse(Int, get(kv, "reps", "7"))
    s = build(workload, N)
    moves = canonical_moves(s)
    open(io -> read_state!(io, s, moves), kv["state"])
    Q = deserialize(kv["queries"])
    S = snapshot(s)
    POLLUTION[] = fill(1.0, 128 * parse(Int, get(kv, "pollute", "0")))
    S.dim in (2, 3) || error("dim 2 or 3")
    return experiment(s, moves, Q, S, kv, workload, N, nqmax, reps, Val(S.dim))
end

# The body is specialised on the dimension (a function barrier, as the package does with `Val(D)`).
function experiment(s, moves, Q, S, kv, workload, N, nqmax, reps, ::Val{D}) where {D}
    println("info\t", workload, "\t", N, "\tdim=$D M=$(S.M) ncells=$(S.nc) maxrad=$(round(S.maxrad; digits = 3)) range=$(S.range) cpu=$(Sys.CPU_NAME)")
    println("info\t", workload, "\t", N, "\tarray MiB: r=$(round(sizeof(S.rWM) / 2^20; digits = 1)) centre compact=$(round((D + 2) * N * 8 / 2^20; digits = 3))")

    for kind in ("Displace", "Reshape", "Permute")
        near_kind(kind, s, Q, S, workload, N, nqmax, reps, Val(D))
    end
    partner_section(s, Q, S, workload, N, nqmax, reps, Val(D))
    maintenance_section(Q, S, workload, N, Val(D))

    # --- the sweep on this CPU, to turn the kernels into shares ----------------------------
    if get(kv, "sweep", "0") == "1"
        k = sweep_steps(s)
        t = timed(() -> measure!(s, moves, (); steps = k))
        println("info\t", workload, "\t", N, "\tsweep_s_this_cpu=", round(t; sigdigits = 4), " attempts_per_sweep=", k)
    end
    return nothing
end


function near_kind(kind, s, Q, S, workload, N, nqmax, reps, ::Val{D}) where {D}
    near, bits = zeros(Int, N + 8), zeros(UInt64, cld(N, 64))
    rrbuf, tmp = zeros(N), zeros(D)
    cen = zeros(D)
    jc = S.jc
    val = Val(D)
    cap2 = slot_cap(S)
    S2, cnt2, _ = slot_arrays(S, cap2)
        qs = Q["near_$kind"]::Vector{Tuple{Vector{Float64}, Float64}}
        nq = min(nqmax, length(qs))
        nq < 10 && return nothing
        qs = qs[1:nq]
        qt = NTuple{3, Float64}[ntuple(d -> d <= D ? q[1][d] : 0.0, 3) for q in qs]
        qR = Float64[q[2] for q in qs]
        # production results (ascending lists), the reference of every check
        ref = Vector{Vector{Int}}(undef, nq)
        iscell = falses(nq)
        for i in 1:nq
            copyto!(cen, qs[i][1])
            P.mark_within!(s, cen, qR[i])
            ref[i] = s.work.near[1:s.work.nnear[]]
            iscell[i] = cell_reach(S, qR[i] + S.thr + S.maxrad) > 0
        end
        meanR = sum(qR) / nq
        meankept = sum(length, ref) / nq
        # the 25 % rule of production, evaluated as in `mark_within!`
        function prod_uses_cells(R)
            k = cell_reach(S, R + S.thr + S.maxrad)
            return k > 0 && 4 * (2k + 1)^D <= length(s.cells.head)
        end
        pcells = count(prod_uses_cells, qR) / nq
        # candidates visited by the cell box against the kept list
        vis = 0
        for i in 1:nq
            n, v = near_cells!(near, bits, S, val, qt[i], qR[i], 1, false)
            vis += n < 0 ? S.N : v
        end
        cmax_, ccount_ = cell_bounds(S)
        visb = 0
        for i in 1:nq
            v = visited_cellbound(S, cmax_, ccount_, val, qt[i], qR[i])
            visb += v < 0 ? S.N : v
        end
        println("info\t", workload, "\t", N, "\tnear $kind: nq=$nq mean R=$(round(meanR; digits = 3)) kept=$(round(meankept; digits = 1)) visited(cell box)=$(round(vis / nq; digits = 1)) visited(per-cell radius bound)=$(round(visb / nq; digits = 1)) cell box valid=$(round(count(iscell) / nq; digits = 2)) production takes cells=$(round(pcells; digits = 2))")

        function check(name, f)
            bad = 0
            for i in 1:min(nq, 600)
                n = f(i)
                n < 0 && continue
                bad += near[1:n] == ref[i] ? 0 : 1
            end
            bad == 0 || println("CHECK FAILED\t", workload, "\t", N, "\tnear $kind\t", name, "\t", bad)
            return nothing
        end
        prod = repeats(nq, reps) do i
            copyto!(cen, qs[i][1])
            P.mark_within!(s, cen, qR[i])
        end
        report(workload, N, "near $kind", "production", prod, nothing)
        forced = repeats(nq, reps) do i
            copyto!(cen, qs[i][1])
            k = cell_reach(S, qR[i] + S.thr + S.maxrad)
            k == 0 ? P.mark_within!(s, cen, qR[i]) : P.mark_within_cells!(s, cen, qR[i], k)
        end
        report(workload, N, "near $kind", "production cells forced", forced, prod)
        for (name, sm, aos) in (("A soa, insertion", 1, false), ("A soa, bitmap", 2, false), ("A aos, insertion", 1, true))
            f = function (i)
                n, _ = near_cells!(near, bits, S, val, qt[i], qR[i], sm, aos)
                if n < 0
                    copyto!(cen, qs[i][1])
                    n = near_scan!(near, rrbuf, cen, S.rWM, S, qR[i])
                end
                return n
            end
            check(name, f)
            report(workload, N, "near $kind", name, repeats(f, nq, reps), prod)
        end
        for (name, sm) in (("A2 slots+counts, insertion", 1), ("A2 slots+counts, bitmap", 2))
            f = function (i)
                n, _ = near_cells_counts!(near, bits, S2, cnt2, cap2, val, qt[i], qR[i], sm)
                if n < 0
                    copyto!(cen, qs[i][1])
                    n = near_scan!(near, rrbuf, cen, S.rWM, S, qR[i])
                end
                return n
            end
            check(name, f)
            report(workload, N, "near $kind", name, repeats(f, nq, reps), prod)
        end
        for (name, sm) in (("A2 slots, insertion", 1), ("A2 slots, bitmap", 2))
            f = function (i)
                n, _ = near_cells!(near, bits, S2, val, qt[i], qR[i], sm, false)
                if n < 0
                    copyto!(cen, qs[i][1])
                    n = near_scan!(near, rrbuf, cen, S.rWM, S, qR[i])
                end
                return n
            end
            check(name, f)
            report(workload, N, "near $kind", name, repeats(f, nq, reps), prod)
        end
        f = function (i)
            copyto!(cen, qs[i][1])
            return near_scan!(near, rrbuf, cen, S.rSMv, S, qR[i])
        end
        check("C scan", f)
        report(workload, N, "near $kind", "C slice-major scan", repeats(f, nq, reps), prod)
        # oracle: the kept list known, only its distances evaluated (the cost of an ideal neighbourhood)
        f = function (i)
            l = ref[i]
            m = length(l)
            qx, qy, qz = qt[i]
            acc = 0.0
            @inbounds for u in 1:m
                q = l[u]
                dx = P.min_image_inv(qx - S.rWM[1, jc, q], S.L, S.invL)
                dy = P.min_image_inv(qy - S.rWM[2, jc, q], S.L, S.invL)
                dz = D == 3 ? P.min_image_inv(qz - S.rWM[3, jc, q], S.L, S.invL) : 0.0
                acc += sqrt((dx * dx + dy * dy) + dz * dz) - S.radius[q]
            end
            return acc
        end
        report(workload, N, "near $kind", "oracle: distances of the kept list only", repeats(f, nq, reps), prod)

        # --- composite attempt: near query + window pass ---------------------------------
        m::Int = kind == "Displace" ? S.M - 1 : min(Int(Q["size_$kind"]), S.M - 1)
        m = max(m, 1)
        rr, rr2, dd = zeros(N), zeros(N), zeros(N)
        a, a2 = zeros(D), zeros(D)
        slots = zeros(Int, N)
        rng0 = [1 + (i * 7919) % (S.M - m) for i in 1:nq]
        # equality of the pass outputs between layouts
        function passes_equal()
            for i in 1:min(nq, 100)
                l = ref[i]
                n = length(l)
                n >= 4 || continue
                copyto!(a, qs[i][1])
                a2 .= a .+ 0.1
                copyto!(view(near, 1:n), l)
                window_pass!(rr, rr2, dd, near, n, S.rWM, a, a2, rng0[i], 1, S)
                r1 = copy(view(rr, 1:n)); r2 = copy(view(dd, 1:n))
                for (q, lay) in enumerate((S.rSMv, S.rB, S.rEv))
                    idx = q == 1 ? near : (for u in 1:n
                            slots[u] = S.slot[near[u]]
                        end; slots)
                    window_pass!(rr, rr2, dd, idx, n, lay, a, a2, rng0[i], 1, S)
                    (view(rr, 1:n) == r1 && view(dd, 1:n) == r2) || (println("CHECK FAILED\tpass layout $q"); return false)
                end
            end
            return true
        end
        passes_equal()
        mapslots!(n) = (@inbounds for u in 1:n
                slots[u] = S.slot[near[u]]
            end)
        qfast(i) = begin
            n, _ = near_cells!(near, bits, S, val, qt[i], qR[i], 1, false)
            if n < 0
                copyto!(cen, qs[i][1])
                n = near_scan!(near, rrbuf, cen, S.rWM, S, qR[i])
            end
            n
        end
        function pass_inputs!(i)
            copyto!(a, qs[i][1])
            a2 .= a .+ 0.1
            return nothing
        end
        # the slice pass alone, over the production near list (layouts B and E pay the label-to-slot map)
        sp_base = nothing
        for (name, lay, mapped) in (("P worldline-major, label order", S.rWM, false), ("C slice-major, label order", S.rSMv, false), ("B worldline-major, cell order", S.rB, true), ("E slice-major, cell order", S.rEv, true))
            ts = repeats(nq, reps) do i
                l = ref[i]
                n = length(l)
                n >= 4 || return
                pass_inputs!(i)
                if mapped
                    @inbounds for u in 1:n
                        slots[u] = S.slot[l[u]]
                    end
                    window_pass!(rr, rr2, dd, slots, n, lay, a, a2, rng0[i], m, S)
                else
                    window_pass!(rr, rr2, dd, l, n, lay, a, a2, rng0[i], m, S)
                end
            end
            report(workload, N, "slice pass $kind (m=$m)", name, ts, sp_base)
            sp_base === nothing && (sp_base = ts)
        end
        att_prod = repeats(nq, reps) do i
            copyto!(cen, qs[i][1])
            P.mark_within!(s, cen, qR[i])
            n = s.work.nnear[]
            n >= 4 || return
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, s.work.near, n, S.rWM, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "production P", att_prod, nothing)
        # the production query is re-used where the layout does not change the query
        att_A = repeats(nq, reps) do i
            n = qfast(i)
            n >= 4 || return
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, near, n, S.rWM, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "A: compact centres, P storage", att_A, att_prod)
        att_A2 = repeats(nq, reps) do i
            n, _ = near_cells_counts!(near, bits, S2, cnt2, cap2, val, qt[i], qR[i], 1)
            if n < 0
                copyto!(cen, qs[i][1])
                n = near_scan!(near, rrbuf, cen, S.rWM, S, qR[i])
            end
            n >= 4 || return
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, near, n, S.rWM, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "A2: fixed slots per cell, P storage", att_A2, att_prod)
        att_C = repeats(nq, reps) do i
            copyto!(cen, qs[i][1])
            n = near_scan!(near, rrbuf, cen, S.rSMv, S, qR[i])
            n >= 4 || return
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, near, n, S.rSMv, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "C: slice-major, scan query", att_C, att_prod)
        att_Cp = repeats(nq, reps) do i
            n = qfast(i)
            n >= 4 || return
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, near, n, S.rSMv, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "A query + C storage", att_Cp, att_prod)
        att_B = repeats(nq, reps) do i
            n = qfast(i)
            n >= 4 || return
            mapslots!(n)
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, slots, n, S.rB, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "B: cell-ordered worldline-major", att_B, att_prod)
        att_E = repeats(nq, reps) do i
            n = qfast(i)
            n >= 4 || return
            mapslots!(n)
            pass_inputs!(i)
            window_pass!(rr, rr2, dd, slots, n, S.rEv, a, a2, rng0[i], m, S)
        end
        report(workload, N, "attempt $kind (m=$m)", "E: cell-ordered slice-major", att_E, att_prod)
    return nothing
end

function partner_section(s, Q, S, workload, N, nqmax, reps, ::Val{D}) where {D}
    near, bits = zeros(Int, N + 8), zeros(UInt64, cld(N, 64))
    rrbuf, tmp = zeros(N), zeros(D)
    cen = zeros(D)
    jc = S.jc
    val = Val(D)
    qs = Q["partner_Permute"]::Vector{Tuple{Vector{Float64}, Int, Float64, Float64}}
    nq = min(nqmax, length(qs))
    if nq >= 10
        qs = qs[1:nq]
        partner, logw, cand = zeros(Int, N + 8), zeros(N + 8), zeros(Int, N + 8)
        pw = s.work
        ref = Vector{Vector{Int}}(undef, nq)
        refordered = Vector{Vector{Int}}(undef, nq)
        for i in 1:nq
            o, jm, t, R = qs[i]
            n = P.collect_partner_candidates!(s, copy(o), jm, t, R, 0, 0, 0)
            refordered[i] = pw.cycle[1:n]
            ref[i] = sort(pw.cycle[1:n])
        end
        println("info\t", workload, "\t", N, "\tpartner: nq=$nq mean R=$(round(sum(q[4] for q in qs) / nq; digits = 3)) mean partners=$(round(sum(length, ref) / nq; digits = 2)) cell box valid=$(round(count(q -> cell_reach(S, q[4] * (1 + 1.0e-9) + S.maxrad) > 0, qs) / nq; digits = 2))")
        function pcheck(name, f)
            bad, ordered = 0, 0
            for i in 1:min(nq, 600)
                o, jm, t, R = qs[i]
                n = f(i)
                n < 0 && continue
                bad += sort(partner[1:n]) == ref[i] ? 0 : 1
                ordered += partner[1:n] == refordered[i] ? 1 : 0
            end
            bad == 0 || println("CHECK FAILED\t", workload, "\t", N, "\tpartner\t", name, "\t", bad)
            return ordered
        end
        os = [copy(q[1]) for q in qs]
        prod = repeats(nq, reps) do i
            _, jm, t, R = qs[i]
            P.collect_partner_candidates!(s, os[i], jm, t, R, 0, 0, 0)
        end
        report(workload, N, "partner Permute", "production", prod, nothing)
        scan(i) = partner_scan!(partner, logw, rrbuf, tmp, S.rSMv, S, os[i], qs[i][2], qs[i][3], qs[i][4])
        scanP(i) = partner_scan!(partner, logw, rrbuf, tmp, S.rWM, S, os[i], qs[i][2], qs[i][3], qs[i][4])
        for (name, f) in (("scan, P storage (replica)", scanP), ("scan, C slice-major", scan))
            ord = pcheck(name, f)
            report(workload, N, "partner Permute", name, repeats(f, nq, reps), prod)
        end
        for (name, lay) in (("cells, A gather from P storage", WML()), ("cells, B cell-ordered worldline-major", WMB()), ("cells, E cell-ordered slice-major", SME()))
            f = function (i)
                n = partner_cells!(partner, logw, cand, tmp, lay, S, val, os[i], qs[i][2], qs[i][3], qs[i][4])
                if n < 0
                    n = partner_scan!(partner, logw, rrbuf, tmp, S.rSMv, S, os[i], qs[i][2], qs[i][3], qs[i][4])
                end
                return n
            end
            ord = pcheck(name, f)
            report(workload, N, "partner Permute", name, repeats(f, nq, reps), prod)
            println("info\t", workload, "\t", N, "\tpartner order equal to production in $ord of $(min(nq, 600)) ($name)")
        end
        cap2 = slot_cap(S)
        S2, cnt2, _ = slot_arrays(S, cap2)
        f = function (i)
            n = partner_cells_counts!(partner, logw, cand, tmp, WML(), S2, cnt2, cap2, val, os[i], qs[i][2], qs[i][3], qs[i][4])
            if n < 0
                n = partner_scan!(partner, logw, rrbuf, tmp, S.rSMv, S, os[i], qs[i][2], qs[i][3], qs[i][4])
            end
            return n
        end
        pcheck("cells, A2 fixed slots, P storage", f)
        report(workload, N, "partner Permute", "cells, A2 fixed slots, P storage", repeats(f, nq, reps), prod)
    end
    return nothing
end

function maintenance_section(Q, S, workload, N, ::Val{D}) where {D}
    cellcount, fill_at = zeros(Int, S.ncells_total), zeros(Int, S.ncells_total)
    lab2, cx2, cy2, cz2, crad2, start2 = copy(S.lab), copy(S.cx), copy(S.cy), copy(S.cz), copy(S.crad), copy(S.start)
    rebuild = repeats(1, 30) do _
        rebuild_compact!(S, cellcount, fill_at, lab2, cx2, cy2, cz2, crad2, S.rWM, S.radius, S.cellof, start2)
    end
    report(workload, N, "maintenance (µs per call)", "A: rebuild compact centre arrays (counting sort)", rebuild, nothing)
    rB2, rE2 = similar(S.rB), similar(S.rE)
    relayout_B = repeats(1, 10) do _
        @inbounds for (i, q) in enumerate(S.lab)
            copyto!(view(rB2, :, :, i), view(S.rWM, :, :, q))
        end
    end
    report(workload, N, "maintenance (µs per call)", "B: reorder all worldlines by cell", relayout_B, nothing)
    relayout_E = repeats(1, 10) do _
        @inbounds for j in 1:S.M, i in 1:N
            for d in 1:D
                rE2[d, i, j] = S.rWM[d, j, S.lab[i]]
            end
        end
    end
    report(workload, N, "maintenance (µs per call)", "E: reorder and transpose all worldlines", relayout_E, nothing)
    # commits: write a window of beads of one worldline; and read and write a whole worldline (Displace)
    nops = 4000
    ps = [1 + (i * 104729) % N for i in 1:nops]
    mw::Int = max(2, Int(Q["size_Reshape"]))
    win = rand(D, mw + 1)
    wr = repeats(nops, 7) do i
        p = ps[i]; j0 = 1 + (i * 31) % (S.M - mw)
        copyto!(view(S.rWM, :, j0:(j0 + mw), p), win)
    end
    report(workload, N, "maintenance (µs per call)", "commit window of $(mw + 1) beads, P (contiguous)", wr, nothing)
    wr = repeats(nops, 7) do i
        p = ps[i]; j0 = 1 + (i * 31) % (S.M - mw)
        @inbounds for u in 0:mw, d in 1:D
            S.rSM[d, p, j0 + u] = win[d, u + 1]
        end
    end
    report(workload, N, "maintenance (µs per call)", "commit window of $(mw + 1) beads, C/E (one line per bead)", wr, nothing)
    sh = [0.01, 0.02, 0.03][1:D]
    wr = repeats(nops, 7) do i
        p = ps[i]
        @inbounds for j in 1:S.M, d in 1:D
            S.rWM[d, j, p] += sh[d]
        end
    end
    report(workload, N, "maintenance (µs per call)", "shift a whole worldline, P (contiguous)", wr, nothing)
    wr = repeats(nops, 7) do i
        p = ps[i]
        @inbounds for j in 1:S.M, d in 1:D
            S.rSM[d, p, j] += sh[d]
        end
    end
    report(workload, N, "maintenance (µs per call)", "shift a whole worldline, C/E (M lines)", wr, nothing)
    # A2: patch of the live centre bead (cell unchanged) and a move to the neighbouring cell
    cap = slot_cap(S)
    S2, count, pos = slot_arrays(S, cap)
    cur = copy(S.cellof)
    xnew = (0.1, 0.2, 0.3)
    wr = repeats(nops, 7) do i
        j = pos[ps[i]]
        @inbounds begin # bounds: pos[p] ∈ slots
            S2.cx[j] = xnew[1] + i; S2.cy[j] = xnew[2]; S2.cz[j] = xnew[3]; S2.crad[j] = 1.0 + i
        end
    end
    report(workload, N, "maintenance (µs per call)", "A2: patch live centre bead and radius of one worldline", wr, nothing)
    nc = S.nc
    wr = repeats(nops, 7) do i
        p = ps[i]
        a = cur[p]
        b = (a - 1) % nc < nc - 1 ? a + 1 : a - 1
        count[b] < cap || return
        slot_move!(S2, count, pos, cap, p, a, b, xnew, 1.0)
        cur[p] = b
    end
    report(workload, N, "maintenance (µs per call)", "A2: move a worldline to the neighbouring cell (swap-remove, append; cap=$cap)", wr, nothing)
    return nothing
end

main(ARGS)

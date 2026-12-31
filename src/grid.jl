# The cell grid of the simulation box, shared by the cell list of a system and the checkerboard.

# Upper bound on the number of cells of a grid.
const MAX_CELLS = 65_536

# Half-width of the grid of an open axis in units of the single-particle cloud size. Particles beyond it
# belong to the edge cells.
const OPEN_GRID_SIGMAS = 6.0

# A grid of `ncells[d]` cells of `width[d]` over [-half[d], half[d]): it wraps on the periodic axes, and the edge
# cells of an open axis reach to infinity. An axis beyond the dimension has one cell of no width, and a grid that
# cannot be built has `ncells[1] == 0`.
struct GridAxes
    ncells::NTuple{3, Int}
    half::NTuple{3, Float64}
    width::NTuple{3, Float64}
    inv_cell::NTuple{3, Float64}
    periodic::NTuple{3, Bool}
end
@inline function GridAxes(ncells::NTuple{3, Int}, half::NTuple{3, Float64}, periodic::NTuple{3, Bool})
    span = (2.0 * half[1], 2.0 * half[2], 2.0 * half[3])
    width = (span[1] / ncells[1], span[2] / ncells[2], span[3] / ncells[3])
    inv_cell = (
        ncells[1] / span[1],
        span[2] > 0.0 ? ncells[2] / span[2] : 0.0,
        span[3] > 0.0 ? ncells[3] / span[3] : 0.0,
    )
    return GridAxes(ncells, half, width, inv_cell, periodic)
end

GridAxes() = GridAxes((0, 0, 0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (false, false, false))

# The half-spans of a grid over `cell`, an open axis reaching to `open_half`, and which of its axes wrap.
grid_half(cell::Box, open_half::Float64) =
    ntuple(d -> d > cell.dim ? 0.0 : (isfinite(cell.length[d]) ? 0.5 * cell.length[d] : open_half), Val(3))
grid_periodic(cell::Box) = ntuple(d -> d <= cell.dim && isfinite(cell.length[d]), Val(3))

# The largest multiple of `parity`, at most `cap`, of cells no narrower than `width` on an axis of length `span`.
@inline most_cells(span::Float64, width::Float64, parity::Int, cap::Int) =
    width > 0.0 ? parity * clamped_floor(span / (parity * width), 0, cap ÷ parity) : cap

"""
    grid_counts(half, dim, width, target; parity = 1, minimum = 1, limit = target) -> NTuple{3, Int}

The cells per axis of a grid over half-spans `half` in `dim` dimensions: multiples of `parity`, at least
`minimum` on each axis, at least `width` wide, and as close to cubic as `target` cells in all allow. Where the
minimum on a short axis brings the total above `limit ≥ minimum^dim`, the longest axes give cells up. The
minimum outranks the width, so a caller that needs both checks `most_cells` first.
"""
function grid_counts(
        half::NTuple{3, Float64}, dim::Int, width::Float64, target::Int;
        parity::Int = 1, minimum::Int = 1, limit::Int = target,
    )
    cube_side = target^(1 / dim)
    counts = ntuple(Val(3)) do d
        d > dim && return 1
        # the span over the geometric mean of the spans, exactly 1 for a cube
        shape = 1.0
        for e in 1:dim
            shape *= half[d] / half[e]
        end
        fill = parity * clamped_floor(cube_side * shape^(1 / dim) / parity, 0, MAX_CELLS ÷ parity)
        return max(minimum, min(most_cells(2.0 * half[d], width, parity, MAX_CELLS), fill))
    end
    while counts[1] * counts[2] * counts[3] > limit
        d = argmax(counts)
        counts[d] > minimum || break
        counts = counts .- parity .* ((1, 2, 3) .== d)
    end
    return counts
end

@inline total_cells(grid::GridAxes) = grid.ncells[1] * grid.ncells[2] * grid.ncells[3]

# The cell of coordinate `x` on axis `d`, and that on the grid moved by the shift draw `s`: a length in [0, L) on a
# periodic axis, a fraction of a cell in [0, 1), about its middle, on an open one.
Base.@propagate_inbounds @inline cell_coord(grid::GridAxes, x::Float64, d::Int) =
    clamped_floor((x + grid.half[d]) * grid.inv_cell[d], 0, grid.ncells[d] - 1)
Base.@propagate_inbounds @inline function cell_coord(grid::GridAxes, x::Float64, s::Float64, d::Int)
    u = x + grid.half[d] - axis_shift(grid, s, d)
    if grid.periodic[d]
        L = 2.0 * grid.half[d]
        u < 0.0 && (u += L)
        u >= L && (u -= L)
    end
    return clamped_floor(u * grid.inv_cell[d], 0, grid.ncells[d] - 1)
end
Base.@propagate_inbounds @inline axis_shift(grid::GridAxes, s::Float64, d::Int) =
    grid.periodic[d] ? s : (s - 0.5) * grid.width[d]

# The cell coordinates of a point in `dim` dimensions, 0 beyond them, without and with the shift draws `s`.
Base.@propagate_inbounds @inline cell_coords(grid::GridAxes, x::AbstractVector{Float64}, dim::Int) = (
    cell_coord(grid, x[1], 1),
    dim >= 2 ? cell_coord(grid, x[2], 2) : 0,
    dim == 3 ? cell_coord(grid, x[3], 3) : 0,
)
Base.@propagate_inbounds @inline cell_coords(grid::GridAxes, x::AbstractVector{Float64}, s::NTuple{3, Float64}, dim::Int) = (
    cell_coord(grid, x[1], s[1], 1),
    dim >= 2 ? cell_coord(grid, x[2], s[2], 2) : 0,
    dim == 3 ? cell_coord(grid, x[3], s[3], 3) : 0,
)

# The 1-based index of the cell with coordinates `(cx, cy, cz)`, which are 0 beyond the dimension.
@inline linear_cell(grid::GridAxes, (cx, cy, cz)::NTuple{3, Int}) =
    cx + grid.ncells[1] * (cy + grid.ncells[2] * cz) + 1

@inline function wrap_cell(c::Int, ncells::Int)
    c < 0 && return c + ncells
    c >= ncells && return c - ncells
    return c
end

# The cell coordinates c0 - k to c0 + k on axis `d`, as two runs of consecutive coordinates, the second empty when
# the first does not wrap. On a periodic axis a window that covers the ring (2k + 1 >= nc) is all of it, each cell
# once; on an open axis the range is clamped to 0:(nc - 1).
Base.@propagate_inbounds @inline function axis_runs(grid::GridAxes, c0::Int, k::Int, d::Int)
    nc = grid.ncells[d]
    grid.periodic[d] || return (max(0, c0 - k):min(nc - 1, c0 + k), 1:0)
    2k + 1 >= nc && return (0:(nc - 1), 1:0)
    lo, hi = c0 - k, c0 + k
    lo < 0 && return (0:hi, (lo + nc):(nc - 1))
    hi >= nc && return (lo:(nc - 1), 0:(hi - nc))
    return (lo:hi, 1:0)
end

# The same as one run of raw coordinates, which `wrap_cell` reduces on a periodic axis.
Base.@propagate_inbounds @inline function axis_span(grid::GridAxes, c0::Int, k::Int, d::Int)
    nc = grid.ncells[d]
    grid.periodic[d] || return max(0, c0 - k):min(nc - 1, c0 + k)
    return 2k + 1 >= nc ? (0:(nc - 1)) : ((c0 - k):(c0 + k))
end

# The rounding margin of a distance to a cell: 10⁻⁹ of the widest cell side.
@inline cell_pad(grid::GridAxes) = 1.0e-9 * max(grid.width...)

# Distances `(below, above)` from coordinate `x` of cell `c0` on axis `d` to the two borders of that cell. The clamp
# absorbs the rounding of `x` at a border; on an open axis an edge cell reaches to infinity, and the clamp makes a
# point beyond the grid count as one at its end, which is closer to every other cell than the point is.
Base.@propagate_inbounds @inline function cell_offset(grid::GridAxes, x::Float64, c0::Int, d::Int)
    w = grid.width[d]
    below = clamp((x + grid.half[d]) - c0 * w, 0.0, w)
    return below, w - below
end

# The smallest distance along axis `d` between a point of cell `c0`, `below` and `above` from its two borders, and any
# point of cell `c`: the shorter way round a periodic axis, and the direct one on an open axis, where the border of
# an edge cell that faces the point is the closest part of it.
Base.@propagate_inbounds @inline function point_axis_gap(
        grid::GridAxes, c::Int, c0::Int, (below, above)::NTuple{2, Float64}, d::Int,
    )
    c == c0 && return 0.0
    w = grid.width[d]
    if grid.periodic[d]
        nc = grid.ncells[d]
        up = c > c0 ? c - c0 : c - c0 + nc
        return min((up - 1) * w + above, (nc - up - 1) * w + below)
    end
    return c > c0 ? (c - c0 - 1) * w + above : (c0 - c - 1) * w + below
end

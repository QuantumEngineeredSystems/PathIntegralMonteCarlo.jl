# Checkerboard spatial domain decomposition for large-N PIMC on CPU and GPU
# (Anderson et al., CPC 184, 1524 (2013); docs/derivations.md §28).
#
# The periodic box [-L/2, L/2)^d is partitioned into an even-per-axis grid of n_c^d cells
# (n_c >= 4 even) with cell width h = L / n_c > r_cut, shifted by a uniform random origin
# ξ ∈ [0, L)^d at the start of each sweep. Cells are partitioned into 2^d disjoint colors by
# coordinate parity (c_1 mod 2, ..., c_d mod 2); cells of the same color are separated by at
# least one full cell width h > r_cut, so beads in distinct cells of the same color cannot
# interact and are updated concurrently with zero data races. Any proposed position that
# leaves its current cell is immediately rejected, preserving exact detailed balance.

const CB_MAX_CELLS = 65_536
const CB_TUNE_WINDOW = 64

"""
    CheckerboardEx(
        backend = HostLoop();
        layout = ChainLast(), ncells = 0, worldline_sweeps = 1,
        permute_sweeps = 0, permute_slices = 0,
    )

Executor for spatial checkerboard domain decomposition of large-`N` bosonic systems
(Anderson et al., CPC 184, 1524 (2013); `docs/derivations.md` §28–§29).

Instead of parallelising across many replicas alone, `CheckerboardEx` parallelises within
each chain across all active spatial cells of a `2^dim`-color checkerboard grid (and across
non-adjacent imaginary-time slices simultaneously). One step of [`thermalise!`](@ref) or
[`measure!`](@ref) performs one full checkerboard sweep over all `N * M` beads, optional
whole-worldline `Displace` checkerboard passes, and optional checkerboard-parallel bosonic
2-particle permutation passes.

- `backend`: [`HostLoop`](@ref) (CPU threads) or a KernelAbstractions backend
  (`CUDABackend()`, `ROCBackend()`, `oneAPIBackend()`, `KernelAbstractions.CPU()`).
- `layout`: [`ChainLast`](@ref) (default, optimal for small replica counts `R` and large `N`)
  or [`ChainFirst`](@ref).
- `ncells`: number of checkerboard cells per axis. `0` (default) chooses the largest even
  integer `>= 4` with cell width `L / ncells > r_cut` capped near `N^(1 / dim)` cells per
  axis; an explicit value must be even, `>= 4`, and satisfy `L / ncells > r_cut`.
- `worldline_sweeps`: number of whole-worldline `Displace` checkerboard passes per sweep
  (default `1`, set `0` to run single-bead checkerboard updates only).
- `permute_sweeps`: number of checkerboard-parallel bosonic 2-particle permutation passes per
  sweep (default `0`, set `>= 1` to sample bosonic exchange cycles and superfluid winding).
- `permute_slices`: number of links `m` in the closing permutation window (`0` = auto, choosing
  the largest `m ∈ 1:min(M - 1, 8)` with `sqrt(2 * λ * m * τ) <= 0.35 * L / ncells`).

Requires the [`Canonical`](@ref) ensemble in `Sector.Z`, the [`Primitive`](@ref) action,
`1 <= dim <= 3`, and a finite-range interaction (or [`NoInteraction`](@ref)). Throws an
`ArgumentError` if any precondition is violated. Every observable runs: the energy, the centroid
virial, the winding, the pair correlation and the density correlation over the cells of the
checkerboard, the others through `observe!` on each replica, and one that does not declare
[`kernel_observable`](@ref PathIntegralMonteCarlo.kernel_observable) on the host, which on a device
backend copies the whole batch to the host at every sample time.

The move tuple of every replica must hold exactly the moves the executor runs: a
[`Displace`](@ref), a [`Reshape`](@ref), and a [`Permute`](@ref) exactly when
`permute_sweeps > 0`. The step of `Displace` is the initial step of the bead and worldline
updates and is tuned during thermalisation. The executor does not yet read the level of
`Reshape`, the weights of the moves or the number of links of `Permute`: the bead update is
the single-bead one, and the permutation window is `permute_slices`. Any other move, a missing
move, or `Permute` against `permute_sweeps` is an `ArgumentError`.

The moves count what the passes attempt and accept ([`attempts`](@ref), [`acceptance_rate`](@ref)),
one proposal one attempt as on the other executors, and a proposal that leaves its cell is a rejected
attempt. The bead pass counts in `Reshape`: one attempt per bead and sweep, the regrowth of a single
bead (a window of two links). The worldline passes count in `Displace`: one attempt per rigid shift
of a worldline that is a cycle of its own and whose centre bead lies in a cell of the pass, so
worldlines in an exchange cycle, and a pass whose cells would be narrower than the worldlines allow,
take none. The permutation passes count in `Permute`: one attempt per proposed exchange of an ordered
pair, `k` of them in a cell of `k >= 2` particles that can exchange. [`move_size`](@ref) of
`Displace` is the step of the worldline passes, tuned by [`thermalise!`](@ref) and frozen by
[`measure!`](@ref).
"""
struct CheckerboardEx{B, L <: ChainLayout} <: AbstractExecutor
    backend::B
    layout::L
    ncells::Int
    worldline_sweeps::Int
    permute_sweeps::Int
    permute_slices::Int
end

function CheckerboardEx(
        backend = HostLoop();
        layout::ChainLayout = ChainLast(),
        ncells::Integer = 0,
        worldline_sweeps::Integer = 1,
        permute_sweeps::Integer = 0,
        permute_slices::Integer = 0,
    )
    nc = Int(ncells)
    (nc == 0 || (nc >= 4 && iseven(nc))) ||
        throw(ArgumentError("ncells must be 0 (auto) or an even integer at least 4, got $nc"))
    ws = Int(worldline_sweeps)
    ws >= 0 || throw(ArgumentError("worldline_sweeps must be non-negative, got $ws"))
    ps = Int(permute_sweeps)
    ps >= 0 || throw(ArgumentError("permute_sweeps must be non-negative, got $ps"))
    pm = Int(permute_slices)
    pm >= 0 || throw(ArgumentError("permute_slices must be non-negative, got $pm"))
    return CheckerboardEx(backend, layout, nc, ws, ps, pm)
end

foreach_replica(f::F, ::CheckerboardEx, count::Int) where {F} = foreach_replica(f, SerialEx(), count)
to_device(::CheckerboardEx{HostLoop}, x) = x
to_host(::CheckerboardEx{HostLoop}, x) = x
to_device(ex::CheckerboardEx, ::Any) = throw(missing_extension(ex))
to_host(ex::CheckerboardEx, ::Any) = throw(missing_extension(ex))
missing_extension(::CheckerboardEx) =
    ArgumentError("load Adapt and KernelAbstractions to use CheckerboardEx with a device backend")

function checkerboard_ncells(L::Float64, dim::Int, N::Int, r_cut::Float64, requested::Int)
    r_pad = r_cut * (1.0 + 1.0e-9)
    if requested > 0
        (requested >= 4 && iseven(requested)) ||
            throw(ArgumentError("ncells must be an even integer at least 4, got $requested"))
        if r_cut > 0.0 && L / requested <= r_pad
            throw(ArgumentError("cell width L/ncells = $(L / requested) must exceed interaction cutoff $r_cut"))
        end
        return requested
    end
    max_mem = max(4, 2 * floor(Int, CB_MAX_CELLS^(1 / dim) / 2))
    target_n = max(4, 2 * floor(Int, max(1, N)^(1 / dim) / 2))
    if r_cut > 0.0
        max_rcut = 2 * floor(Int, L / (2.0 * r_pad))
        max_rcut >= 4 || throw(
            ArgumentError("box side L = $L is too small for checkerboard decomposition with cutoff $r_cut (need L > 4 * r_cut)"),
        )
        return min(max_rcut, min(max_mem, target_n))
    end
    return min(max_mem, target_n)
end

function cb_default_permute_slices(L::Float64, nc::Int, λ::Float64, τ::Float64, M::Int)
    M <= 1 && return 1
    h = L / nc
    denom = 2.0 * λ * τ
    denom <= 0.0 && return 1
    m = floor(Int, (0.35 * h)^2 / denom)
    return clamp(m, 1, min(M - 1, 8))
end

function cb_resolve_permute_slices(L::Float64, λ::Float64, τ::Float64, M::Int, nc::Int, executor::CheckerboardEx)
    executor.permute_sweeps == 0 && return 0
    if executor.permute_slices > 0
        max_m = max(1, M - 1)
        executor.permute_slices <= max_m || throw(
            ArgumentError("permute_slices must be at most $max_m for M = $M, got $(executor.permute_slices)"),
        )
        return executor.permute_slices
    end
    return cb_default_permute_slices(L, nc, λ, τ, M)
end

cb_resolve_permute_slices(s::System, nc::Int, executor::CheckerboardEx) =
    cb_resolve_permute_slices(s.L, s.λ, s.τ, s.M, nc, executor)

function check_checkerboard(systems::AbstractVector{<:System}, moves_list::AbstractVector{<:Tuple}, executor::CheckerboardEx)
    s1 = first(systems)
    r_cut_max = 0.0
    τ_max = 0.0
    for (s, moves) in zip(systems, moves_list)
        s.ensemble isa Canonical || throw(ArgumentError("CheckerboardEx requires the Canonical ensemble"))
        sector(s) == Sector.Z || throw(ArgumentError("CheckerboardEx requires closed worldlines in Sector.Z"))
        s.action isa Primitive || throw(ArgumentError("CheckerboardEx requires the Primitive action"))
        check_checkerboard_moves(moves, executor)
        1 <= s.dim <= 3 || throw(ArgumentError("CheckerboardEx requires 1 <= dim <= 3, got $(s.dim)"))
        !is_anisotropic(s.interaction) || throw(ArgumentError("CheckerboardEx requires an isotropic interaction, got $(typeof(s.interaction))"))
        r_cut = pair_cutoff(s.interaction)
        isfinite(r_cut) || throw(ArgumentError("CheckerboardEx requires a finite-range interaction, got $(typeof(s.interaction))"))
        r_cut_max = max(r_cut_max, r_cut)
        τ_max = max(τ_max, s.τ)
    end
    nc = checkerboard_ncells(s1.L, s1.dim, nparticles(s1), r_cut_max, executor.ncells)
    cb_resolve_permute_slices(s1.L, s1.λ, τ_max, s1.M, nc, executor)
    return nothing
end

check_checkerboard(r::Replicas, executor::CheckerboardEx) = check_checkerboard(r.systems, r.moves, executor)

# The checkerboard runs its own passes (bead updates, whole-worldline displacements and pair
# permutations, in the numbers its executor states) instead of the moves of the tuple. It reads
# from the tuple the step of `Displace`, as the initial step of the bead and worldline updates,
# and writes the tuned step back. It does not read the level of `Reshape`, the move weights or
# the number of links of `Permute`. A move of another kind would be accepted and not run, and
# permutations decide between bosons and distinguishable particles, so the tuple must hold
# `Displace` and `Reshape`, and `Permute` exactly when permutation passes run, and nothing else.
function check_checkerboard_moves(moves::Tuple, executor::CheckerboardEx)
    all(m -> m isa Displace || m isa Reshape || m isa Permute, moves) || throw(
        ArgumentError("CheckerboardEx accepts only Displace, Reshape and Permute moves, got $(map(m -> nameof(typeof(m)), moves))"),
    )
    any(m -> m isa Displace, moves) || throw(ArgumentError("CheckerboardEx requires a Displace move in the move tuple"))
    any(m -> m isa Reshape, moves) || throw(ArgumentError("CheckerboardEx requires a Reshape move in the move tuple"))
    any(m -> m isa Permute, moves) == (executor.permute_sweeps > 0) || throw(
        ArgumentError("CheckerboardEx requires a Permute move exactly when permute_sweeps > 0, got permute_sweeps = $(executor.permute_sweeps)"),
    )
    return nothing
end

# Extract the Displace step size from a moves tuple, or a sensible default if none is present.
function initial_cb_step(moves::Tuple, s::System, nc::Int)
    for m in moves
        m isa Displace && return m.step[]
    end
    return min(s.L / (2.0 * nc), sqrt(2.0 * s.λ * s.β))
end

function writeback_cb_step!(moves::Tuple, step::Float64)
    for m in moves
        if m isa Displace
            m.step[] = step
            return nothing
        end
    end
    return nothing
end

is_checkerboard_parallel(::Any) = false
is_checkerboard_parallel(::ThermodynamicEnergy) = true
is_checkerboard_parallel(::WindingNumber) = true
is_checkerboard_parallel(::WindingSuperfluidFraction{GlobalWinding}) = true
is_checkerboard_parallel(::CentroidVirialEnergy) = true
is_checkerboard_parallel(::PairCorrelation) = true
is_checkerboard_parallel(::DensityITCF) = true

uses_slice_cells(::Any) = false
uses_slice_cells(::ThermodynamicEnergy) = true
uses_slice_cells(::CentroidVirialEnergy) = true
uses_slice_cells(::PairCorrelation) = true

# Device- and host-resident working buffers for CheckerboardEx. Concrete field types, zero Unions.
struct CheckerboardState{
        I3 <: AbstractArray{Int32, 3},
        I2 <: AbstractArray{Int32, 2},
        F4 <: AbstractArray{Float64, 4},
        F3 <: AbstractArray{Float64, 3},
        F2 <: AbstractArray{Float64, 2},
        F1 <: AbstractArray{Float64, 1},
        I1 <: AbstractArray{Int, 1},
        C4 <: AbstractArray{Int, 4},
    }
    ncells::Int
    ncolors::Int
    ncells_color::Int
    permute_m::Int
    gr_tiles::Int
    r_cut::Float64
    r_cut2::Float64
    head::I3
    next::I3
    cell_of::I3
    wl_head::I2
    wl_next::I2
    wl_cell_of::I2
    shifts::F2
    perm_buf::F4
    perm_pot::F3
    e_kin::F3
    e_pot::F3
    e_pair::F3
    e_reach::F3
    w_buf::F3
    cv_kin::F1
    cv_pot::F3
    gr_hist::I3
    max_radius::F1
    step::F1
    wl_attempted::I1
    wl_accepted::I1
    tune_att::I2
    tune_acc::I2
    # the attempts and acceptances of the passes, counts[:, i, k, c] = (attempted, accepted), of the bead pass
    # (k = 1) in the cell i = cell_in_col + ncells_color * (k_slice - 1) of a launch, of the worldline (k = 2) and
    # permutation (k = 3) passes in the cell i = cell_in_col: the work-items of a launch write in order
    counts::C4
end

function CheckerboardState(
        systems::AbstractVector{<:System}, moves_list::AbstractVector{<:Tuple},
        observables::Tuple, executor::CheckerboardEx,
    )
    s = first(systems)
    R = length(systems)
    N = nparticles(s)
    M = s.M
    D = s.dim
    r_cut = maximum(sys -> pair_cutoff(sys.interaction), systems)
    τ_max = maximum(sys -> sys.τ, systems)
    r_cut2 = r_cut > 0.0 ? (r_cut * (1.0 + 1.0e-9))^2 : 0.0
    nc = checkerboard_ncells(s.L, D, N, r_cut, executor.ncells)
    ntotal = nc^D
    ncolors = 1 << D
    ncells_color = ntotal ÷ ncolors
    permute_m = cb_resolve_permute_slices(s.L, s.λ, τ_max, M, nc, executor)
    need_wl = executor.worldline_sweeps > 0
    need_tune_buf = need_wl
    need_perm_buf = executor.permute_sweeps > 0 && permute_m >= 2
    is_device = !(executor.backend isa HostLoop)
    need_energy = any(o -> o isa ThermodynamicEnergy, observables)
    need_winding = is_device && any(o -> o isa WindingNumber || o isa WindingSuperfluidFraction{GlobalWinding}, observables)
    need_cv = any(o -> o isa CentroidVirialEnergy, observables)
    gr_nbins = is_device ? mapreduce(o -> o isa PairCorrelation ? npoints(o.profile) : 0, max, observables; init = 0) : 0
    gr_tiles = gr_nbins > 0 ? min(8, ntotal) : 0
    steps = Float64[initial_cb_step(moves_list[c], systems[c], nc) for c in 1:R]
    return CheckerboardState(
        nc, ncolors, ncells_color, permute_m, gr_tiles, r_cut, r_cut2,
        zeros(Int32, ntotal, M, R),
        zeros(Int32, N, M, R),
        zeros(Int32, N, M, R),
        need_wl ? zeros(Int32, ntotal, R) : zeros(Int32, 0, 0),
        need_wl ? zeros(Int32, N, R) : zeros(Int32, 0, 0),
        need_wl ? zeros(Int32, N, R) : zeros(Int32, 0, 0),
        zeros(Float64, 3, R),
        need_perm_buf ? zeros(Float64, 3, 2 * (permute_m - 1), ncells_color, R) : zeros(Float64, 0, 0, 0, 0),
        need_perm_buf ? zeros(Float64, 2 * (permute_m - 1), ncells_color, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_winding ? zeros(Float64, 4, N, R) : zeros(Float64, 0, 0, 0),
        need_cv ? zeros(Float64, R) : zeros(Float64, 0),
        need_cv ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        gr_nbins > 0 ? zeros(Int32, gr_nbins, M * gr_tiles, R) : zeros(Int32, 0, 0, 0),
        zeros(Float64, R),
        steps,
        zeros(Int, R),
        zeros(Int, R),
        need_tune_buf ? zeros(Int32, ncells_color, R) : zeros(Int32, 0, 0),
        need_tune_buf ? zeros(Int32, ncells_color, R) : zeros(Int32, 0, 0),
        zeros(Int, 2, ncells_color * max(1, M >> 1), 3, R),
    )
end

CheckerboardState(r::Replicas, observables::Tuple, executor::CheckerboardEx) =
    CheckerboardState(r.systems, r.moves, observables, executor)

# ---------------------------------------------------------------------------------------------
# Compact isbits descriptors for checkerboard grids, cells, and Philox sweep streams.

struct CheckerboardGrid{D}
    ncells::Int
    r_cut::Float64
    r_cut2::Float64
end

@inline CheckerboardGrid{D}(cb::CheckerboardState) where {D} = CheckerboardGrid{D}(cb.ncells, cb.r_cut, cb.r_cut2)
@inline CheckerboardGrid{D}(nc::Int, cb::CheckerboardState) where {D} = CheckerboardGrid{D}(nc, cb.r_cut, cb.r_cut2)

struct CheckerboardCell
    cx::Int
    cy::Int
    cz::Int
    linear::Int
end

struct SweepStream
    key::NTuple{2, UInt32}
    sweep::Int
end

Base.@propagate_inbounds @inline cb_load_shift(shifts, c::Int) = (shifts[1, c], shifts[2, c], shifts[3, c])

# ---------------------------------------------------------------------------------------------
# A cell draws from the immutable counter stream keyed by (stream.key, c1, stream.sweep, c3):
# in registers, with no mutable cell or memory traffic, and bit-identical across CPU and GPU. The
# draws are those of `src/random.jl`, shared with the moves of a system.

@inline CellStream(stream::SweepStream, c1::UInt32, c3::UInt32) =
    CellStream(stream.key, c1, UInt32(stream.sweep), c3, UInt32(0))

# ---------------------------------------------------------------------------------------------
# Shifted periodic checkerboard cell geometry.

@inline function cb_cell_coord(x::Float64, ξ::Float64, halfL::Float64, L::Float64, inv_cell::Float64, nc::Int)
    u = x + halfL - ξ
    u < 0.0 && (u += L)
    u >= L && (u -= L)
    c = floor(Int, u * inv_cell)
    return clamp(c, 0, nc - 1)
end

@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::Int, ::Val{1}) = cx + 1
@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::Int, ::Val{2}) = cx + nc * cy + 1
@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::Int, ::Val{3}) = cx + nc * (cy + nc * cz) + 1

@inline function cb_color_cell(idx::Int, color::Int, nc::Int, ::Val{1})
    cx = 2 * (idx - 1) + (color & 1)
    return CheckerboardCell(cx, 0, 0, cx + 1)
end

@inline function cb_color_cell(idx::Int, color::Int, nc::Int, ::Val{2})
    half = nc >> 1
    k = idx - 1
    cx = 2 * (k % half) + (color & 1)
    cy = 2 * (k ÷ half) + ((color >> 1) & 1)
    return CheckerboardCell(cx, cy, 0, cx + nc * cy + 1)
end

@inline function cb_color_cell(idx::Int, color::Int, nc::Int, ::Val{3})
    half = nc >> 1
    k = idx - 1
    hx = k % half
    rem = k ÷ half
    cx = 2 * hx + (color & 1)
    cy = 2 * (rem % half) + ((color >> 1) & 1)
    cz = 2 * (rem ÷ half) + ((color >> 2) & 1)
    return CheckerboardCell(cx, cy, cz, cx + nc * (cy + nc * cz) + 1)
end

@inline cb_cell_from_linear(cell_linear::Int, ::Int, ::Val{1}) = CheckerboardCell(cell_linear - 1, 0, 0, cell_linear)
@inline function cb_cell_from_linear(cell_linear::Int, nc::Int, ::Val{2})
    k = cell_linear - 1
    return CheckerboardCell(k % nc, k ÷ nc, 0, cell_linear)
end
@inline function cb_cell_from_linear(cell_linear::Int, nc::Int, ::Val{3})
    k = cell_linear - 1
    cx = k % nc
    rem = k ÷ nc
    return CheckerboardCell(cx, rem % nc, rem ÷ nc, cell_linear)
end

@inline function cb_in_cell(
        x1::Float64, x2::Float64, x3::Float64,
        ξ::NTuple{3, Float64}, halfL::Float64, L::Float64, inv_cell::Float64,
        nc::Int, cell::CheckerboardCell, ::Val{D},
    ) where {D}
    cb_cell_coord(x1, ξ[1], halfL, L, inv_cell, nc) == cell.cx || return false
    if D >= 2
        cb_cell_coord(x2, ξ[2], halfL, L, inv_cell, nc) == cell.cy || return false
    end
    if D == 3
        cb_cell_coord(x3, ξ[3], halfL, L, inv_cell, nc) == cell.cz || return false
    end
    return true
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, L::Float64, ::Val{1})
    dx = min_image(a.x1 - b.x1, L)
    return dx * dx
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, L::Float64, ::Val{2})
    dx = min_image(a.x1 - b.x1, L)
    dy = min_image(a.x2 - b.x2, L)
    return dx * dx + dy * dy
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, L::Float64, ::Val{3})
    dx = min_image(a.x1 - b.x1, L)
    dy = min_image(a.x2 - b.x2, L)
    dz = min_image(a.x3 - b.x3, L)
    return (dx * dx + dy * dy) + dz * dz
end

Base.@propagate_inbounds @inline function cb_load_vec(r, j::Int, p::Int, ::Val{1})
    return RegVec3(r[1, j, p], 0.0, 0.0, 1)
end
Base.@propagate_inbounds @inline function cb_load_vec(r, j::Int, p::Int, ::Val{2})
    return RegVec3(r[1, j, p], r[2, j, p], 0.0, 2)
end
Base.@propagate_inbounds @inline function cb_load_vec(r, j::Int, p::Int, ::Val{3})
    return RegVec3(r[1, j, p], r[2, j, p], r[3, j, p], 3)
end

Base.@propagate_inbounds @inline function cb_store_vec!(r, j::Int, p::Int, v::RegVec3, ::Val{1})
    r[1, j, p] = v.x1
    return nothing
end
Base.@propagate_inbounds @inline function cb_store_vec!(r, j::Int, p::Int, v::RegVec3, ::Val{2})
    r[1, j, p] = v.x1
    r[2, j, p] = v.x2
    return nothing
end
Base.@propagate_inbounds @inline function cb_store_vec!(r, j::Int, p::Int, v::RegVec3, ::Val{3})
    r[1, j, p] = v.x1
    r[2, j, p] = v.x2
    r[3, j, p] = v.x3
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Canonical single-bead checkerboard cell update.
#
# Acceptance formula (exact detailed balance, docs/derivations.md §28):
# Propose x' from the exact 2-link torus Levy bridge between a = r(p_prev, j-1)
# and b = r(p_next, j+1), with density T(x' | a, b) = rho_0(a, x'; tau) rho_0(x', b; tau) / rho_0(a, b; 2 tau).
# Reject immediately if cell_xi(x') != cell_xi(x) (symmetric boundary rejection).
# Otherwise accept with
#     A(x -> x') = min(1, exp(-tau * (V(x') - V(x)) + Delta U_pair(j - 1) + Delta U_pair(j))).
# The kinetic propagators cancel identically.

@inline function cb_bead_pair_delta(
        s::System, head, next, j::Int, c::Int, p::Int,
        x_old::RegVec3, x_new::RegVec3, a::RegVec3, b::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    interacting(s.interaction) || return 0.0
    L = s.L
    M = s.M
    τ = s.τ
    U = s.interaction
    r = s.r
    j_prev = j == 1 ? M : j - 1
    j_next = j == M ? 1 : j + 1
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    dy_range = D >= 2 ? (-1:1) : (0:0)
    dz_range = D == 3 ? (-1:1) : (0:0)
    acc = 0.0
    # bounds: nidx ∈ 1:nc^D by wrap_cell, head/next indices ∈ 0:N by cell-list construction,
    # j, j_prev, j_next ∈ 1:M, p, q, q_prev, q_next ∈ 1:N under the System shape invariant
    @inbounds for dz in dz_range
        nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
        for dy in dy_range
            ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
            for dx in -1:1
                nx = wrap_cell(cell.cx + dx, nc)
                nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                q = Int(head[nidx, j, c])
                while q != 0
                    if q != p
                        qj = cb_load_vec(r, j, q, Val(D))
                        rr_old = cb_reg_sqdist(x_old, qj, L, Val(D))
                        rr_new = cb_reg_sqdist(x_new, qj, L, Val(D))
                        if rr_old <= r_cut2 || rr_new <= r_cut2
                            if has_bead_terms(U)
                                g_new = bead_term(U, rr_new)
                                g_new == Inf && return -Inf
                                g_old = bead_term(U, rr_old)
                                acc -= τ * (g_new - g_old)
                            else
                                q_next = j == M ? s.next[q] : q
                                q_jnext = cb_load_vec(r, j_next, q_next, Val(D))
                                u_new = pair_link(s, x_new, b, qj, q_jnext, j)
                                u_new == -Inf && return -Inf
                                u_old = pair_link(s, x_old, b, qj, q_jnext, j)
                                acc += u_new - u_old

                                q_prev = j == 1 ? s.prev[q] : q
                                q_jprev = cb_load_vec(r, j_prev, q_prev, Val(D))
                                u_new_p = pair_link(s, a, x_new, q_jprev, qj, j_prev)
                                u_new_p == -Inf && return -Inf
                                u_old_p = pair_link(s, a, x_old, q_jprev, qj, j_prev)
                                acc += u_new_p - u_old_p
                            end
                        end
                    end
                    q = Int(next[q, j, c])
                end
            end
        end
    end
    return acc
end

@inline function cb_update_bead_cell!(
        s::System, head, next, j::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream,
    ) where {D}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:nc^D, j ∈ 1:M, c ∈ 1:R
    @inbounds p = Int(head[cell_linear, j, c])
    p == 0 && return (0, 0)
    nc = grid.ncells
    L = s.L
    halfL = 0.5 * L
    inv_cell = nc / L
    M = s.M
    τ = s.τ
    λ = s.λ
    r = s.r
    j_prev = j == 1 ? M : j - 1
    j_next = j == M ? 1 : j + 1
    c_img = 1.0 / (8.0 * λ * τ)
    σ = sqrt(λ * τ)
    cs = CellStream(stream, UInt32(cell_linear) | (UInt32(j) << 17), UInt32(c))
    # every bead of the cell is one attempt; a proposal that leaves the cell is a rejected one
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N, j/j_prev/j_next ∈ 1:M, next[p, j, c] ∈ 0:N
    @inbounds while p != 0
        attempted += 1
        x_old = cb_load_vec(r, j, p, Val(D))
        p_prev = j == 1 ? s.prev[p] : p
        p_next = j == M ? s.next[p] : p
        a = cb_load_vec(r, j_prev, p_prev, Val(D))
        b = cb_load_vec(r, j_next, p_next, Val(D))
        Δ1 = min_image(b.x1 - a.x1, L)
        k1, cs = draw_image(cs, Δ1, L, c_img)
        z1, cs = draw_normal(cs)
        nx1 = wrap(a.x1 + 0.5 * (Δ1 + L * k1) + σ * z1, L)
        nx2 = 0.0
        nx3 = 0.0
        if D >= 2
            Δ2 = min_image(b.x2 - a.x2, L)
            k2, cs = draw_image(cs, Δ2, L, c_img)
            z2, cs = draw_normal(cs)
            nx2 = wrap(a.x2 + 0.5 * (Δ2 + L * k2) + σ * z2, L)
        end
        if D == 3
            Δ3 = min_image(b.x3 - a.x3, L)
            k3, cs = draw_image(cs, Δ3, L, c_img)
            z3, cs = draw_normal(cs)
            nx3 = wrap(a.x3 + 0.5 * (Δ3 + L * k3) + σ * z3, L)
        end
        # Symmetric boundary-rejection rule: reject immediately if proposal leaves cell.
        if cb_in_cell(nx1, nx2, nx3, ξ, halfL, L, inv_cell, nc, cell, Val(D))
            x_new = RegVec3(nx1, nx2, nx3, D)
            v_new = bead_potential(s, x_new, j)
            logratio = -τ * (v_new - s.pot[j, p])
            logratio += cb_bead_pair_delta(s, head, next, j, c, p, x_old, x_new, a, b, cell, grid)
            acc, cs = draw_metropolis(cs, logratio)
            if acc
                accepted += 1
                cb_store_vec!(r, j, p, x_new, Val(D))
                s.pot[j, p] = v_new
            end
        end
        p = Int(next[p, j, c])
    end
    return (attempted, accepted)
end

# ---------------------------------------------------------------------------------------------
# Canonical whole-worldline checkerboard Displace cell update (1-cycles only).
#
# Acceptance formula (exact detailed balance, docs/derivations.md §28):
# For each 1-cycle worldline p (next[p] == p) whose centre bead lies in cell (cx, cy, cz) of a
# grid with cell width h_wl > r_cut + 2 * max_radius:
# Propose a rigid shift delta ~ Uniform([-step, step]^d). Reject immediately if the shifted
# centre bead leaves cell (cx, cy, cz). Otherwise accept with
#     A(X -> X') = min(1, exp(-tau * sum_j (V(r_{p,j} + delta) - V(r_{p,j})) + Delta U_pair)).
# Because a rigid translation preserves every worldline's radius, max_radius and nc_wl are
# invariant across the entire pass.

@inline function cb_wl_pair_delta(
        s::System, wl_head, wl_next, c::Int, p::Int,
        δ::RegVec3, xc_old::RegVec3, xc_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    interacting(s.interaction) || return 0.0
    L = s.L
    M = s.M
    τ = s.τ
    U = s.interaction
    r = s.r
    jc = centre_slice(s)
    @inbounds rp = s.radius[p] # bounds: p ∈ 1:N under the System shape invariant
    nc = grid.ncells
    r_pad = grid.r_cut * (1.0 + 1.0e-9)
    r_cut2 = grid.r_cut2
    dy_range = D >= 2 ? (-1:1) : (0:0)
    dz_range = D == 3 ? (-1:1) : (0:0)
    acc = 0.0
    # bounds: nidx ∈ 1:nc_wl^D, q ∈ 0:N, j ∈ 1:M under the System shape invariant
    @inbounds for dz in dz_range
        nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
        for dy in dy_range
            ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
            for dx in -1:1
                nx = wrap_cell(cell.cx + dx, nc)
                nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                q = Int(wl_head[nidx, c])
                while q != 0
                    if q != p
                        qc = cb_load_vec(r, jc, q, Val(D))
                        bound = r_pad + rp + s.radius[q]
                        bound2 = bound * bound
                        if cb_reg_sqdist(xc_old, qc, L, Val(D)) <= bound2 ||
                                cb_reg_sqdist(xc_new, qc, L, Val(D)) <= bound2
                            if has_bead_terms(U)
                                for j in 1:M
                                    pj = cb_load_vec(r, j, p, Val(D))
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    pj_new = RegVec3(
                                        wrap(pj.x1 + δ.x1, L),
                                        D >= 2 ? wrap(pj.x2 + δ.x2, L) : 0.0,
                                        D == 3 ? wrap(pj.x3 + δ.x3, L) : 0.0,
                                        D,
                                    )
                                    rr_old = cb_reg_sqdist(pj, qj, L, Val(D))
                                    rr_new = cb_reg_sqdist(pj_new, qj, L, Val(D))
                                    if rr_old <= r_cut2 || rr_new <= r_cut2
                                        g_new = bead_term(U, rr_new)
                                        g_new == Inf && return -Inf
                                        g_old = bead_term(U, rr_old)
                                        acc -= τ * (g_new - g_old)
                                    end
                                end
                            else
                                for j in 1:M
                                    j_next = j == M ? 1 : j + 1
                                    q_next = j == M ? s.next[q] : q
                                    pj = cb_load_vec(r, j, p, Val(D))
                                    pj_next = cb_load_vec(r, j_next, p, Val(D))
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    qj_next = cb_load_vec(r, j_next, q_next, Val(D))
                                    u_new = pair_link(s, pj, pj_next, qj, qj_next, j, δ)
                                    u_new == -Inf && return -Inf
                                    u_old = pair_link(s, pj, pj_next, qj, qj_next, j)
                                    acc += u_new - u_old
                                end
                            end
                        end
                    end
                    q = Int(wl_next[q, c])
                end
            end
        end
    end
    return acc
end

@inline function cb_update_wl_cell!(
        s::System, wl_head, wl_next, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int, step::Float64,
    ) where {D}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:nc_wl^D, c ∈ 1:R
    @inbounds p = Int(wl_head[cell_linear, c])
    p == 0 && return (0, 0)
    nc_wl = grid.ncells
    L = s.L
    halfL = 0.5 * L
    inv_cell = nc_wl / L
    M = s.M
    τ = s.τ
    r = s.r
    jc = centre_slice(s)
    cs = CellStream(stream, UInt32(cell_linear) | (UInt32(pass_idx) << 17), UInt32(c) | (UInt32(1) << 28))
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N, j ∈ 1:M, wl_next[p, c] ∈ 0:N
    @inbounds while p != 0
        if s.next[p] == p
            attempted += 1
            u1, cs = draw_uniform(cs)
            δ1 = step * (2.0 * u1 - 1.0)
            δ2 = 0.0
            δ3 = 0.0
            if D >= 2
                u2, cs = draw_uniform(cs)
                δ2 = step * (2.0 * u2 - 1.0)
            end
            if D == 3
                u3, cs = draw_uniform(cs)
                δ3 = step * (2.0 * u3 - 1.0)
            end
            xc_old = cb_load_vec(r, jc, p, Val(D))
            nx1 = wrap(xc_old.x1 + δ1, L)
            nx2 = D >= 2 ? wrap(xc_old.x2 + δ2, L) : 0.0
            nx3 = D == 3 ? wrap(xc_old.x3 + δ3, L) : 0.0
            if cb_in_cell(nx1, nx2, nx3, ξ, halfL, L, inv_cell, nc_wl, cell, Val(D))
                δ = RegVec3(δ1, δ2, δ3, D)
                xc_new = RegVec3(nx1, nx2, nx3, D)
                logratio = 0.0
                for j in 1:M
                    pj = cb_load_vec(r, j, p, Val(D))
                    pj_new = RegVec3(
                        wrap(pj.x1 + δ1, L),
                        D >= 2 ? wrap(pj.x2 + δ2, L) : 0.0,
                        D == 3 ? wrap(pj.x3 + δ3, L) : 0.0,
                        D,
                    )
                    logratio -= τ * (bead_potential(s, pj_new, j) - s.pot[j, p])
                end
                logratio += cb_wl_pair_delta(s, wl_head, wl_next, c, p, δ, xc_old, xc_new, cell, grid)
                acc, cs = draw_metropolis(cs, logratio)
                if acc
                    accepted += 1
                    for j in 1:M
                        pj = cb_load_vec(r, j, p, Val(D))
                        pj_new = RegVec3(
                            wrap(pj.x1 + δ1, L),
                            D >= 2 ? wrap(pj.x2 + δ2, L) : 0.0,
                            D == 3 ? wrap(pj.x3 + δ3, L) : 0.0,
                            D,
                        )
                        cb_store_vec!(r, j, p, pj_new, Val(D))
                        s.pot[j, p] = bead_potential(s, pj_new, j)
                    end
                end
            end
        end
        p = Int(wl_next[p, c])
    end
    return (attempted, accepted)
end

# ---------------------------------------------------------------------------------------------
# Checkerboard-parallel bosonic 2-particle permutation update (exact detailed balance).
#
# Acceptance formula (docs/derivations.md §29):
# Let m = permute_m ∈ 1:max(1, M - 1) and j0 = M - m + 1. On a shifted 2^d-color grid with
# cell width h = L / nc > r_cut and shift ξ ∈ [0, L)^d, let E(C) be the set of particles whose
# beads on slices j0..M all lie in cell C. For k = |E(C)| >= 2, draw a uniform ordered pair
# (p, q) of distinct particles from E(C) (with p' = next[p], q' = next[q]), swap next[p] <-> next[q],
# and for m >= 2 redraw the m - 1 interior beads j0 + 1 .. M of p (from r_{p, j0} to r_{q', 1})
# and q (from r_{q, j0} to r_{p', 1}) from exact m-link torus Levy bridges. Reject immediately
# if any proposed interior bead leaves cell C (symmetric boundary rejection; E(C) is invariant).
# Otherwise accept with
#     A(X -> X') = min(1, exp(
#         ln rho_0(a_p, b_q; m tau) + ln rho_0(a_q, b_p; m tau)
#       - ln rho_0(a_p, b_p; m tau) - ln rho_0(a_q, b_q; m tau)
#       - tau * Delta V_int + Delta U_pair)),
# where all 2m single-link kinetic propagators cancel identically and the proposal probability
# 1 / (k (k - 1)) is strictly symmetric.

@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{1})
    # bounds: col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds return RegVec3(perm_buf[1, col_idx, cell_in_col, c], 0.0, 0.0, 1)
end
@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{2})
    # bounds: col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds return RegVec3(perm_buf[1, col_idx, cell_in_col, c], perm_buf[2, col_idx, cell_in_col, c], 0.0, 2)
end
@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{3})
    # bounds: col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds return RegVec3(
        perm_buf[1, col_idx, cell_in_col, c],
        perm_buf[2, col_idx, cell_in_col, c],
        perm_buf[3, col_idx, cell_in_col, c],
        3,
    )
end

@inline function cb_perm_eligible(
        r, p::Int, j0::Int, M::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        halfL::Float64, L::Float64, inv_cell::Float64,
    ) where {D}
    nc = grid.ncells
    # bounds: p ∈ 1:N, j ∈ (j0+1):M ⊆ 1:M under the System shape invariant
    @inbounds for j in (j0 + 1):M
        x1 = r[1, j, p]
        x2 = D >= 2 ? r[2, j, p] : 0.0
        x3 = D == 3 ? r[3, j, p] : 0.0
        cb_in_cell(x1, x2, x3, ξ, halfL, L, inv_cell, nc, cell, Val(D)) || return false
    end
    return true
end

@inline function cb_propose_perm_bridge!(
        perm_buf, slot_offset::Int, cell_in_col::Int, c::Int,
        s::System, a::RegVec3, b::RegVec3, m::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        cs::CellStream,
    ) where {D}
    L = s.L
    halfL = 0.5 * L
    nc = grid.ncells
    inv_cell = nc / L
    τ = s.τ
    λ = s.λ
    c_img = 1.0 / (4.0 * λ * τ * m)
    Δ1 = min_image(b.x1 - a.x1, L)
    k1, cs = draw_image(cs, Δ1, L, c_img)
    end1 = a.x1 + Δ1 + L * k1
    cur1 = a.x1
    end2 = 0.0
    cur2 = 0.0
    if D >= 2
        Δ2 = min_image(b.x2 - a.x2, L)
        k2, cs = draw_image(cs, Δ2, L, c_img)
        end2 = a.x2 + Δ2 + L * k2
        cur2 = a.x2
    end
    end3 = 0.0
    cur3 = 0.0
    if D == 3
        Δ3 = min_image(b.x3 - a.x3, L)
        k3, cs = draw_image(cs, Δ3, L, c_img)
        end3 = a.x3 + Δ3 + L * k3
        cur3 = a.x3
    end
    # bounds: slot_offset + i ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds for i in 1:(m - 1)
        K = m - i + 1
        α = (K - 1) / K
        σ = sqrt(2.0 * λ * τ * α)
        z1, cs = draw_normal(cs)
        cur1 = α * cur1 + (1.0 - α) * end1 + σ * z1
        w1 = wrap(cur1, L)
        cb_cell_coord(w1, ξ[1], halfL, L, inv_cell, nc) == cell.cx || return false, cs
        w2 = 0.0
        if D >= 2
            z2, cs = draw_normal(cs)
            cur2 = α * cur2 + (1.0 - α) * end2 + σ * z2
            w2 = wrap(cur2, L)
            cb_cell_coord(w2, ξ[2], halfL, L, inv_cell, nc) == cell.cy || return false, cs
        end
        w3 = 0.0
        if D == 3
            z3, cs = draw_normal(cs)
            cur3 = α * cur3 + (1.0 - α) * end3 + σ * z3
            w3 = wrap(cur3, L)
            cb_cell_coord(w3, ξ[3], halfL, L, inv_cell, nc) == cell.cz || return false, cs
        end
        col_idx = slot_offset + i
        perm_buf[1, col_idx, cell_in_col, c] = w1
        perm_buf[2, col_idx, cell_in_col, c] = w2
        perm_buf[3, col_idx, cell_in_col, c] = w3
    end
    return true, cs
end

@inline function cb_permute_pair_delta(
        s::System, head, next, perm_buf, cell_in_col::Int, c::Int,
        p::Int, q::Int, bp::RegVec3, bq::RegVec3, j0::Int, m::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    U = s.interaction
    interacting(U) || return 0.0
    is_prim = has_bead_terms(U)
    is_prim && m == 1 && return 0.0
    L = s.L
    M = s.M
    τ = s.τ
    r = s.r
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    dy_range = D >= 2 ? (-1:1) : (0:0)
    dz_range = D == 3 ? (-1:1) : (0:0)
    m1 = m - 1
    logratio = 0.0
    # bounds: j, j_next ∈ 1:M, nidx ∈ 1:nc^D by wrap_cell, w, w_next ∈ 0:N,
    # perm_buf columns ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds if is_prim
        for i in 1:m1
            j = j0 + i
            xp_old = cb_load_vec(r, j, p, Val(D))
            xq_old = cb_load_vec(r, j, q, Val(D))
            xp_new = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
            xq_new = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
            rr_old = cb_reg_sqdist(xp_old, xq_old, L, Val(D))
            rr_new = cb_reg_sqdist(xp_new, xq_new, L, Val(D))
            if rr_old <= r_cut2 || rr_new <= r_cut2
                g_new = bead_term(U, rr_new)
                g_new == Inf && return -Inf
                logratio -= τ * (g_new - bead_term(U, rr_old))
            end
            for dz in dz_range
                nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
                for dy in dy_range
                    ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
                    for dx in -1:1
                        nx = wrap_cell(cell.cx + dx, nc)
                        nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                        w = Int(head[nidx, j, c])
                        while w != 0
                            if w != p && w != q
                                xw = cb_load_vec(r, j, w, Val(D))
                                rr_po = cb_reg_sqdist(xp_old, xw, L, Val(D))
                                rr_pnew = cb_reg_sqdist(xp_new, xw, L, Val(D))
                                if rr_po <= r_cut2 || rr_pnew <= r_cut2
                                    g_new = bead_term(U, rr_pnew)
                                    g_new == Inf && return -Inf
                                    logratio -= τ * (g_new - bead_term(U, rr_po))
                                end
                                rr_qo = cb_reg_sqdist(xq_old, xw, L, Val(D))
                                rr_qn = cb_reg_sqdist(xq_new, xw, L, Val(D))
                                if rr_qo <= r_cut2 || rr_qn <= r_cut2
                                    g_new = bead_term(U, rr_qn)
                                    g_new == Inf && return -Inf
                                    logratio -= τ * (g_new - bead_term(U, rr_qo))
                                end
                            end
                            w = Int(next[w, j, c])
                        end
                    end
                end
            end
        end
    else
        for i in 0:m1
            j = j0 + i
            j_next = j == M ? 1 : j + 1
            xp_old = cb_load_vec(r, j, p, Val(D))
            xq_old = cb_load_vec(r, j, q, Val(D))
            xp_new = i == 0 ? xp_old : cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
            xq_new = i == 0 ? xq_old : cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
            if j == M
                xp_n_old = bp
                xq_n_old = bq
                xp_n_new = bq
                xq_n_new = bp
            else
                xp_n_old = cb_load_vec(r, j_next, p, Val(D))
                xq_n_old = cb_load_vec(r, j_next, q, Val(D))
                xp_n_new = cb_load_perm_vec(perm_buf, i + 1, cell_in_col, c, Val(D))
                xq_n_new = cb_load_perm_vec(perm_buf, m1 + i + 1, cell_in_col, c, Val(D))
            end
            u_mut_new = pair_link(s, xp_new, xp_n_new, xq_new, xq_n_new, j)
            u_mut_new == -Inf && return -Inf
            u_mut_old = pair_link(s, xp_old, xp_n_old, xq_old, xq_n_old, j)
            logratio += u_mut_new - u_mut_old
            for dz in dz_range
                nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
                for dy in dy_range
                    ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
                    for dx in -1:1
                        nx = wrap_cell(cell.cx + dx, nc)
                        nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                        w = Int(head[nidx, j, c])
                        while w != 0
                            if w != p && w != q
                                xw = cb_load_vec(r, j, w, Val(D))
                                rr_po = cb_reg_sqdist(xp_old, xw, L, Val(D))
                                rr_pnew = cb_reg_sqdist(xp_new, xw, L, Val(D))
                                rr_qo = cb_reg_sqdist(xq_old, xw, L, Val(D))
                                rr_qn = cb_reg_sqdist(xq_new, xw, L, Val(D))
                                hit_p = rr_po <= r_cut2 || rr_pnew <= r_cut2
                                hit_q = rr_qo <= r_cut2 || rr_qn <= r_cut2
                                if hit_p || hit_q
                                    w_next = j == M ? s.next[w] : w
                                    xw_next = cb_load_vec(r, j_next, w_next, Val(D))
                                    if hit_p
                                        u_new = pair_link(s, xp_new, xp_n_new, xw, xw_next, j)
                                        u_new == -Inf && return -Inf
                                        u_old = pair_link(s, xp_old, xp_n_old, xw, xw_next, j)
                                        logratio += u_new - u_old
                                    end
                                    if hit_q
                                        u_new = pair_link(s, xq_new, xq_n_new, xw, xw_next, j)
                                        u_new == -Inf && return -Inf
                                        u_old = pair_link(s, xq_old, xq_n_old, xw, xw_next, j)
                                        logratio += u_new - u_old
                                    end
                                end
                            end
                            w = Int(next[w, j, c])
                        end
                    end
                end
            end
        end
    end
    return logratio
end

@inline function cb_update_permute_cell!(
        s::System, head, next, perm_buf, perm_pot, cell_in_col::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, m::Int, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int,
    ) where {D}
    M = s.M
    j0 = M - m + 1
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:nc^D, j0 ∈ 1:M, c ∈ 1:R
    @inbounds first_p = Int(head[cell_linear, j0, c])
    first_p == 0 && return (0, 0)
    nc = grid.ncells
    L = s.L
    halfL = 0.5 * L
    inv_cell = nc / L
    r = s.r
    # Count eligible particles in cell_linear on slices j0..M.
    k = 0
    cur = first_p
    # bounds: cur ∈ 0:N
    @inbounds while cur != 0
        if m == 1 || cb_perm_eligible(r, cur, j0, M, cell, grid, ξ, halfL, L, inv_cell)
            k += 1
        end
        cur = Int(next[cur, j0, c])
    end
    k < 2 && return (0, 0)
    τ = s.τ
    t = m * τ
    m1 = m - 1
    cs = CellStream(stream, UInt32(cell_linear) | (UInt32(pass_idx) << 17), UInt32(c) | (UInt32(3) << 28))
    accepted = 0
    # bounds: p, q, p_next, q_next ∈ 1:N, j ∈ j0:M ⊆ 1:M, perm_buf/perm_pot sized for m1
    @inbounds for _ in 1:k
        u1, cs = draw_uniform(cs)
        i1 = clamp(floor(Int, u1 * k) + 1, 1, k)
        u2, cs = draw_uniform(cs)
        i2 = clamp(floor(Int, u2 * (k - 1)) + 1, 1, k - 1)
        i2 >= i1 && (i2 += 1)
        p = 0
        q = 0
        seen = 0
        cur = first_p
        while cur != 0
            if m == 1 || cb_perm_eligible(r, cur, j0, M, cell, grid, ξ, halfL, L, inv_cell)
                seen += 1
                seen == i1 && (p = cur)
                seen == i2 && (q = cur)
                p != 0 && q != 0 && break
            end
            cur = Int(next[cur, j0, c])
        end
        p_next = s.next[p]
        q_next = s.next[q]
        ap = cb_load_vec(r, j0, p, Val(D))
        aq = cb_load_vec(r, j0, q, Val(D))
        bp = cb_load_vec(r, 1, p_next, Val(D))
        bq = cb_load_vec(r, 1, q_next, Val(D))
        in_cell = true
        if m >= 2
            in_cell, cs = cb_propose_perm_bridge!(
                perm_buf, 0, cell_in_col, c, s, ap, bq, m,
                cell, grid, ξ, cs,
            )
            if in_cell
                in_cell, cs = cb_propose_perm_bridge!(
                    perm_buf, m1, cell_in_col, c, s, aq, bp, m,
                    cell, grid, ξ, cs,
                )
            end
        end
        if in_cell
            logratio = free_log_propagator(s, ap, bq, t) + free_log_propagator(s, aq, bp, t) -
                free_log_propagator(s, ap, bp, t) - free_log_propagator(s, aq, bq, t)
            if m >= 2
                for i in 1:m1
                    j = j0 + i
                    xp_new = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
                    xq_new = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
                    vp = bead_potential(s, xp_new, j)
                    vq = bead_potential(s, xq_new, j)
                    perm_pot[i, cell_in_col, c] = vp
                    perm_pot[m1 + i, cell_in_col, c] = vq
                    logratio -= τ * ((vp - s.pot[j, p]) + (vq - s.pot[j, q]))
                end
            end
            logratio += cb_permute_pair_delta(
                s, head, next, perm_buf, cell_in_col, c, p, q, bp, bq, j0, m,
                cell, grid,
            )
            acc, cs = draw_metropolis(cs, logratio)
            if acc
                accepted += 1
                s.next[p] = q_next
                s.next[q] = p_next
                s.prev[q_next] = p
                s.prev[p_next] = q
                if m >= 2
                    for i in 1:m1
                        j = j0 + i
                        cb_store_vec!(r, j, p, cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D)), Val(D))
                        cb_store_vec!(r, j, q, cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D)), Val(D))
                        s.pot[j, p] = perm_pot[i, cell_in_col, c]
                        s.pot[j, q] = perm_pot[m1 + i, cell_in_col, c]
                    end
                end
            end
        end
    end
    # the k proposals of the cell are its attempts, a bridge that leaves the cell a rejected one
    return (k, accepted)
end

# ---------------------------------------------------------------------------------------------
# Parallel O(N M) observables for CheckerboardEx:
# ThermodynamicEnergy, WindingNumber / WindingSuperfluidFraction, CentroidVirialEnergy, PairCorrelation.

@inline function cb_winding_particle(s::System, p::Int, ::Val{D}) where {D}
    L = s.L
    M = s.M
    r = s.r
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    reach = 0.0
    # bounds: p, p_next ∈ 1:N, j, j_next ∈ 1:M under the System shape invariant
    @inbounds for j in 1:M
        p_next = j == M ? s.next[p] : p
        j_next = j == M ? 1 : j + 1
        Δ1 = min_image(r[1, j_next, p_next] - r[1, j, p], L)
        s1 += Δ1
        a1 = abs(Δ1)
        reach = ifelse(a1 > reach, a1, reach)
        if D >= 2
            Δ2 = min_image(r[2, j_next, p_next] - r[2, j, p], L)
            s2 += Δ2
            a2 = abs(Δ2)
            reach = ifelse(a2 > reach, a2, reach)
        end
        if D == 3
            Δ3 = min_image(r[3, j_next, p_next] - r[3, j, p], L)
            s3 += Δ3
            a3 = abs(Δ3)
            reach = ifelse(a3 > reach, a3, reach)
        end
    end
    return s1, s2, s3, reach
end

function cb_winding_sum(s::System, ::Val{D}) where {D}
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    reach = 0.0
    for p in 1:nparticles(s)
        p1, p2, p3, rk = cb_winding_particle(s, p, Val(D))
        s1 += p1
        s2 += p2
        s3 += p3
        reach = ifelse(rk > reach, rk, reach)
    end
    return s1, s2, s3, reach
end

@inline function cb_finish_winding!(o, s::System, s1::Float64, s2::Float64, s3::Float64, reach::Float64, ::Val{D}) where {D}
    # bounds: o.total has length D
    @inbounds begin
        o.total[1] = s1
        D >= 2 && (o.total[2] = s2)
        D == 3 && (o.total[3] = s3)
    end
    record_winding!(o, s, reach)
    return nothing
end

@inline function cb_cv_cell!(
        cv_pot, s::System, o::CentroidVirialEnergy, head, next,
        j::Int, c::Int, cell::CheckerboardCell, grid::CheckerboardGrid{D},
        g_buf::AbstractVector{Float64},
    ) where {D}
    cell_linear = cell.linear
    L = s.L
    M = s.M
    τ = s.τ
    λ = s.λ
    invL = inv(L)
    U = s.interaction
    r = s.r
    delta = o.delta
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    dy_range = D >= 2 ? (-1:1) : (0:0)
    dz_range = D == 3 ? (-1:1) : (0:0)
    has_ext = !(s.potential isa NoPotential)
    is_inter = interacting(U)
    total = 0.0
    # bounds: cell_linear, nidx ∈ 1:nc^D, j ∈ 1:M, p, q ∈ 1:N, g_buf has length D
    @inbounds begin
        p = Int(head[cell_linear, j, c])
        while p != 0
            if has_ext
                v = potential_and_gradient!(g_buf, s.potential, view(r, :, j, p))
                dg = delta[1, j, p] * g_buf[1]
                D >= 2 && (dg += delta[2, j, p] * g_buf[2])
                D == 3 && (dg += delta[3, j, p] * g_buf[3])
                total += v + 0.5 * dg
            end
            if is_inter
                pj = cb_load_vec(r, j, p, Val(D))
                for dz in dz_range
                    nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
                    for dy in dy_range
                        ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
                        for dx in -1:1
                            nx = wrap_cell(cell.cx + dx, nc)
                            nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                            q = Int(head[nidx, j, c])
                            while q != 0
                                if q > p
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    if cb_reg_sqdist(pj, qj, L, Val(D)) <= r_cut2
                                        total += centroid_pair_virial(U, r, s.next, delta, p, q, j, M, D, L, invL, τ, λ, 1.0)
                                    end
                                end
                                q = Int(next[q, j, c])
                            end
                        end
                    end
                end
            end
            p = Int(next[p, j, c])
        end
        cv_pot[cell_linear, j, c] = total
    end
    return nothing
end

@inline function cb_gr_span(rmax::Float64, L::Float64, nc::Int)
    k_span = floor(Int, rmax * (1.0 + 1.0e-9) * (nc / L)) + 1
    full_box = 2 * k_span + 1 >= nc
    return k_span, full_box
end

Base.@propagate_inbounds @inline function cb_itcf_phase(r, j::Int, p::Int, n1::Int, n2::Int, n3::Int, ::Val{1})
    return Float64(n1) * r[1, j, p]
end
Base.@propagate_inbounds @inline function cb_itcf_phase(r, j::Int, p::Int, n1::Int, n2::Int, n3::Int, ::Val{2})
    return Float64(n1) * r[1, j, p] + Float64(n2) * r[2, j, p]
end
Base.@propagate_inbounds @inline function cb_itcf_phase(r, j::Int, p::Int, n1::Int, n2::Int, n3::Int, ::Val{3})
    return (Float64(n1) * r[1, j, p] + Float64(n2) * r[2, j, p]) + Float64(n3) * r[3, j, p]
end

# The attempts and acceptances `att`, `acc` of the cells of replica `c` join those of the sweeps
# before; once `CB_TUNE_WINDOW` attempts are in, the step of the replica is tuned by `tuned_step`.
# The host loop and the device kernel sum over the cells in their own way and close the window
# here.
Base.@propagate_inbounds @inline function cb_close_window!(cb, c::Int, att::Int, acc::Int, step_min::Float64, step_max::Float64)
    total_att = cb.wl_attempted[c] + att
    total_acc = cb.wl_accepted[c] + acc
    if total_att >= CB_TUNE_WINDOW
        cb.step[c] = tuned_step(cb.step[c], total_acc / total_att, step_min, step_max)
        cb.wl_attempted[c] = 0
        cb.wl_accepted[c] = 0
    else
        cb.wl_attempted[c] = total_att
        cb.wl_accepted[c] = total_acc
    end
    return nothing
end

# The attempts `att` and acceptances `acc` of the cell `i` of a launch of the pass `k` (see `CheckerboardState`) of
# replica `c`. The cells of one launch are distinct, so no two work-items add to one entry.
Base.@propagate_inbounds @inline function cb_count!(counts, i::Int, k::Int, c::Int, att::Int, acc::Int)
    counts[1, i, k, c] += att
    counts[2, i, k, c] += acc
    return nothing
end

# The attempts and acceptances of replica `c` in the pass `k`, summed over the cells.
function cb_count_sum(counts::AbstractArray{Int, 4}, k::Int, c::Int)
    att, acc = 0, 0
    for i in axes(counts, 2)
        att += counts[1, i, k, c]
        acc += counts[2, i, k, c]
    end
    return (att, acc)
end

# The counts of the passes of replica `c` added to its moves (see `CheckerboardEx`): the bead pass to `Reshape`,
# the worldline passes to `Displace` and the permutation passes to `Permute`.
function cb_record_attempts!(moves::Tuple, cb::CheckerboardState, c::Int)
    counts = (
        bead = cb_count_sum(cb.counts, 1, c),
        worldline = cb_count_sum(cb.counts, 2, c),
        permute = cb_count_sum(cb.counts, 3, c),
    )
    foreach(m -> cb_record_attempts!(m, counts), moves)
    return nothing
end
cb_record_attempts!(m::Reshape, counts::NamedTuple) = add_attempts!(m.stats, counts.bead...)
cb_record_attempts!(m::Displace, counts::NamedTuple) = add_attempts!(m.stats, counts.worldline...)
cb_record_attempts!(m::Permute, counts::NamedTuple) = add_attempts!(m.stats, counts.permute...)

function cb_tune_step_host!(cb::CheckerboardState, ncells_active::Int, step_min::Float64, step_max::Float64, R::Int)
    # bounds: i ∈ 1:ncells_active ≤ size(cb.tune_att, 1), c ∈ 1:R
    @inbounds for c in 1:R
        att = 0
        acc = 0
        for i in 1:ncells_active
            att += Int(cb.tune_att[i, c])
            acc += Int(cb.tune_acc[i, c])
            cb.tune_att[i, c] = Int32(0)
            cb.tune_acc[i, c] = Int32(0)
        end
        # bounds: c ∈ 1:R on cb.wl_attempted, cb.wl_accepted, cb.step
        cb_close_window!(cb, c, att, acc, step_min, step_max)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Parallel O(N M) ThermodynamicEnergy accumulation using the per-slice checkerboard cell list.

@inline function cb_energy_cell!(
        e_kin, e_pot, e_pair, e_reach, s::System, head, next,
        j::Int, c::Int, cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    cell_linear = cell.linear
    L = s.L
    M = s.M
    τ = s.τ
    λ = s.λ
    U = s.interaction
    r = s.r
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    dy_range = D >= 2 ? (-1:1) : (0:0)
    dz_range = D == 3 ? (-1:1) : (0:0)
    j_next = j == M ? 1 : j + 1
    is_inter = interacting(U)
    kin = 0.0
    pot = 0.0
    pair = 0.0
    reach = 0.0
    # bounds: cell_linear, nidx ∈ 1:nc^D, j/j_next ∈ 1:M, p/q ∈ 1:N under the System shape invariant
    @inbounds begin
        p = Int(head[cell_linear, j, c])
        while p != 0
            p_next = j == M ? s.next[p] : p
            pj = cb_load_vec(r, j, p, Val(D))
            pj_next = cb_load_vec(r, j_next, p_next, Val(D))
            rr_link, far = squared_distance_and_reach(pj_next, pj, L)
            kin += rr_link
            reach = ifelse(far > reach, far, reach)
            pot += s.pot[j, p]
            if is_inter
                for dz in dz_range
                    nz = D == 3 ? wrap_cell(cell.cz + dz, nc) : 0
                    for dy in dy_range
                        ny = D >= 2 ? wrap_cell(cell.cy + dy, nc) : 0
                        for dx in -1:1
                            nx = wrap_cell(cell.cx + dx, nc)
                            nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                            q = Int(head[nidx, j, c])
                            while q != 0
                                if q > p
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    rr = cb_reg_sqdist(pj, qj, L, Val(D))
                                    if rr <= r_cut2
                                        if has_bead_terms(U)
                                            pair -= bead_term(U, rr)
                                        else
                                            q_next = j == M ? s.next[q] : q
                                            qj_next = cb_load_vec(r, j_next, q_next, Val(D))
                                            link = link_geometry(U, pj, pj_next, qj, qj_next, NoShift(), L)
                                            # An exact term reads the link, which lies inside its range only when the pair
                                            # is inside it at bead j. A pair-potential term reads its two ends alone,
                                            # -τ/2 (U(r) + U(r′)), and is counted at bead j, -U(r_j), the end the cell search
                                            # holds: read at both ends, a link of a pair beyond the cutoff at j and inside
                                            # it at j + 1 would lose its half at j + 1.
                                            pair += sum_terms(U) do t
                                                is_exact_propagator(t) ? pair_action_derivative(t, term_link(t, link)..., τ, λ) :
                                                    pair_action_derivative(t, rr, rr, 0.0, τ, λ)
                                            end
                                        end
                                    end
                                end
                                q = Int(next[q, j, c])
                            end
                        end
                    end
                end
            end
            p = Int(next[p, j, c])
        end
        e_kin[cell_linear, j, c] = kin
        e_pot[cell_linear, j, c] = pot
        e_pair[cell_linear, j, c] = pair
        e_reach[cell_linear, j, c] = reach
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Shared helpers for time-slice grouping, grid shifts, and whole-worldline grid sizing.

# Partition 1:M into non-adjacent time-slice groups (2 groups for even M, 3 for odd M).
@inline function cb_slice_group_count(M::Int)
    return iseven(M) ? 2 : 3
end

@inline function cb_slice_group_len(M::Int, g::Int)
    if iseven(M)
        return M >> 1
    end
    g == 1 && return (M - 1) >> 1
    g == 2 && return (M - 1) >> 1
    return 1
end

@inline function cb_slice_in_group(M::Int, g::Int, k::Int)
    if iseven(M)
        return g == 1 ? 2 * k : 2 * k - 1
    end
    g == 1 && return 2 * k
    g == 2 && return 2 * k - 1
    return M
end

@inline function cb_shift_vec(stream::SweepStream, pass_tag::Int, c::Int, L::Float64)
    cs = CellStream(stream, UInt32(pass_tag), UInt32(c) | (UInt32(2) << 28))
    u1, cs = draw_uniform(cs)
    u2, cs = draw_uniform(cs)
    u3, _ = draw_uniform(cs)
    return (u1 * L, u2 * L, u3 * L)
end

@inline function cb_draw_shifts!(shifts, stream::SweepStream, pass_tag::Int, L::Float64, R::Int)
    # bounds: shifts has size (3, R)
    @inbounds for c in 1:R
        s1, s2, s3 = cb_shift_vec(stream, pass_tag, c, L)
        shifts[1, c] = s1
        shifts[2, c] = s2
        shifts[3, c] = s3
    end
    return nothing
end

@inline function cb_wl_ncells(L::Float64, r_cut::Float64, max_rad::Float64, nc_max::Int)
    h_min = (r_cut + 2.0 * max_rad) * (1.0 + 1.0e-9)
    h_min <= 0.0 && return nc_max
    nc = 2 * floor(Int, L / (2.0 * h_min))
    return nc < 4 ? 0 : min(nc, nc_max)
end

# ---------------------------------------------------------------------------------------------
# HostLoop implementation of CheckerboardEx.

function cb_build_slice_cells_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    M = b.setup.M
    L = b.setup.L
    halfL = 0.5 * L
    nc = cb.ncells
    inv_cell = nc / L
    fill!(cb.head, Int32(0))
    for c in 1:R
        s = chain(b, c)
        N = nparticles(s)
        # bounds: shifts has size (3, R), head/next have size (nc^D, M, R) and (N, M, R)
        @inbounds begin
            ξ1, ξ2, ξ3 = cb.shifts[1, c], cb.shifts[2, c], cb.shifts[3, c]
            for j in 1:M
                for p in 1:N
                    cx = cb_cell_coord(s.r[1, j, p], ξ1, halfL, L, inv_cell, nc)
                    cy = D >= 2 ? cb_cell_coord(s.r[2, j, p], ξ2, halfL, L, inv_cell, nc) : 0
                    cz = D == 3 ? cb_cell_coord(s.r[3, j, p], ξ3, halfL, L, inv_cell, nc) : 0
                    idx = cb_linear_cell(cx, cy, cz, nc, Val(D))
                    cb.next[p, j, c] = cb.head[idx, j, c]
                    cb.head[idx, j, c] = Int32(p)
                end
            end
        end
    end
    return nothing
end

function cb_build_wl_cells_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    L = b.setup.L
    halfL = 0.5 * L
    nc_max = cb.ncells
    for c in 1:R
        @inbounds max_rad = cb.max_radius[c] # bounds: c ∈ 1:R on cb.max_radius
        nc_wl = cb_wl_ncells(L, cb.r_cut, max_rad, nc_max)
        nc_wl < 4 && continue
        inv_cell = nc_wl / L
        ntotal = nc_wl^D
        s = chain(b, c)
        N = nparticles(s)
        jc = centre_slice(s)
        # bounds: ntotal <= size(wl_head, 1), p ∈ 1:N
        @inbounds begin
            for i in 1:ntotal
                cb.wl_head[i, c] = Int32(0)
            end
            ξ1, ξ2, ξ3 = cb.shifts[1, c], cb.shifts[2, c], cb.shifts[3, c]
            for p in 1:N
                cx = cb_cell_coord(s.r[1, jc, p], ξ1, halfL, L, inv_cell, nc_wl)
                cy = D >= 2 ? cb_cell_coord(s.r[2, jc, p], ξ2, halfL, L, inv_cell, nc_wl) : 0
                cz = D == 3 ? cb_cell_coord(s.r[3, jc, p], ξ3, halfL, L, inv_cell, nc_wl) : 0
                idx = cb_linear_cell(cx, cy, cz, nc_wl, Val(D))
                cb.wl_next[p, c] = cb.wl_head[idx, c]
                cb.wl_head[idx, c] = Int32(p)
            end
        end
    end
    return nothing
end

function cb_observe_host_one!(
        o::ThermodynamicEnergy, s::System, cb::CheckerboardState, c::Int, ::Val{D}, ::Int,
    ) where {D}
    M = s.M
    grid = CheckerboardGrid{D}(cb)
    nc = grid.ncells
    ntotal = nc^D
    # Use the exact same cell-based energy evaluation as the GPU kernel.
    kin, pot, pair, reach = 0.0, 0.0, 0.0, 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, nc, Val(D))
            cb_energy_cell!(cb.e_kin, cb.e_pot, cb.e_pair, cb.e_reach, s, cb.head, cb.next, j, c, cell, grid)
            # bounds: cell_linear ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R
            @inbounds begin
                kin += cb.e_kin[cell_linear, j, c]
                pot += cb.e_pot[cell_linear, j, c]
                pair += cb.e_pair[cell_linear, j, c]
                rk = cb.e_reach[cell_linear, j, c]
                reach = ifelse(rk > reach, rk, reach)
            end
        end
    end
    push!(o.acc, assemble_thermodynamic_energy(s, kin, pot, pair, reach))
    return nothing
end

function cb_observe_winding_host!(o, s::System, ::Val{D}) where {D}
    s1, s2, s3, reach = cb_winding_sum(s, Val(D))
    cb_finish_winding!(o, s, s1, s2, s3, reach, Val(D))
    return nothing
end

cb_observe_host_one!(o::WindingNumber, s::System, ::CheckerboardState, ::Int, ::Val{D}, ::Int) where {D} =
    cb_observe_winding_host!(o, s, Val(D))

cb_observe_host_one!(o::WindingSuperfluidFraction{GlobalWinding}, s::System, ::CheckerboardState, ::Int, ::Val{D}, ::Int) where {D} =
    cb_observe_winding_host!(o, s, Val(D))

function cb_observe_host_one!(
        o::CentroidVirialEnergy, s::System, cb::CheckerboardState, c::Int, ::Val{D}, ::Int,
    ) where {D}
    M = s.M
    N = nparticles(s)
    grid = CheckerboardGrid{D}(cb)
    nc = grid.ncells
    ntotal = nc^D
    kin = centroid_cycle_kinetic!(o, s)
    pot = 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, nc, Val(D))
            cb_cv_cell!(cb.cv_pot, s, o, cb.head, cb.next, j, c, cell, grid, s.work.gradient)
            # bounds: cell_linear ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R
            @inbounds pot += cb.cv_pot[cell_linear, j, c]
        end
    end
    push!(o.acc, N == 0 ? 0.0 : kin + pot / M)
    return nothing
end

# Any other observable is observed as on every executor, with the observer stream of its position `p` (`sample!`).
cb_observe_host_one!(o, s::System, ::CheckerboardState, ::Int, ::Val, p::Int) = sample!(o, s, p)

cb_observe_host_tuple!(::Tuple{}, ::System, ::CheckerboardState, ::Int, ::Val{D}, ::Int) where {D} = nothing
function cb_observe_host_tuple!(obs::Tuple, s::System, cb::CheckerboardState, c::Int, ::Val{D}, p::Int) where {D}
    cb_observe_host_one!(first(obs), s, cb, c, Val(D), p)
    return cb_observe_host_tuple!(Base.tail(obs), s, cb, c, Val(D), p + 1)
end

function cb_observe_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    need_sys_cells = any(o -> !is_checkerboard_parallel(o) || o isa PairCorrelation, b.observables)
    for c in 1:R
        s = chain(b, c)
        need_sys_cells && cells_active(s) && refresh_bounds_and_cells!(s)
        cb_observe_host_tuple!(chain_observables(b, c), observing(s), cb, c, Val(D), 1)
        end_observation!(s.state)
    end
    return nothing
end

# One full checkerboard sweep (bead, worldline, and permutation passes plus optional observation)
# on `HostLoop`, shared by `Replicas` (`sweep_checkerboard_host!`) and `Tempering`.
function cb_sweep_step_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        sw::Int, key::NTuple{2, UInt32}, grid::CheckerboardGrid{D},
        step_min::Float64, step_max::Float64,
        every::Int, tune::Bool, observe::Bool, ::Val{D},
    ) where {D}
    R = nchains(b)
    M = b.setup.M
    L = b.setup.L
    nc = grid.ncells
    ncolors = cb.ncolors
    ncells_color = cb.ncells_color
    ngroups = cb_slice_group_count(M)
    stream = SweepStream(key, sw)
    cb_draw_shifts!(cb.shifts, stream, 0, L, R)
    cb_build_slice_cells_host!(b, cb, Val(D))
    rev = iseven(sw)
    for g in 1:ngroups
        glen = cb_slice_group_len(M, g)
        for ci in 0:(ncolors - 1)
            col = rev ? (ncolors - 1 - ci) : ci
            Threads.@threads for idx in 1:(R * glen * ncells_color)
                tmp = idx - 1
                cell_in_col = tmp % ncells_color + 1
                tmp ÷= ncells_color
                k_slice = tmp % glen + 1
                c = tmp ÷ glen + 1
                j = cb_slice_in_group(M, g, k_slice)
                cell = cb_color_cell(cell_in_col, col, nc, Val(D))
                # bounds: shifts has size (3, R)
                ξ = @inbounds cb_load_shift(cb.shifts, c)
                att, acc = cb_update_bead_cell!(chain(b, c), cb.head, cb.next, j, c, cell, grid, ξ, stream)
                # bounds: cell_in_col ∈ 1:ncells_color, k_slice ∈ 1:glen ⊆ 1:max(1, M >> 1), c ∈ 1:R, the shape of counts
                att > 0 && @inbounds cb_count!(cb.counts, cell_in_col + ncells_color * (k_slice - 1), 1, c, att, acc)
            end
        end
    end
    if executor.worldline_sweeps > 0
        for c in 1:R
            s = chain(b, c)
            jc = centre_slice(s)
            max_rad_c = 0.0
            # bounds: 1:nparticles(s) ⊆ 1:capacity(s), c ∈ 1:R on cb.max_radius
            @inbounds begin
                for p in 1:nparticles(s)
                    rp = max_distance(view(s.r, :, :, p), view(s.r, :, jc, p), s.L)
                    s.radius[p] = rp
                    max_rad_c = max(max_rad_c, rp)
                end
                cb.max_radius[c] = max_rad_c
            end
        end
        for wpass in 1:executor.worldline_sweeps
            cb_draw_shifts!(cb.shifts, stream, wpass, L, R)
            cb_build_wl_cells_host!(b, cb, Val(D))
            for ci in 0:(ncolors - 1)
                col = rev ? (ncolors - 1 - ci) : ci
                Threads.@threads for idx in 1:(R * ncells_color)
                    tmp = idx - 1
                    cell_in_col = tmp % ncells_color + 1
                    c = tmp ÷ ncells_color + 1
                    @inbounds max_rad = cb.max_radius[c] # bounds: c ∈ 1:R on cb.max_radius
                    nc_wl = cb_wl_ncells(L, cb.r_cut, max_rad, nc)
                    nc_wl < 4 && continue
                    ncells_wl_col = (nc_wl^D) ÷ ncolors
                    cell_in_col > ncells_wl_col && continue
                    wl_grid = CheckerboardGrid{D}(nc_wl, cb)
                    cell = cb_color_cell(cell_in_col, col, nc_wl, Val(D))
                    # bounds: shifts has size (3, R), step has length R
                    @inbounds begin
                        ξ = cb_load_shift(cb.shifts, c)
                        st = cb.step[c]
                    end
                    att, acc = cb_update_wl_cell!(
                        chain(b, c), cb.wl_head, cb.wl_next, c, cell, wl_grid, ξ, stream, wpass, st,
                    )
                    # bounds: cell_in_col ∈ 1:ncells_wl_col ⊆ 1:ncells_color, c ∈ 1:R, the shape of counts
                    att > 0 && @inbounds cb_count!(cb.counts, cell_in_col, 2, c, att, acc)
                    if tune
                        # bounds: cell_in_col ∈ 1:ncells_wl_col ≤ ncells_color, c ∈ 1:R; unique per launch
                        @inbounds begin
                            cb.tune_att[cell_in_col, c] += Int32(att)
                            cb.tune_acc[cell_in_col, c] += Int32(acc)
                        end
                    end
                end
            end
        end
        if tune
            cb_tune_step_host!(cb, ncells_color, step_min, step_max, R)
        end
    end
    if executor.permute_sweeps > 0
        pm = cb.permute_m
        for ppass in 1:executor.permute_sweeps
            cb_draw_shifts!(cb.shifts, stream, 1000 + ppass, L, R)
            cb_build_slice_cells_host!(b, cb, Val(D))
            for ci in 0:(ncolors - 1)
                col = rev ? (ncolors - 1 - ci) : ci
                Threads.@threads for idx in 1:(R * ncells_color)
                    tmp = idx - 1
                    cell_in_col = tmp % ncells_color + 1
                    c = tmp ÷ ncells_color + 1
                    cell = cb_color_cell(cell_in_col, col, nc, Val(D))
                    # bounds: shifts has size (3, R)
                    @inbounds ξ = cb_load_shift(cb.shifts, c)
                    att, acc = cb_update_permute_cell!(
                        chain(b, c), cb.head, cb.next, cb.perm_buf, cb.perm_pot,
                        cell_in_col, c, cell, grid, pm, ξ, stream, ppass,
                    )
                    # bounds: cell_in_col ∈ 1:ncells_color, c ∈ 1:R, the shape of counts
                    att > 0 && @inbounds cb_count!(cb.counts, cell_in_col, 3, c, att, acc)
                end
            end
        end
    end
    if observe && sw % every == 0
        # Rebuild slice cell list if worldline pass moved particles and no permute pass
        # rebuilt it afterward, so cell-based host observables use exact current assignments.
        if executor.permute_sweeps == 0 && executor.worldline_sweeps > 0 &&
                any(o -> o isa ThermodynamicEnergy || o isa CentroidVirialEnergy, b.observables)
            cb_build_slice_cells_host!(b, cb, Val(D))
        end
        cb_observe_host!(b, cb, Val(D))
    end
    return nothing
end

function sweep_checkerboard_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        steps::Int, every::Int, tune::Bool, observe::Bool, ::Val{D},
    ) where {D}
    L = b.setup.L
    grid = CheckerboardGrid{D}(cb)
    key = split64(b.key)
    step_max = 0.5 * L / grid.ncells
    step_min = 1.0e-3 * step_max
    for sw in 1:steps
        cb_sweep_step_host!(executor, b, cb, sw, key, grid, step_min, step_max, every, tune, observe, Val(D))
    end
    return nothing
end

function sweep_checkerboard!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        steps::Int, every::Int, tune::Bool, observe::Bool,
    )
    D = b.setup.dim
    if D == 2
        sweep_checkerboard_host!(executor, b, cb, steps, every, tune, observe, Val(2))
    elseif D == 3
        sweep_checkerboard_host!(executor, b, cb, steps, every, tune, observe, Val(3))
    else
        sweep_checkerboard_host!(executor, b, cb, steps, every, tune, observe, Val(1))
    end
    return nothing
end

sweep_checkerboard!(executor::CheckerboardEx, b::Chains, cb::CheckerboardState, steps::Int, every::Int, tune::Bool, observe::Bool) =
    throw(missing_extension(executor))

function run_checkerboard_batch!(r::Replicas, observables::Tuple, executor::CheckerboardEx, steps::Int, every::Int, tune::Bool)
    check_checkerboard(r, executor)
    s = first(r.systems)
    b_raw = build_chains(
        r.systems, r.moves, fill(observables, length(r)), KernelEx(HostLoop(); layout = executor.layout),
        s.β, s.τ, s.potential, s.interaction, s.action, s.ensemble;
        keep_pair_cache = false,
    )
    b_host = with_chains(b_raw, observables, r)
    cb_host = CheckerboardState(r, observables, executor)
    b_dev = to_device(executor, b_host)
    cb_dev = to_device(executor, cb_host)
    sweep_checkerboard!(executor, b_dev, cb_dev, steps, every, tune, !isempty(observables))
    h = to_host(executor, b_dev)
    cb_out = to_host(executor, cb_dev)
    for c in 1:length(r)
        dst = r.systems[c]
        src = chain(h, c)
        copy_configuration!(dst, src)
        set_observer_base!(dst.state, observer_base(src.state))
        set_observer_stop!(dst.state, observer_stop(src.state))
        writeback_cb_step!(r.moves[c], cb_out.step[c])
        cb_record_attempts!(r.moves[c], cb_out, c)
    end
    return h
end

thermalise_replicas!(r::Replicas, steps::Int, executor::CheckerboardEx) =
    (run_checkerboard_batch!(r, (), executor, steps, typemax(Int), true); nothing)

function measure_replicas!(r::Replicas, observables::Tuple, steps::Int, every::Int, executor::CheckerboardEx)
    h = run_checkerboard_batch!(r, observables, executor, steps, every, false)
    for c in 1:length(r)
        store_chains!(observables, chain_observables(h, c))
    end
    return nothing
end

measure_replicas!(r::Replicas, observables::NamedTuple, steps::Int, every::Int, executor::CheckerboardEx) =
    measure_replicas!(r, values(observables), steps, every, executor)

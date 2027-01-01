# Checkerboard spatial domain decomposition for large-N PIMC on CPU and GPU
# (Anderson et al., CPC 184, 1524 (2013); docs/derivations.md §28, §50).
#
# Each active axis d in 1:dim of the simulation cell is partitioned into an even number
# nc[d] >= 4 of cells of width h[d] > r_eff (periodic axes wrap across [-L_d/2, L_d/2);
# open axes use a clamped grid spanning [-half[d], half[d]] whose edge bins 0 and nc[d] - 1
# extend to -Inf and +Inf without wrapping), shifted by a uniform random origin per sweep.
# Cells are partitioned into 2^d disjoint colors by coordinate parity (c_1 mod 2, ..., c_d mod 2);
# cells of the same color are separated by at least one full cell width h[d] > r_eff, so beads
# in distinct cells of the same color cannot interact and are updated concurrently with zero
# data races. Any proposed position that leaves its current cell is immediately rejected,
# preserving exact detailed balance.

const CB_MAX_CELLS = 65_536
const CB_MAX_PASSES = 32_767
const CB_SHIFT_BEAD_TAG = UInt32(0)
const CB_SHIFT_WL_MASK = UInt32(0) << 16
const CB_SHIFT_PERM_MASK = UInt32(1) << 16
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
whole-worldline displacement checkerboard passes ([`Displace`](@ref), [`MultiTryDisplace`](@ref),
or [`EventChainDisplace`](@ref)), and optional checkerboard-parallel bosonic 2-particle
permutation passes.

- `backend`: [`HostLoop`](@ref) (CPU threads) or a KernelAbstractions backend
  (`CUDABackend()`, `ROCBackend()`, `oneAPIBackend()`, `KernelAbstractions.CPU()`).
- `layout`: [`ChainLast`](@ref) (default, optimal for small replica counts `R` and large `N`)
  or [`ChainFirst`](@ref).
- `ncells`: number of checkerboard cells per axis. `0` (default) chooses even per-axis counts
  `>= 4` with cell width exceeding `r_cut` capped near `N` total cells; an explicit value must
  be even, `>= 4`, and give cell width exceeding `r_cut` on every active axis.
- `worldline_sweeps`: number of whole-worldline displacement checkerboard passes per sweep
  (default `1`, set `0` to run single-bead checkerboard updates only).
- `permute_sweeps`: number of checkerboard-parallel bosonic 2-particle permutation passes per
  sweep (default `0`, set `>= 1` to sample bosonic exchange cycles and superfluid winding).
- `permute_slices`: number of links `m` in the closing permutation window (`0` = auto, choosing
  the largest `m ∈ 1:min(M - 1, 8)` with `sqrt(2 * λ * m * τ) <= 0.35 * min_cell_width`).

Supports [`Primitive`](@ref), [`TakahashiImada`](@ref), and [`Chin`](@ref) actions, both
[`Canonical`](@ref) and [`GrandCanonical`](@ref) ensembles, cubic, rectangular periodic, open,
and mixed [`Box`](@ref) cells in `1 <= dim <= 3`, and any isotropic finite-range interaction
(or [`NoInteraction`](@ref)). For fourth-order actions with coupled pair forces, the
force-squared term couples beads up to `2 * r_cut`, so the cell width on every axis must
exceed `2 * r_cut` (`L_d > 8 * r_cut` on periodic axes; `docs/derivations.md` §38, §50). Throws
an `ArgumentError` if any precondition is violated. Every observable runs: the energy and
winding over the cells of the checkerboard for every action (and the centroid virial, pair
correlation, and density ITCF under [`Primitive`](@ref)), the others through `observe!` on each
replica, and one that does not declare
[`kernel_observable`](@ref PathIntegralMonteCarlo.kernel_observable) on the host, which on a
device backend copies the whole batch to the host at every sample time.

The move tuple of every replica must hold a [`Reshape`](@ref) and exactly one worldline move
([`Displace`](@ref), [`MultiTryDisplace`](@ref), or [`EventChainDisplace`](@ref)), may hold
worm moves ([`OpenClose`](@ref), [`AdvanceRecede`](@ref), [`Swap`](@ref)), and must hold a
[`Permute`](@ref) when `permute_sweeps > 0` and no [`Permute`](@ref) when `permute_sweeps == 0`.
For `Displace` and `MultiTryDisplace`, the move's step is the initial step of the worldline
updates and is tuned during thermalisation; for `EventChainDisplace`, its `chain_length` is
fixed. Any other move, a missing `Reshape`, zero or multiple worldline moves, or `Permute`
against `permute_sweeps` is an `ArgumentError`.

The moves count what the passes attempt and accept ([`attempts`](@ref), [`acceptance_rate`](@ref)),
one proposal one attempt as on the other executors, and a proposal that leaves its cell is a rejected
attempt. The bead pass counts in `Reshape`: one attempt per present interior bead and sweep, the
regrowth of a single bead (a window of two links). The worldline passes count in the worldline move
(`Displace`, `MultiTryDisplace`, or `EventChainDisplace`): when worldlines fit four or more cells of
width above `r_cut + 2 * max_radius` (in `Sector.Z` without coupled forces, with at least one
1-cycle, and under `Primitive()` for `EventChainDisplace`), each pass runs cell-parallel updates on
1-cycles (rigid shifts for `Displace`, cell-restricted `K`-try shifts for `MultiTryDisplace`, and
cell-confined lifted event chains with same-cell 1-cycle lifting and cell-wall/frozen-neighbour
velocity reflection for `EventChainDisplace`; `docs/derivations.md` §41); otherwise (including
fourth-order `TakahashiImada` and `Chin` actions for `EventChainDisplace`, `docs/derivations.md` §40)
each chain runs `nparticles(s)` whole-cycle attempts of the worldline move per pass (skipped in
`Sector.G` for `EventChainDisplace`), so the worldline move acts whenever `worldline_sweeps > 0` and
`nparticles(s) > 0` (and in `Sector.Z` for `EventChainDisplace`).
The permutation passes count in `Permute`: one attempt per proposed exchange of an ordered pair, `k`
of them in a cell of `k >= 2` particles that can exchange. Worm moves (`OpenClose`, `AdvanceRecede`,
`Swap`) run per chain after the checkerboard passes and count in themselves. [`move_size`](@ref) of
`Displace` or `MultiTryDisplace` is the step of the worldline passes, tuned by [`thermalise!`](@ref)
and frozen by [`measure!`](@ref).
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
    0 <= ws <= CB_MAX_PASSES ||
        throw(ArgumentError("worldline_sweeps must be in 0:$CB_MAX_PASSES, got $ws"))
    ps = Int(permute_sweeps)
    0 <= ps <= CB_MAX_PASSES ||
        throw(ArgumentError("permute_sweeps must be in 0:$CB_MAX_PASSES, got $ps"))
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

# The axes of a checkerboard grid: `ncells[d]` cells of `width[d]` over [-half[d], half[d]), wrapping on the
# periodic axes, with the edge cells reaching to infinity on the open ones. An axis beyond the dimension has one
# cell of no width.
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

# The grid of `cell` for `N` particles coupled up to `eff_cut`, with `requested` cells per axis (0 chooses them). The
# grid of an open axis spans the cloud of width `σ_max` and at least the cells the cutoff needs.
function checkerboard_axes(cell::Box, N::Int, eff_cut::Float64, σ_max::Float64, requested::Int)
    dim = cell.dim
    open_half = max(OPEN_GRID_SIGMAS * σ_max, 0.5 * max(5, requested + 1) * eff_cut)
    periodic = isfinite.(cell.length)
    half = ntuple(d -> d > dim ? 0.0 : (periodic[d] ? 0.5 * cell.length[d] : open_half), Val(3))
    active = ntuple(d -> d <= dim && periodic[d], Val(3))
    return GridAxes(checkerboard_ncells(cell, N, eff_cut, half, requested), half, active)
end

@inline function cb_min_width(axes::GridAxes, dim::Int)
    w1, w2, w3 = axes.width
    dim == 1 && return w1
    dim == 2 && return min(w1, w2)
    return min(w1, min(w2, w3))
end

@inline function cb_fallback_step_max(cell::Box, λ::Float64, β_max::Float64, σ_max::Float64)
    h = min_periodic_half(cell)
    isfinite(h) && return h
    return 100.0 * max(σ_max, sqrt(2.0 * λ * β_max))
end

function checkerboard_ncells(
        cell::Box, N::Int, eff_cut::Float64, half::NTuple{3, Float64}, requested::Int,
    )::NTuple{3, Int}
    dim = cell.dim
    r_pad = eff_cut * (1.0 + 1.0e-9)
    if requested > 0
        (requested >= 4 && iseven(requested)) ||
            throw(ArgumentError("ncells must be an even integer at least 4, got $requested"))
        (requested <= CB_MAX_CELLS && Int128(requested)^dim <= CB_MAX_CELLS) ||
            throw(ArgumentError("ncells^dim exceeds the checkerboard cell limit $CB_MAX_CELLS for ncells = $requested in $dim dimensions"))
        for d in 1:dim
            span_d = 2.0 * half[d]
            if eff_cut > 0.0 && span_d / requested <= r_pad
                throw(ArgumentError("cell width $(span_d / requested) on axis $d must exceed interaction cutoff $eff_cut"))
            end
        end
        return (requested, dim >= 2 ? requested : 1, dim == 3 ? requested : 1)
    end
    if is_cubic(cell)
        L = cell.length[1]
        max_mem = max(4, 2 * floor(Int, CB_MAX_CELLS^(1 / dim) / 2))
        target_n = max(4, 2 * floor(Int, max(1, N)^(1 / dim) / 2))
        nc = if eff_cut > 0.0
            max_rcut = 2 * floor(Int, L / (2.0 * r_pad))
            max_rcut >= 4 || throw(
                ArgumentError("box side L = $L is too small for checkerboard decomposition with cutoff $eff_cut (need L > 4 * r_cut)"),
            )
            min(max_rcut, min(max_mem, target_n))
        else
            min(max_mem, target_n)
        end
        return (nc, dim >= 2 ? nc : 1, dim == 3 ? nc : 1)
    end
    s1 = 2.0 * half[1]
    s2 = dim >= 2 ? 2.0 * half[2] : 1.0
    s3 = dim == 3 ? 2.0 * half[3] : 1.0
    mr1 = eff_cut > 0.0 ? 2 * floor(Int, s1 / (2.0 * r_pad)) : CB_MAX_CELLS
    mr2 = (dim >= 2 && eff_cut > 0.0) ? 2 * floor(Int, s2 / (2.0 * r_pad)) : CB_MAX_CELLS
    mr3 = (dim == 3 && eff_cut > 0.0) ? 2 * floor(Int, s3 / (2.0 * r_pad)) : CB_MAX_CELLS
    if eff_cut > 0.0
        mr1 >= 4 || throw(ArgumentError("axis 1 span $s1 is too small for checkerboard decomposition with cutoff $eff_cut (need > 4 * r_cut)"))
        (dim < 2 || mr2 >= 4) || throw(ArgumentError("axis 2 span $s2 is too small for checkerboard decomposition with cutoff $eff_cut (need > 4 * r_cut)"))
        (dim < 3 || mr3 >= 4) || throw(ArgumentError("axis 3 span $s3 is too small for checkerboard decomposition with cutoff $eff_cut (need > 4 * r_cut)"))
    end
    target_cells = min(CB_MAX_CELLS, max(pow_dim(4, dim), N))
    V_grid = dim == 1 ? s1 : (dim == 2 ? s1 * s2 : s1 * s2 * s3)
    h_target = (V_grid / target_cells)^(1 / dim)
    n1 = min(mr1, max(4, 2 * floor(Int, s1 / (2.0 * h_target))))
    n2 = dim >= 2 ? min(mr2, max(4, 2 * floor(Int, s2 / (2.0 * h_target)))) : 1
    n3 = dim == 3 ? min(mr3, max(4, 2 * floor(Int, s3 / (2.0 * h_target)))) : 1
    while Int128(n1) * Int128(n2) * Int128(n3) > CB_MAX_CELLS
        if n1 >= n2 && n1 >= n3
            n1 -= 2
        elseif n2 >= n3
            n2 -= 2
        else
            n3 -= 2
        end
    end
    return (n1, n2, n3)
end

function cb_default_permute_slices(min_h::Float64, λ::Float64, τ::Float64, M::Int)
    M <= 1 && return 1
    denom = 2.0 * λ * τ
    denom <= 0.0 && return 1
    m = floor(Int, (0.35 * min_h)^2 / denom)
    return clamp(m, 1, min(M - 1, 8))
end

function cb_resolve_permute_slices(min_h::Float64, λ::Float64, τ::Float64, M::Int, executor::CheckerboardEx)
    executor.permute_sweeps == 0 && return 0
    if executor.permute_slices > 0
        max_m = max(1, M - 1)
        executor.permute_slices <= max_m || throw(
            ArgumentError("permute_slices must be at most $max_m for M = $M, got $(executor.permute_slices)"),
        )
        return executor.permute_slices
    end
    return cb_default_permute_slices(min_h, λ, τ, M)
end

is_wl_move(m) = m isa Displace || m isa MultiTryDisplace || m isa EventChainDisplace
is_worm_move(m) = m isa OpenClose || m isa AdvanceRecede || m isa Swap
is_cb_move(m) = is_wl_move(m) || m isa Reshape || m isa Permute || is_worm_move(m)

@inline cb_wl_tunable(::Displace) = true
@inline cb_wl_tunable(::MultiTryDisplace) = true
@inline cb_wl_tunable(::EventChainDisplace) = false

@inline worm_subtuple(::Tuple{}) = ()
@inline function worm_subtuple(moves::Tuple)
    m = first(moves)
    rest = worm_subtuple(Base.tail(moves))
    return is_worm_move(m) ? (m, rest...) : rest
end

@inline has_worm_moves(moves::Tuple) = !isempty(worm_subtuple(moves))

@inline find_wl_move(moves::Tuple{Displace, Vararg}) = first(moves)
@inline find_wl_move(moves::Tuple{MultiTryDisplace, Vararg}) = first(moves)
@inline find_wl_move(moves::Tuple{EventChainDisplace, Vararg}) = first(moves)
@inline find_wl_move(moves::Tuple) = find_wl_move(Base.tail(moves))

# Effective spatial coupling cutoff of the checkerboard grid (docs/derivations.md §38):
# under fourth-order actions with coupled pair forces, moving bead p changes pair forces on
# neighbors q within r_cut, so |F_q|^2 couples beads up to 2 * r_cut apart.
function cb_effective_cutoff(action::AbstractAction, U::AbstractInteraction)
    r_cut = pair_cutoff(U)
    return coupled_forces(action, U) ? 2.0 * r_cut : r_cut
end
cb_effective_cutoff(s::System) = cb_effective_cutoff(s.action, s.interaction)

# Fixed number of worm move steps per checkerboard sweep (state-independent, preserving exact
# detailed balance in GrandCanonical where nparticles(s) varies).
@inline cb_worm_steps(cap::Int) = max(4, min(cap, 16))
@inline cb_worm_steps(s::System) = cb_worm_steps(capacity(s))

# Compile-time-elided open-worm check: `false` whenever the move tuple has no worm moves (and
# `check_checkerboard` forbids starting in `Sector.G` without worm moves), so non-worm device
# kernels dead-code-eliminate open-worm branches while both `Canonical` and `GrandCanonical`
# systems with worm moves track open worms identically.
@inline cb_worm_open(s::System, ::Val{true}) = worm_open(s)
@inline cb_worm_open(::System, ::Val{false}) = false
@inline cb_worm_open(s::System, b::Chains) = has_worm_moves(b.moves) && worm_open(s)

# Bring a chain's System caches into exact sync before running generic moves (`Displace`,
# worm moves), DEO tempering swaps, or non-parallel observables that read `radius`, `cells`,
# `pairs`, or `force_cache`.
@noinline function cb_sync_system_caches!(s::System)
    pruned(s) && refresh_bounds_and_cells!(s)
    pair_cached(s) && refresh_pairs!(s)
    coupled_forces(s) && invalidate_forces!(s)
    return nothing
end

function check_checkerboard(systems::AbstractVector{<:System}, moves_list::AbstractVector{<:Tuple}, executor::CheckerboardEx)
    s1 = first(systems)
    eff_cut_max = 0.0
    τ_max = 0.0
    σ_max = 0.0
    cap_max = 0
    all_per = is_all_periodic(s1.cell)
    for (s, moves) in zip(systems, moves_list)
        !is_open_time(s) || throw(ArgumentError("CheckerboardEx does not support OpenTime systems"))
        check_checkerboard_moves(moves, executor)
        (!worm_open(s) || has_worm_moves(moves)) || throw(
            ArgumentError("CheckerboardEx requires worm moves when a system starts in Sector.G"),
        )
        1 <= s.dim <= 3 || throw(ArgumentError("CheckerboardEx requires 1 <= dim <= 3, got $(s.dim)"))
        s.M <= CB_MAX_PASSES || throw(ArgumentError("CheckerboardEx requires M <= $CB_MAX_PASSES, got $(s.M)"))
        !is_anisotropic(s.interaction) || throw(ArgumentError("CheckerboardEx requires an isotropic interaction, got $(typeof(s.interaction))"))
        r_cut = pair_cutoff(s.interaction)
        isfinite(r_cut) || throw(ArgumentError("CheckerboardEx requires a finite-range interaction, got $(typeof(s.interaction))"))
        eff_cut_max = max(eff_cut_max, cb_effective_cutoff(s))
        τ_max = max(τ_max, s.τ)
        cap_max = max(cap_max, capacity(s))
        if !all_per
            σ_max = max(σ_max, cloud_size(s.potential, s.λ, s.β))
        end
    end
    axes = checkerboard_axes(s1.cell, cap_max, eff_cut_max, σ_max, executor.ncells)
    cb_resolve_permute_slices(cb_min_width(axes, s1.dim), s1.λ, τ_max, s1.M, executor)
    return nothing
end

check_checkerboard(r::Replicas, executor::CheckerboardEx) = check_checkerboard(r.systems, r.moves, executor)

# The checkerboard runs its own passes (bead updates, whole-worldline displacements via
# `Displace`, `MultiTryDisplace`, or `EventChainDisplace`, and pair permutations, in the
# numbers its executor states) together with any worm moves in the tuple (`OpenClose`,
# `AdvanceRecede`, `Swap`). For `Displace` and `MultiTryDisplace`, it reads the initial step
# and writes the tuned step back. Any move outside this set is refused, exactly one worldline
# move must be present, and `Permute` must be present in the move tuple if and only if
# `permute_sweeps > 0`.
function check_checkerboard_moves(moves::Tuple, executor::CheckerboardEx)
    all(is_cb_move, moves) || throw(
        ArgumentError("CheckerboardEx accepts only Displace, MultiTryDisplace, EventChainDisplace, Reshape, Permute, OpenClose, AdvanceRecede and Swap moves, got $(map(m -> nameof(typeof(m)), moves))"),
    )
    n_wl = count(is_wl_move, moves)
    n_wl == 1 || throw(
        ArgumentError("CheckerboardEx requires exactly one worldline move (Displace, MultiTryDisplace, or EventChainDisplace), got $n_wl"),
    )
    any(m -> m isa Reshape, moves) || throw(ArgumentError("CheckerboardEx requires a Reshape move in the move tuple"))
    has_perm = any(m -> m isa Permute, moves)
    has_perm == (executor.permute_sweeps > 0) || throw(
        ArgumentError("CheckerboardEx requires a Permute move exactly when permute_sweeps > 0, got permute_sweeps = $(executor.permute_sweeps)"),
    )
    return nothing
end

# Extract the worldline move step size from a moves tuple, or a sensible default if none is present.
initial_cb_step(::Tuple{}, s::System, min_h::Float64) = min(0.5 * min_h, sqrt(2.0 * s.λ * s.β))
function initial_cb_step(moves::Tuple, s::System, min_h::Float64)
    m = first(moves)
    (m isa Displace || m isa MultiTryDisplace) && return m.step[]
    m isa EventChainDisplace && return m.chain_length
    return initial_cb_step(Base.tail(moves), s, min_h)
end

writeback_cb_step!(::Tuple{}, ::Float64) = nothing
function writeback_cb_step!(moves::Tuple, step::Float64)
    m = first(moves)
    if m isa Displace || m isa MultiTryDisplace
        m.step[] = step
        return nothing
    end
    m isa EventChainDisplace && return nothing
    return writeback_cb_step!(Base.tail(moves), step)
end

is_checkerboard_parallel(::Any, ::Bool) = false
is_checkerboard_parallel(::ThermodynamicEnergy, ::Bool) = true
is_checkerboard_parallel(::WindingNumber, ::Bool) = true
is_checkerboard_parallel(::WindingSuperfluidFraction{GlobalWinding}, ::Bool) = true
is_checkerboard_parallel(o::CentroidVirialEnergy, is_prim::Bool) = is_prim && o.window == 0
is_checkerboard_parallel(::PairCorrelation, is_prim::Bool) = is_prim
is_checkerboard_parallel(::DensityITCF, is_prim::Bool) = is_prim
is_checkerboard_parallel(o, act::AbstractAction) = is_checkerboard_parallel(o, act isa Primitive)

uses_slice_cells(::Any, ::Bool) = false
uses_slice_cells(::ThermodynamicEnergy, ::Bool) = true
uses_slice_cells(o::CentroidVirialEnergy, is_prim::Bool) = is_prim && o.window == 0
uses_slice_cells(::PairCorrelation, is_prim::Bool) = is_prim
uses_slice_cells(o, act::AbstractAction) = uses_slice_cells(o, act isa Primitive)

is_builtin_cb_potential(::NoPotential) = true
is_builtin_cb_potential(::HarmonicTrap) = true
is_builtin_cb_potential(::OpticalLattice) = true
is_builtin_cb_potential(::StandingWaves) = true
is_builtin_cb_potential(::AbstractPotential) = false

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
        A1 <: AbstractArray{GridAxes, 1},
    }
    axes::GridAxes
    fallback_step_max::Float64
    ncolors::Int
    ncells_color::Int
    permute_m::Int
    gr_tiles::Int
    r_cut::Float64
    r_cut2::Float64
    is_primitive::Bool
    coupled::Bool
    need_pruned::Bool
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
    grad_buf::F4
    # the axes of the worldline grid of each chain with wl_mode 1, fixed over the passes of a sweep
    wl_axes::A1
    step::F1
    wl_attempted::I1
    wl_accepted::I1
    wl_mode::I1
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
    cap = maximum(capacity, systems)
    M = s.M
    D = s.dim
    r_cut = maximum(sys -> pair_cutoff(sys.interaction), systems)
    eff_cut = maximum(cb_effective_cutoff, systems)
    τ_max = maximum(sys -> sys.τ, systems)
    β_max = maximum(sys -> sys.β, systems)
    σ_max = is_all_periodic(s.cell) ? 0.0 : maximum(sys -> cloud_size(sys.potential, sys.λ, sys.β), systems)
    r_cut2 = r_cut > 0.0 ? (r_cut * (1.0 + 1.0e-9))^2 : 0.0
    axes = checkerboard_axes(s.cell, cap, eff_cut, σ_max, executor.ncells)
    nc = axes.ncells
    min_h = cb_min_width(axes, D)
    fallback_step_max = cb_fallback_step_max(s.cell, s.λ, β_max, σ_max)
    ntotal = nc[1] * nc[2] * nc[3]
    ncolors = 1 << D
    ncells_color = ntotal ÷ ncolors
    permute_m = cb_resolve_permute_slices(min_h, s.λ, τ_max, M, executor)
    need_wl = executor.worldline_sweeps > 0
    need_tune_buf = need_wl && cb_wl_tunable(find_wl_move(first(moves_list)))
    need_perm_buf = executor.permute_sweeps > 0 && permute_m >= 2
    is_device = !(executor.backend isa HostLoop)
    is_prim = s.action isa Primitive
    coupled = any(coupled_forces, systems)
    need_pruned = any(pruned, systems)
    need_energy = any(o -> o isa ThermodynamicEnergy, observables)
    need_winding = is_device && any(o -> o isa WindingNumber || o isa WindingSuperfluidFraction{GlobalWinding}, observables)
    need_cv = is_prim && any(o -> o isa CentroidVirialEnergy && o.window == 0, observables)
    gr_nbins = is_device && is_prim ? mapreduce(o -> o isa PairCorrelation ? npoints(o.profile) : 0, max, observables; init = 0) : 0
    gr_tiles = gr_nbins > 0 ? min(8, ntotal) : 0
    need_grad_buf = any(sys -> !(sys.action isa Primitive) && !is_builtin_cb_potential(sys.potential), systems)
    steps = Float64[initial_cb_step(moves_list[c], systems[c], min_h) for c in 1:R]
    return CheckerboardState(
        axes, fallback_step_max,
        ncolors, ncells_color, permute_m, gr_tiles, r_cut, r_cut2, is_prim, coupled, need_pruned,
        zeros(Int32, ntotal, M, R),
        zeros(Int32, cap, M, R),
        zeros(Int32, cap, M, R),
        need_wl ? zeros(Int32, ntotal, R) : zeros(Int32, 0, 0),
        need_wl ? zeros(Int32, cap, R) : zeros(Int32, 0, 0),
        need_wl ? zeros(Int32, cap, R) : zeros(Int32, 0, 0),
        zeros(Float64, 3, R),
        need_perm_buf ? zeros(Float64, 3, 2 * (permute_m - 1), ncells_color, R) : zeros(Float64, 0, 0, 0, 0),
        need_perm_buf ? zeros(Float64, 2 * (permute_m - 1), ncells_color, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_energy ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        need_winding ? zeros(Float64, 4, cap, R) : zeros(Float64, 0, 0, 0),
        need_cv ? zeros(Float64, R) : zeros(Float64, 0),
        need_cv ? zeros(Float64, ntotal, M, R) : zeros(Float64, 0, 0, 0),
        gr_nbins > 0 ? zeros(Int32, gr_nbins, M * gr_tiles, R) : zeros(Int32, 0, 0, 0),
        need_grad_buf ? zeros(Float64, D, ntotal, M, R) : zeros(Float64, 0, 0, 0, 0),
        fill(axes, R),
        steps,
        zeros(Int, R),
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
    ncells::NTuple{3, Int}
    half::NTuple{3, Float64}
    width::NTuple{3, Float64}
    inv_cell::NTuple{3, Float64}
    periodic::NTuple{3, Bool}
    r_cut::Float64
    r_cut2::Float64
end

@inline CheckerboardGrid{D}(axes::GridAxes, cb::CheckerboardState) where {D} =
    CheckerboardGrid{D}(axes.ncells, axes.half, axes.width, axes.inv_cell, axes.periodic, cb.r_cut, cb.r_cut2)
@inline CheckerboardGrid{D}(cb::CheckerboardState) where {D} = CheckerboardGrid{D}(cb.axes, cb)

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
    CellStream(stream.key, c1, stream.sweep % UInt32, c3, UInt32(0))

# ---------------------------------------------------------------------------------------------
# Shifted per-axis checkerboard cell geometry (periodic and clamped open axes).

@inline cb_axis_shift(s_raw::Float64, width::Float64, periodic::Bool) =
    periodic ? s_raw : (s_raw - 0.5) * width

# The cell of `x` on axis `d` of `grid` (a `CheckerboardGrid` or its `GridAxes`) under the shift draw `s_raw`.
@inline function cb_cell_coord(x::Float64, s_raw::Float64, grid, d::Int)
    # bounds: d ∈ 1:3
    @inbounds half, inv_cell, nc, periodic = grid.half[d], grid.inv_cell[d], grid.ncells[d], grid.periodic[d]
    if periodic
        L = 2.0 * half
        u = x + half - s_raw
        u < 0.0 && (u += L)
        u >= L && (u -= L)
        return clamped_floor(u * inv_cell, 0, nc - 1)
    end
    ξ = @inbounds cb_axis_shift(s_raw, grid.width[d], false) # bounds: d ∈ 1:3
    return clamped_floor((x + half - ξ) * inv_cell, 0, nc - 1)
end

# The raw coordinates of the cells of `grid` next to `cell` and of itself on each axis, wrapped by `wrap_cell`.
@inline function cb_neighbor_spans(cell::CheckerboardCell, grid::CheckerboardGrid{D}) where {D}
    nc, per = grid.ncells, grid.periodic
    xlo, xhi = axis_span(cell.cx, 1, nc[1], per[1])
    ylo, yhi = D >= 2 ? axis_span(cell.cy, 1, nc[2], per[2]) : (0, 0)
    zlo, zhi = D == 3 ? axis_span(cell.cz, 1, nc[3], per[3]) : (0, 0)
    return xlo:xhi, ylo:yhi, zlo:zhi
end

@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::NTuple{3, Int}, ::Val{1}) = cx + 1
@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::NTuple{3, Int}, ::Val{2}) = cx + nc[1] * cy + 1
@inline cb_linear_cell(cx::Int, cy::Int, cz::Int, nc::NTuple{3, Int}, ::Val{3}) = cx + nc[1] * (cy + nc[2] * cz) + 1

@inline function cb_color_cell(idx::Int, color::Int, nc::NTuple{3, Int}, ::Val{1})
    cx = 2 * (idx - 1) + (color & 1)
    return CheckerboardCell(cx, 0, 0, cx + 1)
end

@inline function cb_color_cell(idx::Int, color::Int, nc::NTuple{3, Int}, ::Val{2})
    hx = nc[1] >> 1
    k = idx - 1
    cx = 2 * (k % hx) + (color & 1)
    cy = 2 * (k ÷ hx) + ((color >> 1) & 1)
    return CheckerboardCell(cx, cy, 0, cx + nc[1] * cy + 1)
end

@inline function cb_color_cell(idx::Int, color::Int, nc::NTuple{3, Int}, ::Val{3})
    hx = nc[1] >> 1
    hy = nc[2] >> 1
    k = idx - 1
    ix = k % hx
    rem = k ÷ hx
    cx = 2 * ix + (color & 1)
    cy = 2 * (rem % hy) + ((color >> 1) & 1)
    cz = 2 * (rem ÷ hy) + ((color >> 2) & 1)
    return CheckerboardCell(cx, cy, cz, cx + nc[1] * (cy + nc[2] * cz) + 1)
end

@inline cb_cell_from_linear(cell_linear::Int, ::NTuple{3, Int}, ::Val{1}) = CheckerboardCell(cell_linear - 1, 0, 0, cell_linear)
@inline function cb_cell_from_linear(cell_linear::Int, nc::NTuple{3, Int}, ::Val{2})
    k = cell_linear - 1
    return CheckerboardCell(k % nc[1], k ÷ nc[1], 0, cell_linear)
end
@inline function cb_cell_from_linear(cell_linear::Int, nc::NTuple{3, Int}, ::Val{3})
    k = cell_linear - 1
    cx = k % nc[1]
    rem = k ÷ nc[1]
    return CheckerboardCell(cx, rem % nc[2], rem ÷ nc[2], cell_linear)
end

@inline function cb_in_cell(
        x1::Float64, x2::Float64, x3::Float64,
        s_raw::NTuple{3, Float64}, grid::CheckerboardGrid{D}, cell::CheckerboardCell,
    ) where {D}
    cb_cell_coord(x1, s_raw[1], grid, 1) == cell.cx || return false
    if D >= 2
        cb_cell_coord(x2, s_raw[2], grid, 2) == cell.cy || return false
    end
    if D == 3
        cb_cell_coord(x3, s_raw[3], grid, 3) == cell.cz || return false
    end
    return true
end

# The deviates of a D-dimensional proposal in whole blocks of the stream: one standard normal per
# axis, a uniform shift in [-step, step]^D, and that shift with a further uniform deviate. The
# components beyond D are zero.
@inline function cb_draw_normals(cs::CellStream, ::Val{D}) where {D}
    if D == 1
        z1, cs = draw_normal(cs)
        return z1, 0.0, 0.0, cs
    end
    z1, z2, cs = draw_normal2(cs)
    D == 2 && return z1, z2, 0.0, cs
    z3, cs = draw_normal(cs)
    return z1, z2, z3, cs
end

@inline symmetric_shift(u::Float64, step::Float64) = step * (2.0 * u - 1.0)

@inline function cb_draw_shift(cs::CellStream, step::Float64, ::Val{D}) where {D}
    if D == 1
        u1, cs = draw_uniform(cs)
        return symmetric_shift(u1, step), 0.0, 0.0, cs
    end
    u1, u2, cs = draw_uniform2(cs)
    D == 2 && return symmetric_shift(u1, step), symmetric_shift(u2, step), 0.0, cs
    u3, cs = draw_uniform(cs)
    return symmetric_shift(u1, step), symmetric_shift(u2, step), symmetric_shift(u3, step), cs
end

@inline function cb_draw_shift_and_uniform(cs::CellStream, step::Float64, ::Val{D}) where {D}
    u1, u2, cs = draw_uniform2(cs)
    D == 1 && return symmetric_shift(u1, step), 0.0, 0.0, u2, cs
    if D == 2
        u, cs = draw_uniform(cs)
        return symmetric_shift(u1, step), symmetric_shift(u2, step), 0.0, u, cs
    end
    u3, u, cs = draw_uniform2(cs)
    return symmetric_shift(u1, step), symmetric_shift(u2, step), symmetric_shift(u3, step), u, cs
end

# The minimum-image displacement of a link along axis `d` and the periodic image drawn for it. An open axis has one
# image and draws nothing.
@inline function cb_link_image(cs::CellStream, dx::Float64, box::Box, d::Int, c_img::Float64)
    # bounds: d ∈ 1:3
    @inbounds len, fold, inverse = box.length[d], box.fold[d], box.inverse[d]
    isfinite(len) || return dx, 0.0, cs
    Δ = min_image_axis(dx, fold, inverse)
    k, cs = draw_image(cs, Δ, len, c_img)
    return Δ, fold * k, cs
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, cell::Box, ::Val{1})
    dx = min_image_axis(a.x1 - b.x1, cell.fold[1], cell.inverse[1])
    return dx * dx
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, cell::Box, ::Val{2})
    dx = min_image_axis(a.x1 - b.x1, cell.fold[1], cell.inverse[1])
    dy = min_image_axis(a.x2 - b.x2, cell.fold[2], cell.inverse[2])
    return dx * dx + dy * dy
end

@inline function cb_reg_sqdist(a::RegVec3, b::RegVec3, cell::Box, ::Val{3})
    dx = min_image_axis(a.x1 - b.x1, cell.fold[1], cell.inverse[1])
    dy = min_image_axis(a.x2 - b.x2, cell.fold[2], cell.inverse[2])
    dz = min_image_axis(a.x3 - b.x3, cell.fold[3], cell.inverse[3])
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
# Race-free potential and gradient evaluation for checkerboard passes (register-only for all
# built-in potentials; per-(cell, slice, chain) scratch for custom user potentials).

@inline function cb_potential_and_gradient(::NoPotential, ::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    return (0.0, 0.0, 0.0, 0.0)
end

@inline function cb_potential_and_gradient(V::HarmonicTrap, x::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    k = V.k
    g1 = k * x.x1
    g2 = D >= 2 ? k * x.x2 : 0.0
    g3 = D == 3 ? k * x.x3 : 0.0
    s2 = x.x1 * x.x1 + (D >= 2 ? x.x2 * x.x2 : 0.0) + (D == 3 ? x.x3 * x.x3 : 0.0)
    return (0.5 * k * s2, g1, g2, g3)
end

@inline function cb_potential_and_gradient(V::OpticalLattice, x::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    I, g1, g2 = lattice_intensity_and_gradient(V, x)
    s = V.depth * 2.0 / V.nbeams
    return (V.depth * I, s * g1, s * g2, 0.0)
end

@inline function cb_potential_and_gradient(V::StandingWaves, x::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    v, g1, g2, g3 = 0.0, 0.0, 0.0, 0.0
    wv = V.wavevectors
    amps = V.amplitudes
    # bounds: wavevectors has D rows (checked by check_dimension) and length(amps) columns
    @inbounds for k in eachindex(amps)
        φ = wv[1, k] * x.x1
        D >= 2 && (φ += wv[2, k] * x.x2)
        D == 3 && (φ += wv[3, k] * x.x3)
        sφ, cφ = sincos(φ)
        a = amps[k]
        v += a * cφ * cφ
        f = a * 2.0 * sφ * cφ
        g1 -= f * wv[1, k]
        D >= 2 && (g2 -= f * wv[2, k])
        D == 3 && (g3 -= f * wv[3, k])
    end
    return (v, g1, g2, g3)
end

@inline function cb_potential_and_gradient(V::AbstractPotential, x::RegVec3, ::Val{D}, grad_buf, cell_linear::Int, j::Int, c::Int) where {D}
    # bounds: grad_buf is sized (D, ntotal, M, R) whenever a custom potential runs with a fourth-order action
    g = @inbounds view(grad_buf, :, cell_linear, j, c)
    v = potential_and_gradient!(g, V, x)
    @inbounds begin
        g1 = g[1]
        g2 = D >= 2 ? g[2] : 0.0
        g3 = D == 3 ? g[3] : 0.0
    end
    return (v, g1, g2, g3)
end

@inline cb_bead_potential(s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D} =
    cb_bead_potential(s.action, s, x, j, Val(D), grad_buf, cell_linear, c)

@inline cb_bead_potential(::Primitive, s::System, x::RegVec3, ::Int, ::Val{D}, ::Any, ::Int, ::Int) where {D} =
    potential(s.potential, x) + interaction_self_energy(s.interaction)

@inline function cb_bead_potential(::TakahashiImada, s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return potential(s.potential, x) + v_self
    v, g1, g2, g3 = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    g2sum = (g1 * g1 + (D >= 2 ? g2 * g2 : 0.0)) + (D == 3 ? g3 * g3 : 0.0)
    return v + v_self + (s.τ^2 * s.λ / 12.0) * g2sum
end

@inline function cb_bead_potential(a::Chin, s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    c_j, d_j = slice_weights(a, j)
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return c_j * (potential(s.potential, x) + v_self)
    v, g1, g2, g3 = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    g2sum = (g1 * g1 + (D >= 2 ? g2 * g2 : 0.0)) + (D == 3 ? g3 * g3 : 0.0)
    return c_j * (v + v_self) + d_j * s.τ^2 * s.λ * g2sum
end

@inline cb_energy_potential(s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D} =
    cb_energy_potential(s.action, s, j, p, Val(D), grad_buf, cell_linear, c)

@inline cb_energy_potential(::Primitive, s::System, j::Int, p::Int, ::Val{D}, ::Any, ::Int, ::Int) where {D} =
    @inbounds s.pot[j, p] # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity

@inline function cb_energy_potential(::TakahashiImada, s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.pot, s.r, s.force_cache.forces
    @inbounds if coupled_forces(s)
        F = s.force_cache.forces
        f1 = F[1, j, p]
        f2 = D >= 2 ? F[2, j, p] : 0.0
        f3 = D == 3 ? F[3, j, p] : 0.0
        return s.pot[j, p] + (s.τ^2 * s.λ / 4.0) * ((f1 * f1 + f2 * f2) + f3 * f3)
    end
    x = @inbounds cb_load_vec(s.r, j, p, Val(D))
    v, g1, g2, g3 = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    g2sum = (g1 * g1 + (D >= 2 ? g2 * g2 : 0.0)) + (D == 3 ? g3 * g3 : 0.0)
    return v + interaction_self_energy(s.interaction) + (s.τ^2 * s.λ / 4.0) * g2sum
end

@inline function cb_energy_potential(a::Chin, s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    c_j, d_j = slice_weights(a, j)
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.pot, s.r, s.force_cache.forces
    @inbounds if coupled_forces(s)
        f2sum = 0.0
        if d_j > 0.0
            F = s.force_cache.forces
            f1 = F[1, j, p]
            f2 = D >= 2 ? F[2, j, p] : 0.0
            f3 = D == 3 ? F[3, j, p] : 0.0
            f2sum = (f1 * f1 + f2 * f2) + f3 * f3
        end
        return s.pot[j, p] + 3.0 * d_j * s.τ^2 * s.λ * f2sum
    end
    x = @inbounds cb_load_vec(s.r, j, p, Val(D))
    v, g1, g2, g3 = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    g2sum = (g1 * g1 + (D >= 2 ? g2 * g2 : 0.0)) + (D == 3 ? g3 * g3 : 0.0)
    return c_j * (v + interaction_self_energy(s.interaction)) + 3.0 * d_j * s.τ^2 * s.λ * g2sum
end

# ---------------------------------------------------------------------------------------------
# Coupled fourth-order force-cache helpers for CheckerboardEx (docs/derivations.md §38).
# When `coupled_forces(s)` holds, cell width h = L / nc > 2 * r_cut guarantees that distinct
# cells of the same color share no force-coupled neighbor q (|x_p - x_q| <= r_cut), so force
# evaluations and updates are strictly local and race-free.

@inline function cb_build_slice_forces_cell!(
        s::System, head, next, grad_buf, j::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    force_weight(s, j) == 0.0 && return nothing
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc), j ∈ 1:M, c ∈ 1:R
    @inbounds p = Int(head[cell_linear, j, c])
    p == 0 && return nothing
    box = s.cell
    U = s.interaction
    r = s.r
    F = s.force_cache.forces
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    # bounds: p, q ∈ 1:N ≤ capacity, j ∈ 1:M, nidx ∈ 1:prod(nc), c ∈ 1:R
    @inbounds while p != 0
        xp = cb_load_vec(r, j, p, Val(D))
        _, f1, f2, f3 = cb_potential_and_gradient(s.potential, xp, Val(D), grad_buf, cell_linear, j, c)
        for uz in z_span
            nz = wrap_cell(uz, nc[3])
            for uy in y_span
                ny = wrap_cell(uy, nc[2])
                for ux in x_span
                    nx = wrap_cell(ux, nc[1])
                    nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                    q = Int(head[nidx, j, c])
                    while q != 0
                        if q != p
                            xq = cb_load_vec(r, j, q, Val(D))
                            dx1 = min_image_axis(xp.x1 - xq.x1, box.fold[1], box.inverse[1])
                            dx2 = D >= 2 ? min_image_axis(xp.x2 - xq.x2, box.fold[2], box.inverse[2]) : 0.0
                            dx3 = D == 3 ? min_image_axis(xp.x3 - xq.x3, box.fold[3], box.inverse[3]) : 0.0
                            rr = (dx1 * dx1 + dx2 * dx2) + dx3 * dx3
                            if rr <= r_cut2
                                g = pair_gradient(U, rr)
                                f1 += g * dx1
                                D >= 2 && (f2 += g * dx2)
                                D == 3 && (f3 += g * dx3)
                            end
                        end
                        q = Int(next[q, j, c])
                    end
                end
            end
        end
        F[1, j, p] = f1
        D >= 2 && (F[2, j, p] = f2)
        D == 3 && (F[3, j, p] = f3)
        p = Int(next[p, j, c])
    end
    return nothing
end

@inline function cb_bead_force_delta(
        s::System, head, next, grad_buf, j::Int, c::Int, p::Int,
        x_old::RegVec3, x_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    box = s.cell
    U = s.interaction
    r = s.r
    F = s.force_cache.forces
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    # bounds: p, q ∈ 1:N ≤ capacity, j ∈ 1:M, nidx ∈ 1:prod(nc), c ∈ 1:R
    @inbounds begin
        fp_o1 = F[1, j, p]
        fp_o2 = D >= 2 ? F[2, j, p] : 0.0
        fp_o3 = D == 3 ? F[3, j, p] : 0.0
        ΔF2 = -((fp_o1 * fp_o1 + fp_o2 * fp_o2) + fp_o3 * fp_o3)
        _, fp_n1, fp_n2, fp_n3 = cb_potential_and_gradient(s.potential, x_new, Val(D), grad_buf, cell.linear, j, c)
        for uz in z_span
            nz = wrap_cell(uz, nc[3])
            for uy in y_span
                ny = wrap_cell(uy, nc[2])
                for ux in x_span
                    nx = wrap_cell(ux, nc[1])
                    nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                    q = Int(head[nidx, j, c])
                    while q != 0
                        if q != p
                            xq = cb_load_vec(r, j, q, Val(D))
                            do1 = min_image_axis(xq.x1 - x_old.x1, box.fold[1], box.inverse[1])
                            do2 = D >= 2 ? min_image_axis(xq.x2 - x_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            do3 = D == 3 ? min_image_axis(xq.x3 - x_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rro = (do1 * do1 + do2 * do2) + do3 * do3
                            dn1 = min_image_axis(xq.x1 - x_new.x1, box.fold[1], box.inverse[1])
                            dn2 = D >= 2 ? min_image_axis(xq.x2 - x_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dn3 = D == 3 ? min_image_axis(xq.x3 - x_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rrn = (dn1 * dn1 + dn2 * dn2) + dn3 * dn3
                            if rro <= r_cut2 || rrn <= r_cut2
                                go = rro <= r_cut2 ? pair_gradient(U, rro) : 0.0
                                gn = rrn <= r_cut2 ? pair_gradient(U, rrn) : 0.0
                                fq_o1 = F[1, j, q]
                                fq_n1 = fq_o1 - go * do1 + gn * dn1
                                ΔF2 += fq_n1 * fq_n1 - fq_o1 * fq_o1
                                fp_n1 -= gn * dn1
                                if D >= 2
                                    fq_o2 = F[2, j, q]
                                    fq_n2 = fq_o2 - go * do2 + gn * dn2
                                    ΔF2 += fq_n2 * fq_n2 - fq_o2 * fq_o2
                                    fp_n2 -= gn * dn2
                                end
                                if D == 3
                                    fq_o3 = F[3, j, q]
                                    fq_n3 = fq_o3 - go * do3 + gn * dn3
                                    ΔF2 += fq_n3 * fq_n3 - fq_o3 * fq_o3
                                    fp_n3 -= gn * dn3
                                end
                            end
                        end
                        q = Int(next[q, j, c])
                    end
                end
            end
        end
        ΔF2 += (fp_n1 * fp_n1 + fp_n2 * fp_n2) + fp_n3 * fp_n3
    end
    return ΔF2, fp_n1, fp_n2, fp_n3
end

@inline function cb_bead_force_commit!(
        s::System, head, next, j::Int, c::Int, p::Int,
        x_old::RegVec3, x_new::RegVec3,
        fp_n1::Float64, fp_n2::Float64, fp_n3::Float64,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    box = s.cell
    U = s.interaction
    r = s.r
    F = s.force_cache.forces
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    # bounds: p, q ∈ 1:N ≤ capacity, j ∈ 1:M, nidx ∈ 1:prod(nc), c ∈ 1:R
    @inbounds begin
        F[1, j, p] = fp_n1
        D >= 2 && (F[2, j, p] = fp_n2)
        D == 3 && (F[3, j, p] = fp_n3)
        for uz in z_span
            nz = wrap_cell(uz, nc[3])
            for uy in y_span
                ny = wrap_cell(uy, nc[2])
                for ux in x_span
                    nx = wrap_cell(ux, nc[1])
                    nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                    q = Int(head[nidx, j, c])
                    while q != 0
                        if q != p
                            xq = cb_load_vec(r, j, q, Val(D))
                            do1 = min_image_axis(xq.x1 - x_old.x1, box.fold[1], box.inverse[1])
                            do2 = D >= 2 ? min_image_axis(xq.x2 - x_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            do3 = D == 3 ? min_image_axis(xq.x3 - x_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rro = (do1 * do1 + do2 * do2) + do3 * do3
                            dn1 = min_image_axis(xq.x1 - x_new.x1, box.fold[1], box.inverse[1])
                            dn2 = D >= 2 ? min_image_axis(xq.x2 - x_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dn3 = D == 3 ? min_image_axis(xq.x3 - x_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rrn = (dn1 * dn1 + dn2 * dn2) + dn3 * dn3
                            if rro <= r_cut2 || rrn <= r_cut2
                                go = rro <= r_cut2 ? pair_gradient(U, rro) : 0.0
                                gn = rrn <= r_cut2 ? pair_gradient(U, rrn) : 0.0
                                F[1, j, q] = F[1, j, q] - go * do1 + gn * dn1
                                D >= 2 && (F[2, j, q] = F[2, j, q] - go * do2 + gn * dn2)
                                D == 3 && (F[3, j, q] = F[3, j, q] - go * do3 + gn * dn3)
                            end
                        end
                        q = Int(next[q, j, c])
                    end
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Single-bead checkerboard cell update (exact detailed balance for Primitive, TakahashiImada,
# Chin, Canonical and GrandCanonical; docs/derivations.md §28, §38).
#
# For any present interior bead (p, j) (skipping the open worm head and tail in Sector.G):
# Propose x' from the exact 2-link torus Levy bridge between a = r(p_prev, j-1)
# and b = r(p_next, j+1), with density T(x' | a, b) = rho_0(a, x'; tau) rho_0(x', b; tau) / rho_0(a, b; 2 tau).
# Reject immediately if cell_xi(x') != cell_xi(x) (symmetric boundary rejection).
# Otherwise accept with
#     A(x -> x') = min(1, exp(-tau * (W_j(x') - W_j(x)) + Delta U_pair - d_j * tau^3 * lambda * Delta(|F_j|^2))).
# The kinetic propagators cancel identically.

@inline function cb_bead_pair_delta(
        s::System, head, next, j::Int, c::Int, p::Int,
        x_old::RegVec3, x_new::RegVec3, a::RegVec3, b::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ::Val{OPEN},
    ) where {D, OPEN}
    interacting(s.interaction) || return 0.0
    box = s.cell
    M = s.M
    τ = s.τ
    U = s.interaction
    r = s.r
    j_prev = j == 1 ? M : j - 1
    j_next = j == M ? 1 : j + 1
    c_j, _ = action_slice_weights(s.action, j)
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    acc = 0.0
    # bounds: nidx ∈ 1:prod(nc), head/next indices ∈ 0:N by cell-list construction,
    # j, j_prev, j_next ∈ 1:M, p, q, q_prev, q_next ∈ 1:N under the System shape invariant
    @inbounds for uz in z_span
        nz = wrap_cell(uz, nc[3])
        for uy in y_span
            ny = wrap_cell(uy, nc[2])
            for ux in x_span
                nx = wrap_cell(ux, nc[1])
                nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                q = Int(head[nidx, j, c])
                while q != 0
                    if q != p
                        qj = cb_load_vec(r, j, q, Val(D))
                        rr_old = cb_reg_sqdist(x_old, qj, box, Val(D))
                        rr_new = cb_reg_sqdist(x_new, qj, box, Val(D))
                        if rr_old <= r_cut2 || rr_new <= r_cut2
                            if has_bead_terms(U)
                                w_q = if !OPEN
                                    1.0
                                else
                                    q_prev = j == 1 ? s.prev[q] : q
                                    0.5 * (Float64(link_present(s, q, j)) + Float64(link_present(s, q_prev, j_prev)))
                                end
                                g_new = bead_term(U, rr_new)
                                g_new == Inf && return -Inf
                                g_old = bead_term(U, rr_old)
                                acc -= τ * c_j * w_q * (g_new - g_old)
                            else
                                if !OPEN || link_present(s, q, j)
                                    q_next = j == M ? s.next[q] : q
                                    q_jnext = cb_load_vec(r, j_next, q_next, Val(D))
                                    u_new = pair_link(s, x_new, b, qj, q_jnext, j)
                                    u_new == -Inf && return -Inf
                                    u_old = pair_link(s, x_old, b, qj, q_jnext, j)
                                    acc += u_new - u_old
                                end

                                q_prev = j == 1 ? s.prev[q] : q
                                if !OPEN || link_present(s, q_prev, j_prev)
                                    q_jprev = cb_load_vec(r, j_prev, q_prev, Val(D))
                                    u_new_p = pair_link(s, a, x_new, q_jprev, qj, j_prev)
                                    u_new_p == -Inf && return -Inf
                                    u_old_p = pair_link(s, a, x_old, q_jprev, qj, j_prev)
                                    acc += u_new_p - u_old_p
                                end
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
        s::System, head, next, grad_buf, j::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, can_open::Val{CAN_OPEN},
    ) where {D, CAN_OPEN}
    if cb_worm_open(s, can_open)
        return cb_update_bead_cell_inner!(s, head, next, grad_buf, j, c, cell, grid, ξ, stream, Val(true))
    end
    return cb_update_bead_cell_inner!(s, head, next, grad_buf, j, c, cell, grid, ξ, stream, Val(false))
end

@inline function cb_update_bead_cell_inner!(
        s::System, head, next, grad_buf, j::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, ::Val{OPEN},
    ) where {D, OPEN}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc), j ∈ 1:M, c ∈ 1:R
    @inbounds p = Int(head[cell_linear, j, c])
    p == 0 && return (0, 0)
    box = s.cell
    M = s.M
    τ = s.τ
    λ = s.λ
    r = s.r
    j_prev = j == 1 ? M : j - 1
    j_next = j == M ? 1 : j + 1
    c_img = 1.0 / (8.0 * λ * τ)
    σ = sqrt(λ * τ)
    whead = OPEN ? state_head(s.state) : 0
    wslice = OPEN ? state_slice(s.state) : 0
    wtail_p = 0
    wtail_j = 0
    if OPEN
        tj = wslice + state_gap(s.state)
        if tj <= M
            wtail_p = whead
            wtail_j = tj
        else
            wtail_p = @inbounds s.next[whead] # bounds: whead ∈ 1:N ≤ capacity
            wtail_j = tj - M
        end
    end
    use_force = coupled_forces(s) && force_weight(s, j) > 0.0
    fw = use_force ? force_weight(s, j) : 0.0
    cs = CellStream(stream, (cell_linear % UInt32) | ((j % UInt32) << 17), c % UInt32)
    # every present interior bead of the cell is one attempt; a proposal that leaves the cell is a rejected one
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N, j/j_prev/j_next ∈ 1:M, next[p, j, c] ∈ 0:N
    @inbounds while p != 0
        if OPEN && ((p == whead && j == wslice) || (p == wtail_p && j == wtail_j))
            p = Int(next[p, j, c])
            continue
        end
        attempted += 1
        x_old = cb_load_vec(r, j, p, Val(D))
        p_prev = j == 1 ? s.prev[p] : p
        p_next = j == M ? s.next[p] : p
        a = cb_load_vec(r, j_prev, p_prev, Val(D))
        b = cb_load_vec(r, j_next, p_next, Val(D))
        Δ1, w1, cs = cb_link_image(cs, b.x1 - a.x1, box, 1, c_img)
        Δ2, w2, Δ3, w3 = 0.0, 0.0, 0.0, 0.0
        if D >= 2
            Δ2, w2, cs = cb_link_image(cs, b.x2 - a.x2, box, 2, c_img)
        end
        if D == 3
            Δ3, w3, cs = cb_link_image(cs, b.x3 - a.x3, box, 3, c_img)
        end
        z1, z2, z3, cs = cb_draw_normals(cs, Val(D))
        nx1 = wrap_axis(a.x1 + 0.5 * (Δ1 + w1) + σ * z1, box.length[1], box.fold[1])
        nx2 = D >= 2 ? wrap_axis(a.x2 + 0.5 * (Δ2 + w2) + σ * z2, box.length[2], box.fold[2]) : 0.0
        nx3 = D == 3 ? wrap_axis(a.x3 + 0.5 * (Δ3 + w3) + σ * z3, box.length[3], box.fold[3]) : 0.0
        # Symmetric boundary-rejection rule: reject immediately if proposal leaves cell.
        if cb_in_cell(nx1, nx2, nx3, ξ, grid, cell)
            x_new = RegVec3(nx1, nx2, nx3, D)
            v_new = cb_bead_potential(s, x_new, j, Val(D), grad_buf, cell_linear, c)
            logratio = -τ * (v_new - s.pot[j, p])
            logratio += cb_bead_pair_delta(s, head, next, j, c, p, x_old, x_new, a, b, cell, grid, Val(OPEN))
            fp_n1, fp_n2, fp_n3 = 0.0, 0.0, 0.0
            if use_force && isfinite(logratio)
                ΔF2, fp_n1, fp_n2, fp_n3 = cb_bead_force_delta(s, head, next, grad_buf, j, c, p, x_old, x_new, cell, grid)
                logratio = isfinite(ΔF2) ? logratio - fw * ΔF2 : -Inf
            end
            acc, cs = draw_metropolis(cs, logratio)
            if acc
                accepted += 1
                cb_store_vec!(r, j, p, x_new, Val(D))
                s.pot[j, p] = v_new
                if use_force
                    cb_bead_force_commit!(s, head, next, j, c, p, x_old, x_new, fp_n1, fp_n2, fp_n3, cell, grid)
                end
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

# Helpers splitting mixed `InteractionSum` into bead-level (`has_bead_terms(t)`) and link-level
# (`!has_bead_terms(t)`) contributions. For a primitive pair-potential term inside a mixed sum,
# the link action -τ/2 (c_j U(r_j) + c_{j+1} U(r_{j+1})) is nonzero even when only the j+1 end
# lies within r_cut; evaluating `has_bead_terms(t)` terms per slice on the moved beads and
# `!has_bead_terms(t)` terms per link (whose finite `interaction_range` guarantees zero whenever
# either end exceeds r_cut) is exact for all interactions and compiles away cleanly for single-kind
# interactions.
@inline cb_has_any_bead_terms(U::AbstractInteraction) =
    summed(U) ? term_any(has_bead_terms, interaction_terms(U)) : has_bead_terms(U)

@inline cb_has_any_link_terms(U::AbstractInteraction) =
    summed(U) ? term_any(t -> !has_bead_terms(t), interaction_terms(U)) : !has_bead_terms(U)

@inline cb_bead_terms_sum(U::AbstractInteraction, rr::Float64) =
    sum_terms(t -> has_bead_terms(t) ? bead_term(t, rr) : 0.0, U)

@inline function cb_link_terms_action(
        s::System, a::RegVec3, a′::RegVec3, b::RegVec3, b′::RegVec3, j::Int,
    )
    U = s.interaction
    if !cb_has_any_bead_terms(U)
        return pair_link(s, a, a′, b, b′, j)
    end
    link = link_geometry(U, a, a′, b, b′, NoShift(), s.cell)
    return sum_terms(t -> has_bead_terms(t) ? 0.0 : term_link_action(s, t, link, s.τ, j), U)
end

@inline function cb_link_terms_action(
        s::System, a::RegVec3, a′::RegVec3, b::RegVec3, b′::RegVec3, j::Int, δ::RegVec3,
    )
    U = s.interaction
    if !cb_has_any_bead_terms(U)
        return pair_link(s, a, a′, b, b′, j, δ)
    end
    link = link_geometry(U, a, a′, b, b′, δ, s.cell)
    return sum_terms(t -> has_bead_terms(t) ? 0.0 : term_link_action(s, t, link, s.τ, j), U)
end

@inline function cb_wl_pair_delta(
        s::System, wl_head, wl_next, c::Int, p::Int,
        δ::RegVec3, xc_old::RegVec3, xc_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    interacting(s.interaction) || return 0.0
    box = s.cell
    M = s.M
    τ = s.τ
    U = s.interaction
    r = s.r
    jc = centre_slice(s)
    @inbounds rp = s.radius[p] # bounds: p ∈ 1:N under the System shape invariant
    nc = grid.ncells
    r_pad = grid.r_cut * (1.0 + 1.0e-9)
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    has_bead = cb_has_any_bead_terms(U)
    has_link = cb_has_any_link_terms(U)
    acc = 0.0
    # bounds: nidx ∈ 1:prod(nc_wl), q ∈ 0:N, j ∈ 1:M under the System shape invariant
    @inbounds for uz in z_span
        nz = wrap_cell(uz, nc[3])
        for uy in y_span
            ny = wrap_cell(uy, nc[2])
            for ux in x_span
                nx = wrap_cell(ux, nc[1])
                nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                q = Int(wl_head[nidx, c])
                while q != 0
                    if q != p
                        qc = cb_load_vec(r, jc, q, Val(D))
                        bound = r_pad + rp + s.radius[q]
                        bound2 = bound * bound
                        if cb_reg_sqdist(xc_old, qc, box, Val(D)) <= bound2 ||
                                cb_reg_sqdist(xc_new, qc, box, Val(D)) <= bound2
                            if has_bead
                                for j in 1:M
                                    pj = cb_load_vec(r, j, p, Val(D))
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    pj_new = RegVec3(
                                        wrap_axis(pj.x1 + δ.x1, box.length[1], box.fold[1]),
                                        D >= 2 ? wrap_axis(pj.x2 + δ.x2, box.length[2], box.fold[2]) : 0.0,
                                        D == 3 ? wrap_axis(pj.x3 + δ.x3, box.length[3], box.fold[3]) : 0.0,
                                        D,
                                    )
                                    rr_old = cb_reg_sqdist(pj, qj, box, Val(D))
                                    rr_new = cb_reg_sqdist(pj_new, qj, box, Val(D))
                                    if rr_old <= r_cut2 || rr_new <= r_cut2
                                        c_j, _ = action_slice_weights(s.action, j)
                                        g_new = cb_bead_terms_sum(U, rr_new)
                                        g_new == Inf && return -Inf
                                        g_old = cb_bead_terms_sum(U, rr_old)
                                        acc -= τ * c_j * (g_new - g_old)
                                    end
                                end
                            end
                            if has_link
                                for j in 1:M
                                    j_next = j == M ? 1 : j + 1
                                    q_next = j == M ? s.next[q] : q
                                    pj = cb_load_vec(r, j, p, Val(D))
                                    pj_next = cb_load_vec(r, j_next, p, Val(D))
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    qj_next = cb_load_vec(r, j_next, q_next, Val(D))
                                    u_new = cb_link_terms_action(s, pj, pj_next, qj, qj_next, j, δ)
                                    u_new == -Inf && return -Inf
                                    u_old = cb_link_terms_action(s, pj, pj_next, qj, qj_next, j)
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
        ::Displace, s::System, wl_head, wl_next, grad_buf, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int, step::Float64,
    ) where {D}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc_wl), c ∈ 1:R
    @inbounds p = Int(wl_head[cell_linear, c])
    p == 0 && return (0, 0)
    box = s.cell
    M = s.M
    τ = s.τ
    r = s.r
    jc = centre_slice(s)
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(1) << 28))
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N, j ∈ 1:M, wl_next[p, c] ∈ 0:N
    @inbounds while p != 0
        if s.next[p] == p
            attempted += 1
            δ1, δ2, δ3, cs = cb_draw_shift(cs, step, Val(D))
            xc_old = cb_load_vec(r, jc, p, Val(D))
            nx1 = wrap_axis(xc_old.x1 + δ1, box.length[1], box.fold[1])
            nx2 = D >= 2 ? wrap_axis(xc_old.x2 + δ2, box.length[2], box.fold[2]) : 0.0
            nx3 = D == 3 ? wrap_axis(xc_old.x3 + δ3, box.length[3], box.fold[3]) : 0.0
            if cb_in_cell(nx1, nx2, nx3, ξ, grid, cell)
                δ = RegVec3(δ1, δ2, δ3, D)
                xc_new = RegVec3(nx1, nx2, nx3, D)
                logratio = 0.0
                for j in 1:M
                    pj = cb_load_vec(r, j, p, Val(D))
                    pj_new = RegVec3(
                        wrap_axis(pj.x1 + δ1, box.length[1], box.fold[1]),
                        D >= 2 ? wrap_axis(pj.x2 + δ2, box.length[2], box.fold[2]) : 0.0,
                        D == 3 ? wrap_axis(pj.x3 + δ3, box.length[3], box.fold[3]) : 0.0,
                        D,
                    )
                    logratio -= τ * (cb_bead_potential(s, pj_new, j, Val(D), grad_buf, cell_linear, c) - s.pot[j, p])
                end
                logratio += cb_wl_pair_delta(s, wl_head, wl_next, c, p, δ, xc_old, xc_new, cell, grid)
                acc, cs = draw_metropolis(cs, logratio)
                if acc
                    accepted += 1
                    for j in 1:M
                        pj = cb_load_vec(r, j, p, Val(D))
                        pj_new = RegVec3(
                            wrap_axis(pj.x1 + δ1, box.length[1], box.fold[1]),
                            D >= 2 ? wrap_axis(pj.x2 + δ2, box.length[2], box.fold[2]) : 0.0,
                            D == 3 ? wrap_axis(pj.x3 + δ3, box.length[3], box.fold[3]) : 0.0,
                            D,
                        )
                        cb_store_vec!(r, j, p, pj_new, Val(D))
                        s.pot[j, p] = cb_bead_potential(s, pj_new, j, Val(D), grad_buf, cell_linear, c)
                    end
                end
            end
        end
        p = Int(wl_next[p, c])
    end
    return (attempted, accepted)
end

# Log-weight change Δ ln π(x + δ; x) for a rigid shift δ of 1-cycle worldline p whose centre
# moves from xc_old to xc_new inside cell C (reusing cb_bead_potential and cb_wl_pair_delta).
@inline function cb_wl_shift_logratio(
        s::System, wl_head, wl_next, grad_buf, cell_linear::Int, c::Int, p::Int,
        δ::RegVec3, xc_old::RegVec3, xc_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    logratio = 0.0
    if !(s.potential isa NoPotential)
        M = s.M
        box = s.cell
        τ = s.τ
        r = s.r
        # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.r and s.pot
        @inbounds for j in 1:M
            pj = cb_load_vec(r, j, p, Val(D))
            pj_new = RegVec3(
                wrap_axis(pj.x1 + δ.x1, box.length[1], box.fold[1]),
                D >= 2 ? wrap_axis(pj.x2 + δ.x2, box.length[2], box.fold[2]) : 0.0,
                D == 3 ? wrap_axis(pj.x3 + δ.x3, box.length[3], box.fold[3]) : 0.0,
                D,
            )
            logratio -= τ * (cb_bead_potential(s, pj_new, j, Val(D), grad_buf, cell_linear, c) - s.pot[j, p])
        end
    end
    return logratio + cb_wl_pair_delta(s, wl_head, wl_next, c, p, δ, xc_old, xc_new, cell, grid)
end

# Canonical whole-worldline checkerboard MultiTryDisplace cell update (1-cycles only).
#
# Acceptance formula (exact detailed balance with zero boundary normalisation ratio,
# docs/derivations.md §41.1):
# For each 1-cycle worldline p (next[p] == p) in active cell C of a grid with cell width
# h_wl > r_cut + 2 * max_radius, define the cell-restricted target weight
#     w_C(z) = (pi(z) / pi(x)) * 1_{z_c in C}
# (zero whenever the shifted centre z_c leaves C).
# 1. Draw K forward shifts delta_k ~ Unif([-step, step]^d), evaluate lw_k = ln w_C(x + delta_k)
#    (-Inf if outside C or hard-core overlap), and select y = x + delta* with probability
#    w_C(y) / sum_k w_C(x + delta_k) via exact online weighted reservoir sampling.
#    If all K forward trials have lw_k == -Inf, reject immediately.
# 2. Draw K - 1 reverse shifts delta*_m ~ Unif([-step, step]^d) from y, set x*_K = x (lw = 0),
#    evaluate lw*_m = ln w_C(y + delta*_m) (-Inf if outside C or hard-core overlap).
# 3. Accept y with probability min(1, (sum_k w_C(y_k)) / (sum_m w_C(x*_m))) in log space.
@inline function cb_update_wl_cell!(
        move::MultiTryDisplace, s::System, wl_head, wl_next, grad_buf, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int, step::Float64,
    ) where {D}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc_wl), c ∈ 1:R
    @inbounds p = Int(wl_head[cell_linear, c])
    p == 0 && return (0, 0)
    box = s.cell
    M = s.M
    r = s.r
    jc = centre_slice(s)
    K = move.trials
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(1) << 28))
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N ≤ capacity, j ∈ 1:M, wl_next[p, c] ∈ 0:N
    @inbounds while p != 0
        if s.next[p] == p
            attempted += 1
            xc_old = cb_load_vec(r, jc, p, Val(D))
            log_sum_y = -Inf
            chosen = RegVec3(0.0, 0.0, 0.0, D)
            xc_chosen = xc_old
            for _ in 1:K
                δ1, δ2, δ3, u_sel, cs = cb_draw_shift_and_uniform(cs, step, Val(D))
                yc1 = wrap_axis(xc_old.x1 + δ1, box.length[1], box.fold[1])
                yc2 = D >= 2 ? wrap_axis(xc_old.x2 + δ2, box.length[2], box.fold[2]) : 0.0
                yc3 = D == 3 ? wrap_axis(xc_old.x3 + δ3, box.length[3], box.fold[3]) : 0.0
                if cb_in_cell(yc1, yc2, yc3, ξ, grid, cell)
                    δ = RegVec3(δ1, δ2, δ3, D)
                    yc = RegVec3(yc1, yc2, yc3, D)
                    lw = cb_wl_shift_logratio(s, wl_head, wl_next, grad_buf, cell_linear, c, p, δ, xc_old, yc, cell, grid)
                    if lw != -Inf
                        first_finite = log_sum_y == -Inf
                        log_sum_y = logaddexp_exact(log_sum_y, lw)
                        if first_finite || u_sel < exp(lw - log_sum_y)
                            chosen = δ
                            xc_chosen = yc
                        end
                    end
                end
            end
            if log_sum_y != -Inf
                log_sum_x = 0.0
                for _ in 1:(K - 1)
                    δ1, δ2, δ3, cs = cb_draw_shift(cs, step, Val(D))
                    rx1 = wrap_axis(xc_chosen.x1 + δ1, box.length[1], box.fold[1])
                    rx2 = D >= 2 ? wrap_axis(xc_chosen.x2 + δ2, box.length[2], box.fold[2]) : 0.0
                    rx3 = D == 3 ? wrap_axis(xc_chosen.x3 + δ3, box.length[3], box.fold[3]) : 0.0
                    if cb_in_cell(rx1, rx2, rx3, ξ, grid, cell)
                        δ_tot = RegVec3(
                            min_image_axis(chosen.x1 + δ1, box.fold[1], box.inverse[1]),
                            D >= 2 ? min_image_axis(chosen.x2 + δ2, box.fold[2], box.inverse[2]) : 0.0,
                            D == 3 ? min_image_axis(chosen.x3 + δ3, box.fold[3], box.inverse[3]) : 0.0,
                            D,
                        )
                        rx = RegVec3(rx1, rx2, rx3, D)
                        lw_ref = cb_wl_shift_logratio(s, wl_head, wl_next, grad_buf, cell_linear, c, p, δ_tot, xc_old, rx, cell, grid)
                        log_sum_x = logaddexp_exact(log_sum_x, lw_ref)
                    end
                end
                acc, cs = draw_metropolis(cs, log_sum_y - log_sum_x)
                if acc
                    accepted += 1
                    for j in 1:M
                        pj = cb_load_vec(r, j, p, Val(D))
                        pj_new = RegVec3(
                            wrap_axis(pj.x1 + chosen.x1, box.length[1], box.fold[1]),
                            D >= 2 ? wrap_axis(pj.x2 + chosen.x2, box.length[2], box.fold[2]) : 0.0,
                            D == 3 ? wrap_axis(pj.x3 + chosen.x3, box.length[3], box.fold[3]) : 0.0,
                            D,
                        )
                        cb_store_vec!(r, j, p, pj_new, Val(D))
                        s.pot[j, p] = cb_bead_potential(s, pj_new, j, Val(D), grad_buf, cell_linear, c)
                    end
                end
            end
        end
        p = Int(wl_next[p, c])
    end
    return (attempted, accepted)
end

@inline function cb_ec_shift_particle!(s::System, p::Int, α::Int, delta::Float64, ::Val{D}) where {D}
    delta == 0.0 && return nothing
    box = s.cell
    len_α = @inbounds box.length[α] # bounds: α ∈ 1:D ≤ 3
    fold_α = @inbounds box.fold[α]  # bounds: α ∈ 1:D ≤ 3
    r = s.r
    has_ext = !(s.potential isa NoPotential)
    v_self = interaction_self_energy(s.interaction)
    # bounds: α ∈ 1:D == size(r, 1), j ∈ 1:M, p ∈ 1:N ≤ capacity
    @inbounds for j in 1:s.M
        r[α, j, p] = wrap_axis(r[α, j, p] + delta, len_α, fold_α)
        if has_ext
            x = cb_load_vec(r, j, p, Val(D))
            s.pot[j, p] = potential(s.potential, x) + v_self
        end
    end
    return nothing
end

# Canonical whole-worldline checkerboard EventChainDisplace cell update (1-cycles only).
#
# Event and lifting rules (exact global balance on the cell-confined conditional measure,
# docs/derivations.md §41.2, §50):
# Let P_1(C) = {p in cell C : next[p] == p} be the k_1 >= 1 mobile 1-cycles in active cell C
# of a grid with h_wl > r_cut + 2 * max_radius. All other particles (neighbors in adjacent
# frozen cells C' != C and any multi-particle cycles with next[q] != q) are static during the
# pass. Run k_1 independent lifted event chains of length move.chain_length:
# - Pick active_p uniformly from P_1(C), axis alpha uniformly in 1:D, direction dir in {-1, +1}.
# - Cell boundary wall along alpha (absent on the exterior side of open-axis edge cells 0 and nc-1),
#   triggering velocity reflection (active_p, dir) -> (active_p, -dir).
# - External potential V(r_p): exact external_event_distance, triggering velocity reflection.
# - Pair factor (active_p, q) over the neighborhood of C: exact pair_event_distance.
#   If q in P_1(C) (same cell and next[q] == q): forward pair lifting (active_p, dir) -> (q, dir).
#   Otherwise (frozen neighbor cell or multi-particle cycle): velocity reflection (active_p, dir) -> (active_p, -dir).
# Not inlined: the cell receives the system by reference, where the inlined body copies it for every pair event.
@noinline function cb_update_wl_cell!(
        move::EventChainDisplace, s::System, wl_head, wl_next, ::Any, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int, ::Float64,
    ) where {D}
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc_wl), c ∈ 1:R
    @inbounds first_p = Int(wl_head[cell_linear, c])
    first_p == 0 && return (0, 0)
    k1 = 0
    cur = first_p
    # bounds: cur ∈ 0:N ≤ capacity on s.next and wl_next
    @inbounds while cur != 0
        s.next[cur] == cur && (k1 += 1)
        cur = Int(wl_next[cur, c])
    end
    k1 == 0 && return (0, 0)
    nc_wl = grid.ncells
    per = grid.periodic
    box = s.cell
    jc = centre_slice(s)
    r = s.r
    U = s.interaction
    has_ext = !(s.potential isa NoPotential)
    has_int = interacting(U)
    is_pruned = pruned(s)
    ctx = ec_context(U)
    ext_ctx = external_ec_context(s.potential)
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    ℓ_total = move.chain_length
    ℓ_tol = 1.0e-14 * ℓ_total
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(1) << 28))
    # bounds: cell coordinates, wl_head/wl_next ∈ 0:N ≤ capacity, α ∈ 1:D, jc ∈ 1:M
    @inbounds for _ in 1:k1
        u_p, u_α, cs = draw_uniform2(cs)
        idx_p = clamped_floor(u_p * k1, 0, k1 - 1) + 1
        active_p = 0
        seen = 0
        cur = first_p
        while cur != 0
            if s.next[cur] == cur
                seen += 1
                if seen == idx_p
                    active_p = cur
                    break
                end
            end
            cur = Int(wl_next[cur, c])
        end
        α = clamped_floor(u_α * D, 0, D - 1) + 1
        u_dir, cs = draw_uniform(cs)
        dir = u_dir < 0.5 ? 1.0 : -1.0
        c_α = α == 1 ? cell.cx : (α == 2 ? cell.cy : cell.cz)
        s_raw_α = α == 1 ? ξ[1] : (α == 2 ? ξ[2] : ξ[3])
        h_α = grid.width[α]
        half_h = 0.5 * h_α
        half_grid_α = grid.half[α]
        per_α = per[α]
        nc_α = nc_wl[α]
        len_α = box.length[α]
        fold_α = box.fold[α]
        inv_α = box.inverse[α]
        halfL_α = 0.5 * len_α
        ξ_α = cb_axis_shift(s_raw_α, h_α, per_α)
        x_mid_α = wrap_axis((c_α + 0.5) * h_α + ξ_α - half_grid_α, len_α, fold_α)
        ℓ_rem = ℓ_total
        while ℓ_rem > ℓ_tol
            block, cs = draw_block(cs)
            key = EventKey(join64(block[1], block[2]))
            s_best = min(ℓ_rem, halfL_α)
            winner = 0
            x_c = r[α, jc, active_p]
            exterior = !per_α && (dir < 0.0 ? c_α == 0 : c_α == nc_α - 1)
            s_wall = exterior ? Inf : max(0.0, half_h - dir * min_image_axis(x_c - x_mid_α, fold_α, inv_α))
            if s_wall < s_best
                s_best = s_wall
                winner = -1
            end
            if s_best > 0.0
                if has_ext
                    s_ev = external_event_distance(s.potential, s, active_p, α, dir, s_best, key, ext_ctx)
                    if s_ev < s_best
                        s_best = s_ev
                        winner = -1
                    end
                end
                if has_int && s_best > 0.0
                    for uz in z_span
                        nz = wrap_cell(uz, nc_wl[3])
                        for uy in y_span
                            ny = wrap_cell(uy, nc_wl[2])
                            for ux in x_span
                                nx = wrap_cell(ux, nc_wl[1])
                                nidx = cb_linear_cell(nx, ny, nz, nc_wl, Val(D))
                                same_cell = (nidx == cell_linear)
                                q = Int(wl_head[nidx, c])
                                while q != 0
                                    if q != active_p
                                        if !is_pruned || !transverse_apart(s, active_p, q, α, jc)
                                            s_ev = pair_event_distance(U, s, active_p, q, α, dir, s_best, key, 1.0, ctx)
                                            if s_ev < s_best
                                                s_best = s_ev
                                                winner = (same_cell && s.next[q] == q) ? q : -1
                                            end
                                        end
                                    end
                                    q = Int(wl_next[q, c])
                                end
                            end
                        end
                    end
                end
            end
            cb_ec_shift_particle!(s, active_p, α, dir * s_best, Val(D))
            ℓ_rem -= s_best
            if winner > 0
                active_p = winner
            elseif winner < 0
                dir = -dir
            end
        end
    end
    return (k1, k1)
end

# Per-chain generic whole-cycle worldline pass (`Displace`, `MultiTryDisplace`, or
# `EventChainDisplace`) used when the cell-parallel worldline grid cannot run on chain `c`
# (wide worldlines with `L / (r_cut + 2 * max_radius) < 4`, coupled fourth-order forces, open
# worm in `Sector.G`, or all particles in multi-particle exchange cycles). Callers synchronise
# caches (`cb_sync_system_caches!`) before calling. Because `N`, `next`, `max_radius`, and
# `sector` are strict invariants of every rigid worldline move, switching on `wl_mode`
# preserves exact detailed/global balance (docs/derivations.md §38, §41).
@noinline function cb_wl_fallback_chain!(
        s::System, d_move::Displace, step, counts, tune_att, tune_acc,
        c::Int, worldline_sweeps::Int, tune::Bool,
    )
    N = nparticles(s)
    N == 0 && return nothing
    # bounds: c ∈ 1:R on step, counts, tune_att, tune_acc
    @inbounds d_move.step[] = step[c]
    att = 0
    acc = 0
    ctx = Solo(s)
    for _ in 1:worldline_sweeps
        for _ in 1:N
            att += 1
            acc += Int(attempt!(d_move, s, ctx))
        end
    end
    # bounds: cell index 1 ∈ 1:ncells_color, k = 2, c ∈ 1:R; exclusive with wl_mode == 1
    @inbounds begin
        cb_count!(counts, 1, 2, c, att, acc)
        if tune
            tune_att[1, c] += att % Int32
            tune_acc[1, c] += acc % Int32
        end
    end
    return nothing
end

@noinline function cb_wl_fallback_chain!(
        s::System, mt_move::MultiTryDisplace, step, counts, tune_att, tune_acc,
        c::Int, worldline_sweeps::Int, tune::Bool,
    )
    N = nparticles(s)
    N == 0 && return nothing
    # bounds: c ∈ 1:R on step, counts, tune_att, tune_acc
    @inbounds mt_move.step[] = step[c]
    att = 0
    acc = 0
    ctx = Solo(s)
    for _ in 1:worldline_sweeps
        for _ in 1:N
            att += 1
            acc += Int(attempt!(mt_move, s, ctx))
        end
    end
    # bounds: cell index 1 ∈ 1:ncells_color, k = 2, c ∈ 1:R; exclusive with wl_mode == 1
    @inbounds begin
        cb_count!(counts, 1, 2, c, att, acc)
        if tune
            tune_att[1, c] += att % Int32
            tune_acc[1, c] += acc % Int32
        end
    end
    return nothing
end

@noinline function cb_wl_fallback_chain!(
        s::System, ec_move::EventChainDisplace, ::Any, counts, ::Any, ::Any,
        c::Int, worldline_sweeps::Int, ::Bool,
    )
    N = nparticles(s)
    (N == 0 || sector(s) != Sector.Z) && return nothing
    att = 0
    acc = 0
    ctx = Solo(s)
    for _ in 1:worldline_sweeps
        for _ in 1:N
            att += 1
            acc += Int(attempt!(ec_move, s, ctx))
        end
    end
    # bounds: cell index 1 ∈ 1:ncells_color, k = 2, c ∈ 1:R; exclusive with wl_mode == 1
    @inbounds cb_count!(counts, 1, 2, c, att, acc)
    return nothing
end

# Per-chain canonical worm pass (`OpenClose`, `AdvanceRecede`, `Swap`) on `CheckerboardEx`:
# reuses `select_and_step!` from `src/run.jl` with zero duplicated worm physics. Callers
# synchronise caches (`cb_sync_system_caches!`) before calling.
@noinline function cb_worm_chain!(s::System, wmoves::Tuple, wcum::Tuple, nsteps::Int, tune::Bool)
    ctx = Solo(s)
    for _ in 1:nsteps
        select_and_step!(wmoves, wcum, uniform(s.choices), s, tune, ctx, Inlined())
        refit_cells!(s)
    end
    return nothing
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
    # bounds: perm_buf has shape (3, 2 * (permute_m - 1), ncells_color, R) fixed by CheckerboardState; col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds return RegVec3(perm_buf[1, col_idx, cell_in_col, c], 0.0, 0.0, 1)
end
@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{2})
    # bounds: perm_buf has shape (3, 2 * (permute_m - 1), ncells_color, R) fixed by CheckerboardState; col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds return RegVec3(perm_buf[1, col_idx, cell_in_col, c], perm_buf[2, col_idx, cell_in_col, c], 0.0, 2)
end
@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{3})
    # bounds: perm_buf has shape (3, 2 * (permute_m - 1), ncells_color, R) fixed by CheckerboardState; col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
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
    ) where {D}
    # bounds: p ∈ 1:N, j ∈ (j0+1):M ⊆ 1:M under the System shape invariant
    @inbounds for j in (j0 + 1):M
        x1 = r[1, j, p]
        x2 = D >= 2 ? r[2, j, p] : 0.0
        x3 = D == 3 ? r[3, j, p] : 0.0
        cb_in_cell(x1, x2, x3, ξ, grid, cell) || return false
    end
    return true
end

@inline function cb_propose_perm_bridge!(
        perm_buf, slot_offset::Int, cell_in_col::Int, c::Int,
        s::System, a::RegVec3, b::RegVec3, m::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
        cs::CellStream,
    ) where {D}
    box = s.cell
    nc = grid.ncells
    τ = s.τ
    λ = s.λ
    c_img = 1.0 / (4.0 * λ * τ * m)
    Δ1, image1, cs = cb_link_image(cs, b.x1 - a.x1, box, 1, c_img)
    end1 = a.x1 + Δ1 + image1
    cur1 = a.x1
    end2 = 0.0
    cur2 = 0.0
    if D >= 2
        Δ2, image2, cs = cb_link_image(cs, b.x2 - a.x2, box, 2, c_img)
        end2 = a.x2 + Δ2 + image2
        cur2 = a.x2
    end
    end3 = 0.0
    cur3 = 0.0
    if D == 3
        Δ3, image3, cs = cb_link_image(cs, b.x3 - a.x3, box, 3, c_img)
        end3 = a.x3 + Δ3 + image3
        cur3 = a.x3
    end
    # bounds: slot_offset + i ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds for i in 1:(m - 1)
        K = m - i + 1
        α = (K - 1) / K
        σ = sqrt(2.0 * λ * τ * α)
        z1, z2, z3, cs = cb_draw_normals(cs, Val(D))
        cur1 = α * cur1 + (1.0 - α) * end1 + σ * z1
        w1 = wrap_axis(cur1, box.length[1], box.fold[1])
        cb_cell_coord(w1, ξ[1], grid, 1) == cell.cx || return false, cs
        w2 = 0.0
        if D >= 2
            cur2 = α * cur2 + (1.0 - α) * end2 + σ * z2
            w2 = wrap_axis(cur2, box.length[2], box.fold[2])
            cb_cell_coord(w2, ξ[2], grid, 2) == cell.cy || return false, cs
        end
        w3 = 0.0
        if D == 3
            cur3 = α * cur3 + (1.0 - α) * end3 + σ * z3
            w3 = wrap_axis(cur3, box.length[3], box.fold[3])
            cb_cell_coord(w3, ξ[3], grid, 3) == cell.cz || return false, cs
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
    has_bead = cb_has_any_bead_terms(U)
    has_link = cb_has_any_link_terms(U)
    !has_link && m == 1 && return 0.0
    box = s.cell
    M = s.M
    τ = s.τ
    r = s.r
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    m1 = m - 1
    logratio = 0.0
    # bounds: j, j_next ∈ 1:M, nidx ∈ 1:prod(nc), w, w_next ∈ 0:N,
    # perm_buf columns ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds if has_bead && m > 1
        for i in 1:m1
            j = j0 + i
            c_j, _ = action_slice_weights(s.action, j)
            xp_old = cb_load_vec(r, j, p, Val(D))
            xq_old = cb_load_vec(r, j, q, Val(D))
            xp_new = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
            xq_new = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
            rr_old = cb_reg_sqdist(xp_old, xq_old, box, Val(D))
            rr_new = cb_reg_sqdist(xp_new, xq_new, box, Val(D))
            if rr_old <= r_cut2 || rr_new <= r_cut2
                g_new = cb_bead_terms_sum(U, rr_new)
                g_new == Inf && return -Inf
                logratio -= τ * c_j * (g_new - cb_bead_terms_sum(U, rr_old))
            end
            for uz in z_span
                nz = wrap_cell(uz, nc[3])
                for uy in y_span
                    ny = wrap_cell(uy, nc[2])
                    for ux in x_span
                        nx = wrap_cell(ux, nc[1])
                        nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                        w = Int(head[nidx, j, c])
                        while w != 0
                            if w != p && w != q
                                xw = cb_load_vec(r, j, w, Val(D))
                                rr_po = cb_reg_sqdist(xp_old, xw, box, Val(D))
                                rr_pnew = cb_reg_sqdist(xp_new, xw, box, Val(D))
                                if rr_po <= r_cut2 || rr_pnew <= r_cut2
                                    g_new = cb_bead_terms_sum(U, rr_pnew)
                                    g_new == Inf && return -Inf
                                    logratio -= τ * c_j * (g_new - cb_bead_terms_sum(U, rr_po))
                                end
                                rr_qo = cb_reg_sqdist(xq_old, xw, box, Val(D))
                                rr_qn = cb_reg_sqdist(xq_new, xw, box, Val(D))
                                if rr_qo <= r_cut2 || rr_qn <= r_cut2
                                    g_new = cb_bead_terms_sum(U, rr_qn)
                                    g_new == Inf && return -Inf
                                    logratio -= τ * c_j * (g_new - cb_bead_terms_sum(U, rr_qo))
                                end
                            end
                            w = Int(next[w, j, c])
                        end
                    end
                end
            end
        end
    end
    # bounds: j = j0 + i ∈ 1:M, j_next ∈ 1:M, nidx ∈ 1:prod(nc), w ∈ 0:N ≤ capacity,
    # s.next[w] ∈ 1:N, perm_buf columns ∈ 1:(2*(m-1)) with m ≤ permute_m fixed by CheckerboardState,
    # cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds if has_link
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
            u_mut_new = cb_link_terms_action(s, xp_new, xp_n_new, xq_new, xq_n_new, j)
            u_mut_new == -Inf && return -Inf
            u_mut_old = cb_link_terms_action(s, xp_old, xp_n_old, xq_old, xq_n_old, j)
            logratio += u_mut_new - u_mut_old
            for uz in z_span
                nz = wrap_cell(uz, nc[3])
                for uy in y_span
                    ny = wrap_cell(uy, nc[2])
                    for ux in x_span
                        nx = wrap_cell(ux, nc[1])
                        nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                        w = Int(head[nidx, j, c])
                        while w != 0
                            if w != p && w != q
                                xw = cb_load_vec(r, j, w, Val(D))
                                rr_po = cb_reg_sqdist(xp_old, xw, box, Val(D))
                                rr_pnew = cb_reg_sqdist(xp_new, xw, box, Val(D))
                                rr_qo = cb_reg_sqdist(xq_old, xw, box, Val(D))
                                rr_qn = cb_reg_sqdist(xq_new, xw, box, Val(D))
                                hit_p = rr_po <= r_cut2 || rr_pnew <= r_cut2
                                hit_q = rr_qo <= r_cut2 || rr_qn <= r_cut2
                                if hit_p || hit_q
                                    w_next = j == M ? s.next[w] : w
                                    xw_next = cb_load_vec(r, j_next, w_next, Val(D))
                                    if hit_p
                                        u_new = cb_link_terms_action(s, xp_new, xp_n_new, xw, xw_next, j)
                                        u_new == -Inf && return -Inf
                                        u_old = cb_link_terms_action(s, xp_old, xp_n_old, xw, xw_next, j)
                                        logratio += u_new - u_old
                                    end
                                    if hit_q
                                        u_new = cb_link_terms_action(s, xq_new, xq_n_new, xw, xw_next, j)
                                        u_new == -Inf && return -Inf
                                        u_old = cb_link_terms_action(s, xq_old, xq_n_old, xw, xw_next, j)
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

@inline function cb_permute_force_delta(
        s::System, head, next, perm_buf, grad_buf, cell_in_col::Int, c::Int,
        p::Int, q::Int, j0::Int, m::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    box = s.cell
    U = s.interaction
    r = s.r
    F = s.force_cache.forces
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    m1 = m - 1
    logratio = 0.0
    # bounds: p, q, w ∈ 1:N ≤ capacity, j ∈ (j0+1):M ⊆ 1:M, nidx ∈ 1:prod(nc), perm_buf columns ∈ 1:(2*m1)
    @inbounds for i in 1:m1
        j = j0 + i
        fw = force_weight(s, j)
        fw == 0.0 && continue
        xp_old = cb_load_vec(r, j, p, Val(D))
        xq_old = cb_load_vec(r, j, q, Val(D))
        xp_new = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
        xq_new = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
        fp_o1 = F[1, j, p]
        fp_o2 = D >= 2 ? F[2, j, p] : 0.0
        fp_o3 = D == 3 ? F[3, j, p] : 0.0
        fq_o1 = F[1, j, q]
        fq_o2 = D >= 2 ? F[2, j, q] : 0.0
        fq_o3 = D == 3 ? F[3, j, q] : 0.0
        ΔF2 = -((fp_o1 * fp_o1 + fp_o2 * fp_o2) + fp_o3 * fp_o3) -
            ((fq_o1 * fq_o1 + fq_o2 * fq_o2) + fq_o3 * fq_o3)
        _, fp_n1, fp_n2, fp_n3 = cb_potential_and_gradient(s.potential, xp_new, Val(D), grad_buf, cell.linear, j, c)
        _, fq_n1, fq_n2, fq_n3 = cb_potential_and_gradient(s.potential, xq_new, Val(D), grad_buf, cell.linear, j, c)
        # Mutual pair (p, q) at new positions: force on p is +g * (xp_new - xq_new)
        dpq1 = min_image_axis(xp_new.x1 - xq_new.x1, box.fold[1], box.inverse[1])
        dpq2 = D >= 2 ? min_image_axis(xp_new.x2 - xq_new.x2, box.fold[2], box.inverse[2]) : 0.0
        dpq3 = D == 3 ? min_image_axis(xp_new.x3 - xq_new.x3, box.fold[3], box.inverse[3]) : 0.0
        rr_pq = (dpq1 * dpq1 + dpq2 * dpq2) + dpq3 * dpq3
        if rr_pq <= r_cut2
            gpq = pair_gradient(U, rr_pq)
            fp_n1 += gpq * dpq1
            fq_n1 -= gpq * dpq1
            if D >= 2
                fp_n2 += gpq * dpq2
                fq_n2 -= gpq * dpq2
            end
            if D == 3
                fp_n3 += gpq * dpq3
                fq_n3 -= gpq * dpq3
            end
        end
        for uz in z_span
            nz = wrap_cell(uz, nc[3])
            for uy in y_span
                ny = wrap_cell(uy, nc[2])
                for ux in x_span
                    nx = wrap_cell(ux, nc[1])
                    nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                    w = Int(head[nidx, j, c])
                    while w != 0
                        if w != p && w != q
                            xw = cb_load_vec(r, j, w, Val(D))
                            dpo1 = min_image_axis(xw.x1 - xp_old.x1, box.fold[1], box.inverse[1])
                            dpo2 = D >= 2 ? min_image_axis(xw.x2 - xp_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            dpo3 = D == 3 ? min_image_axis(xw.x3 - xp_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rpo = (dpo1 * dpo1 + dpo2 * dpo2) + dpo3 * dpo3
                            dpn1 = min_image_axis(xw.x1 - xp_new.x1, box.fold[1], box.inverse[1])
                            dpn2 = D >= 2 ? min_image_axis(xw.x2 - xp_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dpn3 = D == 3 ? min_image_axis(xw.x3 - xp_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rpn = (dpn1 * dpn1 + dpn2 * dpn2) + dpn3 * dpn3
                            dqo1 = min_image_axis(xw.x1 - xq_old.x1, box.fold[1], box.inverse[1])
                            dqo2 = D >= 2 ? min_image_axis(xw.x2 - xq_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            dqo3 = D == 3 ? min_image_axis(xw.x3 - xq_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rqo = (dqo1 * dqo1 + dqo2 * dqo2) + dqo3 * dqo3
                            dqn1 = min_image_axis(xw.x1 - xq_new.x1, box.fold[1], box.inverse[1])
                            dqn2 = D >= 2 ? min_image_axis(xw.x2 - xq_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dqn3 = D == 3 ? min_image_axis(xw.x3 - xq_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rqn = (dqn1 * dqn1 + dqn2 * dqn2) + dqn3 * dqn3
                            if rpo <= r_cut2 || rpn <= r_cut2 || rqo <= r_cut2 || rqn <= r_cut2
                                gpo = rpo <= r_cut2 ? pair_gradient(U, rpo) : 0.0
                                gpn = rpn <= r_cut2 ? pair_gradient(U, rpn) : 0.0
                                gqo = rqo <= r_cut2 ? pair_gradient(U, rqo) : 0.0
                                gqn = rqn <= r_cut2 ? pair_gradient(U, rqn) : 0.0
                                fw_o1 = F[1, j, w]
                                fw_n1 = fw_o1 - gpo * dpo1 + gpn * dpn1 - gqo * dqo1 + gqn * dqn1
                                ΔF2 += fw_n1 * fw_n1 - fw_o1 * fw_o1
                                fp_n1 -= gpn * dpn1
                                fq_n1 -= gqn * dqn1
                                if D >= 2
                                    fw_o2 = F[2, j, w]
                                    fw_n2 = fw_o2 - gpo * dpo2 + gpn * dpn2 - gqo * dqo2 + gqn * dqn2
                                    ΔF2 += fw_n2 * fw_n2 - fw_o2 * fw_o2
                                    fp_n2 -= gpn * dpn2
                                    fq_n2 -= gqn * dqn2
                                end
                                if D == 3
                                    fw_o3 = F[3, j, w]
                                    fw_n3 = fw_o3 - gpo * dpo3 + gpn * dpn3 - gqo * dqo3 + gqn * dqn3
                                    ΔF2 += fw_n3 * fw_n3 - fw_o3 * fw_o3
                                    fp_n3 -= gpn * dpn3
                                    fq_n3 -= gqn * dqn3
                                end
                            end
                        end
                        w = Int(next[w, j, c])
                    end
                end
            end
        end
        ΔF2 += ((fp_n1 * fp_n1 + fp_n2 * fp_n2) + fp_n3 * fp_n3) +
            ((fq_n1 * fq_n1 + fq_n2 * fq_n2) + fq_n3 * fq_n3)
        isfinite(ΔF2) || return -Inf
        logratio -= fw * ΔF2
    end
    return logratio
end

@inline function cb_permute_force_commit_slice!(
        s::System, head, next, grad_buf, j::Int, c::Int, p::Int, q::Int,
        xp_old::RegVec3, xq_old::RegVec3, xp_new::RegVec3, xq_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    force_weight(s, j) == 0.0 && return nothing
    box = s.cell
    U = s.interaction
    r = s.r
    F = s.force_cache.forces
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    # bounds: p, q, w ∈ 1:N ≤ capacity, j ∈ 1:M, nidx ∈ 1:prod(nc), c ∈ 1:R
    @inbounds begin
        _, fp_n1, fp_n2, fp_n3 = cb_potential_and_gradient(s.potential, xp_new, Val(D), grad_buf, cell.linear, j, c)
        _, fq_n1, fq_n2, fq_n3 = cb_potential_and_gradient(s.potential, xq_new, Val(D), grad_buf, cell.linear, j, c)
        dpq1 = min_image_axis(xp_new.x1 - xq_new.x1, box.fold[1], box.inverse[1])
        dpq2 = D >= 2 ? min_image_axis(xp_new.x2 - xq_new.x2, box.fold[2], box.inverse[2]) : 0.0
        dpq3 = D == 3 ? min_image_axis(xp_new.x3 - xq_new.x3, box.fold[3], box.inverse[3]) : 0.0
        rr_pq = (dpq1 * dpq1 + dpq2 * dpq2) + dpq3 * dpq3
        if rr_pq <= r_cut2
            gpq = pair_gradient(U, rr_pq)
            fp_n1 += gpq * dpq1
            fq_n1 -= gpq * dpq1
            if D >= 2
                fp_n2 += gpq * dpq2
                fq_n2 -= gpq * dpq2
            end
            if D == 3
                fp_n3 += gpq * dpq3
                fq_n3 -= gpq * dpq3
            end
        end
        for uz in z_span
            nz = wrap_cell(uz, nc[3])
            for uy in y_span
                ny = wrap_cell(uy, nc[2])
                for ux in x_span
                    nx = wrap_cell(ux, nc[1])
                    nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                    w = Int(head[nidx, j, c])
                    while w != 0
                        if w != p && w != q
                            xw = cb_load_vec(r, j, w, Val(D))
                            dpo1 = min_image_axis(xw.x1 - xp_old.x1, box.fold[1], box.inverse[1])
                            dpo2 = D >= 2 ? min_image_axis(xw.x2 - xp_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            dpo3 = D == 3 ? min_image_axis(xw.x3 - xp_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rpo = (dpo1 * dpo1 + dpo2 * dpo2) + dpo3 * dpo3
                            dpn1 = min_image_axis(xw.x1 - xp_new.x1, box.fold[1], box.inverse[1])
                            dpn2 = D >= 2 ? min_image_axis(xw.x2 - xp_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dpn3 = D == 3 ? min_image_axis(xw.x3 - xp_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rpn = (dpn1 * dpn1 + dpn2 * dpn2) + dpn3 * dpn3
                            dqo1 = min_image_axis(xw.x1 - xq_old.x1, box.fold[1], box.inverse[1])
                            dqo2 = D >= 2 ? min_image_axis(xw.x2 - xq_old.x2, box.fold[2], box.inverse[2]) : 0.0
                            dqo3 = D == 3 ? min_image_axis(xw.x3 - xq_old.x3, box.fold[3], box.inverse[3]) : 0.0
                            rqo = (dqo1 * dqo1 + dqo2 * dqo2) + dqo3 * dqo3
                            dqn1 = min_image_axis(xw.x1 - xq_new.x1, box.fold[1], box.inverse[1])
                            dqn2 = D >= 2 ? min_image_axis(xw.x2 - xq_new.x2, box.fold[2], box.inverse[2]) : 0.0
                            dqn3 = D == 3 ? min_image_axis(xw.x3 - xq_new.x3, box.fold[3], box.inverse[3]) : 0.0
                            rqn = (dqn1 * dqn1 + dqn2 * dqn2) + dqn3 * dqn3
                            if rpo <= r_cut2 || rpn <= r_cut2 || rqo <= r_cut2 || rqn <= r_cut2
                                gpo = rpo <= r_cut2 ? pair_gradient(U, rpo) : 0.0
                                gpn = rpn <= r_cut2 ? pair_gradient(U, rpn) : 0.0
                                gqo = rqo <= r_cut2 ? pair_gradient(U, rqo) : 0.0
                                gqn = rqn <= r_cut2 ? pair_gradient(U, rqn) : 0.0
                                F[1, j, w] = F[1, j, w] - gpo * dpo1 + gpn * dpn1 - gqo * dqo1 + gqn * dqn1
                                fp_n1 -= gpn * dpn1
                                fq_n1 -= gqn * dqn1
                                if D >= 2
                                    F[2, j, w] = F[2, j, w] - gpo * dpo2 + gpn * dpn2 - gqo * dqo2 + gqn * dqn2
                                    fp_n2 -= gpn * dpn2
                                    fq_n2 -= gqn * dqn2
                                end
                                if D == 3
                                    F[3, j, w] = F[3, j, w] - gpo * dpo3 + gpn * dpn3 - gqo * dqo3 + gqn * dqn3
                                    fp_n3 -= gpn * dpn3
                                    fq_n3 -= gqn * dqn3
                                end
                            end
                        end
                        w = Int(next[w, j, c])
                    end
                end
            end
        end
        F[1, j, p] = fp_n1
        F[1, j, q] = fq_n1
        if D >= 2
            F[2, j, p] = fp_n2
            F[2, j, q] = fq_n2
        end
        if D == 3
            F[3, j, p] = fp_n3
            F[3, j, q] = fq_n3
        end
    end
    return nothing
end

@inline function cb_update_permute_cell!(
        s::System, head, next, perm_buf, perm_pot, grad_buf, cell_in_col::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, m::Int, ξ::NTuple{3, Float64},
        stream::SweepStream, pass_idx::Int, can_open::Val{CAN_OPEN},
    ) where {D, CAN_OPEN}
    (cb_worm_open(s, can_open) || nparticles(s) < 2) && return (0, 0)
    M = s.M
    j0 = M - m + 1
    cell_linear = cell.linear
    # bounds: cell_linear ∈ 1:prod(nc), j0 ∈ 1:M, c ∈ 1:R
    @inbounds first_p = Int(head[cell_linear, j0, c])
    first_p == 0 && return (0, 0)
    r = s.r
    # Count eligible particles in cell_linear on slices j0..M.
    k = 0
    cur = first_p
    # bounds: cur ∈ 0:N
    @inbounds while cur != 0
        if m == 1 || cb_perm_eligible(r, cur, j0, M, cell, grid, ξ)
            k += 1
        end
        cur = Int(next[cur, j0, c])
    end
    k < 2 && return (0, 0)
    τ = s.τ
    t = m * τ
    m1 = m - 1
    coupled = coupled_forces(s)
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(3) << 28))
    accepted = 0
    # bounds: p, q, p_next, q_next ∈ 1:N, j ∈ j0:M ⊆ 1:M, perm_buf/perm_pot sized for m1
    @inbounds for _ in 1:k
        u1, u2, cs = draw_uniform2(cs)
        i1 = clamped_floor(u1 * k, 0, k - 1) + 1
        i2 = clamped_floor(u2 * (k - 1), 0, k - 2) + 1
        i2 >= i1 && (i2 += 1)
        p = 0
        q = 0
        seen = 0
        cur = first_p
        while cur != 0
            if m == 1 || cb_perm_eligible(r, cur, j0, M, cell, grid, ξ)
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
                    vp = cb_bead_potential(s, xp_new, j, Val(D), grad_buf, cell_linear, c)
                    vq = cb_bead_potential(s, xq_new, j, Val(D), grad_buf, cell_linear, c)
                    perm_pot[i, cell_in_col, c] = vp
                    perm_pot[m1 + i, cell_in_col, c] = vq
                    logratio -= τ * ((vp - s.pot[j, p]) + (vq - s.pot[j, q]))
                end
            end
            logratio += cb_permute_pair_delta(
                s, head, next, perm_buf, cell_in_col, c, p, q, bp, bq, j0, m,
                cell, grid,
            )
            if coupled && m >= 2 && isfinite(logratio)
                logratio += cb_permute_force_delta(
                    s, head, next, perm_buf, grad_buf, cell_in_col, c, p, q, j0, m, cell, grid,
                )
            end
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
                        xp_new = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
                        xq_new = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
                        if coupled
                            xp_old = cb_load_vec(r, j, p, Val(D))
                            xq_old = cb_load_vec(r, j, q, Val(D))
                            cb_permute_force_commit_slice!(
                                s, head, next, grad_buf, j, c, p, q,
                                xp_old, xq_old, xp_new, xq_new, cell, grid,
                            )
                        end
                        cb_store_vec!(r, j, p, xp_new, Val(D))
                        cb_store_vec!(r, j, q, xq_new, Val(D))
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
    box = s.cell
    p1 = isfinite(box.length[1])
    p2 = D >= 2 && isfinite(box.length[2])
    p3 = D == 3 && isfinite(box.length[3])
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
        if p1
            Δ1 = min_image_axis(r[1, j_next, p_next] - r[1, j, p], box.fold[1], box.inverse[1])
            s1 += Δ1
            a1 = abs(Δ1)
            reach = ifelse(a1 > reach, a1, reach)
        end
        if p2
            Δ2 = min_image_axis(r[2, j_next, p_next] - r[2, j, p], box.fold[2], box.inverse[2])
            s2 += Δ2
            a2 = abs(Δ2)
            reach = ifelse(a2 > reach, a2, reach)
        end
        if p3
            Δ3 = min_image_axis(r[3, j_next, p_next] - r[3, j, p], box.fold[3], box.inverse[3])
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
        g_buf::AbstractVector{Float64}, can_open::Val{CAN_OPEN},
    ) where {D, CAN_OPEN}
    cell_linear = cell.linear
    if cb_worm_open(s, can_open)
        @inbounds cv_pot[cell_linear, j, c] = 0.0 # bounds: cell_linear ∈ 1:prod(nc), j ∈ 1:M, c ∈ 1:R
        return nothing
    end
    box = s.cell
    M = s.M
    τ = s.τ
    λ = s.λ
    U = s.interaction
    r = s.r
    delta = o.delta
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    has_ext = !(s.potential isa NoPotential)
    is_inter = interacting(U)
    total = 0.0
    # bounds: cell_linear, nidx ∈ 1:prod(nc), j ∈ 1:M, p, q ∈ 1:N, g_buf has length D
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
                for uz in z_span
                    nz = wrap_cell(uz, nc[3])
                    for uy in y_span
                        ny = wrap_cell(uy, nc[2])
                        for ux in x_span
                            nx = wrap_cell(ux, nc[1])
                            nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                            q = Int(head[nidx, j, c])
                            while q != 0
                                if q > p
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    if cb_reg_sqdist(pj, qj, box, Val(D)) <= r_cut2
                                        total += centroid_pair_virial(U, r, s.next, delta, p, q, j, M, D, box, τ, λ, 1.0)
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

# The number of cells on each axis that a pair within `rmax` can lie apart.
@inline cb_gr_reach(rmax::Float64, axes::GridAxes) =
    ntuple(d -> floor(Int, rmax * (1.0 + 1.0e-9) * axes.inv_cell[d]) + 1, Val(3))

# The phase k ⋅ r of a bead over 2π, with `k` in units of 2π.
Base.@propagate_inbounds @inline cb_itcf_phase(r, j::Int, p::Int, k::NTuple{3, Float64}, ::Val{1}) = k[1] * r[1, j, p]
Base.@propagate_inbounds @inline cb_itcf_phase(r, j::Int, p::Int, k::NTuple{3, Float64}, ::Val{2}) =
    k[1] * r[1, j, p] + k[2] * r[2, j, p]
Base.@propagate_inbounds @inline cb_itcf_phase(r, j::Int, p::Int, k::NTuple{3, Float64}, ::Val{3}) =
    (k[1] * r[1, j, p] + k[2] * r[2, j, p]) + k[3] * r[3, j, p]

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
    cb_record_attempts!(moves, counts)
    return nothing
end
cb_record_attempts!(::Tuple{}, ::NamedTuple) = nothing
function cb_record_attempts!(moves::Tuple, counts::NamedTuple)
    cb_record_attempts!(first(moves), counts)
    return cb_record_attempts!(Base.tail(moves), counts)
end
cb_record_attempts!(m::Reshape, counts::NamedTuple) = add_attempts!(m.stats, counts.bead...)
cb_record_attempts!(m::Displace, counts::NamedTuple) = add_attempts!(m.stats, counts.worldline...)
cb_record_attempts!(m::MultiTryDisplace, counts::NamedTuple) = add_attempts!(m.stats, counts.worldline...)
cb_record_attempts!(m::EventChainDisplace, counts::NamedTuple) = add_attempts!(m.stats, counts.worldline...)
cb_record_attempts!(m::Permute, counts::NamedTuple) = add_attempts!(m.stats, counts.permute...)
cb_record_attempts!(::OpenClose, ::NamedTuple) = nothing
cb_record_attempts!(::AdvanceRecede, ::NamedTuple) = nothing
cb_record_attempts!(::Swap, ::NamedTuple) = nothing

cb_writeback_worm!(::Tuple{}, ::Tuple{}) = nothing
function cb_writeback_worm!(dst::Tuple, src::Tuple)
    cb_writeback_one_worm!(first(dst), first(src))
    return cb_writeback_worm!(Base.tail(dst), Base.tail(src))
end
cb_writeback_one_worm!(dst::OpenClose, src::OpenClose) = (copy_move!(dst, src); nothing)
cb_writeback_one_worm!(dst::AdvanceRecede, src::AdvanceRecede) = (copy_move!(dst, src); nothing)
cb_writeback_one_worm!(dst::Swap, src::Swap) = (copy_move!(dst, src); nothing)
cb_writeback_one_worm!(::AbstractMove, ::AbstractMove) = nothing

@inline function cb_wl_step_bounds(wl_mode::Int, min_width::Float64, fallback_step_max::Float64)
    step_max = wl_mode == 1 ? 0.5 * min_width : fallback_step_max
    return (1.0e-3 * step_max, step_max)
end

function cb_tune_step_host!(cb::CheckerboardState, ncells_active::Int, min_width::Float64, R::Int)
    fb_max = cb.fallback_step_max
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
        step_min, step_max = cb_wl_step_bounds(cb.wl_mode[c], min_width, fb_max)
        # bounds: c ∈ 1:R on cb.wl_attempted, cb.wl_accepted, cb.step
        cb_close_window!(cb, c, att, acc, step_min, step_max)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Parallel O(N M) ThermodynamicEnergy accumulation using the per-slice checkerboard cell list.

@inline function cb_energy_cell!(
        e_kin, e_pot, e_pair, e_reach, s::System, head, next, grad_buf,
        j::Int, c::Int, cell::CheckerboardCell, grid::CheckerboardGrid{D},
        can_open::Val{CAN_OPEN},
    ) where {D, CAN_OPEN}
    cell_linear = cell.linear
    if cb_worm_open(s, can_open)
        # bounds: cell_linear ∈ 1:prod(nc), j ∈ 1:M, c ∈ 1:R
        @inbounds begin
            e_kin[cell_linear, j, c] = 0.0
            e_pot[cell_linear, j, c] = 0.0
            e_pair[cell_linear, j, c] = 0.0
            e_reach[cell_linear, j, c] = 0.0
        end
        return nothing
    end
    box = s.cell
    M = s.M
    τ = s.τ
    λ = s.λ
    U = s.interaction
    r = s.r
    c_j, _ = action_slice_weights(s.action, j)
    nc = grid.ncells
    r_cut2 = grid.r_cut2
    x_span, y_span, z_span = cb_neighbor_spans(cell, grid)
    j_next = j == M ? 1 : j + 1
    is_inter = interacting(U)
    kin = 0.0
    pot = 0.0
    pair = 0.0
    reach = 0.0
    # bounds: cell_linear, nidx ∈ 1:prod(nc), j/j_next ∈ 1:M, p/q ∈ 1:N under the System shape invariant
    @inbounds begin
        p = Int(head[cell_linear, j, c])
        while p != 0
            p_next = j == M ? s.next[p] : p
            pj = cb_load_vec(r, j, p, Val(D))
            pj_next = cb_load_vec(r, j_next, p_next, Val(D))
            rr_link, far = squared_distance_and_reach(pj_next, pj, box)
            kin += rr_link
            reach = ifelse(far > reach, far, reach)
            pot += cb_energy_potential(s, j, p, Val(D), grad_buf, cell_linear, c)
            if is_inter
                for uz in z_span
                    nz = wrap_cell(uz, nc[3])
                    for uy in y_span
                        ny = wrap_cell(uy, nc[2])
                        for ux in x_span
                            nx = wrap_cell(ux, nc[1])
                            nidx = cb_linear_cell(nx, ny, nz, nc, Val(D))
                            q = Int(head[nidx, j, c])
                            while q != 0
                                if q > p
                                    qj = cb_load_vec(r, j, q, Val(D))
                                    rr = cb_reg_sqdist(pj, qj, box, Val(D))
                                    if rr <= r_cut2
                                        if has_bead_terms(U)
                                            pair -= c_j * bead_term(U, rr)
                                        else
                                            q_next = j == M ? s.next[q] : q
                                            qj_next = cb_load_vec(r, j_next, q_next, Val(D))
                                            link = link_geometry(U, pj, pj_next, qj, qj_next, NoShift(), box)
                                            # An exact term reads the link, which lies inside its range only when the pair
                                            # is inside it at bead j. A pair-potential term reads its two ends alone,
                                            # -τ/2 (c_j U(r) + c_{j+1} U(r′)), and is counted at bead j, -c_j U(r_j), the end
                                            # the cell search holds: read at both ends, a link of a pair beyond the cutoff
                                            # at j and inside it at j + 1 would lose its half at j + 1.
                                            pair += sum_terms(U) do t
                                                is_exact_propagator(t) ? pair_action_derivative(t, term_link(t, link)..., τ, λ) :
                                                    c_j * pair_action_derivative(t, rr, rr, 0.0, τ, λ)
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

@inline function cb_shift_vec(stream::SweepStream, pass_tag::UInt32, c::Int, cell::Box)
    cs = CellStream(stream, pass_tag, (c % UInt32) | (UInt32(2) << 28))
    u1, u2, cs = draw_uniform2(cs)
    u3, _ = draw_uniform(cs)
    s1 = isfinite(cell.length[1]) ? u1 * cell.length[1] : u1
    s2 = isfinite(cell.length[2]) ? u2 * cell.length[2] : u2
    s3 = isfinite(cell.length[3]) ? u3 * cell.length[3] : u3
    return (s1, s2, s3)
end

@inline function cb_draw_shifts!(shifts, stream::SweepStream, pass_tag::UInt32, cell::Box, R::Int)
    # bounds: shifts has size (3, R)
    @inbounds for c in 1:R
        s1, s2, s3 = cb_shift_vec(stream, pass_tag, c, cell)
        shifts[1, c] = s1
        shifts[2, c] = s2
        shifts[3, c] = s3
    end
    return nothing
end

@inline function cb_wl_ncells_axis(span::Float64, h_min::Float64, nc_max::Int)
    h_min <= 0.0 && return nc_max
    nc = 2 * clamped_floor(span / (2.0 * h_min), 0, nc_max >> 1)
    return nc < 4 ? 0 : nc
end

# The axes of the worldline grid of a chain whose largest worldline radius is `max_rad`: the bead grid coarsened to
# cells wider than r_cut + 2 max_rad. `ncells[1] == 0` when an axis cannot hold four of them.
@inline function cb_wl_axes(axes::GridAxes, r_cut::Float64, max_rad::Float64, ::Val{D}) where {D}
    h_min = (r_cut + 2.0 * max_rad) * (1.0 + 1.0e-9)
    half, nc = axes.half, axes.ncells
    n1 = cb_wl_ncells_axis(2.0 * half[1], h_min, nc[1])
    n2 = D >= 2 ? cb_wl_ncells_axis(2.0 * half[2], h_min, nc[2]) : 1
    n3 = D == 3 ? cb_wl_ncells_axis(2.0 * half[3], h_min, nc[3]) : 1
    (n1 == 0 || n2 == 0 || n3 == 0) && return GridAxes((0, 1, 1), half, axes.periodic)
    return GridAxes((n1, n2, n3), half, axes.periodic)
end

@inline function cb_chain_wl_mode(
        wl_move, s::System, cb, wl_axes::GridAxes, has_one_cycle::Bool, can_open::Val{CAN_OPEN},
    ) where {CAN_OPEN}
    nparticles(s) == 0 && return -1
    open = cb_worm_open(s, can_open)
    (wl_move isa EventChainDisplace && open) && return -1
    (wl_move isa EventChainDisplace && !(s.action isa Primitive)) && return 0
    if !coupled_forces(s) && !open && has_one_cycle && wl_axes.ncells[1] >= 4
        return 1
    end
    return 0
end

# ---------------------------------------------------------------------------------------------
# HostLoop implementation of CheckerboardEx.

function cb_build_slice_cells_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    M = b.setup.M
    axes = cb.axes
    nc = axes.ncells
    fill!(cb.head, Int32(0))
    for c in 1:R
        s = chain(b, c)
        N = nparticles(s)
        open = cb_worm_open(s, b)
        # bounds: shifts has size (3, R), head/next have size (prod(nc), M, R) and (cap, M, R)
        @inbounds begin
            ξ1, ξ2, ξ3 = cb.shifts[1, c], cb.shifts[2, c], cb.shifts[3, c]
            if !open
                for j in 1:M
                    for p in 1:N
                        cx = cb_cell_coord(s.r[1, j, p], ξ1, axes, 1)
                        cy = D >= 2 ? cb_cell_coord(s.r[2, j, p], ξ2, axes, 2) : 0
                        cz = D == 3 ? cb_cell_coord(s.r[3, j, p], ξ3, axes, 3) : 0
                        idx = cb_linear_cell(cx, cy, cz, nc, Val(D))
                        cb.next[p, j, c] = cb.head[idx, j, c]
                        cb.head[idx, j, c] = Int32(p)
                    end
                end
            else
                for j in 1:M
                    for p in 1:N
                        bead_present(s, p, j) || continue
                        cx = cb_cell_coord(s.r[1, j, p], ξ1, axes, 1)
                        cy = D >= 2 ? cb_cell_coord(s.r[2, j, p], ξ2, axes, 2) : 0
                        cz = D == 3 ? cb_cell_coord(s.r[3, j, p], ξ3, axes, 3) : 0
                        idx = cb_linear_cell(cx, cy, cz, nc, Val(D))
                        cb.next[p, j, c] = cb.head[idx, j, c]
                        cb.head[idx, j, c] = Int32(p)
                    end
                end
            end
        end
    end
    return nothing
end

function cb_build_slice_forces_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    M = b.setup.M
    grid = CheckerboardGrid{D}(cb)
    nc = grid.ncells
    ntotal = nc[1] * nc[2] * nc[3]
    Threads.@threads for idx in 1:(R * M * ntotal)
        tmp = idx - 1
        cell_linear = tmp % ntotal + 1
        tmp ÷= ntotal
        j = tmp % M + 1
        c = tmp ÷ M + 1
        cell = cb_cell_from_linear(cell_linear, nc, Val(D))
        cb_build_slice_forces_cell!(chain(b, c), cb.head, cb.next, cb.grad_buf, j, c, cell, grid)
    end
    return nothing
end

function cb_build_wl_cells_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    for c in 1:R
        # bounds: c ∈ 1:R on cb.wl_mode, cb.wl_axes
        @inbounds begin
            cb.wl_mode[c] == 1 || continue
            wl_axes = cb.wl_axes[c]
        end
        nc_wl = wl_axes.ncells
        ntotal = nc_wl[1] * nc_wl[2] * nc_wl[3]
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
                cx = cb_cell_coord(s.r[1, jc, p], ξ1, wl_axes, 1)
                cy = D >= 2 ? cb_cell_coord(s.r[2, jc, p], ξ2, wl_axes, 2) : 0
                cz = D == 3 ? cb_cell_coord(s.r[3, jc, p], ξ3, wl_axes, 3) : 0
                idx = cb_linear_cell(cx, cy, cz, nc_wl, Val(D))
                cb.wl_next[p, c] = cb.wl_head[idx, c]
                cb.wl_head[idx, c] = Int32(p)
            end
        end
    end
    return nothing
end

function cb_observe_host_one!(
        o::ThermodynamicEnergy, s::System, cb::CheckerboardState, c::Int, ::Val{D}, can_open::Val, ::Int,
    ) where {D}
    M = s.M
    grid = CheckerboardGrid{D}(cb)
    nc = grid.ncells
    ntotal = nc[1] * nc[2] * nc[3]
    # Use the exact same cell-based energy evaluation as the GPU kernel.
    kin, pot, pair, reach = 0.0, 0.0, 0.0, 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, nc, Val(D))
            cb_energy_cell!(cb.e_kin, cb.e_pot, cb.e_pair, cb.e_reach, s, cb.head, cb.next, cb.grad_buf, j, c, cell, grid, can_open)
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

cb_observe_host_one!(o::WindingNumber, s::System, ::CheckerboardState, ::Int, ::Val{D}, ::Val, ::Int) where {D} =
    cb_observe_winding_host!(o, s, Val(D))

cb_observe_host_one!(o::WindingSuperfluidFraction{GlobalWinding}, s::System, ::CheckerboardState, ::Int, ::Val{D}, ::Val, ::Int) where {D} =
    cb_observe_winding_host!(o, s, Val(D))

function cb_observe_host_one!(
        o::CentroidVirialEnergy, s::System, cb::CheckerboardState, c::Int, ::Val{D}, can_open::Val, p::Int,
    ) where {D}
    if !(s.action isa Primitive) || o.window != 0
        return sample!(o, s, p)
    end
    M = s.M
    N = nparticles(s)
    grid = CheckerboardGrid{D}(cb)
    nc = grid.ncells
    ntotal = nc[1] * nc[2] * nc[3]
    kin = centroid_cycle_kinetic!(o, s)
    pot = 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, nc, Val(D))
            cb_cv_cell!(cb.cv_pot, s, o, cb.head, cb.next, j, c, cell, grid, s.work.gradient, can_open)
            # bounds: cell_linear ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R
            @inbounds pot += cb.cv_pot[cell_linear, j, c]
        end
    end
    tail = 0.5 * Float64(N) * Float64(N - 1) * interaction_tail_energy(s.interaction)
    push!(o.acc, N == 0 ? 0.0 : kin + N * interaction_self_energy(s.interaction) + tail + pot / M)
    return nothing
end

# Any other observable is observed as on every executor, with the observer stream of its position `p` (`sample!`).
cb_observe_host_one!(o, s::System, ::CheckerboardState, ::Int, ::Val, ::Val, p::Int) = sample!(o, s, p)

cb_observe_host_tuple!(::Tuple{}, ::System, ::CheckerboardState, ::Int, ::Val{D}, ::Val, ::Int) where {D} = nothing
function cb_observe_host_tuple!(obs::Tuple, s::System, cb::CheckerboardState, c::Int, ::Val{D}, can_open::Val, p::Int) where {D}
    o = first(obs)
    observes(o, sector(s)) && cb_observe_host_one!(o, s, cb, c, Val(D), can_open, p)
    return cb_observe_host_tuple!(Base.tail(obs), s, cb, c, Val(D), can_open, p + 1)
end

function cb_observe_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    is_prim = cb.is_primitive
    can_open = Val(has_worm_moves(b.moves))
    need_sys_cells = any(o -> !is_checkerboard_parallel(o, is_prim) || o isa PairCorrelation || o isa DensityITCF, b.observables)
    for c in 1:R
        s = chain(b, c)
        need_sys_cells && cb_sync_system_caches!(s)
        cb_observe_host_tuple!(chain_observables(b, c), observing(s), cb, c, Val(D), can_open, 1)
        end_observation!(s.state)
    end
    return nothing
end

# Move passes (bead, worldline, permutation, and optional worm) of one checkerboard sweep on
# `HostLoop`, operating on `b_state = without_observables(b)` so move loops do not recompile
# for each observable tuple.
function cb_sweep_moves_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        sw::Int, key::NTuple{2, UInt32}, grid::CheckerboardGrid{D},
        tune::Bool, ::Val{D},
    ) where {D}
    R = nchains(b)
    M = b.setup.M
    box = b.setup.cell
    coupled = cb.coupled
    has_worm = has_worm_moves(b.moves)
    can_open = Val(has_worm)
    wcum = has_worm ? cumulative_weights(worm_subtuple(b.moves)) : ()
    wsteps = has_worm ? cb_worm_steps(size(cb.next, 1)) : 0
    nc = grid.ncells
    ncolors = cb.ncolors
    ncells_color = cb.ncells_color
    ngroups = cb_slice_group_count(M)
    stream = SweepStream(key, sw)
    cb_draw_shifts!(cb.shifts, stream, CB_SHIFT_BEAD_TAG, box, R)
    cb_build_slice_cells_host!(b, cb, Val(D))
    coupled && cb_build_slice_forces_host!(b, cb, Val(D))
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
                att, acc = cb_update_bead_cell!(chain(b, c), cb.head, cb.next, cb.grad_buf, j, c, cell, grid, ξ, stream, can_open)
                # bounds: cell_in_col ∈ 1:ncells_color, k_slice ∈ 1:glen ⊆ 1:max(1, M >> 1), c ∈ 1:R, the shape of counts
                att > 0 && @inbounds cb_count!(cb.counts, cell_in_col + ncells_color * (k_slice - 1), 1, c, att, acc)
            end
        end
    end
    if executor.worldline_sweeps > 0
        wl_move = find_wl_move(b.moves)
        tune_wl = tune && cb_wl_tunable(wl_move)
        any_par = false
        any_fb = false
        for c in 1:R
            s = chain(b, c)
            N = nparticles(s)
            jc = centre_slice(s)
            max_rad_c = 0.0
            has_one_cycle = false
            # bounds: 1:N ⊆ 1:capacity(s), c ∈ 1:R on cb.wl_axes, cb.wl_mode
            @inbounds begin
                for p in 1:N
                    rp = max_distance(view(s.r, :, :, p), view(s.r, :, jc, p), s.cell)
                    s.radius[p] = rp
                    max_rad_c = max(max_rad_c, rp)
                    s.next[p] == p && (has_one_cycle = true)
                end
                wl_axes = cb_wl_axes(cb.axes, cb.r_cut, max_rad_c, Val(D))
                cb.wl_axes[c] = wl_axes
                mode = cb_chain_wl_mode(wl_move, s, cb, wl_axes, has_one_cycle, can_open)
                cb.wl_mode[c] = mode
                any_par |= (mode == 1)
                any_fb |= (mode == 0)
            end
        end
        if any_par
            for wpass in 1:executor.worldline_sweeps
                cb_draw_shifts!(cb.shifts, stream, (wpass % UInt32) | CB_SHIFT_WL_MASK, box, R)
                cb_build_wl_cells_host!(b, cb, Val(D))
                for ci in 0:(ncolors - 1)
                    col = rev ? (ncolors - 1 - ci) : ci
                    Threads.@threads for idx in 1:(R * ncells_color)
                        tmp = idx - 1
                        cell_in_col = tmp % ncells_color + 1
                        c = tmp ÷ ncells_color + 1
                        # bounds: c ∈ 1:R on cb.wl_mode, cb.wl_axes
                        @inbounds begin
                            cb.wl_mode[c] == 1 || continue
                            wl_grid = CheckerboardGrid{D}(cb.wl_axes[c], cb)
                        end
                        nc_wl = wl_grid.ncells
                        ncells_wl_col = (nc_wl[1] * nc_wl[2] * nc_wl[3]) ÷ ncolors
                        cell_in_col > ncells_wl_col && continue
                        cell = cb_color_cell(cell_in_col, col, nc_wl, Val(D))
                        # bounds: shifts has size (3, R), step has length R
                        @inbounds begin
                            ξ = cb_load_shift(cb.shifts, c)
                            st = cb.step[c]
                        end
                        att, acc = cb_update_wl_cell!(
                            wl_move, chain(b, c), cb.wl_head, cb.wl_next, cb.grad_buf, c, cell, wl_grid, ξ, stream, wpass, st,
                        )
                        # bounds: cell_in_col ∈ 1:ncells_wl_col ⊆ 1:ncells_color, c ∈ 1:R, the shape of counts
                        att > 0 && @inbounds cb_count!(cb.counts, cell_in_col, 2, c, att, acc)
                        if tune_wl
                            # bounds: cell_in_col ∈ 1:ncells_wl_col ≤ ncells_color, c ∈ 1:R; unique per launch
                            @inbounds begin
                                cb.tune_att[cell_in_col, c] += Int32(att)
                                cb.tune_acc[cell_in_col, c] += Int32(acc)
                            end
                        end
                    end
                end
            end
        end
        if any_fb
            Threads.@threads for c in 1:R
                @inbounds cb.wl_mode[c] == 0 || continue # bounds: c ∈ 1:R
                s = chain(b, c)
                cb_sync_system_caches!(s)
                cb_wl_fallback_chain!(
                    s, find_wl_move(chain_moves(b, c)),
                    cb.step, cb.counts, cb.tune_att, cb.tune_acc,
                    c, executor.worldline_sweeps, tune_wl,
                )
            end
        end
        if tune_wl
            cb_tune_step_host!(cb, ncells_color, cb_min_width(cb.axes, D), R)
        end
    end
    if executor.permute_sweeps > 0
        pm = cb.permute_m
        for ppass in 1:executor.permute_sweeps
            cb_draw_shifts!(cb.shifts, stream, (ppass % UInt32) | CB_SHIFT_PERM_MASK, box, R)
            cb_build_slice_cells_host!(b, cb, Val(D))
            coupled && ppass == 1 && executor.worldline_sweeps > 0 && cb_build_slice_forces_host!(b, cb, Val(D))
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
                        chain(b, c), cb.head, cb.next, cb.perm_buf, cb.perm_pot, cb.grad_buf,
                        cell_in_col, c, cell, grid, pm, ξ, stream, ppass, can_open,
                    )
                    # bounds: cell_in_col ∈ 1:ncells_color, c ∈ 1:R, the shape of counts
                    att > 0 && @inbounds cb_count!(cb.counts, cell_in_col, 3, c, att, acc)
                end
            end
        end
    end
    if has_worm
        Threads.@threads for c in 1:R
            s = chain(b, c)
            cb_sync_system_caches!(s)
            cb_worm_chain!(s, worm_subtuple(chain_moves(b, c)), wcum, wsteps, tune)
        end
    end
    return nothing
end

# One full checkerboard sweep (bead, worldline, permutation, and optional worm passes plus
# optional observation) on `HostLoop`, shared by `Replicas` (`sweep_checkerboard_host!`) and
# `Tempering`.
function cb_sweep_step_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        sw::Int, key::NTuple{2, UInt32}, grid::CheckerboardGrid{D},
        every::Int, tune::Bool, observe::Bool, ::Val{D},
    ) where {D}
    b_state = without_observables(b)
    cb_sweep_moves_host!(executor, b_state, cb, sw, key, grid, tune, Val(D))
    if observe && sw % every == 0
        is_prim = cb.is_primitive
        coupled = cb.coupled
        has_worm = has_worm_moves(b.moves)
        need_energy = any(o -> o isa ThermodynamicEnergy, b.observables)
        need_slice_cells_obs = any(o -> uses_slice_cells(o, is_prim) && !(o isa PairCorrelation), b.observables)
        # Rebuild slice cell list (and coupled forces if needed) if worldline or worm passes
        # moved particles after the last slice-cell build.
        moved_after_cells = (executor.permute_sweeps == 0 && executor.worldline_sweeps > 0) || has_worm
        if moved_after_cells && need_slice_cells_obs
            cb_build_slice_cells_host!(b_state, cb, Val(D))
            coupled && need_energy && cb_build_slice_forces_host!(b_state, cb, Val(D))
        end
        cb_observe_host!(b, cb, Val(D))
    end
    return nothing
end

function sweep_checkerboard_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState,
        steps::Int, every::Int, tune::Bool, observe::Bool, ::Val{D},
    ) where {D}
    grid = CheckerboardGrid{D}(cb)
    key = split64(b.key)
    for sw in 1:steps
        cb_sweep_step_host!(executor, b, cb, sw, key, grid, every, tune, observe, Val(D))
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
    if tune
        foreach(resume_all!, r.moves)
    else
        foreach(check_tuned_all, r.moves)
    end
    b_host = with_chains(Chains(r, observables, KernelEx(HostLoop(); layout = executor.layout, shared_choices = false)), observables, r)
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
        cb_writeback_worm!(r.moves[c], chain_moves(h, c))
        tune && settle_all!(r.moves[c])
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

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

# The grid of `cell` for `N` particles coupled up to `eff_cut`, with `requested` cells per axis (0 chooses them). The
# grid of an open axis spans the cloud of width `σ_max` and at least the cells the cutoff needs. The colours need an
# even number of cells, at least four, on every axis.
function checkerboard_axes(cell::Box, N::Int, eff_cut::Float64, σ_max::Float64, requested::Int)
    dim = cell.dim
    (requested <= MAX_CELLS && Int128(requested)^dim <= MAX_CELLS) ||
        throw(ArgumentError("ncells^dim exceeds the checkerboard cell limit $MAX_CELLS for ncells = $requested in $dim dimensions"))
    half = grid_half(cell, max(OPEN_GRID_SIGMAS * σ_max, 0.5 * max(5, requested + 1) * eff_cut))
    width = eff_cut * (1.0 + 1.0e-9)
    for d in 1:dim
        span = 2.0 * half[d]
        most = most_cells(span, width, 2, MAX_CELLS)
        most >= 4 || throw(ArgumentError("axis $d span $span is too small for checkerboard decomposition with cutoff $eff_cut (need > 4 * r_cut)"))
        most >= requested || throw(ArgumentError("cell width $(span / requested) on axis $d must exceed interaction cutoff $eff_cut"))
    end
    ncells = requested > 0 ? ntuple(d -> d <= dim ? requested : 1, Val(3)) :
        grid_counts(half, dim, width, clamp(N, pow_dim(4, dim), MAX_CELLS); parity = 2, minimum = 4, limit = MAX_CELLS)
    return GridAxes(ncells, half, grid_periodic(cell))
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

# Set the step of a worldline move that has one.
cb_set_step!(m::Displace, step::Float64) = (m.step[] = step; nothing)
cb_set_step!(m::MultiTryDisplace, step::Float64) = (m.step[] = step; nothing)
cb_set_step!(::EventChainDisplace, ::Float64) = nothing

writeback_cb_step!(::Tuple{}, ::Float64) = nothing
function writeback_cb_step!(moves::Tuple, step::Float64)
    m = first(moves)
    is_wl_move(m) && return cb_set_step!(m, step)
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
    min_h = cb_min_width(axes, D)
    fallback_step_max = cb_fallback_step_max(s.cell, s.λ, β_max, σ_max)
    ntotal = total_cells(axes)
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
    axes::GridAxes
    r_cut::Float64
    r_cut2::Float64
end

@inline CheckerboardGrid{D}(axes::GridAxes, cb::CheckerboardState) where {D} = CheckerboardGrid{D}(axes, cb.r_cut, cb.r_cut2)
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
# Cells of the shifted checkerboard grid.

# The cell `idx` of `color` on a grid with an even number of cells on every axis of the dimension.
@inline function cb_color_cell(idx::Int, color::Int, axes::GridAxes)
    hx, hy = axes.ncells[1] >> 1, max(1, axes.ncells[2] >> 1)
    k = idx - 1
    row = k ÷ hx
    cx = 2 * (k % hx) + (color & 1)
    cy = 2 * (row % hy) + ((color >> 1) & 1)
    cz = 2 * (row ÷ hy) + ((color >> 2) & 1)
    return CheckerboardCell(cx, cy, cz, linear_cell(axes, (cx, cy, cz)))
end

@inline function cb_cell_from_linear(linear::Int, axes::GridAxes)
    nx, ny, _ = axes.ncells
    k = linear - 1
    row = k ÷ nx
    return CheckerboardCell(k % nx, row % ny, row ÷ ny, linear)
end

# Whether `x` lies in `cell` of `grid` under the shift draws `s`.
@inline function cb_in_cell(x::RegVec3, s::NTuple{3, Float64}, grid::CheckerboardGrid{D}, cell::CheckerboardCell) where {D}
    # bounds: the axes are 1:D ≤ 3
    return @inbounds cell_coord(grid.axes, x.x1, s[1], 1) == cell.cx &&
        (D < 2 || cell_coord(grid.axes, x.x2, s[2], 2) == cell.cy) &&
        (D < 3 || cell_coord(grid.axes, x.x3, s[3], 3) == cell.cz)
end

# A log weight of -Inf is a hard overlap: nothing that follows changes it, so the fold over the neighbours ends after
# the cell it is found in. A test after every particle would cost more than the rest of the cell.
@inline overlapped(acc::Float64) = acc == -Inf
@inline overlapped(::Any) = false

# Fold `f(acc, q, idx)` over the particles `q` of the cell `idx` in the lists `head[idx, at...]` and `next[q, at...]`.
@inline function fold_cell(f::F, acc, head, next, at::Tuple, idx::Int) where {F}
    # bounds: idx ∈ 1:prod(ncells), the lists hold particles in 1:N ≤ capacity ended by 0, `at` is a list of the state
    @inbounds begin
        q = Int(head[idx, at...])
        while q != 0
            acc = @inline f(acc, q, idx)
            q = Int(next[q, at...])
        end
    end
    return acc
end

# Fold `f(acc, q, idx)` over the particles `q` of the cells `idx` within `reach[d]` cells of `cell`, itself included,
# each cell once: the counterpart of `fold_neighbor_cells` on the checkerboard.
@inline function fold_neighbors(
        f::F, acc, head, next, at::Tuple, cell::CheckerboardCell, grid::CheckerboardGrid{D}, reach::NTuple{3, Int} = (1, 1, 1),
    ) where {F, D}
    axes = grid.axes
    nx, ny, nz = axes.ncells
    # bounds: the axes are 1:D ≤ 3
    @inbounds begin
        xs = axis_span(axes, cell.cx, reach[1], 1)
        ys = D >= 2 ? axis_span(axes, cell.cy, reach[2], 2) : (0:0)
        zs = D == 3 ? axis_span(axes, cell.cz, reach[3], 3) : (0:0)
    end
    for uz in zs, uy in ys, ux in xs
        idx = linear_cell(axes, (wrap_cell(ux, nx), wrap_cell(uy, ny), wrap_cell(uz, nz)))
        acc = fold_cell(f, acc, head, next, at, idx)
        overlapped(acc) && return acc
    end
    return acc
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

@inline symmetric_shift(u1::Float64, u2::Float64, u3::Float64, step::Float64, dim::Int) =
    RegVec3(step * (2.0 * u1 - 1.0), step * (2.0 * u2 - 1.0), step * (2.0 * u3 - 1.0), dim)

@inline function cb_draw_shift(cs::CellStream, step::Float64, ::Val{D}) where {D}
    if D == 1
        u1, cs = draw_uniform(cs)
        return symmetric_shift(u1, 0.5, 0.5, step, D), cs
    end
    u1, u2, cs = draw_uniform2(cs)
    D == 2 && return symmetric_shift(u1, u2, 0.5, step, D), cs
    u3, cs = draw_uniform(cs)
    return symmetric_shift(u1, u2, u3, step, D), cs
end

@inline function cb_draw_shift_and_uniform(cs::CellStream, step::Float64, ::Val{D}) where {D}
    u1, u2, cs = draw_uniform2(cs)
    D == 1 && return symmetric_shift(u1, 0.5, 0.5, step, D), u2, cs
    if D == 2
        u, cs = draw_uniform(cs)
        return symmetric_shift(u1, u2, 0.5, step, D), u, cs
    end
    u3, u, cs = draw_uniform2(cs)
    return symmetric_shift(u1, u2, u3, step, D), u, cs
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

# The mean of a bead on axis `d` of the bridge between its neighbours `a` and `b`, through the image drawn for it.
@inline function cb_bridge_midpoint(cs::CellStream, a::Float64, b::Float64, box::Box, d::Int, c_img::Float64)
    Δ, w, cs = cb_link_image(cs, b - a, box, d, c_img)
    return a + 0.5 * (Δ + w), cs
end

# ---------------------------------------------------------------------------------------------
# Race-free potential and gradient evaluation for checkerboard passes (register-only for all
# built-in potentials; per-(cell, slice, chain) scratch for custom user potentials).

@inline function cb_potential_and_gradient(::NoPotential, ::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    return 0.0, RegVec3(0.0, 0.0, 0.0, D)
end

@inline function cb_potential_and_gradient(V::HarmonicTrap, x::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    k = V.k
    g1 = k * x.x1
    g2 = D >= 2 ? k * x.x2 : 0.0
    g3 = D == 3 ? k * x.x3 : 0.0
    s2 = x.x1 * x.x1 + (D >= 2 ? x.x2 * x.x2 : 0.0) + (D == 3 ? x.x3 * x.x3 : 0.0)
    return 0.5 * k * s2, RegVec3(g1, g2, g3, D)
end

@inline function cb_potential_and_gradient(V::OpticalLattice, x::RegVec3, ::Val{D}, ::Any, ::Int, ::Int, ::Int) where {D}
    I, g1, g2 = lattice_intensity_and_gradient(V, x)
    s = V.depth * 2.0 / V.nbeams
    return V.depth * I, RegVec3(s * g1, s * g2, 0.0, D)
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
    return v, RegVec3(g1, g2, g3, D)
end

@inline function cb_potential_and_gradient(V::AbstractPotential, x::RegVec3, ::Val{D}, grad_buf, cell_linear::Int, j::Int, c::Int) where {D}
    # bounds: grad_buf is sized (D, ntotal, M, R) whenever a custom potential runs with a fourth-order action
    g = @inbounds view(grad_buf, :, cell_linear, j, c)
    v = potential_and_gradient!(g, V, x)
    return v, @inbounds RegVec3(g, D)
end

@inline cb_bead_potential(s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D} =
    cb_bead_potential(s.action, s, x, j, Val(D), grad_buf, cell_linear, c)

@inline cb_bead_potential(::Primitive, s::System, x::RegVec3, ::Int, ::Val{D}, ::Any, ::Int, ::Int) where {D} =
    potential(s.potential, x) + interaction_self_energy(s.interaction)

@inline function cb_bead_potential(::TakahashiImada, s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return potential(s.potential, x) + v_self
    v, g = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    return v + v_self + (s.τ^2 * s.λ / 12.0) * squared_norm(g)
end

@inline function cb_bead_potential(a::Chin, s::System, x::RegVec3, j::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    c_j, d_j = slice_weights(a, j)
    v_self = interaction_self_energy(s.interaction)
    coupled_forces(s) && return c_j * (potential(s.potential, x) + v_self)
    v, g = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    return c_j * (v + v_self) + d_j * s.τ^2 * s.λ * squared_norm(g)
end

@inline cb_energy_potential(s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D} =
    cb_energy_potential(s.action, s, j, p, Val(D), grad_buf, cell_linear, c)

@inline cb_energy_potential(::Primitive, s::System, j::Int, p::Int, ::Val{D}, ::Any, ::Int, ::Int) where {D} =
    @inbounds s.pot[j, p] # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity

@inline function cb_energy_potential(::TakahashiImada, s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.pot, s.r, s.force_cache.forces
    @inbounds if coupled_forces(s)
        return s.pot[j, p] + (s.τ^2 * s.λ / 4.0) * squared_norm(load_bead(s.force_cache.forces, j, p, Val(D)))
    end
    x = @inbounds load_bead(s.r, j, p, Val(D))
    v, g = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    return v + interaction_self_energy(s.interaction) + (s.τ^2 * s.λ / 4.0) * squared_norm(g)
end

@inline function cb_energy_potential(a::Chin, s::System, j::Int, p::Int, ::Val{D}, grad_buf, cell_linear::Int, c::Int) where {D}
    c_j, d_j = slice_weights(a, j)
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.pot, s.r, s.force_cache.forces
    @inbounds if coupled_forces(s)
        f2sum = d_j > 0.0 ? squared_norm(load_bead(s.force_cache.forces, j, p, Val(D))) : 0.0
        return s.pot[j, p] + 3.0 * d_j * s.τ^2 * s.λ * f2sum
    end
    x = @inbounds load_bead(s.r, j, p, Val(D))
    v, g = cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell_linear, j, c)
    return c_j * (v + interaction_self_energy(s.interaction)) + 3.0 * d_j * s.τ^2 * s.λ * squared_norm(g)
end

# ---------------------------------------------------------------------------------------------
# Coupled fourth-order force-cache helpers for CheckerboardEx (docs/derivations.md §38).
# When `coupled_forces(s)` holds, cell width h = L / nc > 2 * r_cut guarantees that distinct
# cells of the same color share no force-coupled neighbor q (|x_p - x_q| <= r_cut), so force
# evaluations and updates are strictly local and race-free.

# The gradient factor of a pair at separation `Δ`, 0 beyond the cutoff.
@inline function gradient_within(U::AbstractInteraction, Δ::Separation, r_cut2::Float64)
    rr = squared_norm(Δ)
    return rr <= r_cut2 ? pair_gradient(U, rr) : 0.0
end

@inline function cb_build_slice_forces_cell!(
        s::System, head, next, grad_buf, j::Int, c::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    force_weight(s, j) == 0.0 && return nothing
    box, U, r, F = s.cell, s.interaction, s.r, s.force_cache.forces
    # bounds: p, q ∈ 1:N ≤ capacity, j ∈ 1:M
    fold_cell(nothing, head, next, (j, c), cell.linear) do _, p, _
        xp = @inbounds load_bead(r, j, p, Val(D))
        _, external = cb_potential_and_gradient(s.potential, xp, Val(D), grad_buf, cell.linear, j, c)
        force = fold_neighbors(external, head, next, (j, c), cell, grid) do f, q, _
            q == p && return f
            Δ = @inbounds Separation(xp, load_bead(r, j, q, Val(D)), box, Val(D))
            return add_scaled(f, gradient_within(U, Δ, grid.r_cut2), Δ)
        end
        @inbounds store_bead!(F, j, p, force, Val(D))
        return nothing
    end
    return nothing
end

# The forces that the pairs among the moved beads at `news` add to `forces`.
@inline add_mutual_forces(forces::NTuple{1, RegVec3}, ::AbstractInteraction, news, ::Box, ::CheckerboardGrid) = forces
@inline function add_mutual_forces(forces::NTuple{2, RegVec3}, U::AbstractInteraction, news, box::Box, grid::CheckerboardGrid{D}) where {D}
    Δ = @inbounds Separation(news[1], news[2], box, Val(D)) # bounds: both have D entries
    g = gradient_within(U, Δ, grid.r_cut2)
    return add_scaled(forces[1], g, Δ), add_scaled(forces[2], -g, Δ)
end

# The force on a bead after each of its pairs changes from gradient `g` at `Δ` to `g′` at `Δ′`.
@inline exchange_forces(f::RegVec3, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = f
@inline exchange_forces(f::RegVec3, g::Tuple, Δ::Tuple, g′::Tuple, Δ′::Tuple) = exchange_forces(
    add_scaled(add_scaled(f, -first(g), first(Δ)), first(g′), first(Δ′)),
    Base.tail(g), Base.tail(Δ), Base.tail(g′), Base.tail(Δ′),
)

# The change of the forces of slice `j` when its beads `moved` go from `olds` to `news`: fold `f(acc, q, F, F′)` over
# the other particles `q` in range of a moved bead, with the force on `q` before and after, and return `acc` with the
# new forces on the moved beads, whose external parts are `external`.
@inline function fold_force_changes(
        f::Fn, acc, s::System, head, next, j::Int, c::Int, moved::NTuple{K, Int},
        olds::NTuple{K, RegVec3}, news::NTuple{K, RegVec3}, external::NTuple{K, RegVec3}, cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {Fn, K, D}
    box, U, r, F, r_cut2 = s.cell, s.interaction, s.r, s.force_cache.forces, grid.r_cut2
    start = (acc, add_mutual_forces(external, U, news, box, grid))
    in_range = d -> squared_norm(d) <= r_cut2
    # The inner closures capture `box` and `U`: `@inline` keeps them from being copied into a call per particle.
    # bounds: q ∈ 1:N ≤ capacity, j ∈ 1:M, and the points have D entries
    return fold_neighbors(start, head, next, (j, c), cell, grid) do (acc, forces), q, _
        any(map(==(q), moved)) && return acc, forces
        xq = @inbounds load_bead(r, j, q, Val(D))
        Δ = map(x -> (@inline; @inbounds Separation(xq, x, box, Val(D))), olds)
        Δ′ = map(x -> (@inline; @inbounds Separation(xq, x, box, Val(D))), news)
        any(map(in_range, Δ)) | any(map(in_range, Δ′)) || return acc, forces
        g = map(d -> (@inline; gradient_within(U, d, r_cut2)), Δ)
        g′ = map(d -> (@inline; gradient_within(U, d, r_cut2)), Δ′)
        Fq = @inbounds load_bead(F, j, q, Val(D))
        return (@inline f(acc, q, Fq, exchange_forces(Fq, g, Δ, g′, Δ′))),
            map((fp, gp, d) -> add_scaled(fp, -gp, d), forces, g′, Δ′)
    end
end

# The gradients of the external potential at the points `news` of slice `j`.
@inline cb_external_gradients(s::System, news::Tuple, grad_buf, j::Int, c::Int, cell::CheckerboardCell, ::Val{D}) where {D} =
    map(x -> (@inline; last(cb_potential_and_gradient(s.potential, x, Val(D), grad_buf, cell.linear, j, c))), news)

# The change of Σ_q |F_q|² on slice `j` when its beads `moved` go from `olds` to `news`.
@inline function cb_force_square_change(
        s::System, head, next, j::Int, c::Int, moved::NTuple{K, Int},
        olds::NTuple{K, RegVec3}, news::NTuple{K, RegVec3}, external::NTuple{K, RegVec3}, cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {K, D}
    F = s.force_cache.forces
    # bounds: moved ⊆ 1:N ≤ capacity, j ∈ 1:M
    before = sum(map(p -> squared_norm(@inbounds load_bead(F, j, p, Val(D))), moved))
    change, forces = fold_force_changes(-before, s, head, next, j, c, moved, olds, news, external, cell, grid) do acc, _, f, f′
        ((acc + (f′.x1 * f′.x1 - f.x1 * f.x1)) + (f′.x2 * f′.x2 - f.x2 * f.x2)) + (f′.x3 * f′.x3 - f.x3 * f.x3)
    end
    return change + sum(map(squared_norm, forces))
end

@inline function cb_commit_forces!(
        s::System, head, next, j::Int, c::Int, moved::NTuple{K, Int},
        olds::NTuple{K, RegVec3}, news::NTuple{K, RegVec3}, external::NTuple{K, RegVec3}, cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {K, D}
    F = s.force_cache.forces
    # bounds: q ∈ 1:N ≤ capacity, moved ⊆ 1:N, j ∈ 1:M
    _, forces = fold_force_changes(nothing, s, head, next, j, c, moved, olds, news, external, cell, grid) do _, q, _, f′
        @inbounds store_bead!(F, j, q, f′, Val(D))
    end
    map((p, f) -> @inbounds(store_bead!(F, j, p, f, Val(D))), moved, forces)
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

# `acc` plus the change of a pair term of weight `w` read at a bead, from squared distance `rr` to `rr′`.
@inline function cb_add_bead_change(acc::Float64, U::AbstractInteraction, rr::Float64, rr′::Float64, r_cut2::Float64, w::Float64)
    rr <= r_cut2 || rr′ <= r_cut2 || return acc
    g′ = cb_bead_terms_sum(U, rr′)
    g′ == Inf && return -Inf
    return acc - w * (g′ - cb_bead_terms_sum(U, rr))
end

# `acc` plus the change of the link action `action` of slice `j` with the link `(b, b_next)` when `(a, a_next)`
# becomes `(a′, a′_next)`.
@inline function cb_add_link_change(
        acc::Float64, action::A, s::System, a::RegVec3, a_next::RegVec3, a′::RegVec3, a′_next::RegVec3,
        b::RegVec3, b_next::RegVec3, j::Int,
    ) where {A}
    u′ = action(s, a′, a′_next, b, b_next, j)
    u′ == -Inf && return -Inf
    return acc + (u′ - action(s, a, a_next, b, b_next, j))
end

@inline function cb_bead_pair_delta(
        s::System, head, next, j::Int, c::Int, p::Int,
        x_old::RegVec3, x_new::RegVec3, a::RegVec3, b::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ::Val{OPEN},
    ) where {D, OPEN}
    interacting(s.interaction) || return 0.0
    box, M, U, r, r_cut2 = s.cell, s.M, s.interaction, s.r, grid.r_cut2
    j_prev = j == 1 ? M : j - 1
    j_next = j == M ? 1 : j + 1
    weight = s.τ * first(action_slice_weights(s.action, j))
    # bounds: j, j_prev, j_next ∈ 1:M, p, q, q_prev, q_next ∈ 1:N under the System shape invariant
    return fold_neighbors(0.0, head, next, (j, c), cell, grid) do acc, q, _
        q == p && return acc
        @inbounds begin
            qj = load_bead(r, j, q, Val(D))
            rr_old = squared_distance(x_old, qj, box, Val(D))
            rr_new = squared_distance(x_new, qj, box, Val(D))
            (rr_old <= r_cut2) | (rr_new <= r_cut2) || return acc
            q_prev = j == 1 ? s.prev[q] : q
            if has_bead_terms(U)
                w_q = OPEN ? 0.5 * (Float64(link_present(s, q, j)) + Float64(link_present(s, q_prev, j_prev))) : 1.0
                return cb_add_bead_change(acc, U, rr_old, rr_new, r_cut2, weight * w_q)
            end
            if !OPEN || link_present(s, q, j)
                q_next = j == M ? s.next[q] : q
                acc = cb_add_link_change(acc, pair_link, s, x_old, b, x_new, b, qj, load_bead(r, j_next, q_next, Val(D)), j)
                overlapped(acc) && return acc
            end
            if !OPEN || link_present(s, q_prev, j_prev)
                acc = cb_add_link_change(acc, pair_link, s, a, x_old, a, x_new, load_bead(r, j_prev, q_prev, Val(D)), qj, j_prev)
            end
            return acc
        end
    end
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
        x_old = load_bead(r, j, p, Val(D))
        p_prev = j == 1 ? s.prev[p] : p
        p_next = j == M ? s.next[p] : p
        a = load_bead(r, j_prev, p_prev, Val(D))
        b = load_bead(r, j_next, p_next, Val(D))
        m1, cs = cb_bridge_midpoint(cs, a.x1, b.x1, box, 1, c_img)
        m2, cs = D >= 2 ? cb_bridge_midpoint(cs, a.x2, b.x2, box, 2, c_img) : (0.0, cs)
        m3, cs = D == 3 ? cb_bridge_midpoint(cs, a.x3, b.x3, box, 3, c_img) : (0.0, cs)
        z1, z2, z3, cs = cb_draw_normals(cs, Val(D))
        x_new = wrapped_shift(RegVec3(m1, m2, m3, D), RegVec3(σ * z1, σ * z2, σ * z3, D), box, Val(D))
        # Symmetric boundary-rejection rule: reject immediately if proposal leaves cell.
        if cb_in_cell(x_new, ξ, grid, cell)
            v_new = cb_bead_potential(s, x_new, j, Val(D), grad_buf, cell_linear, c)
            logratio = -τ * (v_new - s.pot[j, p])
            logratio += cb_bead_pair_delta(s, head, next, j, c, p, x_old, x_new, a, b, cell, grid, Val(OPEN))
            external = (RegVec3(0.0, 0.0, 0.0, D),)
            if use_force && isfinite(logratio)
                external = cb_external_gradients(s, (x_new,), grad_buf, j, c, cell, Val(D))
                ΔF2 = cb_force_square_change(s, head, next, j, c, (p,), (x_old,), (x_new,), external, cell, grid)
                logratio = isfinite(ΔF2) ? logratio - fw * ΔF2 : -Inf
            end
            acc, cs = draw_metropolis(cs, logratio)
            if acc
                accepted += 1
                store_bead!(r, j, p, x_new, Val(D))
                s.pot[j, p] = v_new
                use_force && cb_commit_forces!(s, head, next, j, c, (p,), (x_old,), (x_new,), external, cell, grid)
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
    r_pad = grid.r_cut * (1.0 + 1.0e-9)
    r_cut2 = grid.r_cut2
    has_bead = cb_has_any_bead_terms(U)
    has_link = cb_has_any_link_terms(U)
    # bounds: q ∈ 1:N, j ∈ 1:M under the System shape invariant
    return fold_neighbors(0.0, wl_head, wl_next, (c,), cell, grid) do acc, q, _
        (q == p || overlapped(acc)) && return acc
        @inbounds begin
            qc = load_bead(r, jc, q, Val(D))
            bound = r_pad + rp + s.radius[q]
            bound2 = bound * bound
            squared_distance(xc_old, qc, box, Val(D)) <= bound2 || squared_distance(xc_new, qc, box, Val(D)) <= bound2 || return acc
            if has_bead
                for j in 1:M
                    pj = load_bead(r, j, p, Val(D))
                    qj = load_bead(r, j, q, Val(D))
                    rr_old = squared_distance(pj, qj, box, Val(D))
                    rr_new = squared_distance(wrapped_shift(pj, δ, box, Val(D)), qj, box, Val(D))
                    acc = cb_add_bead_change(acc, U, rr_old, rr_new, r_cut2, τ * first(action_slice_weights(s.action, j)))
                    overlapped(acc) && return acc
                end
            end
            if has_link
                for j in 1:M
                    j_next = j == M ? 1 : j + 1
                    q_next = j == M ? s.next[q] : q
                    pj, pj_next = load_bead(r, j, p, Val(D)), load_bead(r, j_next, p, Val(D))
                    qj, qj_next = load_bead(r, j, q, Val(D)), load_bead(r, j_next, q_next, Val(D))
                    u_new = cb_link_terms_action(s, pj, pj_next, qj, qj_next, j, δ)
                    u_new == -Inf && return -Inf
                    acc += u_new - cb_link_terms_action(s, pj, pj_next, qj, qj_next, j)
                end
            end
            return acc
        end
    end
end

# Log-weight change Δ ln π(x + δ; x) for a rigid shift δ of 1-cycle worldline p whose centre
# moves from xc_old to xc_new inside cell C.
@inline function cb_wl_shift_logratio(
        s::System, wl_head, wl_next, grad_buf, c::Int, p::Int,
        δ::RegVec3, xc_old::RegVec3, xc_new::RegVec3,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    logratio = 0.0
    if !(s.potential isa NoPotential)
        # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.r and s.pot
        @inbounds for j in 1:s.M
            x = wrapped_shift(load_bead(s.r, j, p, Val(D)), δ, s.cell, Val(D))
            logratio -= s.τ * (cb_bead_potential(s, x, j, Val(D), grad_buf, cell.linear, c) - s.pot[j, p])
        end
    end
    return logratio + cb_wl_pair_delta(s, wl_head, wl_next, c, p, δ, xc_old, xc_new, cell, grid)
end

# Shift the 1-cycle worldline `p` by `δ`.
@inline function cb_commit_shift!(s::System, grad_buf, c::Int, p::Int, δ::RegVec3, cell::CheckerboardCell, ::Val{D}) where {D}
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity on s.r and s.pot
    @inbounds for j in 1:s.M
        x = wrapped_shift(load_bead(s.r, j, p, Val(D)), δ, s.cell, Val(D))
        store_bead!(s.r, j, p, x, Val(D))
        s.pot[j, p] = cb_bead_potential(s, x, j, Val(D), grad_buf, cell.linear, c)
    end
    return nothing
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
    jc = centre_slice(s)
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(1) << 28))
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N, wl_next[p, c] ∈ 0:N
    @inbounds while p != 0
        if s.next[p] == p
            attempted += 1
            δ, cs = cb_draw_shift(cs, step, Val(D))
            xc_old = load_bead(s.r, jc, p, Val(D))
            xc_new = wrapped_shift(xc_old, δ, s.cell, Val(D))
            if cb_in_cell(xc_new, ξ, grid, cell)
                logratio = cb_wl_shift_logratio(s, wl_head, wl_next, grad_buf, c, p, δ, xc_old, xc_new, cell, grid)
                acc, cs = draw_metropolis(cs, logratio)
                if acc
                    accepted += 1
                    cb_commit_shift!(s, grad_buf, c, p, δ, cell, Val(D))
                end
            end
        end
        p = Int(wl_next[p, c])
    end
    return (attempted, accepted)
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
    jc = centre_slice(s)
    K = move.trials
    cs = CellStream(stream, (cell_linear % UInt32) | ((pass_idx % UInt32) << 17), (c % UInt32) | (UInt32(1) << 28))
    attempted = 0
    accepted = 0
    # bounds: p ∈ 1:N ≤ capacity, wl_next[p, c] ∈ 0:N
    @inbounds while p != 0
        if s.next[p] == p
            attempted += 1
            xc_old = load_bead(s.r, jc, p, Val(D))
            log_sum_y = -Inf
            chosen = RegVec3(0.0, 0.0, 0.0, D)
            xc_chosen = xc_old
            for _ in 1:K
                δ, u_sel, cs = cb_draw_shift_and_uniform(cs, step, Val(D))
                yc = wrapped_shift(xc_old, δ, box, Val(D))
                if cb_in_cell(yc, ξ, grid, cell)
                    lw = cb_wl_shift_logratio(s, wl_head, wl_next, grad_buf, c, p, δ, xc_old, yc, cell, grid)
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
                    δ, cs = cb_draw_shift(cs, step, Val(D))
                    rx = wrapped_shift(xc_chosen, δ, box, Val(D))
                    if cb_in_cell(rx, ξ, grid, cell)
                        δ_tot = RegVec3(
                            min_image_axis(chosen.x1 + δ.x1, box.fold[1], box.inverse[1]),
                            D >= 2 ? min_image_axis(chosen.x2 + δ.x2, box.fold[2], box.inverse[2]) : 0.0,
                            D == 3 ? min_image_axis(chosen.x3 + δ.x3, box.fold[3], box.inverse[3]) : 0.0,
                            D,
                        )
                        lw_ref = cb_wl_shift_logratio(s, wl_head, wl_next, grad_buf, c, p, δ_tot, xc_old, rx, cell, grid)
                        log_sum_x = logaddexp_exact(log_sum_x, lw_ref)
                    end
                end
                acc, cs = draw_metropolis(cs, log_sum_y - log_sum_x)
                if acc
                    accepted += 1
                    cb_commit_shift!(s, grad_buf, c, p, chosen, cell, Val(D))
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
            x = load_bead(r, j, p, Val(D))
            s.pot[j, p] = potential(s.potential, x) + v_self
        end
    end
    return nothing
end

# The first event of the pair factors of the active 1-cycle `p` along `dir` on axis `α` before `s_best`, and its
# partner: `q` when the event lifts to a 1-cycle of the same cell, and -1 when it reflects the velocity.
@inline function cb_ec_pair_event(
        s::System, wl_head, wl_next, c::Int, cell::CheckerboardCell, grid::CheckerboardGrid, p::Int, α::Int, dir::Float64,
        s_best::Float64, winner::Int, key::EventKey, ctx::Tuple,
    )
    U, jc, is_pruned = s.interaction, centre_slice(s), pruned(s)
    return fold_neighbors((s_best, winner), wl_head, wl_next, (c,), cell, grid) do (horizon, partner), q, idx
        (q == p || (is_pruned && transverse_apart(s, p, q, α, jc))) && return horizon, partner
        s_ev = pair_event_distance(U, s, p, q, α, dir, horizon, key, 1.0, ctx)
        s_ev < horizon || return horizon, partner
        return s_ev, (idx == cell.linear && @inbounds(s.next[q]) == q ? q : -1) # bounds: q ∈ 1:N ≤ capacity
    end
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
    axes = grid.axes
    box = s.cell
    jc = centre_slice(s)
    r = s.r
    U = s.interaction
    has_ext = !(s.potential isa NoPotential)
    has_int = interacting(U)
    ctx = ec_context(U)
    ext_ctx = external_ec_context(s.potential)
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
        h_α = axes.width[α]
        half_h = 0.5 * h_α
        half_grid_α = axes.half[α]
        per_α = axes.periodic[α]
        nc_α = axes.ncells[α]
        len_α = box.length[α]
        fold_α = box.fold[α]
        inv_α = box.inverse[α]
        halfL_α = 0.5 * len_α
        ξ_α = axis_shift(axes, s_raw_α, α)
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
                    s_best, winner = cb_ec_pair_event(
                        s, wl_head, wl_next, c, cell, grid, active_p, α, dir, s_best, winner, key, ctx,
                    )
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
        s::System, move::AbstractMove, step, counts, tune_att, tune_acc,
        c::Int, worldline_sweeps::Int, tune::Bool,
    )
    N = nparticles(s)
    (N == 0 || !is_applicable(move, sector(s))) && return nothing
    @inbounds cb_set_step!(move, step[c]) # bounds: c ∈ 1:R
    att = 0
    acc = 0
    ctx = Solo(s)
    for _ in 1:worldline_sweeps, _ in 1:N
        att += 1
        acc += Int(attempt!(move, s, ctx))
    end
    # bounds: cell index 1 ∈ 1:ncells_color, k = 2, c ∈ 1:R; exclusive with wl_mode == 1
    @inbounds begin
        cb_count!(counts, 1, 2, c, att, acc)
        if tune && cb_wl_tunable(move)
            tune_att[1, c] += att % Int32
            tune_acc[1, c] += acc % Int32
        end
    end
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

@inline function cb_load_perm_vec(perm_buf, col_idx::Int, cell_in_col::Int, c::Int, ::Val{D}) where {D}
    # bounds: perm_buf has shape (3, 2 * (permute_m - 1), ncells_color, R) fixed by CheckerboardState; col_idx ∈ 1:(2*(m-1)), cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    return @inbounds load_bead(view(perm_buf, :, :, :, c), col_idx, cell_in_col, Val(D))
end

@inline function cb_perm_eligible(
        r, p::Int, j0::Int, M::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D}, ξ::NTuple{3, Float64},
    ) where {D}
    # bounds: p ∈ 1:N, j ∈ (j0+1):M ⊆ 1:M under the System shape invariant
    @inbounds for j in (j0 + 1):M
        cb_in_cell(load_bead(r, j, p, Val(D)), ξ, grid, cell) || return false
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
    axes = grid.axes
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
        cell_coord(axes, w1, ξ[1], 1) == cell.cx || return false, cs
        w2 = 0.0
        if D >= 2
            cur2 = α * cur2 + (1.0 - α) * end2 + σ * z2
            w2 = wrap_axis(cur2, box.length[2], box.fold[2])
            cell_coord(axes, w2, ξ[2], 2) == cell.cy || return false, cs
        end
        w3 = 0.0
        if D == 3
            cur3 = α * cur3 + (1.0 - α) * end3 + σ * z3
            w3 = wrap_axis(cur3, box.length[3], box.fold[3])
            cell_coord(axes, w3, ξ[3], 3) == cell.cz || return false, cs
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
    has_link = cb_has_any_link_terms(U)
    box, M, r, r_cut2 = s.cell, s.M, s.r, grid.r_cut2
    m1 = m - 1
    logratio = 0.0
    # bounds: j, j_next ∈ 1:M, w, w_next ∈ 1:N ≤ capacity, perm_buf columns ∈ 1:(2*(m-1)) with m ≤ permute_m fixed by
    # CheckerboardState, cell_in_col ∈ 1:ncells_color, c ∈ 1:R
    @inbounds if cb_has_any_bead_terms(U)
        for i in 1:m1
            j = j0 + i
            weight = s.τ * first(action_slice_weights(s.action, j))
            xp, xq = load_bead(r, j, p, Val(D)), load_bead(r, j, q, Val(D))
            xp′ = cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
            xq′ = cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
            rr, rr′ = squared_distance(xp, xq, box, Val(D)), squared_distance(xp′, xq′, box, Val(D))
            logratio = cb_add_bead_change(logratio, U, rr, rr′, r_cut2, weight)
            overlapped(logratio) && return logratio
            logratio = fold_neighbors(logratio, head, next, (j, c), cell, grid) do acc, w, _
                (w == p || w == q) && return acc
                xw = @inbounds load_bead(r, j, w, Val(D))
                distance2 = x -> (@inline; @inbounds squared_distance(x, xw, box, Val(D)))
                acc = cb_add_bead_change(acc, U, distance2(xp), distance2(xp′), r_cut2, weight)
                overlapped(acc) && return acc
                return cb_add_bead_change(acc, U, distance2(xq), distance2(xq′), r_cut2, weight)
            end
            overlapped(logratio) && return logratio
        end
    end
    @inbounds if has_link
        for i in 0:m1
            j = j0 + i
            j_next = j == M ? 1 : j + 1
            xp, xq = load_bead(r, j, p, Val(D)), load_bead(r, j, q, Val(D))
            xp′ = i == 0 ? xp : cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D))
            xq′ = i == 0 ? xq : cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D))
            # the ends of the links of p and q before and after the exchange
            yp, yq, yp′, yq′ = j == M ? (bp, bq, bq, bp) : (
                    load_bead(r, j_next, p, Val(D)), load_bead(r, j_next, q, Val(D)),
                    cb_load_perm_vec(perm_buf, i + 1, cell_in_col, c, Val(D)),
                    cb_load_perm_vec(perm_buf, m1 + i + 1, cell_in_col, c, Val(D)),
                )
            u_new = cb_link_terms_action(s, xp′, yp′, xq′, yq′, j)
            u_new == -Inf && return -Inf
            logratio += u_new - cb_link_terms_action(s, xp, yp, xq, yq, j)
            logratio = fold_neighbors(logratio, head, next, (j, c), cell, grid) do acc, w, _
                (w == p || w == q) && return acc
                @inbounds begin
                    xw = load_bead(r, j, w, Val(D))
                    within = x -> (@inline; @inbounds(squared_distance(x, xw, box, Val(D))) <= r_cut2)
                    hit_p = within(xp) | within(xp′)
                    hit_q = within(xq) | within(xq′)
                    hit_p || hit_q || return acc
                    yw = load_bead(r, j_next, j == M ? s.next[w] : w, Val(D))
                end
                if hit_p
                    acc = cb_add_link_change(acc, cb_link_terms_action, s, xp, yp, xp′, yp′, xw, yw, j)
                    overlapped(acc) && return acc
                end
                return hit_q ? cb_add_link_change(acc, cb_link_terms_action, s, xq, yq, xq′, yq′, xw, yw, j) : acc
            end
            overlapped(logratio) && return logratio
        end
    end
    return logratio
end

@inline function cb_permute_force_delta(
        s::System, head, next, perm_buf, grad_buf, cell_in_col::Int, c::Int,
        p::Int, q::Int, j0::Int, m::Int,
        cell::CheckerboardCell, grid::CheckerboardGrid{D},
    ) where {D}
    m1 = m - 1
    logratio = 0.0
    for i in 1:m1
        j = j0 + i
        fw = force_weight(s, j)
        fw == 0.0 && continue
        olds = @inbounds (load_bead(s.r, j, p, Val(D)), load_bead(s.r, j, q, Val(D))) # bounds: p, q ∈ 1:N ≤ capacity, j ∈ (j0+1):M ⊆ 1:M
        news = (cb_load_perm_vec(perm_buf, i, cell_in_col, c, Val(D)), cb_load_perm_vec(perm_buf, m1 + i, cell_in_col, c, Val(D)))
        external = cb_external_gradients(s, news, grad_buf, j, c, cell, Val(D))
        ΔF2 = cb_force_square_change(s, head, next, j, c, (p, q), olds, news, external, cell, grid)
        isfinite(ΔF2) || return -Inf
        logratio -= fw * ΔF2
    end
    return logratio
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
        ap = load_bead(r, j0, p, Val(D))
        aq = load_bead(r, j0, q, Val(D))
        bp = load_bead(r, 1, p_next, Val(D))
        bq = load_bead(r, 1, q_next, Val(D))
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
                        if coupled && force_weight(s, j) != 0.0
                            olds = (load_bead(r, j, p, Val(D)), load_bead(r, j, q, Val(D)))
                            news = (xp_new, xq_new)
                            external = cb_external_gradients(s, news, grad_buf, j, c, cell, Val(D))
                            cb_commit_forces!(s, head, next, j, c, (p, q), olds, news, external, cell, grid)
                        end
                        store_bead!(r, j, p, xp_new, Val(D))
                        store_bead!(r, j, q, xq_new, Val(D))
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
    box, M, U, r, delta = s.cell, s.M, s.interaction, s.r, o.delta
    # bounds: j ∈ 1:M, p, q ∈ 1:N, g_buf has length D
    total = fold_cell(0.0, head, next, (j, c), cell_linear) do total, p, _
        if !(s.potential isa NoPotential)
            @inbounds begin
                v = potential_and_gradient!(g_buf, s.potential, view(r, :, j, p))
                dg = delta[1, j, p] * g_buf[1]
                D >= 2 && (dg += delta[2, j, p] * g_buf[2])
                D == 3 && (dg += delta[3, j, p] * g_buf[3])
            end
            total += v + 0.5 * dg
        end
        interacting(U) || return total
        pj = @inbounds load_bead(r, j, p, Val(D))
        return fold_neighbors(total, head, next, (j, c), cell, grid) do acc, q, _
            q > p || return acc
            rr = @inbounds squared_distance(pj, load_bead(r, j, q, Val(D)), box, Val(D))
            rr <= grid.r_cut2 || return acc
            return acc + centroid_pair_virial(U, r, s.next, delta, p, q, j, M, D, box, s.τ, s.λ, 1.0)
        end
    end
    @inbounds cv_pot[cell_linear, j, c] = total # bounds: cell_linear ∈ 1:prod(nc), j ∈ 1:M, c ∈ 1:R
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
    box, M, U, r, r_cut2 = s.cell, s.M, s.interaction, s.r, grid.r_cut2
    c_j = first(action_slice_weights(s.action, j))
    j_next = j == M ? 1 : j + 1
    # bounds: cell_linear ∈ 1:prod(nc), j/j_next ∈ 1:M, p/q ∈ 1:N under the System shape invariant
    kin, pot, pair, reach = fold_cell((0.0, 0.0, 0.0, 0.0), head, next, (j, c), cell_linear) do (kin, pot, pair, reach), p, _
        @inbounds begin
            pj = load_bead(r, j, p, Val(D))
            pj_next = load_bead(r, j_next, j == M ? s.next[p] : p, Val(D))
            rr_link, far = squared_distance_and_reach(pj_next, pj, box)
        end
        pot += cb_energy_potential(s, j, p, Val(D), grad_buf, cell_linear, c)
        if interacting(U)
            pair = fold_neighbors(pair, head, next, (j, c), cell, grid) do acc, q, _
                q > p || return acc
                qj = @inbounds load_bead(r, j, q, Val(D))
                rr = @inbounds squared_distance(pj, qj, box, Val(D))
                rr <= r_cut2 || return acc
                has_bead_terms(U) && return acc - c_j * bead_term(U, rr)
                qj_next = @inbounds load_bead(r, j_next, j == M ? s.next[q] : q, Val(D))
                link = link_geometry(U, pj, pj_next, qj, qj_next, NoShift(), box)
                # An exact term reads the link, which lies inside its range only when the pair
                # is inside it at bead j. A pair-potential term reads its two ends alone,
                # -τ/2 (c_j U(r) + c_{j+1} U(r′)), and is counted at bead j, -c_j U(r_j), the end
                # the cell search holds: read at both ends, a link of a pair beyond the cutoff
                # at j and inside it at j + 1 would lose its half at j + 1.
                return acc + sum_terms(U) do t
                    is_exact_propagator(t) ? pair_action_derivative(t, term_link(t, link)..., s.τ, s.λ) :
                        c_j * pair_action_derivative(t, rr, rr, 0.0, s.τ, s.λ)
                end
            end
        end
        return kin + rr_link, pot, pair, ifelse(far > reach, far, reach)
    end
    @inbounds begin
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

# The axes of the worldline grid of a chain whose largest worldline radius is `max_rad`: the bead grid coarsened to
# cells wider than r_cut + 2 max_rad. `ncells[1] == 0` when an axis cannot hold four of them.
@inline function cb_wl_axes(axes::GridAxes, r_cut::Float64, max_rad::Float64, ::Val{D}) where {D}
    h_min = (r_cut + 2.0 * max_rad) * (1.0 + 1.0e-9)
    half, nc = axes.half, axes.ncells
    counts = ntuple(d -> d <= D ? most_cells(2.0 * half[d], h_min, 2, nc[d]) : 1, Val(3))
    fits = counts[1] >= 4 && (D < 2 || counts[2] >= 4) && (D < 3 || counts[3] >= 4)
    return GridAxes(fits ? counts : (0, 1, 1), half, axes.periodic)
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
    fill!(cb.head, Int32(0))
    for c in 1:R
        s = chain(b, c)
        N = nparticles(s)
        open = cb_worm_open(s, b)
        # bounds: shifts has size (3, R), head/next have size (prod(nc), M, R) and (cap, M, R)
        @inbounds begin
            ξ = cb_load_shift(cb.shifts, c)
            for j in 1:M, p in 1:N
                open && !bead_present(s, p, j) && continue
                idx = linear_cell(axes, cell_coords(axes, load_bead(s.r, j, p, Val(D)), ξ, D))
                cb.next[p, j, c] = cb.head[idx, j, c]
                cb.head[idx, j, c] = Int32(p)
            end
        end
    end
    return nothing
end

function cb_build_slice_forces_host!(b::Chains, cb::CheckerboardState, ::Val{D}) where {D}
    R = nchains(b)
    M = b.setup.M
    grid = CheckerboardGrid{D}(cb)
    ntotal = total_cells(grid.axes)
    Threads.@threads for idx in 1:(R * M * ntotal)
        tmp = idx - 1
        cell_linear = tmp % ntotal + 1
        tmp ÷= ntotal
        j = tmp % M + 1
        c = tmp ÷ M + 1
        cell = cb_cell_from_linear(cell_linear, grid.axes)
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
        ntotal = total_cells(wl_axes)
        s = chain(b, c)
        N = nparticles(s)
        jc = centre_slice(s)
        # bounds: ntotal <= size(wl_head, 1), p ∈ 1:N
        @inbounds begin
            for i in 1:ntotal
                cb.wl_head[i, c] = Int32(0)
            end
            ξ = cb_load_shift(cb.shifts, c)
            for p in 1:N
                idx = linear_cell(wl_axes, cell_coords(wl_axes, load_bead(s.r, jc, p, Val(D)), ξ, D))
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
    ntotal = total_cells(grid.axes)
    # Use the exact same cell-based energy evaluation as the GPU kernel.
    kin, pot, pair, reach = 0.0, 0.0, 0.0, 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, grid.axes)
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
    ntotal = total_cells(grid.axes)
    kin = centroid_cycle_kinetic!(o, s)
    pot = 0.0
    for j in 1:M
        for cell_linear in 1:ntotal
            cell = cb_cell_from_linear(cell_linear, grid.axes)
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
                cell = cb_color_cell(cell_in_col, col, grid.axes)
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
                        ncells_wl_col = total_cells(wl_grid.axes) ÷ ncolors
                        cell_in_col > ncells_wl_col && continue
                        cell = cb_color_cell(cell_in_col, col, wl_grid.axes)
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
                    cell = cb_color_cell(cell_in_col, col, grid.axes)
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

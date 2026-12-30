# Workgroup-per-chain move kernel: `W` lanes cooperate on chain `c = @index(Group, Linear)`.
# Lane 1 draws from the chain's PhiloxStreams and writes state updates; all `W` lanes split the
# O(N) / O(nnear * M) particle and pair-action loops and reduce via `@localmem` + `@synchronize()`.

# Zero-size placeholder for `@localmem` fields not allocated by `move_workgroup_kernel!`.
struct NoLocalScratch end

# Workgroup scratch bundle for workgroup kernels: holds the lane index, the 5 core `@localmem`
# buffers (`smem`, `imem`, `iscratch`, `fscratch`, `partials`), and (in observable / `in_workgroup`
# kernels) the histogram tile `hist` and per-lane gradient scratch `gmem`. On GPU backends where
# `@localmem` yields `isbits` device views, `WorkgroupScratch` is `isbits`; on `KernelAbstractions.CPU()`,
# it is fully concrete and scalar-replaced with zero boxing.
struct WorkgroupScratch{W, SM, IM, IS, FS, PA, HM, GM} <: PathIntegralMonteCarlo.Lanes
    lane::Int
    smem::SM
    imem::IM
    iscratch::IS
    fscratch::FS
    partials::PA
    hist::HM
    gmem::GM
end

@inline function WorkgroupScratch(
        ::Val{W}, lane::Int, smem::SM, imem::IM, iscratch::IS, fscratch::FS, partials::PA,
        hist::HM = NoLocalScratch(), gmem::GM = NoLocalScratch(),
    ) where {W, SM, IM, IS, FS, PA, HM, GM}
    return WorkgroupScratch{W, SM, IM, IS, FS, PA, HM, GM}(
        lane, smem, imem, iscratch, fscratch, partials, hist, gmem,
    )
end

# Single-barrier lane-1 → all-lanes broadcasts over `wg.iscratch` (7 Int slots) and `wg.fscratch`
# (4 Float64 slots). Each call uses one `@synchronize()`: consecutive broadcasts without an
# intervening barrier must use disjoint slots. Slot layout:
# - `fscratch[1]`: reserved for `move_workgroup_kernel!`'s move-selection draw `u`.
# - `fscratch[2:4]`: move float broadcasts (`share`).
# - `iscratch[1:7]`: move integer broadcasts (`share`).
@inline function wg_store_tuple!(buf, vals::NTuple{N, T}, offset::Int = 0) where {N, T}
    # bounds: iscratch has 7 slots (offset + N ≤ 7); fscratch has 4 slots (offset + N ≤ 4)
    @inbounds for i in 1:N
        buf[offset + i] = vals[i]
    end
    return nothing
end

@inline function lane_broadcast(wg::WorkgroupScratch, val::Float64, slot::Int = 2)
    if wg.lane == 1
        @inbounds wg.fscratch[slot] = val # bounds: fscratch has 4 entries, slot ∈ 1:4
    end
    @synchronize()
    @inbounds return wg.fscratch[slot] # bounds: fscratch has 4 entries, slot ∈ 1:4
end

@inline function lane_broadcast(wg::WorkgroupScratch, ivals::NTuple{NI, Int}, fvals::NTuple{NF, Float64}) where {NI, NF}
    if wg.lane == 1
        wg_store_tuple!(wg.iscratch, ivals)
        wg_store_tuple!(wg.fscratch, fvals, 1)
    end
    @synchronize()
    # bounds: iscratch has 7 entries (NI ≤ 7) and fscratch has 4 entries (1 + NF ≤ 4)
    ires = ntuple(i -> @inbounds(wg.iscratch[i]), Val(NI))
    fres = ntuple(i -> @inbounds(wg.fscratch[1 + i]), Val(NF))
    return ires, fres
end

# The lane primitives of src/lanes.jl for the lanes of a workgroup (ADR 0136). Lane 1 is the
# leading lane: it runs what a move does in a `once`, and the lanes add the terms of a `lane_sum`
# among them. A workgroup has at least two lanes: one lane is the kernel of a chain
# (`launch_moves!` with `Val(1)`), whose context is `Solo`.
@inline function PathIntegralMonteCarlo.once(f::F, wg::WorkgroupScratch, init::T) where {F, T}
    return wg.lane == 1 ? (@inline f())::T : init
end
@inline function PathIntegralMonteCarlo.once(f::F, wg::WorkgroupScratch) where {F}
    wg.lane == 1 && @inline f()
    return nothing
end
@inline PathIntegralMonteCarlo.lane_barrier(::WorkgroupScratch) = (@synchronize(); nothing)

# Two barriers: lane 1 writes `iscratch` and `fscratch` (slot 1 of `fscratch` is reserved for the
# move-selection draw), the first barrier publishes them to every lane, every lane reads, and the
# trailing barrier fences the reads so a subsequent `share` cannot overwrite the scratch before all
# lanes have read it. The sizes are checked at compile time (`NI` and `NF` are types).
@inline function PathIntegralMonteCarlo.share(
        wg::WorkgroupScratch, value::Tuple{NTuple{NI, Int}, NTuple{NF, Float64}},
    ) where {NI, NF}
    NI <= 7 && NF <= 3 || throw(ArgumentError("share holds at most 7 integers and 3 floats"))
    res = lane_broadcast(wg, value[1], value[2])
    @synchronize()
    return res
end

# The partial sum `v` belongs to the lane `mod1(v, W)`, which adds its terms `v, v + V, ...` in
# order; the leading lane combines them after the barrier, in the order of the host. Every lane
# writes its own entries of `wg.partials` only, and the first barrier of the next sum follows the
# reads of the leading lane, so the buffer is free again. Both barriers run unconditionally for
# every `n` (including `n < 1`) so SPIR-V/PoCL's barrier CFG analysis never sees split barrier
# paths at kernel exit.
@inline function PathIntegralMonteCarlo.lane_sum(f::F, wg::WorkgroupScratch{W}, n::Int) where {F, W}
    @synchronize()
    q = wg.partials
    m = 0
    if n >= 1
        V = PathIntegralMonteCarlo.lane_count(n)
        m = min(n, V)
        # bounds: v ≤ m ≤ V ≤ MAX_PARTIALS = length(q)
        @inbounds for v in wg.lane:W:m
            total = 0.0
            for i in v:V:n
                t = @inline f(i)
                total = i == v ? t : total + t
            end
            q[v] = total
        end
    end
    @synchronize()
    if n >= 1 && wg.lane == 1
        # a term of -Inf is still -Inf after the additions, as on the host
        return PathIntegralMonteCarlo.halve_partials!(q, m)
    end
    return 0.0
end

# Workgroup log-sum-exp over `lw[1:n]` in the exact reduction order of `lane_sum`: reduces the
# maximum through `wg.smem`, then accumulates `exp(lw[i] - maxw)` into `wg.partials` by partial
# sum `mod1(i, V)` (writing `lw[i]` in place when `write_exp` holds) and halves on lane 1.
# Kept out of line (it takes no closure) with a single unified exit barrier so SPIR-V/PoCL's
# barrier CFG analysis never splits exit paths when `n` is a compile-time constant.
function PathIntegralMonteCarlo.lane_logsumexp_impl!(
        wg::WorkgroupScratch{W}, lw::AbstractVector{Float64}, n::Int, write_exp::Bool,
    ) where {W}
    if n < 1
        @synchronize()
        return -Inf, 0.0
    end
    checkbounds(lw, 1:n)
    smem = wg.smem
    q = wg.partials
    V = PathIntegralMonteCarlo.lane_count(n)
    m = min(n, V)
    @synchronize()
    local_max = -Inf
    # bounds: checkbounds above
    @inbounds for i in wg.lane:W:n
        v = lw[i]
        local_max = ifelse(v > local_max || isnan(v), v, local_max)
    end
    @inbounds smem[wg.lane] = local_max # bounds: wg.lane ∈ 1:W on W-element smem
    @synchronize()
    if wg.lane == 1
        maxw = @inbounds smem[1] # bounds: W ≥ 1 on W-element smem
        # bounds: l ∈ 2:W on W-element smem
        @inbounds for l in 2:W
            v = smem[l]
            maxw = ifelse(v > maxw || isnan(v), v, maxw)
        end
        @inbounds smem[1] = maxw # bounds: W ≥ 1 on W-element smem
    end
    @synchronize()
    maxw = @inbounds smem[1] # bounds: W ≥ 1 on W-element smem
    if maxw == -Inf
        if write_exp
            # bounds: checkbounds above
            @inbounds for i in wg.lane:W:n
                lw[i] = 0.0
            end
        end
    else
        # bounds: v ≤ m ≤ V ≤ MAX_PARTIALS = length(q), and checkbounds above on lw
        @inbounds for v in wg.lane:W:m
            total = 0.0
            for i in v:V:n
                ew = exp(lw[i] - maxw)
                write_exp && (lw[i] = ew)
                total += ew
            end
            q[v] = total
        end
    end
    @synchronize()
    (maxw == -Inf || wg.lane != 1) && return -Inf, 0.0
    return maxw, PathIntegralMonteCarlo.halve_partials!(q, m)
end

# Reduce per-lane `(best_d, best_k)` candidates across `1:active` lanes (`active = clamp(n, 0, W)`)
# through `wg.smem` and `wg.imem`, broadcasting the global minimum to every lane. Kept out of line
# (no closure) with a single uniform barrier schedule across all `n` (including `n < 1`) so
# SPIR-V/PoCL never sees split barrier paths.
@noinline function lane_argmin_reduce!(
        wg::WorkgroupScratch{W}, best_d::Float64, best_k::Int, active::Int,
        fallback_d::Float64, fallback_k::Int,
    ) where {W}
    smem = wg.smem
    imem = wg.imem
    # bounds: wg.lane ∈ 1:W on W-element smem and imem
    @inbounds begin
        smem[wg.lane] = best_d
        imem[wg.lane] = best_k
    end
    @synchronize()
    if wg.lane == 1
        if active >= 1
            bd = @inbounds smem[1] # bounds: W ≥ 1 on smem
            bk = @inbounds imem[1] # bounds: W ≥ 1 on imem
            # bounds: l ∈ 2:active ⊆ 1:W on W-element smem and imem
            @inbounds for l in 2:active
                d = smem[l]
                k = imem[l]
                if PathIntegralMonteCarlo.argmin_less(d, k, bd, bk)
                    bd = d
                    bk = k
                end
            end
        else
            bd = fallback_d
            bk = fallback_k
        end
        # bounds: W ≥ 1 on smem and imem
        @inbounds smem[1] = bd
        @inbounds imem[1] = bk
    end
    @synchronize()
    # bounds: W ≥ 1 on smem and imem
    @inbounds return smem[1], imem[1]
end

@inline function PathIntegralMonteCarlo.lane_argmin(f::F, wg::WorkgroupScratch{W}, n::Int) where {F, W}
    @synchronize()
    best_d = Inf
    best_k = 0
    if wg.lane <= n
        best_d, best_k = (@inline f(wg.lane))::Tuple{Float64, Int}
        i = wg.lane + W
        while i <= n
            d, k = (@inline f(i))::Tuple{Float64, Int}
            if PathIntegralMonteCarlo.argmin_less(d, k, best_d, best_k)
                best_d = d
                best_k = k
            end
            i += W
        end
    end
    active = n < 1 ? 0 : min(n, W)
    return lane_argmin_reduce!(wg, best_d, best_k, active, Inf, 0)
end

@inline function PathIntegralMonteCarlo.lane_argmin(
        f::F, wg::WorkgroupScratch{W}, n::Int, init::Tuple{Float64, Int},
    ) where {F, W}
    @synchronize()
    best_d, best_k = init
    i = wg.lane
    while i <= n
        d, k = (@inline f(i, best_d))::Tuple{Float64, Int}
        if PathIntegralMonteCarlo.argmin_less(d, k, best_d, best_k)
            best_d = d
            best_k = k
        end
        i += W
    end
    active = n < 1 ? 0 : min(n, W)
    return lane_argmin_reduce!(wg, best_d, best_k, active, init[1], init[2])
end

@inline function PathIntegralMonteCarlo.lane_for(f::F, wg::WorkgroupScratch{W}, n::Int) where {F, W}
    @synchronize()
    i = wg.lane
    while i <= n
        @inline f(i)
        i += W
    end
    @synchronize()
    return nothing
end

# Per-lane gradient scratch view (`dim <= 3`) for observables that evaluate `potential_and_gradient!`
# concurrently across lanes.
@inline function PathIntegralMonteCarlo.lane_gradient(wg::WorkgroupScratch, s::PathIntegralMonteCarlo.System)
    # bounds: called only when `can_parallel_gradient(wg, s.dim)` holds (`s.dim <= 3`) and `wg.lane ∈ 1:W`
    @inbounds return view(wg.gmem, 1:(s.dim), wg.lane)
end

# Workgroup tile handle passed to the body of `lane_hist!`: each lane writes only its own row of
# the `(W, B)` `@localmem Int32` tile, so concurrent hits across lanes require zero atomics.
struct WorkgroupHist{HM}
    hist::HM
    lane::Int
    bin_lo::Int
    bin_hi::Int
end

@inline function (h::WorkgroupHist)(b::Int)
    if h.bin_lo <= b <= h.bin_hi
        # bounds: h.lane ∈ 1:W and b - h.bin_lo + 1 ∈ 1:tile_len ≤ size(h.hist, 2)
        @inbounds h.hist[h.lane, b - h.bin_lo + 1] += Int32(1)
    end
    return nothing
end

@inline PathIntegralMonteCarlo.first_tile(h::WorkgroupHist) = h.bin_lo == 1

# Exact tiled histogram across `W` lanes: zeroes each lane's row of the `(W, B)` tile, runs `fill!`
# with the active tile handle, synchronises, sums exact `Int32` counts across lanes on disjoint bins
# `wg.lane:W:tile_len` calling `flush!(b, cnt)` for nonzero bins, and synchronises again before the
# next tile or return. Uniform barrier schedule for every `nbins` (including `nbins < 1`).
@inline function PathIntegralMonteCarlo.lane_hist!(
        fill!::B, flush!::F, wg::WorkgroupScratch{W}, nbins::Int,
    ) where {B, F, W}
    @synchronize()
    hist = wg.hist
    tile_cap = size(hist, 2)
    bin_lo = 1
    while bin_lo <= nbins
        bin_hi = min(nbins, bin_lo + tile_cap - 1)
        tile_len = bin_hi - bin_lo + 1
        # bounds: wg.lane ∈ 1:W, b_idx ∈ 1:tile_len ≤ size(hist, 2)
        @inbounds for b_idx in 1:tile_len
            hist[wg.lane, b_idx] = Int32(0)
        end
        @inline fill!(WorkgroupHist(hist, wg.lane, bin_lo, bin_hi))
        @synchronize()
        # bounds: l ∈ 1:W, b_idx ∈ 1:tile_len ≤ size(hist, 2); lanes flush disjoint bins
        @inbounds for b_idx in wg.lane:W:tile_len
            cnt = Int32(0)
            for l in 1:W
                cnt += hist[l, b_idx]
            end
            if cnt != Int32(0)
                @inline flush!(bin_lo + b_idx - 1, Int(cnt))
            end
        end
        @synchronize()
        bin_lo += tile_cap
    end
    return nothing
end

# The `@localmem` buffers of a workgroup of `W` lanes and the `WorkgroupScratch` over them: `@localmem`
# must stand in the body of the kernel, so every kernel that runs moves or lane primitives takes
# its workgroup from here.
macro workgroup_scratch(W)
    return esc(
        quote
            lane = @index(Local, Linear)
            smem = @localmem Float64 ($W,)
            imem = @localmem Int ($W,)
            iscratch = @localmem Int (7,)
            fscratch = @localmem Float64 (4,)
            partials = @localmem Float64 (PathIntegralMonteCarlo.MAX_PARTIALS,)
            WorkgroupScratch(Val($W), lane, smem, imem, iscratch, fscratch, partials)
        end
    )
end

macro workgroup_obs_scratch(W, B)
    return esc(
        quote
            lane = @index(Local, Linear)
            smem = @localmem Float64 ($W,)
            imem = @localmem Int ($W,)
            iscratch = @localmem Int (7,)
            fscratch = @localmem Float64 (4,)
            partials = @localmem Float64 (PathIntegralMonteCarlo.MAX_PARTIALS,)
            hist = @localmem Int32 ($W, $B)
            gmem = @localmem Float64 (3, $W)
            WorkgroupScratch(Val($W), lane, smem, imem, iscratch, fscratch, partials, hist, gmem)
        end
    )
end

@kernel function move_workgroup_kernel!(b, cumulative, steps::Int, tune::Bool, ::Val{W}) where {W}
    c = @index(Group, Linear)
    wg = @workgroup_scratch(W)
    lane = wg.lane
    # bounds: launch_moves! sets ndrange = nchains(b) * W so c ∈ 1:nchains(b)
    @inbounds begin
        s = PathIntegralMonteCarlo.chain(b, c)
        moves = PathIntegralMonteCarlo.chain_moves(b, c)
    end
    for _ in 1:steps
        u = lane == 1 ? PathIntegralMonteCarlo.uniform(s.choices) : 0.0
        u = lane_broadcast(wg, u, 1)
        PathIntegralMonteCarlo.select_and_step!(moves, cumulative, u, s, tune, wg)
        @synchronize()
        # the step ends in a barrier, and the broadcast of the next step publishes what lane 1 stores
        lane == 1 && PathIntegralMonteCarlo.refit_cells!(s)
    end
end

# Unified workgroup-per-chain observable kernel: dispatches every kernel observable to its single
# host/lane implementation `sample!(o, s, p, wg)` (`observe!(o, s, wg)`). Observables that override
# `observe!(o, s, ctx::Lanes)` parallelise across all `W` lanes; all others run on lane 1 via `once`.
@kernel function observe_workgroup_kernel!(b, observable, p::Int, ::Val{W}, ::Val{B}) where {W, B}
    c = @index(Group, Linear)
    wg = @workgroup_obs_scratch(W, B)
    # bounds: launch_wg_observable! sets ndrange = nchains(b) * W so c ∈ 1:nchains(b)
    @inbounds begin
        s = PathIntegralMonteCarlo.observing(PathIntegralMonteCarlo.chain(b, c))
        o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    end
    if PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
        PathIntegralMonteCarlo.sample!(o, s, p, wg)
    end
    PathIntegralMonteCarlo.lane_barrier(wg)
end

function launch_wg_observable!(backend, b_state, obs, n::Int, ::Val{W}, p::Int) where {W}
    if PathIntegralMonteCarlo.uses_lane_hist(obs)
        observe_workgroup_kernel!(backend, W)(b_state, obs, p, Val(W), Val(4096 ÷ W); ndrange = n * W)
    else
        observe_workgroup_kernel!(backend, W)(b_state, obs, p, Val(W), Val(1); ndrange = n * W)
    end
    return nothing
end

# One workgroup runs `f` on every lane and the leading lane stores the value: the entry point of
# `in_workgroup`.
@kernel function in_workgroup_kernel!(out, f::F, ::Val{W}) where {F, W}
    wg = @workgroup_obs_scratch(W, 4096 ÷ W)
    value = f(wg)
    if wg.lane == 1
        @inbounds out[1] = value # bounds: out has one entry
    end
end

function PathIntegralMonteCarlo.in_workgroup(f::F, ex::KernelEx{<:Backend}; lanes::Integer = ex.lanes_per_chain) where {F}
    W = Int(lanes)
    2 <= W <= 64 && ispow2(W) || throw(ArgumentError("a workgroup has a power of two of lanes in 2..64, got $W"))
    backend = ex.backend
    out = allocate(backend, Float64, 1)
    in_workgroup_kernel!(backend, W)(out, f, Val(W); ndrange = W)
    synchronize(backend)
    return Array(out)[1]
end

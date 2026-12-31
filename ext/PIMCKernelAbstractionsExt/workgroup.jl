# Workgroup-per-chain move kernel: `W` lanes cooperate on chain `c = @index(Group, Linear)`.
# Lane 1 draws from the chain's PhiloxStreams and writes state updates; all `W` lanes split the
# O(N) / O(nnear * M) particle and pair-action loops and reduce via `@localmem` + `@synchronize()`.

# Workgroup scratch bundle for `move_workgroup_kernel!`: holds the lane index and the 9 `@localmem`
# buffers allocated for a workgroup of `W` lanes. On GPU backends where `@localmem` yields `isbits`
# device views, `WorkgroupScratch` is `isbits`; on `KernelAbstractions.CPU()`, it is fully concrete
# and scalar-replaced with zero boxing.
struct WorkgroupScratch{W, SM, IM, IS, FS, TS, TU, TL, U6, PA} <: PathIntegralMonteCarlo.Lanes
    lane::Int
    smem::SM
    imem::IM
    iscratch::IS
    fscratch::FS
    trial_shifts::TS
    trial_u::TU
    trial_lw::TL
    u64scratch::U6
    partials::PA
end

@inline function WorkgroupScratch(
        ::Val{W}, lane::Int, smem::SM, imem::IM, iscratch::IS, fscratch::FS,
        trial_shifts::TS, trial_u::TU, trial_lw::TL, u64scratch::U6, partials::PA,
    ) where {W, SM, IM, IS, FS, TS, TU, TL, U6, PA}
    return WorkgroupScratch{W, SM, IM, IS, FS, TS, TU, TL, U6, PA}(
        lane, smem, imem, iscratch, fscratch, trial_shifts, trial_u, trial_lw, u64scratch, partials,
    )
end

@inline function wg_sum(smem, val::T, lane::Int, ::Val{W}) where {T <: Real, W}
    # bounds: smem has W entries and lane ∈ 1:W from workgroupsize = W
    @inbounds smem[lane] = val
    @synchronize()
    stride = W >> 1
    while stride >= 1
        if lane <= stride
            # bounds: lane + stride <= 2 * stride <= W on W-element smem
            @inbounds smem[lane] += smem[lane + stride]
        end
        @synchronize()
        stride >>= 1
    end
    @inbounds res = smem[1] # bounds: W >= 1 on smem
    @synchronize()
    return res
end

@inline function wg_max(smem, val::Float64, lane::Int, ::Val{W}) where {W}
    # bounds: smem has W entries and lane ∈ 1:W from workgroupsize = W
    @inbounds smem[lane] = val
    @synchronize()
    stride = W >> 1
    while stride >= 1
        if lane <= stride
            # bounds: lane + stride <= 2 * stride <= W on W-element smem
            @inbounds begin
                a = smem[lane]
                b = smem[lane + stride]
                smem[lane] = ifelse(a >= b, a, b)
            end
        end
        @synchronize()
        stride >>= 1
    end
    @inbounds res = smem[1] # bounds: W >= 1 on smem
    @synchronize()
    return res
end

@inline function wg_argmin(smem, imem, val::Float64, idx::Int, lane::Int, ::Val{W}) where {W}
    # bounds: smem and imem have W entries and lane ∈ 1:W from workgroupsize = W
    @inbounds begin
        smem[lane] = val
        imem[lane] = idx
    end
    @synchronize()
    stride = W >> 1
    while stride >= 1
        if lane <= stride
            # bounds: lane + stride <= 2 * stride <= W on W-element smem and imem
            @inbounds begin
                a = smem[lane]
                b = smem[lane + stride]
                ia = imem[lane]
                ib = imem[lane + stride]
                if (b < a) || (b == a && ib != 0 && (ia == 0 || ib < ia))
                    smem[lane] = b
                    imem[lane] = ib
                end
            end
        end
        @synchronize()
        stride >>= 1
    end
    # bounds: W >= 1 on smem and imem
    @inbounds res_val = smem[1]
    @inbounds res_idx = imem[1]
    @synchronize()
    return res_val, res_idx
end

@inline wg_sum(wg::WorkgroupScratch{W}, val::T) where {W, T <: Real} = wg_sum(wg.smem, val, wg.lane, Val(W))
@inline wg_max(wg::WorkgroupScratch{W}, val::Float64) where {W} = wg_max(wg.smem, val, wg.lane, Val(W))
@inline wg_argmin(wg::WorkgroupScratch{W}, val::Float64, idx::Int) where {W} = wg_argmin(wg.smem, wg.imem, val, idx, wg.lane, Val(W))

# Single-barrier lane-1 → all-lanes broadcasts over `wg.iscratch` (8 Int slots) and `wg.fscratch`
# (4 Float64 slots). Each call uses one `@synchronize()`: consecutive broadcasts without an
# intervening barrier must use disjoint slots. Slot layout:
# - `fscratch[1]`: reserved for `move_workgroup_kernel!`'s move-selection draw `u`.
# - `fscratch[2:3]`: move float broadcasts (default `slot = 2`); `MultiTryDisplace` puts `δ_max`
#   in `fscratch[3]` so it is disjoint from `log_sum_y` in `fscratch[2]`.
# - `iscratch[1:7]`: move integer broadcasts; `EventChainDisplace` puts its inner `ncycle` in
#   `iscratch[5]` (disjoint from its outer 4-tuple in `iscratch[1:4]`), and `Permute` its partner
#   count in `iscratch[3]` (disjoint from its (n₁, j₀) pair in `iscratch[1:2]`).
@inline function wg_store_tuple!(buf, vals::NTuple{N, T}, offset::Int = 0) where {N, T}
    # bounds: iscratch has 8 slots (offset + N ≤ 7); fscratch has 4 slots (offset + N ≤ 4)
    @inbounds for i in 1:N
        buf[offset + i] = vals[i]
    end
    return nothing
end

@inline function lane_broadcast(wg::WorkgroupScratch, val::Int, slot::Int = 1)
    if wg.lane == 1
        @inbounds wg.iscratch[slot] = val # bounds: iscratch has 8 entries, slot ∈ 1:8
    end
    @synchronize()
    @inbounds return wg.iscratch[slot] # bounds: iscratch has 8 entries, slot ∈ 1:8
end

@inline function lane_broadcast(wg::WorkgroupScratch, val::Float64, slot::Int = 2)
    if wg.lane == 1
        @inbounds wg.fscratch[slot] = val # bounds: fscratch has 4 entries, slot ∈ 1:4
    end
    @synchronize()
    @inbounds return wg.fscratch[slot] # bounds: fscratch has 4 entries, slot ∈ 1:4
end

@inline function lane_broadcast(wg::WorkgroupScratch, ivals::NTuple{NI, Int}) where {NI}
    if wg.lane == 1
        wg_store_tuple!(wg.iscratch, ivals)
    end
    @synchronize()
    # bounds: iscratch has 8 entries and NI ≤ 7 at all call sites
    return ntuple(i -> @inbounds(wg.iscratch[i]), Val(NI))
end

@inline function lane_broadcast(wg::WorkgroupScratch, ivals::NTuple{NI, Int}, fvals::NTuple{NF, Float64}) where {NI, NF}
    if wg.lane == 1
        wg_store_tuple!(wg.iscratch, ivals)
        wg_store_tuple!(wg.fscratch, fvals, 1)
    end
    @synchronize()
    # bounds: iscratch has 8 entries (NI ≤ 7) and fscratch has 4 entries (1 + NF ≤ 4)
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
# reads of the leading lane, so the buffer is free again. Even for `n < 1`, the entry barrier runs
# so prior `once` writes are published.
@inline function PathIntegralMonteCarlo.lane_sum(f::F, wg::WorkgroupScratch{W}, n::Int) where {F, W}
    @synchronize()
    n < 1 && return 0.0
    V = PathIntegralMonteCarlo.lane_count(n)
    m = min(n, V)
    q = wg.partials
    # bounds: v ≤ m ≤ V ≤ MAX_PARTIALS = length(q)
    @inbounds for v in wg.lane:W:m
        total = 0.0
        for i in v:V:n
            t = @inline f(i)
            total = i == v || t == -Inf ? t : total + t
            t == -Inf && break
        end
        q[v] = total
    end
    @synchronize()
    wg.lane == 1 || return 0.0
    # -Inf wins over every other term, +Inf and NaN included, as on the host
    # bounds: m ≤ MAX_PARTIALS = length(q)
    @inbounds for v in 1:m
        q[v] == -Inf && return -Inf
    end
    return PathIntegralMonteCarlo.halve_partials!(q, m)
end

# Workgroup log-sum-exp over `lw[1:n]` given per-lane `local_max` (or scanning `lw[1:n]` first).
# When `write_exp` is true, overwrites `lw[1:n]` in place with `exp(lw[i] - maxw)` for sampling.
@inline function wg_logsumexp(
        wg::WorkgroupScratch{W}, lw::AbstractVector{Float64}, n::Int,
        local_max::Float64, write_exp::Bool,
    ) where {W}
    maxw = wg_max(wg, local_max)
    local_tot = 0.0
    # bounds: i ∈ 1:n ≤ length(lw)
    @inbounds for i in wg.lane:W:n
        ew = exp(lw[i] - maxw)
        write_exp && (lw[i] = ew)
        local_tot += ew
    end
    total = wg_sum(wg, local_tot)
    return maxw, total
end

@inline function wg_logsumexp(
        wg::WorkgroupScratch{W}, lw::AbstractVector{Float64}, n::Int, write_exp::Bool,
    ) where {W}
    local_max = -Inf
    # bounds: i ∈ 1:n ≤ length(lw)
    @inbounds for i in wg.lane:W:n
        v = lw[i]
        local_max = ifelse(v > local_max, v, local_max)
    end
    return wg_logsumexp(wg, lw, n, local_max, write_exp)
end

function attempt_wg!(move::Displace, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    if N < 1
        if lane == 1
            PathIntegralMonteCarlo.record!(move.stats, false)
            tune && PathIntegralMonteCarlo.tune!(move, s)
        end
        return nothing
    end
    w = s.work
    M = s.M
    ncycle = 0
    lr = 0.0
    δ = 0.0
    if lane == 1
        p = PathIntegralMonteCarlo.rand_range(PathIntegralMonteCarlo.choice_stream(s), 1, N)
        ncycle = PathIntegralMonteCarlo.collect_cycle!(w, s, p, true)
        for d in 1:s.dim
            # bounds: d ∈ 1:s.dim on w.shift
            @inbounds w.shift[d] = move.step[] * (2 * PathIntegralMonteCarlo.uniform(s.rng) - 1)
        end
        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, d ∈ 1:s.dim on System arrays
        @inbounds for c in 1:ncycle, j in 1:M
            pc = w.cycle[c]
            for d in 1:s.dim
                x = PathIntegralMonteCarlo.wrap(s.r[d, j, pc] + w.shift[d], s.cell, d)
                w.point[d] = x
                w.moved_cycle[d, j, c] = x
            end
            v = PathIntegralMonteCarlo.bead_potential(s, w.point, j)
            w.pot_cycle[j, c] = v
            PathIntegralMonteCarlo.bead_present(s, pc, j) && (lr -= s.τ * (v - s.pot[j, pc]))
        end
        lr += PathIntegralMonteCarlo.force_change_shifted(s, ncycle)
        δ = sqrt(PathIntegralMonteCarlo.sum_abs2(w.shift))
    end
    (ncycle,), (logratio, δ) = lane_broadcast(wg, (ncycle,), (lr, δ))

    if PathIntegralMonteCarlo.interacting(s.interaction)
        cached = PathIntegralMonteCarlo.pair_cached(s)
        cells_on = PathIntegralMonteCarlo.cells_active(s)
        ph = PathIntegralMonteCarlo.worm_head_predecessor(s)
        jc = PathIntegralMonteCarlo.centre_slice(s)
        ε = PathIntegralMonteCarlo.shift_rounding(s, move.step[], ncycle)
        local_sum = 0.0
        for c in 1:ncycle
            # bounds: c ∈ 1:ncycle ≤ N
            @inbounds p = w.cycle[c]
            use_cells = cells_on && p != ph
            c′ = c == ncycle ? 1 : c + 1
            moved_centre = view(w.moved_cycle, :, jc, c)
            if cached
                if lane == 1
                    if use_cells
                        PathIntegralMonteCarlo.mark_displaced!(s, p, moved_centre, δ, ε)
                        n_raw = w.nnear[]
                    else
                        n_raw = N
                    end
                    # bounds: each partner q ∉ cycle is added at most once, so npartners[c] ≤ N - 1
                    @inbounds begin
                        w.npartners[c] = 0
                        for k in 1:n_raw
                            q = use_cells ? w.near[k] : k
                            (w.incycle[q] || PathIntegralMonteCarlo.apart_displaced(s, p, moved_centre, q, ε)) && continue
                            w.npartners[c] += 1
                            w.partners[w.npartners[c], c] = q
                        end
                    end
                end
                @synchronize()
                @inbounds n_cand = w.npartners[c] # bounds: c ∈ 1:ncycle ≤ N
            elseif use_cells
                c > 1 && @synchronize()
                if lane == 1
                    PathIntegralMonteCarlo.mark_displaced!(s, p, moved_centre, δ, ε)
                end
                @synchronize()
                n_cand = w.nnear[]
            else
                n_cand = N
            end
            if local_sum != -Inf
                total_items = n_cand * M
                # bounds: k ∈ 1:n_cand, j ∈ 1:M, q ∈ 1:N
                @inbounds for idx in lane:W:total_items
                    k = (idx - 1) ÷ M + 1
                    j = idx - (k - 1) * M
                    q = cached ? w.partners[k, c] : (use_cells ? w.near[k] : k)
                    !cached && (w.incycle[q] || PathIntegralMonteCarlo.apart_displaced(s, p, moved_centre, q, ε)) && continue
                    if !(PathIntegralMonteCarlo.link_present(s, p, j) && PathIntegralMonteCarlo.link_present(s, q, j))
                        cached && (w.pair_trial[q, j, c] = 0.0)
                        continue
                    end
                    j′, cj′ = j < M ? (j + 1, c) : (1, c′)
                    q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                    a, a′ = view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′)
                    b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
                    u = PathIntegralMonteCarlo.pair_link(s, a, a′, b, b′, j)
                    if u == -Inf
                        local_sum = -Inf
                        break
                    end
                    cached && (w.pair_trial[q, j, c] = u)
                    u_old = if cached
                        s.pairs[q, p, j]
                    else
                        p′, _ = PathIntegralMonteCarlo.successor(s, p, j)
                        PathIntegralMonteCarlo.pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), b, b′, j)
                    end
                    local_sum += u - u_old
                end
            end
        end

        if ncycle > 1
            cached && @synchronize()
            # bounds: c, e ∈ 1:ncycle ≤ N, j ∈ 1:M
            @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
                p, q = w.cycle[c], w.cycle[e]
                PathIntegralMonteCarlo.apart(s, p, q, ε) && continue
                c′, e′ = c + 1, e == ncycle ? 1 : e + 1
                if cached && lane == 1
                    w.npartners[c] += 1
                    w.partners[w.npartners[c], c] = q
                    w.npartners[e] += 1
                    w.partners[w.npartners[e], e] = p
                end
                if local_sum != -Inf
                    for j in lane:W:M
                        if !(PathIntegralMonteCarlo.link_present(s, p, j) && PathIntegralMonteCarlo.link_present(s, q, j))
                            if cached
                                w.pair_trial[q, j, c] = 0.0
                                w.pair_trial[p, j, e] = 0.0
                            end
                            continue
                        end
                        j′, cj′, ej′ = j < M ? (j + 1, c, e) : (1, c′, e′)
                        u = PathIntegralMonteCarlo.pair_link(
                            s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                            view(w.moved_cycle, :, j, e), view(w.moved_cycle, :, j′, ej′), j,
                        )
                        if u == -Inf
                            local_sum = -Inf
                            break
                        end
                        if cached
                            w.pair_trial[q, j, c] = u
                            w.pair_trial[p, j, e] = u
                            u_old = s.pairs[q, p, j]
                        else
                            p′, _ = PathIntegralMonteCarlo.successor(s, p, j)
                            q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                            u_old = PathIntegralMonteCarlo.pair_link(
                                s, view(s.r, :, j, p), view(s.r, :, j′, p′),
                                view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                            )
                        end
                        local_sum += u - u_old
                    end
                end
            end
        end
        logratio += wg_sum(wg, local_sum)
    end

    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, logratio)
        if accepted
            # bounds: c ∈ 1:ncycle ≤ N
            @inbounds for c in 1:ncycle
                pc = w.cycle[c]
                PathIntegralMonteCarlo.move_worldline!(s, pc, view(w.moved_cycle, :, :, c), view(w.pot_cycle, :, c))
                PathIntegralMonteCarlo.commit_worldline_pairs!(s, pc, c)
            end
        end
        PathIntegralMonteCarlo.finish_force_proposal!(s, accepted)
        PathIntegralMonteCarlo.clear_cycle!(w, ncycle)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
        tune && PathIntegralMonteCarlo.tune!(move, s)
    end
    return nothing
end

# Parallel pair action (or action change when `subtract_old` is true) of `m` proposed links in
# `window[:, 1:(m+1)]` against `w.near[1:w.nnear[]]`, writing layer 1 of `pair_trial` when
# `pair_cached(s)` holds. When `skip_self` is true, link `i` sits on `(p, j) = chain_bead(s, p0, j0 + i - 1)`
# and skips `p`; when false (new worldline), link `i` sits on `mod1(j0 + i - 1, M)` and skips none.
@inline function wg_window_pairs!(
        s, window::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int,
        skip_self::Bool, subtract_old::Bool, wg::WorkgroupScratch{W},
    ) where {W}
    lane = wg.lane
    w = s.work
    near = w.near
    nnear = w.nnear[]
    cached = PathIntegralMonteCarlo.pair_cached(s)
    open = PathIntegralMonteCarlo.worm_open(s)
    total_items = m * nnear
    local_sum = 0.0
    # bounds: i ∈ 1:m, k ∈ 1:nnear, near[k] ∈ 1:N
    @inbounds for idx in lane:W:total_items
        i = (idx - 1) ÷ nnear + 1
        k = idx - (i - 1) * nnear
        q = near[k]
        p, j = skip_self ? PathIntegralMonteCarlo.chain_bead(s, p0, j0 + i - 1) : (0, mod1(j0 + i - 1, s.M))
        if q == p || (open && !PathIntegralMonteCarlo.link_present(s, q, j))
            cached && (w.pair_trial[q, i, 1] = 0.0)
            continue
        end
        q′, j′ = PathIntegralMonteCarlo.successor(s, q, j)
        b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
        u_new = PathIntegralMonteCarlo.pair_link(s, view(window, :, i), view(window, :, i + 1), b, b′, j)
        if u_new == -Inf
            local_sum = -Inf
            break
        end
        cached && (w.pair_trial[q, i, 1] = u_new)
        if subtract_old
            u_old = if cached
                s.pairs[q, p, j]
            else
                p′, _ = PathIntegralMonteCarlo.successor(s, p, j)
                PathIntegralMonteCarlo.pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), b, b′, j)
            end
            local_sum += u_new - u_old
        else
            local_sum += u_new
        end
    end
    return wg_sum(wg, local_sum)
end

@inline function wg_window_pair_delta!(
        s, window::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, wg::WorkgroupScratch{W},
    ) where {W}
    PathIntegralMonteCarlo.interacting(s.interaction) || return 0.0
    return wg_window_pairs!(s, window, p0, j0, m, true, true, wg)
end

@inline function wg_window_pair_action!(
        s, window::AbstractMatrix{Float64}, p0::Int, j0::Int, m::Int, skip_self::Bool,
        wg::WorkgroupScratch{W},
    ) where {W}
    PathIntegralMonteCarlo.interacting(s.interaction) || return 0.0
    if wg.lane == 1
        PathIntegralMonteCarlo.mark_near!(s, view(window, :, 1), m, window)
        PathIntegralMonteCarlo.pruned(s) && j0 + m > s.M && PathIntegralMonteCarlo.include_near_predecessors!(s)
    end
    @synchronize()
    return wg_window_pairs!(s, window, p0, j0, m, skip_self, false, wg)
end

function attempt_wg!(move::Permute, s, ::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    if N < 2
        if lane == 1
            PathIntegralMonteCarlo.record!(move.stats, false)
        end
        return nothing
    end
    w = s.work
    m = clamp(move.slices, 2, s.M - 1)
    n1 = 0
    j0 = 0
    if lane == 1
        choice_rng = PathIntegralMonteCarlo.choice_stream(s)
        n1 = PathIntegralMonteCarlo.rand_range(choice_rng, 1, N)
        j0 = PathIntegralMonteCarlo.rand_range(choice_rng, 1, s.M)
    end
    n1, j0 = lane_broadcast(wg, (n1, j0))
    jm = j0 + m
    t = m * s.τ
    x1 = view(s.r, :, j0, n1)
    E1 = PathIntegralMonteCarlo.chain_end(s, n1, jm)

    R_partner = PathIntegralMonteCarlo.partner_cutoff(s, t, move.cutoff)
    n2 = 0
    # Partners within the cutoff (ADR 0122): lane 1 collects them and their weights.
    # `ncand` goes to `iscratch[3]`: no barrier separates it from the (n1, j0) broadcast.
    ncand = 0
    if lane == 1
        if PathIntegralMonteCarlo.squared_distance(x1, E1, s.cell) <= R_partner * R_partner
            ncand = PathIntegralMonteCarlo.collect_permute_candidates!(s, x1, E1, j0, jm, t, R_partner)
        end
        ncand == 0 && PathIntegralMonteCarlo.record!(move.stats, false)
    end
    ncand = lane_broadcast(wg, ncand, 3)
    ncand == 0 && return nothing
    maxw, total = wg_logsumexp(wg, w.logweights, ncand, true)

    if lane == 1
        idx = PathIntegralMonteCarlo.draw_categorical(s.rng, w.logweights, ncand, total)
        @inbounds n2 = w.cycle[idx] # bounds: idx ∈ 1:ncand
        if n2 == n1
            PathIntegralMonteCarlo.record!(move.stats, false)
        else
            PathIntegralMonteCarlo.permute_reverse_weights!(
                s, x1, E1, PathIntegralMonteCarlo.chain_end(s, n2, jm), n1, n2, j0, jm, t, ncand,
            )
        end
    end
    n2 = lane_broadcast(wg, n2)
    n2 == n1 && return nothing
    logΣ = maxw + log(total)
    maxw′, total′ = wg_logsumexp(wg, w.logweights, ncand, false)
    logΣ′ = maxw′ + log(total′)

    lr = 0.0
    if lane == 1
        oldA = PathIntegralMonteCarlo.gather_chain!(w.old_a, s, n1, j0, m)
        oldB = PathIntegralMonteCarlo.gather_chain!(w.old_b, s, n2, j0, m)
        newA = PathIntegralMonteCarlo.propose_bridge!(s, w.bridge_a, view(oldA, :, 1), view(oldB, :, m + 1), m)
        newB = PathIntegralMonteCarlo.propose_bridge!(s, w.bridge_b, view(oldB, :, 1), view(oldA, :, m + 1), m)
        lr = logΣ - logΣ′ +
            PathIntegralMonteCarlo.interior_potential_change!(w.pot_a, s, newA, n1, j0, m) +
            PathIntegralMonteCarlo.interior_potential_change!(w.pot_b, s, newB, n2, j0, m) +
            PathIntegralMonteCarlo.force_change_placed(s, newA, n1, newB, n2, j0, 2:m)
        if PathIntegralMonteCarlo.interacting(s.interaction)
            PathIntegralMonteCarlo.mark_near!(s, view(oldA, :, 1), m, newA, oldA, newB, oldB)
            cached = PathIntegralMonteCarlo.pair_cached(s)
            # bounds: i ∈ 1:m on bridge_a, bridge_b, pair_mutual
            @inbounds for i in 1:m
                pa, j = PathIntegralMonteCarlo.chain_bead(s, n1, j0 + i - 1)
                pb, _ = PathIntegralMonteCarlo.chain_bead(s, n2, j0 + i - 1)
                u_mut = PathIntegralMonteCarlo.pair_link(s, view(newA, :, i), view(newA, :, i + 1), view(newB, :, i), view(newB, :, i + 1), j)
                w.pair_mutual[i] = u_mut
                old_mut = cached ? s.pairs[pb, pa, j] : PathIntegralMonteCarlo.link_action(s, pa, pb, j)
                lr += u_mut - old_mut
            end
        end
    end
    logratio = lane_broadcast(wg, lr)

    if PathIntegralMonteCarlo.interacting(s.interaction) && logratio != -Inf
        newA, newB = w.bridge_a, w.bridge_b
        near = w.near
        nnear = w.nnear[]
        cached = PathIntegralMonteCarlo.pair_cached(s)
        total_items = m * nnear
        local_sum = 0.0
        # bounds: i ∈ 1:m, k ∈ 1:nnear, near[k] ∈ 1:N
        @inbounds for idx in lane:W:total_items
            i = (idx - 1) ÷ nnear + 1
            k = idx - (i - 1) * nnear
            q = near[k]
            pa, j = PathIntegralMonteCarlo.chain_bead(s, n1, j0 + i - 1)
            pb, _ = PathIntegralMonteCarlo.chain_bead(s, n2, j0 + i - 1)
            if q == pa || q == pb || !PathIntegralMonteCarlo.link_present(s, q, j)
                if cached
                    w.pair_trial[q, i, 1] = 0.0
                    w.pair_trial[q, i, 2] = 0.0
                end
                continue
            end
            q′, j′ = PathIntegralMonteCarlo.successor(s, q, j)
            bq, bq′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
            u_a = PathIntegralMonteCarlo.pair_link(s, view(newA, :, i), view(newA, :, i + 1), bq, bq′, j)
            if u_a == -Inf
                local_sum = -Inf
                break
            end
            u_b = PathIntegralMonteCarlo.pair_link(s, view(newB, :, i), view(newB, :, i + 1), bq, bq′, j)
            if u_b == -Inf
                local_sum = -Inf
                break
            end
            if cached
                w.pair_trial[q, i, 1] = u_a
                w.pair_trial[q, i, 2] = u_b
                old_a = s.pairs[q, pa, j]
                old_b = s.pairs[q, pb, j]
            else
                pa′, _ = PathIntegralMonteCarlo.successor(s, pa, j)
                pb′, _ = PathIntegralMonteCarlo.successor(s, pb, j)
                old_a = PathIntegralMonteCarlo.pair_link(s, view(s.r, :, j, pa), view(s.r, :, j′, pa′), bq, bq′, j)
                old_b = PathIntegralMonteCarlo.pair_link(s, view(s.r, :, j, pb), view(s.r, :, j′, pb′), bq, bq′, j)
            end
            local_sum += (u_a - old_a) + (u_b - old_b)
        end
        logratio += wg_sum(wg, local_sum)
    end

    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, logratio)
        accepted && PathIntegralMonteCarlo.commit_permute!(s, n1, n2, j0, m)
        PathIntegralMonteCarlo.finish_force_proposal!(s, accepted)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
    end
    return nothing
end

# Parallel cached/uncached pair action of `m` existing links along the chain from `(p0, j0)`.
# Uses `CellList` via `mark_within!` when `pruned(s)` and `!pair_cached(s)`.
function wg_cached_window_action(s, p0::Int, j0::Int, m::Int, wg::WorkgroupScratch{W}) where {W}
    PathIntegralMonteCarlo.interacting(s.interaction) || return 0.0
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    local_sum = 0.0
    cached = PathIntegralMonteCarlo.pair_cached(s)
    if cached || !PathIntegralMonteCarlo.pruned(s)
        total_items = m * N
        # bounds: i ∈ 1:m, q ∈ 1:N, chain_bead ∈ 1:N × 1:M
        @inbounds for idx in lane:W:total_items
            i = (idx - 1) ÷ N + 1
            q = idx - (i - 1) * N
            p, j = PathIntegralMonteCarlo.chain_bead(s, p0, j0 + i - 1)
            q == p && continue
            if cached
                local_sum += s.pairs[q, p, j]
            elseif PathIntegralMonteCarlo.link_present(s, p, j) && PathIntegralMonteCarlo.link_present(s, q, j)
                p′, j′ = PathIntegralMonteCarlo.successor(s, p, j)
                q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                local_sum += PathIntegralMonteCarlo.pair_link(
                    s, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                )
            end
        end
        return wg_sum(wg, local_sum)
    else
        # A window of 1 ≤ m ≤ M links from (p0, j0) spans at most two particles: p0 on j0..M and
        # s.next[p0] on 1..(j0 + m - 1 - M).
        w = s.work
        m1 = min(m, s.M - j0 + 1)
        near = w.near
        jc = PathIntegralMonteCarlo.centre_slice(s)
        ph = PathIntegralMonteCarlo.worm_head_predecessor(s)
        for seg in 1:(m1 < m ? 2 : 1)
            seg > 1 && @synchronize()
            # bounds: p0 ∈ 1:N on s.next
            p_seg, j_start, m_seg = seg == 1 ? (p0, j0, m1) : (@inbounds(s.next[p0]), 1, m - m1)
            if lane == 1
                if p_seg == ph
                    PathIntegralMonteCarlo.mark_all_present!(s)
                else
                    PathIntegralMonteCarlo.mark_within!(s, view(s.r, :, jc, p_seg), s.radius[p_seg])
                end
            end
            @synchronize()
            nnear = w.nnear[]
            # bounds: i ∈ 1:m_seg, k ∈ 1:nnear, near[k] ∈ 1:N
            @inbounds for idx in lane:W:(m_seg * nnear)
                i = (idx - 1) ÷ nnear + 1
                k = idx - (i - 1) * nnear
                q = near[k]
                j = j_start + i - 1
                (q == p_seg || !PathIntegralMonteCarlo.link_present(s, p_seg, j) || !PathIntegralMonteCarlo.link_present(s, q, j)) && continue
                p′, j′ = PathIntegralMonteCarlo.successor(s, p_seg, j)
                q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                local_sum += PathIntegralMonteCarlo.pair_link(
                    s, view(s.r, :, j, p_seg), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                )
            end
        end
        return wg_sum(wg, local_sum)
    end
end

function attempt_wg!(move::OpenClose, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    w = s.work
    op = 0
    p = 0
    j = 0
    m_links = 0
    mbar = 0
    g_worm = 0
    lr = 0.0
    if lane == 1
        rng = s.rng
        worldline = s.ensemble isa PathIntegralMonteCarlo.GrandCanonical ? rand(rng, Bool) : false
        open = PathIntegralMonteCarlo.worm_open(s)
        if open
            if worldline
                # remove_worm! (GrandCanonical only)
                p_w, j_w, g_w, mbar_w = PathIntegralMonteCarlo.worm_state(s)
                if @inbounds s.next[p_w] == p_w # bounds: p_w ∈ 1:N
                    op = 4
                    p = p_w
                    m_links = s.M - g_w
                    j = mod1(j_w + g_w, s.M)
                    mbar = mbar_w
                    g_worm = g_w
                    tail = view(s.r, :, j, p)
                    tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, m_links, PathIntegralMonteCarlo.nparticles(s) - 1)
                    lr = -PathIntegralMonteCarlo.log_insert_weight(s, move, mbar, PathIntegralMonteCarlo.chemical_potential(s.ensemble), PathIntegralMonteCarlo.nparticles(s), PathIntegralMonteCarlo.resolve_tail(move, s), tail) +
                        s.τ * PathIntegralMonteCarlo.cached_potential(s, p, j, 1:(m_links + 1)) +
                        tail_delta +
                        PathIntegralMonteCarlo.force_change_removed(s, p, j, 1:s.M)
                end
            else
                # close_worm!
                op = 2
                p_w, j_w, g_w, mbar_w = PathIntegralMonteCarlo.worm_state(s)
                p, j, m_links, mbar, g_worm = p_w, j_w, g_w, mbar_w, g_w
                ends = PathIntegralMonteCarlo.gather_chain!(w.old_a, s, p, j, m_links)
                new = PathIntegralMonteCarlo.propose_bridge!(s, w.bridge_a, view(ends, :, 1), view(ends, :, m_links + 1), m_links)
                logρ = PathIntegralMonteCarlo.free_log_propagator(s, view(new, :, 1), view(new, :, m_links + 1), m_links * s.τ)
                tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, -m_links, PathIntegralMonteCarlo.nparticles(s) - 1)
                lr = PathIntegralMonteCarlo.log_close_weight(s, move, mbar, m_links, logρ) +
                    PathIntegralMonteCarlo.new_potential!(w.pot_a, s, new, j, 2:m_links) +
                    tail_delta +
                    PathIntegralMonteCarlo.force_change_placed(s, new, p, j, 2:m_links)
            end
        else
            if worldline
                # insert_worm! (GrandCanonical only)
                if PathIntegralMonteCarlo.nparticles(s) < PathIntegralMonteCarlo.capacity(s)
                    op = 3
                    mbar = PathIntegralMonteCarlo.largest_gap(move, s)
                    j = PathIntegralMonteCarlo.rand_range(rng, 1, s.M)
                    g_worm = PathIntegralMonteCarlo.rand_range(rng, 1, mbar)
                    m_links = s.M - g_worm
                    walk = view(w.bridge_a, :, 1:(m_links + 1))
                    q = PathIntegralMonteCarlo.resolve_tail(move, s)
                    tail = PathIntegralMonteCarlo.draw_tail!(rng, view(walk, :, 1), q, s.cell)
                    PathIntegralMonteCarlo.free_walk!(rng, walk, s.cell, s.τ, s.λ)
                    tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, -m_links, PathIntegralMonteCarlo.nparticles(s))
                    lr = PathIntegralMonteCarlo.log_insert_weight(s, move, mbar, PathIntegralMonteCarlo.chemical_potential(s.ensemble), PathIntegralMonteCarlo.nparticles(s) + 1, q, tail) +
                        PathIntegralMonteCarlo.new_potential!(w.pot_a, s, w.bridge_a, j, 1:(m_links + 1)) +
                        tail_delta +
                        PathIntegralMonteCarlo.force_change_inserted(s, w.bridge_a, j, 1:(m_links + 1))
                end
            else
                # open_worm!
                if PathIntegralMonteCarlo.nparticles(s) >= 1
                    op = 1
                    mbar = PathIntegralMonteCarlo.largest_gap(move, s)
                    p = PathIntegralMonteCarlo.rand_range(rng, 1, PathIntegralMonteCarlo.nparticles(s))
                    j = PathIntegralMonteCarlo.rand_range(rng, 1, s.M)
                    m_links = PathIntegralMonteCarlo.rand_range(rng, 1, mbar)
                    g_worm = m_links
                    old = PathIntegralMonteCarlo.gather_chain!(w.old_a, s, p, j, m_links)
                    logρ = PathIntegralMonteCarlo.free_log_propagator(s, view(old, :, 1), view(old, :, m_links + 1), m_links * s.τ)
                    tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, m_links, PathIntegralMonteCarlo.nparticles(s) - 1)
                    lr = -PathIntegralMonteCarlo.log_close_weight(s, move, mbar, m_links, logρ) +
                        s.τ * PathIntegralMonteCarlo.cached_potential(s, p, j, 2:m_links) +
                        tail_delta +
                        PathIntegralMonteCarlo.force_change_removed(s, p, j, 2:m_links)
                end
            end
        end
        if op == 0
            PathIntegralMonteCarlo.record!(move.stats, false)
            tune && PathIntegralMonteCarlo.tune!(move, s)
        end
    end
    (op, p, j, m_links, mbar, g_worm), (logratio,) = lane_broadcast(wg, (op, p, j, m_links, mbar, g_worm), (lr,))
    op == 0 && return nothing

    if op == 1 || op == 4
        logratio -= wg_cached_window_action(s, p, j, m_links, wg)
    elseif op == 2
        logratio += wg_window_pair_action!(s, w.bridge_a, p, j, m_links, true, wg)
    else
        logratio += wg_window_pair_action!(s, w.bridge_a, 0, j, m_links, false, wg)
    end

    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, logratio)
        if accepted
            if op == 1
                PathIntegralMonteCarlo.set_worm!(s, p, j, m_links, mbar)
                PathIntegralMonteCarlo.clear_links!(s, p, j, m_links)
            elseif op == 2
                PathIntegralMonteCarlo.write_chain!(s, w.bridge_a, w.pot_a, p, j, m_links)
                PathIntegralMonteCarlo.set_worm!(s, 0, 0, 0)
                PathIntegralMonteCarlo.commit_pairs!(s, p, j, m_links, 1, 0, 0, 1)
            elseif op == 3
                PathIntegralMonteCarlo.commit_insert_worm!(s, j, m_links, g_worm, mbar)
            else
                PathIntegralMonteCarlo.set_worm!(s, 0, 0, 0)
                PathIntegralMonteCarlo.remove_worldline!(s, p)
            end
        end
        PathIntegralMonteCarlo.finish_force_proposal!(s, accepted)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
        tune && PathIntegralMonteCarlo.tune!(move, s)
    end
    return nothing
end

# Lane-1 proposal for partial worm advance/recede (1 ≤ k ≤ K), shared by GrandCanonical and Canonical.
# Returns `(op, p0, j0, lr)` where `op == 0` marks an immediately rejected step (bounds violated),
# `1` = head advance, `2` = head recede, `3` = tail advance, `4` = tail recede.
function wg_propose_partial_worm!(
        s, at_head::Bool, advance::Bool, k::Int, p_w::Int, j_w::Int, g_w::Int, limit_w::Int,
    )
    w = s.work
    rng = s.rng
    return if at_head
        if advance
            k < g_w || return 0, 0, 0, 0.0
            walk = view(w.bridge_a, :, 1:(k + 1))
            for d in 1:s.dim
                @inbounds walk[d, 1] = s.r[d, j_w, p_w] # bounds: d ∈ 1:s.dim
            end
            PathIntegralMonteCarlo.free_walk!(rng, walk, s.cell, s.τ, s.λ)
            tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, -k, PathIntegralMonteCarlo.nparticles(s) - 1)
            lr = PathIntegralMonteCarlo.new_potential!(w.pot_a, s, w.bridge_a, j_w, 2:(k + 1)) +
                tail_delta +
                PathIntegralMonteCarlo.force_change_placed(s, w.bridge_a, p_w, j_w, 2:(k + 1))
            return 1, p_w, j_w, lr
        else
            g_w + k <= limit_w || return 0, 0, 0, 0.0
            p0, j0 = j_w > k ? (p_w, j_w - k) : (PathIntegralMonteCarlo.predecessor(s, p_w), j_w - k + s.M)
            tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, k, PathIntegralMonteCarlo.nparticles(s) - 1)
            lr = s.τ * PathIntegralMonteCarlo.cached_potential(s, p0, j0, 2:(k + 1)) +
                tail_delta +
                PathIntegralMonteCarlo.force_change_removed(s, p0, j0, 2:(k + 1))
            return 2, p0, j0, lr
        end
    else
        if advance
            k < g_w || return 0, 0, 0, 0.0
            walk = view(w.old_a, :, 1:(k + 1))
            pt, jt = PathIntegralMonteCarlo.chain_bead(s, p_w, j_w + g_w)
            for d in 1:s.dim
                @inbounds walk[d, 1] = s.r[d, jt, pt] # bounds: d ∈ 1:s.dim
            end
            PathIntegralMonteCarlo.free_walk!(rng, walk, s.cell, s.τ, s.λ)
            @inbounds for i in 1:(k + 1), d in 1:s.dim # bounds: i ∈ 1:(k+1) ≤ M, d ∈ 1:s.dim
                w.bridge_a[d, i] = walk[d, k + 2 - i]
            end
            p0, j0 = PathIntegralMonteCarlo.chain_bead(s, p_w, j_w + g_w - k)
            tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, -k, PathIntegralMonteCarlo.nparticles(s) - 1)
            lr = PathIntegralMonteCarlo.new_potential!(w.pot_a, s, w.bridge_a, j0, 1:k) +
                tail_delta +
                PathIntegralMonteCarlo.force_change_placed(s, w.bridge_a, p0, j0, 1:k)
            return 3, p0, j0, lr
        else
            g_w + k <= limit_w || return 0, 0, 0, 0.0
            p0, j0 = PathIntegralMonteCarlo.chain_bead(s, p_w, j_w + g_w)
            tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, k, PathIntegralMonteCarlo.nparticles(s) - 1)
            lr = s.τ * PathIntegralMonteCarlo.cached_potential(s, p0, j0, 1:k) +
                tail_delta +
                PathIntegralMonteCarlo.force_change_removed(s, p0, j0, 1:k)
            return 4, p0, j0, lr
        end
    end
end

function attempt_wg!(move::AdvanceRecede, s, ::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    w = s.work
    op = 0
    p0 = 0
    j0 = 0
    k_links = 0
    aux1 = 0
    aux2 = 0
    aux3 = 0
    lr = 0.0
    if lane == 1
        rng = s.rng
        p_w, j_w, g_w, limit_w = PathIntegralMonteCarlo.worm_state(s)
        K = min(move.slices, limit_w - 1)
        if s.ensemble isa PathIntegralMonteCarlo.GrandCanonical
            at_head, advance = rand(rng, Bool), rand(rng, Bool)
            k = PathIntegralMonteCarlo.rand_range(rng, 1, K + 1)
            if k <= K
                k_links = k
                op, p0, j0, lr = wg_propose_partial_worm!(s, at_head, advance, k, p_w, j_w, g_w, limit_w)
            else
                # Whole worldline advance or recede (GrandCanonical)
                if advance
                    n = PathIntegralMonteCarlo.nparticles(s)
                    if n < PathIntegralMonteCarlo.capacity(s)
                        op = 5
                        M = s.M
                        k_links = M
                        a, σ = PathIntegralMonteCarlo.worldline_start(s, at_head)
                        walk = view(w.old_a, :, 1:(M + 1))
                        pe, je = at_head ? (a, σ - 1) : PathIntegralMonteCarlo.chain_bead(s, a, σ)
                        for d in 1:s.dim
                            @inbounds walk[d, 1] = s.r[d, je, pe] # bounds: d ∈ 1:s.dim
                        end
                        PathIntegralMonteCarlo.free_walk!(rng, walk, s.cell, s.τ, s.λ)
                        @inbounds for i in 1:(M + 1), d in 1:s.dim # bounds: i ∈ 1:(M+1), d ∈ 1:s.dim
                            w.bridge_a[d, i] = walk[d, at_head ? i : M + 2 - i]
                        end
                        new_range, j_raw = at_head ? (2:(M + 1), σ - 1) : (1:M, σ)
                        p0 = 0
                        j0 = mod1(j_raw, M)
                        aux1 = a
                        aux2 = σ
                        aux3 = at_head ? 1 : 0
                        tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, -(M * n - g_w))
                        lr = s.β * PathIntegralMonteCarlo.chemical_potential(s.ensemble) + log(n / (n + 1)) +
                            PathIntegralMonteCarlo.new_potential!(w.pot_a, s, w.bridge_a, j_raw, new_range) +
                            tail_delta +
                            PathIntegralMonteCarlo.force_change_inserted(s, w.bridge_a, j_raw, new_range)
                    end
                else
                    if @inbounds s.next[p_w] != p_w # bounds: p_w ∈ 1:N
                        op = 6
                        n = PathIntegralMonteCarlo.nparticles(s)
                        k_links = s.M
                        a, σ = at_head ? (PathIntegralMonteCarlo.predecessor(s, p_w), j_w + 1) : PathIntegralMonteCarlo.worldline_start(s, false)
                        p0, j0 = PathIntegralMonteCarlo.chain_bead(s, a, at_head ? σ - 1 : σ)
                        aux1 = a
                        aux2 = σ
                        aux3 = at_head ? 1 : 0
                        tail_delta = PathIntegralMonteCarlo.tail_action_delta(s, s.M * (n - 1) - g_w)
                        lr = -s.β * PathIntegralMonteCarlo.chemical_potential(s.ensemble) + log(n / (n - 1)) +
                            s.τ * PathIntegralMonteCarlo.cached_potential(s, a, σ, 1:s.M) +
                            tail_delta +
                            PathIntegralMonteCarlo.force_change_removed(s, a, σ, 1:s.M)
                    end
                end
            end
        elseif K >= 1
            # Canonical
            at_head, advance = rand(rng, Bool), rand(rng, Bool)
            k = PathIntegralMonteCarlo.rand_range(rng, 1, K)
            k_links = k
            op, p0, j0, lr = wg_propose_partial_worm!(s, at_head, advance, k, p_w, j_w, g_w, limit_w)
        end
        op == 0 && PathIntegralMonteCarlo.record!(move.stats, false)
    end
    (op, p0, j0, k_links, aux1, aux2, aux3), (logratio,) = lane_broadcast(wg, (op, p0, j0, k_links, aux1, aux2, aux3), (lr,))
    op == 0 && return nothing

    if op == 1 || op == 3
        logratio += wg_window_pair_action!(s, w.bridge_a, p0, j0, k_links, true, wg)
    elseif op == 5
        logratio += wg_window_pair_action!(s, w.bridge_a, 0, j0, k_links, false, wg)
    else
        logratio -= wg_cached_window_action(s, p0, j0, k_links, wg)
    end

    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, logratio)
        if accepted
            p_w, j_w, g_w = PathIntegralMonteCarlo.worm_state(s)
            if op == 1
                PathIntegralMonteCarlo.commit_advance_worm!(s, p0, j0, k_links, g_w)
            elseif op == 2
                PathIntegralMonteCarlo.set_worm!(s, p0, j0, g_w + k_links)
                PathIntegralMonteCarlo.clear_links!(s, p0, j0, k_links)
            elseif op == 3
                PathIntegralMonteCarlo.commit_advance_tail!(s, p_w, j_w, p0, j0, k_links, g_w)
            elseif op == 4
                PathIntegralMonteCarlo.set_worm!(s, p_w, j_w, g_w + k_links)
                PathIntegralMonteCarlo.clear_links!(s, p0, j0, k_links)
            elseif op == 5
                PathIntegralMonteCarlo.commit_advance_worldline!(s, aux1, aux2, aux3 == 1)
            else
                PathIntegralMonteCarlo.commit_recede_worldline!(s, aux1, aux2, aux3 == 1)
            end
        end
        PathIntegralMonteCarlo.finish_force_proposal!(s, accepted)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
    end
    return nothing
end

function attempt_wg!(move::Swap, s, ::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    if N < 2
        if lane == 1
            PathIntegralMonteCarlo.record!(move.stats, false)
        end
        return nothing
    end
    w = s.work
    m = clamp(move.slices, 1, s.M - 1)
    p, j, g = PathIntegralMonteCarlo.worm_state(s)
    jm = j + m
    t = m * s.τ
    xh = view(s.r, :, j, p)
    R_partner = PathIntegralMonteCarlo.partner_cutoff(s, t, move.cutoff)

    ncand = 0
    if lane == 1
        ncand = PathIntegralMonteCarlo.collect_partner_candidates!(s, xh, jm, t, R_partner, p, 0, 0)
        ncand == 0 && PathIntegralMonteCarlo.record!(move.stats, false)
    end
    ncand = lane_broadcast(wg, ncand)
    ncand == 0 && return nothing

    maxw, total = wg_logsumexp(wg, w.logweights, ncand, true)

    d = 0
    ncand′ = 0
    if lane == 1
        idx = PathIntegralMonteCarlo.draw_categorical(s.rng, w.logweights, ncand, total)
        @inbounds d_cand = w.cycle[idx] # bounds: idx ∈ 1:ncand
        xδ, Eα = view(s.r, :, j, d_cand), PathIntegralMonteCarlo.chain_end(s, d_cand, jm)
        if PathIntegralMonteCarlo.squared_distance(xδ, Eα, s.cell) <= R_partner * R_partner
            @inbounds w.logweights[1] = PathIntegralMonteCarlo.free_log_propagator(s, xδ, Eα, t) # bounds: N ≥ 2
            ncand′ = PathIntegralMonteCarlo.collect_partner_candidates!(s, xδ, jm, t, R_partner, d_cand, p, 1)
            d = d_cand
        else
            PathIntegralMonteCarlo.record!(move.stats, false)
        end
    end
    d, ncand′ = lane_broadcast(wg, (d, ncand′))
    d == 0 && return nothing
    logΣ = maxw + log(total)

    maxw′, total′ = wg_logsumexp(wg, w.logweights, ncand′, false)
    logΣ′ = maxw′ + log(total′)

    lr = 0.0
    if lane == 1
        old = PathIntegralMonteCarlo.gather_chain!(w.old_a, s, d, j, m)
        new = PathIntegralMonteCarlo.propose_bridge!(s, w.bridge_a, xh, view(old, :, m + 1), m)
        lr = logΣ - logΣ′ + PathIntegralMonteCarlo.interior_potential_change!(w.pot_a, s, new, d, j, m) +
            PathIntegralMonteCarlo.force_change_placed(s, new, d, j, 2:m)
        if PathIntegralMonteCarlo.interacting(s.interaction)
            PathIntegralMonteCarlo.mark_near!(s, view(old, :, 1), m, new, old)
        end
    end
    logratio = lane_broadcast(wg, lr)
    logratio += wg_window_pair_delta!(s, w.bridge_a, d, j, m, wg)

    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, logratio)
        accepted && PathIntegralMonteCarlo.commit_swap!(s, p, d, j, m, g)
        PathIntegralMonteCarlo.finish_force_proposal!(s, accepted)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
    end
    return nothing
end

# Evaluate a batch of `B <= W` Multi-Try Metropolis displacements in parallel across `W` lanes.
# Lanes are partitioned into `B` groups of `g = W ÷ B` lanes; each group evaluates one trial's
# potential and pair-action change (using `CellList` when active) and reduces into `wg.trial_lw[1:B]`.
@inline function wg_shifted_pos(
        r, j::Int, p::Int, from_chosen::Bool,
        c1::Float64, c2::Float64, c3::Float64,
        s1::Float64, s2::Float64, s3::Float64,
        cell::PathIntegralMonteCarlo.Box, dim::Int,
    )
    # bounds: d ∈ 1:dim ≤ 3, j ∈ 1:M, p ∈ 1:N on System arrays
    @inbounds begin
        b1 = from_chosen ? PathIntegralMonteCarlo.wrap(r[1, j, p] + c1, cell, 1) : r[1, j, p]
        x1 = PathIntegralMonteCarlo.wrap(b1 + s1, cell, 1)
        x2 = if dim >= 2
            b2 = from_chosen ? PathIntegralMonteCarlo.wrap(r[2, j, p] + c2, cell, 2) : r[2, j, p]
            PathIntegralMonteCarlo.wrap(b2 + s2, cell, 2)
        else
            0.0
        end
        x3 = if dim >= 3
            b3 = from_chosen ? PathIntegralMonteCarlo.wrap(r[3, j, p] + c3, cell, 3) : r[3, j, p]
            PathIntegralMonteCarlo.wrap(b3 + s3, cell, 3)
        else
            0.0
        end
    end
    return PathIntegralMonteCarlo.RegVec3(x1, x2, x3, dim)
end

function wg_eval_multitry_batch!(
        s, ncycle::Int, B::Int, from_chosen::Bool, c1::Float64, c2::Float64, c3::Float64,
        δ_chosen::Float64, δ_max::Float64, step::Float64, wg::WorkgroupScratch{W},
    ) where {W}
    lane = wg.lane
    trial_shifts = wg.trial_shifts
    trial_lw = wg.trial_lw
    smem = wg.smem
    w = s.work
    M, cell, τ, dim = s.M, s.cell, s.τ, s.dim
    g = W ÷ B
    active = lane <= B * g
    t = active ? (lane - 1) ÷ g + 1 : 1
    sub = active ? (lane - 1) - (t - 1) * g + 1 : 1

    # bounds: t ∈ 1:B ≤ W on (3, W) trial_shifts
    @inbounds begin
        s1 = trial_shifts[1, t]
        s2 = dim >= 2 ? trial_shifts[2, t] : 0.0
        s3 = dim >= 3 ? trial_shifts[3, t] : 0.0
    end
    δ_shift = sqrt(s1 * s1 + s2 * s2 + s3 * s3)
    δ_bound_t = from_chosen ? δ_chosen + δ_shift : δ_shift

    local_sum = 0.0
    if active
        total_beads = ncycle * M
        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, d ∈ 1:dim ≤ 3 on System arrays
        @inbounds for idx in sub:g:total_beads
            c = (idx - 1) ÷ M + 1
            j = idx - (c - 1) * M
            p = w.cycle[c]
            PathIntegralMonteCarlo.bead_present(s, p, j) || continue
            x = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
            v = PathIntegralMonteCarlo.bead_potential(s, x, j)
            local_sum -= τ * (v - s.pot[j, p])
        end
    end

    if PathIntegralMonteCarlo.interacting(s.interaction)
        cached = PathIntegralMonteCarlo.pair_cached(s)
        cells_on = PathIntegralMonteCarlo.cells_active(s)
        ph = PathIntegralMonteCarlo.worm_head_predecessor(s)
        jc = PathIntegralMonteCarlo.centre_slice(s)
        open = PathIntegralMonteCarlo.worm_open(s)
        N = PathIntegralMonteCarlo.nparticles(s)
        δ_bound_max = from_chosen ? δ_chosen + δ_max : δ_max
        for c in 1:ncycle
            @inbounds p = w.cycle[c] # bounds: c ∈ 1:ncycle ≤ N
            use_cells = cells_on && p != ph
            if use_cells
                c > 1 && @synchronize()
                if lane == 1
                    PathIntegralMonteCarlo.mark_within!(s, view(s.r, :, jc, p), nextfloat(s.radius[p] + δ_bound_max))
                end
                @synchronize()
                n_cand = w.nnear[]
            else
                n_cand = N
            end
            if active && local_sum != -Inf
                total_items = n_cand * M
                # bounds: k ∈ 1:n_cand, j ∈ 1:M, q ∈ 1:N on System arrays
                @inbounds for idx in sub:g:total_items
                    k = (idx - 1) ÷ M + 1
                    j = idx - (k - 1) * M
                    q = use_cells ? w.near[k] : k
                    (w.incycle[q] || PathIntegralMonteCarlo.apart(s, p, q, δ_bound_t)) && continue
                    present = !open || (PathIntegralMonteCarlo.link_present(s, p, j) && PathIntegralMonteCarlo.link_present(s, q, j))
                    present || continue
                    p′, j′ = PathIntegralMonteCarlo.successor(s, p, j)
                    q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                    a_new = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                    a′_new = wg_shifted_pos(s.r, j′, p′, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                    b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
                    u = PathIntegralMonteCarlo.pair_link(s, a_new, a′_new, b, b′, j)
                    if u == -Inf
                        local_sum = -Inf
                        break
                    end
                    u_old = cached ? s.pairs[q, p, j] : PathIntegralMonteCarlo.pair_link(s, view(s.r, :, j, p), view(s.r, :, j′, p′), b, b′, j)
                    local_sum += u - u_old
                end
            end
        end
        if ncycle > 1 && active && local_sum != -Inf
            ε = from_chosen ? 2 * PathIntegralMonteCarlo.shift_rounding(s, step, ncycle) : PathIntegralMonteCarlo.shift_rounding(s, step, ncycle)
            # bounds: c, e ∈ 1:ncycle ≤ N, j ∈ 1:M on System arrays
            @inbounds for c in 1:(ncycle - 1)
                p = w.cycle[c]
                for e in (c + 1):ncycle
                    q = w.cycle[e]
                    PathIntegralMonteCarlo.apart(s, p, q, ε) && continue
                    for j in sub:g:M
                        present = !open || (PathIntegralMonteCarlo.link_present(s, p, j) && PathIntegralMonteCarlo.link_present(s, q, j))
                        present || continue
                        p′, j′ = PathIntegralMonteCarlo.successor(s, p, j)
                        q′, _ = PathIntegralMonteCarlo.successor(s, q, j)
                        a_new = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                        a′_new = wg_shifted_pos(s.r, j′, p′, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                        b_new = wg_shifted_pos(s.r, j, q, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                        b′_new = wg_shifted_pos(s.r, j′, q′, from_chosen, c1, c2, c3, s1, s2, s3, cell, dim)
                        u = PathIntegralMonteCarlo.pair_link(s, a_new, a′_new, b_new, b′_new, j)
                        if u == -Inf
                            local_sum = -Inf
                            break
                        end
                        u_old = cached ? s.pairs[q, p, j] : PathIntegralMonteCarlo.pair_link(
                                s, view(s.r, :, j, p), view(s.r, :, j′, p′),
                                view(s.r, :, j, q), view(s.r, :, j′, q′), j,
                            )
                        local_sum += u - u_old
                    end
                    local_sum == -Inf && break
                end
                local_sum == -Inf && break
            end
        end
    end

    # Reduce each trial's `g` lanes into `trial_lw[1:B]` in one barrier.
    # bounds: lane ∈ 1:W on smem, 1:B on trial_lw
    @inbounds smem[lane] = active ? local_sum : 0.0
    @synchronize()
    if lane <= B
        acc = 0.0
        base = (lane - 1) * g
        # bounds: base + sidx <= B * g <= W on smem, lane ∈ 1:B ≤ W on trial_lw
        @inbounds begin
            for sidx in 1:g
                acc += smem[base + sidx]
            end
            trial_lw[lane] = acc
        end
    end
    @synchronize()
    return nothing
end

# Draw `B` Multi-Try shifts on lane 1 (plus reservoir uniforms when `draw_u` holds) and broadcast
# `δ_max` in `fscratch[3]` (disjoint from `move_workgroup_kernel!`'s `u` in `fscratch[1]` and
# `log_sum_y` in `fscratch[2]`).
@inline function wg_draw_multitry_shifts!(
        wg::WorkgroupScratch, rng, B::Int, dim::Int, step::Float64, draw_u::Bool,
    )
    δ_max = 0.0
    if wg.lane == 1
        trial_shifts = wg.trial_shifts
        trial_u = wg.trial_u
        # bounds: t ∈ 1:B ≤ W, d ∈ 1:dim ≤ 3
        @inbounds for t in 1:B
            r2 = 0.0
            for d in 1:dim
                sd = step * (2 * PathIntegralMonteCarlo.uniform(rng) - 1)
                trial_shifts[d, t] = sd
                r2 += sd * sd
            end
            draw_u && (trial_u[t] = PathIntegralMonteCarlo.uniform(rng))
            r = sqrt(r2)
            δ_max = ifelse(r > δ_max, r, δ_max)
        end
    end
    return lane_broadcast(wg, δ_max, 3)
end

function attempt_wg!(move::MultiTryDisplace, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    if N < 1
        if lane == 1
            PathIntegralMonteCarlo.record!(move.stats, false)
            tune && PathIntegralMonteCarlo.tune!(move, s)
        end
        return nothing
    end
    # Fallback for coupled forces (Takahashi-Imada) or dim > 3: exact serial on lane 1.
    if PathIntegralMonteCarlo.coupled_forces(s) || !(s.action isa PathIntegralMonteCarlo.Primitive) || s.dim > 3
        if lane == 1
            accepted = PathIntegralMonteCarlo.attempt!(move, s, PathIntegralMonteCarlo.Solo(s))
            PathIntegralMonteCarlo.record!(move.stats, accepted)
            tune && PathIntegralMonteCarlo.tune!(move, s)
        end
        return nothing
    end

    w = s.work
    dim = s.dim
    K = move.trials
    trial_shifts = wg.trial_shifts
    trial_u = wg.trial_u
    trial_lw = wg.trial_lw

    ncycle = 0
    if lane == 1
        p = PathIntegralMonteCarlo.rand_range(PathIntegralMonteCarlo.choice_stream(s), 1, N)
        ncycle = PathIntegralMonteCarlo.collect_cycle!(w, s, p, true)
    end
    ncycle = lane_broadcast(wg, ncycle)
    step = move.step[]

    # Step 1: forward trials in batches of B = min(K - k0, W)
    log_sum_y = -Inf
    k0 = 0
    while k0 < K
        B = min(K - k0, W)
        δ_max = wg_draw_multitry_shifts!(wg, s.rng, B, dim, step, true)

        wg_eval_multitry_batch!(s, ncycle, B, false, 0.0, 0.0, 0.0, 0.0, δ_max, step, wg)

        if lane == 1
            chosen = view(w.old_a, :, 1)
            # bounds: t ∈ 1:B ≤ W, d ∈ 1:dim ≤ 3
            @inbounds for t in 1:B
                lw = trial_lw[t]
                if lw != -Inf
                    first_finite = log_sum_y == -Inf
                    log_sum_y = PathIntegralMonteCarlo.logaddexp_exact(log_sum_y, lw)
                    if first_finite || trial_u[t] < exp(lw - log_sum_y)
                        for d in 1:dim
                            chosen[d] = trial_shifts[d, t]
                        end
                    end
                end
            end
        end
        k0 += B
        k0 < K && @synchronize()
    end

    log_sum_y = lane_broadcast(wg, log_sum_y)
    if log_sum_y == -Inf
        if lane == 1
            PathIntegralMonteCarlo.clear_cycle!(w, ncycle)
            PathIntegralMonteCarlo.record!(move.stats, false)
            tune && PathIntegralMonteCarlo.tune!(move, s)
        end
        return nothing
    end

    # Broadcast chosen shift to all lanes for backward reference evaluation
    # bounds: w.old_a has dim rows
    @inbounds begin
        c1 = w.old_a[1, 1]
        c2 = dim >= 2 ? w.old_a[2, 1] : 0.0
        c3 = dim >= 3 ? w.old_a[3, 1] : 0.0
    end
    δ_chosen = sqrt(c1 * c1 + c2 * c2 + c3 * c3)

    # Step 2: K - 1 reference points around y_j, plus x_K* = x (lw = 0.0)
    log_sum_x = 0.0
    m0 = 0
    while m0 < K - 1
        B = min(K - 1 - m0, W)
        δ_max = wg_draw_multitry_shifts!(wg, s.rng, B, dim, step, false)

        wg_eval_multitry_batch!(s, ncycle, B, true, c1, c2, c3, δ_chosen, δ_max, step, wg)

        if lane == 1
            @inbounds for t in 1:B # bounds: t ∈ 1:B ≤ W
                log_sum_x = PathIntegralMonteCarlo.logaddexp_exact(log_sum_x, trial_lw[t])
            end
        end
        m0 += B
        m0 < K - 1 && @synchronize()
    end

    # Step 3: accept/reject and commit on lane 1
    if lane == 1
        accepted = PathIntegralMonteCarlo.metropolis(s.rng, log_sum_y - log_sum_x)
        if accepted
            PathIntegralMonteCarlo.commit_multitry_displace!(s, ncycle, view(w.old_a, :, 1), step)
        end
        PathIntegralMonteCarlo.clear_cycle!(w, ncycle)
        PathIntegralMonteCarlo.record!(move.stats, accepted)
        tune && PathIntegralMonteCarlo.tune!(move, s)
    end
    return nothing
end

# Workgroup-per-chain rejection-free EventChainDisplace: all `W` lanes evaluate candidate
# inter-cycle partner collision distances in parallel and reduce via `wg_argmin`. The budgets of a
# pair are keyed by the draw of lane 1 for the segment, as on the host (`EventKey`), so the lanes find
# the event and the partner of the host loop.
function attempt_wg!(move::EventChainDisplace, s, ::Bool, wg::WorkgroupScratch{W}) where {W}
    lane = wg.lane
    N = PathIntegralMonteCarlo.nparticles(s)
    if PathIntegralMonteCarlo.sector(s) != PathIntegralMonteCarlo.Sector.Z || N < 1
        if lane == 1
            PathIntegralMonteCarlo.record!(move.stats, false)
        end
        return nothing
    end
    w = s.work
    α = 0
    dir_sign = 0
    ncycles = 0
    active_rep = 0
    if lane == 1
        α = PathIntegralMonteCarlo.ec_rand_int(s.rng, s.dim)
        dir_sign = PathIntegralMonteCarlo.uniform(s.rng) < 0.5 ? 1 : -1
        # bounds: p ∈ 1:N ⊆ 1:capacity
        @inbounds for p in 1:N
            w.incycle[p] && continue
            ncycles += 1
            w.cycle[ncycles] = p
            q = p
            while !w.incycle[q]
                w.incycle[q] = true
                q = s.next[q]
            end
        end
        @inbounds for p in 1:N # bounds: p ∈ 1:N ⊆ 1:capacity
            w.incycle[p] = false
        end
        active_rep = @inbounds w.cycle[PathIntegralMonteCarlo.ec_rand_int(s.rng, ncycles)] # bounds: 1 ≤ idx ≤ ncycles ≤ N
    end
    α, dir_sign, ncycles, active_rep = lane_broadcast(wg, (α, dir_sign, ncycles, active_rep))
    dir = Float64(dir_sign)

    has_ext = !(s.potential isa PathIntegralMonteCarlo.NoPotential)
    has_pairs = ncycles > 1 && PathIntegralMonteCarlo.interacting(s.interaction)
    if !has_ext && !has_pairs
        if lane == 1
            ncycle = PathIntegralMonteCarlo.collect_cycle!(w, s, active_rep, false)
            PathIntegralMonteCarlo.ec_advance_cycle!(s, ncycle, α, dir * move.chain_length)
            PathIntegralMonteCarlo.record!(move.stats, true)
        end
        return nothing
    end

    U = s.interaction
    ctx = PathIntegralMonteCarlo.ec_context(U)
    ext_ctx = PathIntegralMonteCarlo.external_ec_context(s.potential)
    force_ctx = PathIntegralMonteCarlo.force_ec_context(s.potential, U, s.action)
    is_coupled = PathIntegralMonteCarlo.coupled_forces(s)
    has_force = !(s.action isa PathIntegralMonteCarlo.Primitive) && (has_ext || (is_coupled && ncycles > 1))
    is_pruned = PathIntegralMonteCarlo.pruned(s)
    cached = PathIntegralMonteCarlo.pair_cached(s)
    jc = PathIntegralMonteCarlo.centre_slice(s)
    halfL = 0.5 * s.cell.length[α]
    M = s.M
    ℓ_rem = move.chain_length
    ℓ_tol = 1.0e-14 * move.chain_length

    while ℓ_rem > ℓ_tol
        if lane == 1
            ncycle = PathIntegralMonteCarlo.collect_cycle!(w, s, active_rep, true)
            if has_force && is_coupled
                for j in 1:M
                    _, dj = PathIntegralMonteCarlo.action_slice_weights(s.action, j)
                    dj > 0.0 && PathIntegralMonteCarlo.force_sum(s, j)
                end
            end
            # bounds: iscratch has 8 entries (slot 5 disjoint from outer 1:4); u64scratch has 1 entry
            @inbounds begin
                wg.iscratch[5] = ncycle
                wg.u64scratch[1] = rand(s.rng, UInt64)
            end
        end
        @synchronize()
        # bounds: iscratch has 8 entries; u64scratch has 1 entry
        @inbounds begin
            ncycle = wg.iscratch[5]
            key = PathIntegralMonteCarlo.EventKey(wg.u64scratch[1])
        end

        local_s_best = min(ℓ_rem, halfL)
        local_winner = 0
        if has_pairs
            # bounds: c ∈ 1:ncycle ≤ N, q ∈ 1:N ⊆ 1:capacity
            @inbounds for c in 1:ncycle
                p = w.cycle[c]
                for q in lane:W:N
                    w.incycle[q] && continue
                    is_pruned && PathIntegralMonteCarlo.transverse_apart(s, p, q, α, jc) && continue
                    s_ev = PathIntegralMonteCarlo.pair_event_distance(U, s, p, q, α, dir, local_s_best, key, 1.0, ctx)
                    if s_ev < local_s_best
                        local_s_best = s_ev
                        local_winner = q
                    end
                end
            end
        end
        if has_ext
            # bounds: c ∈ 1:ncycle ≤ N
            @inbounds for c in lane:W:ncycle
                p = w.cycle[c]
                s_ev = PathIntegralMonteCarlo.external_event_distance(s.potential, s, p, α, dir, local_s_best, key, ext_ctx)
                if s_ev < local_s_best
                    local_s_best = s_ev
                    local_winner = -1
                end
            end
        end
        if has_force
            if is_coupled
                for j in lane:W:M
                    s_ev = PathIntegralMonteCarlo.coupled_force_slice_event(s, ncycle, j, α, dir, local_s_best, key, force_ctx)
                    if s_ev < local_s_best
                        local_s_best = s_ev
                        local_winner = -1
                    end
                end
            else
                # bounds: c ∈ 1:ncycle ≤ N
                @inbounds for c in lane:W:ncycle
                    p = w.cycle[c]
                    s_ev = PathIntegralMonteCarlo.uncoupled_force_event(s.potential, s, p, α, dir, local_s_best, key, force_ctx)
                    if s_ev < local_s_best
                        local_s_best = s_ev
                        local_winner = -1
                    end
                end
            end
        end

        s_best, winner = wg_argmin(wg, local_s_best, local_winner)
        delta = dir * s_best
        if delta != 0.0
            if cached
                if lane == 1
                    PathIntegralMonteCarlo.ec_advance_cycle!(s, ncycle, α, delta)
                end
            else
                # Parallelize uncached worldline coordinate updates across lanes for GPU throughput.
                # Uncoupled fourth-order `bead_potential` writes `s.work.gradient`, so update `s.pot`
                # on lane 1 after synchronizing in that case to avoid a multi-lane data race.
                pot_serial = has_ext && !(s.action isa PathIntegralMonteCarlo.Primitive) && !is_coupled
                # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M, α ∈ 1:dim
                @inbounds for c in 1:ncycle
                    p = w.cycle[c]
                    for j in lane:W:M
                        s.r[α, j, p] = PathIntegralMonteCarlo.wrap(s.r[α, j, p] + delta, s.cell, α)
                        has_ext && !pot_serial && (s.pot[j, p] = PathIntegralMonteCarlo.bead_potential(s, view(s.r, :, j, p), j))
                    end
                end
                @synchronize()
                if lane == 1
                    if pot_serial
                        # bounds: c ∈ 1:ncycle ≤ N, j ∈ 1:M
                        @inbounds for c in 1:ncycle
                            p = w.cycle[c]
                            for j in 1:M
                                s.pot[j, p] = PathIntegralMonteCarlo.bead_potential(s, view(s.r, :, j, p), j)
                            end
                        end
                    end
                    @inbounds for c in 1:ncycle # bounds: c ∈ 1:ncycle ≤ N
                        PathIntegralMonteCarlo.refresh_bounds!(s, w.cycle[c])
                    end
                    PathIntegralMonteCarlo.invalidate_forces!(s)
                end
            end
        end
        if lane == 1
            PathIntegralMonteCarlo.clear_cycle!(w, ncycle)
        end

        ℓ_rem -= s_best
        if winner > 0
            active_rep = winner
        elseif winner < 0
            dir = -dir
        end
        ℓ_rem > ℓ_tol && @synchronize()
    end

    if lane == 1
        PathIntegralMonteCarlo.record!(move.stats, true)
    end
    return nothing
end

function attempt_wg!(move::Wind, s, ::Bool, wg::WorkgroupScratch{W}) where {W}
    if wg.lane == 1
        accepted = PathIntegralMonteCarlo.attempt!(move, s, PathIntegralMonteCarlo.Solo(s))
        PathIntegralMonteCarlo.record!(move.stats, accepted)
    end
    return nothing
end

function attempt_wg!(move::DelayedAcceptance, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    if wg.lane == 1
        accepted = PathIntegralMonteCarlo.attempt!(move, s, PathIntegralMonteCarlo.Solo(s))
        PathIntegralMonteCarlo.record!(move.stats, accepted)
        tune && PathIntegralMonteCarlo.tune!(move, s)
    end
    return nothing
end

@inline function step_wg!(move, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    if PathIntegralMonteCarlo.is_applicable(move, PathIntegralMonteCarlo.sector(s))
        attempt_wg!(move, s, tune, wg)
    end
    @synchronize()
    return nothing
end

# A move written against the lane primitives runs as it is, with the workgroup as its context.
@inline function step_lanes!(move, s, tune::Bool, wg::WorkgroupScratch)
    @inline PathIntegralMonteCarlo.step!(move, s, tune, wg)
    @synchronize()
    return nothing
end
@inline step_wg!(move::Reshape, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)

@inline select_and_step_wg!(::Tuple{}, ::Tuple{}, ::Float64, s, ::Bool, ::WorkgroupScratch) = nothing
@inline function select_and_step_wg!(moves::Tuple, cumulative::Tuple, u::Float64, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    if u <= first(cumulative) || length(moves) == 1
        step_wg!(first(moves), s, tune, wg)
    else
        select_and_step_wg!(Base.tail(moves), Base.tail(cumulative), u, s, tune, wg)
    end
    return nothing
end

@inline has_multitry_move(::Tuple{}) = Val(false)
@inline has_multitry_move(moves::Tuple) =
    first(moves) isa MultiTryDisplace ? Val(true) : has_multitry_move(Base.tail(moves))

@inline has_event_chain_move(::Tuple{}) = Val(false)
@inline has_event_chain_move(moves::Tuple) =
    first(moves) isa EventChainDisplace ? Val(true) : has_event_chain_move(Base.tail(moves))

# The `@localmem` buffers of a workgroup of `W` lanes and the `WorkgroupScratch` over them: `@localmem`
# must stand in the body of the kernel, so every kernel that runs moves or lane primitives takes
# its workgroup from here. `MTR` and `EC` size the buffers of `MultiTryDisplace` and
# `EventChainDisplace`.
macro workgroup_scratch(W, MTR, EC)
    return esc(
        quote
            lane = @index(Local, Linear)
            smem = @localmem Float64 ($W,)
            imem = @localmem Int ($EC ? $W : 1,)
            iscratch = @localmem Int (8,)
            fscratch = @localmem Float64 (4,)
            trial_shifts = @localmem Float64 ($MTR ? 3 : 1, $MTR ? $W : 1)
            trial_u = @localmem Float64 ($MTR ? $W : 1,)
            trial_lw = @localmem Float64 ($MTR ? $W : 1,)
            u64scratch = @localmem UInt64 (1,)
            partials = @localmem Float64 (PathIntegralMonteCarlo.MAX_PARTIALS,)
            WorkgroupScratch(Val($W), lane, smem, imem, iscratch, fscratch, trial_shifts, trial_u, trial_lw, u64scratch, partials)
        end
    )
end

@kernel function move_workgroup_kernel!(b, cumulative, steps::Int, tune::Bool, ::Val{W}, ::Val{MTR}, ::Val{EC}) where {W, MTR, EC}
    c = @index(Group, Linear)
    wg = @workgroup_scratch(W, MTR, EC)
    lane = wg.lane
    s = PathIntegralMonteCarlo.chain(b, c)
    moves = PathIntegralMonteCarlo.chain_moves(b, c)
    for _ in 1:steps
        u = lane == 1 ? PathIntegralMonteCarlo.uniform(s.choices) : 0.0
        u = lane_broadcast(wg, u, 1)
        select_and_step_wg!(moves, cumulative, u, s, tune, wg)
        # the step ends in a barrier, and the broadcast of the next step publishes what lane 1 stores
        lane == 1 && PathIntegralMonteCarlo.refit_cells!(s)
    end
end


# Workgroup-per-chain ThermodynamicEnergy observable kernel: splits the O(N M) kinetic/potential
# loop and the O(N^2 M) pair-derivative loop across `W` lanes with balanced pairing.
@kernel function observe_energy_workgroup_kernel!(b, observable, ::Val{W}) where {W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    g_smem = @localmem Float64 (3, W)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = active ? PathIntegralMonteCarlo.nparticles(s) : 0
    M = s.M
    dim = s.dim
    known_grad_action = s.action isa PathIntegralMonteCarlo.TakahashiImada || s.action isa PathIntegralMonteCarlo.Chin
    parallel_pot = s.action isa PathIntegralMonteCarlo.Primitive || PathIntegralMonteCarlo.coupled_forces(s) || (known_grad_action && dim <= 3)
    g_lane = view(g_smem, 1:min(dim, 3), lane)
    local_kin = 0.0
    local_pot = 0.0
    local_reach = 0.0
    total_beads = N * M
    # bounds: p ∈ 1:N, j ∈ 1:M, d ∈ 1:min(dim, 3) on System arrays and g_smem
    @inbounds for idx in lane:W:total_beads
        p = (idx - 1) ÷ M + 1
        j = idx - (p - 1) * M
        p′, j′ = PathIntegralMonteCarlo.successor(s, p, j)
        rr, far = PathIntegralMonteCarlo.squared_distance_and_reach(view(s.r, :, j′, p′), view(s.r, :, j, p), s.cell)
        local_kin += rr
        local_reach = ifelse(far > local_reach, far, local_reach)
        if parallel_pot
            local_pot += PathIntegralMonteCarlo.energy_potential(s.action, s, j, p, g_lane)
        end
    end
    if !parallel_pot && lane == 1
        # bounds: p ∈ 1:N, j ∈ 1:M under the System shape invariant
        @inbounds for p in 1:N, j in 1:M
            local_pot += PathIntegralMonteCarlo.energy_potential(s.action, s, j, p)
        end
    end
    kinetic = wg_sum(smem, local_kin, lane, Val(W))
    pot = wg_sum(smem, local_pot, lane, Val(W))
    reach = wg_max(smem, local_reach, lane, Val(W))

    local_pair = 0.0
    if active && PathIntegralMonteCarlo.interacting(s.interaction)
        halfN = N >> 1
        # bounds: p1, p2, q ∈ 1:N, j ∈ 1:M under the System shape invariant
        @inbounds for idx in lane:W:halfN
            p1 = idx
            for q in (p1 + 1):N
                PathIntegralMonteCarlo.apart(s, p1, q, 0.0) && continue
                for j in 1:M
                    local_pair += PathIntegralMonteCarlo.link_action_derivative(s, p1, q, j)
                end
            end
            p2 = N - idx
            if p2 > p1
                for q in (p2 + 1):N
                    PathIntegralMonteCarlo.apart(s, p2, q, 0.0) && continue
                    for j in 1:M
                        local_pair += PathIntegralMonteCarlo.link_action_derivative(s, p2, q, j)
                    end
                end
            end
        end
    end
    pair = wg_sum(smem, local_pair, lane, Val(W))

    if lane == 1 && active
        pot += PathIntegralMonteCarlo.force_energy(s)
        push!(o.acc, PathIntegralMonteCarlo.assemble_thermodynamic_energy(s, kinetic, pot, pair, reach))
    end
end

function launch_wg_observable!(backend, b_state, obs::ThermodynamicEnergy, n::Int, ::Val{W}, ::Int) where {W}
    observe_energy_workgroup_kernel!(backend, W)(b_state, obs, Val(W); ndrange = n * W)
    return nothing
end

# Workgroup-per-chain CentroidVirialEnergy observable kernel: lane 1 unwraps permutation cycles
# into `o.delta` and computes the cycle kinetic term, then all `W` lanes split the external
# potential/virial and pair-virial loops (CellList-accelerated when `cells_active(s)` holds)
# and reduce via `wg_sum` in `@localmem`.
@kernel function observe_centroid_virial_workgroup_kernel!(b, observable, ::Val{W}) where {W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    g_smem = @localmem Float64 (3, W)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = active ? PathIntegralMonteCarlo.nparticles(s) : 0
    M = s.M
    dim = s.dim
    delta = o.delta

    kinetic = 0.0
    if lane == 1 && N > 0
        kinetic = PathIntegralMonteCarlo.centroid_cycle_kinetic!(o, s)
    end
    @synchronize()

    local_ext = 0.0
    if N > 0 && !(s.potential isa PathIntegralMonteCarlo.NoPotential)
        if s.action isa PathIntegralMonteCarlo.Primitive && dim <= 3
            g_lane = view(g_smem, 1:dim, lane)
            total_beads = N * M
            # bounds: p ∈ 1:N, j ∈ 1:M, d ∈ 1:dim ≤ 3 on System arrays and g_smem
            @inbounds for idx in lane:W:total_beads
                p = (idx - 1) ÷ M + 1
                j = idx - (p - 1) * M
                v = PathIntegralMonteCarlo.potential_and_gradient!(g_lane, s.potential, view(s.r, :, j, p))
                dg = 0.0
                for d in 1:dim
                    dg += delta[d, j, p] * g_lane[d]
                end
                local_ext += v + 0.5 * dg
            end
        elseif lane == 1
            # bounds: p ∈ 1:N, j ∈ 1:M under the System shape invariant
            @inbounds for p in 1:N, j in 1:M
                local_ext += PathIntegralMonteCarlo.centroid_virial_potential(s.action, s, delta, j, p)
            end
        end
    end
    ext_pot = wg_sum(smem, local_ext, lane, Val(W))

    local_pair = 0.0
    if N >= 2 && PathIntegralMonteCarlo.interacting(s.interaction)
        cell = s.cell
        if PathIntegralMonteCarlo.cells_active(s)
            jc = PathIntegralMonteCarlo.centre_slice(s)
            near = s.work.near
            for p in 1:(N - 1)
                p > 1 && @synchronize()
                if lane == 1
                    # bounds: p ∈ 1:N, jc ∈ 1:M under the System shape invariant
                    @inbounds PathIntegralMonteCarlo.mark_within!(s, view(s.r, :, jc, p), s.radius[p])
                end
                @synchronize()
                n_cand = s.work.nnear[]
                total_items = n_cand * M
                # bounds: k ∈ 1:n_cand, j ∈ 1:M, near[k] ∈ 1:N
                @inbounds for idx in lane:W:total_items
                    k = (idx - 1) ÷ M + 1
                    j = idx - (k - 1) * M
                    q = near[k]
                    q > p || continue
                    local_pair += PathIntegralMonteCarlo.centroid_pair_virial(s.interaction, s.r, s.next, delta, p, q, j, M, dim, cell, s.τ, s.λ, PathIntegralMonteCarlo.slice_position_weight(s, j))
                end
            end
        else
            # bounds: p, q ∈ 1:N, j ∈ 1:M under the System shape invariant
            @inbounds for p in 1:(N - 1)
                n_q = N - p
                total_items = n_q * M
                for idx in lane:W:total_items
                    k = (idx - 1) ÷ M
                    j = idx - k * M
                    q = p + 1 + k
                    PathIntegralMonteCarlo.apart(s, p, q, 0.0) && continue
                    local_pair += PathIntegralMonteCarlo.centroid_pair_virial(s.interaction, s.r, s.next, delta, p, q, j, M, dim, cell, s.τ, s.λ, PathIntegralMonteCarlo.slice_position_weight(s, j))
                end
            end
        end
    end
    pair_pot = wg_sum(smem, local_pair, lane, Val(W))

    if lane == 1 && active
        if N == 0
            push!(o.acc, 0.0)
        else
            tail = 0.5 * Float64(N) * Float64(N - 1) * Float64(M) * PathIntegralMonteCarlo.interaction_tail_energy(s.interaction)
            pot = N * M * PathIntegralMonteCarlo.interaction_self_energy(s.interaction) + tail + ext_pot + pair_pot + PathIntegralMonteCarlo.centroid_force_virial(s, delta)
            push!(o.acc, kinetic + pot / M)
        end
    end
end

function launch_wg_observable!(backend, b_state, obs::CentroidVirialEnergy, n::Int, ::Val{W}, ::Int) where {W}
    observe_centroid_virial_workgroup_kernel!(backend, W)(b_state, obs, Val(W); ndrange = n * W)
    return nothing
end

@inline function wg_zero_hist_tile!(hist_smem, lane::Int, tile_len::Int)
    # bounds: lane ∈ 1:W, b_idx ∈ 1:tile_len ≤ B on (W, B) hist_smem
    @inbounds for b_idx in 1:tile_len
        hist_smem[lane, b_idx] = Int32(0)
    end
    return nothing
end

@inline function wg_hist_add!(
        hist_smem, lane::Int, rr::Float64, rmax2::Float64, Δ::Float64, bin_lo::Int, bin_hi::Int,
    )
    rr <= rmax2 || return nothing
    i = PathIntegralMonteCarlo.clamped_floor(sqrt(rr) / Δ, 0, bin_hi) + 1
    if bin_lo <= i <= bin_hi
        # bounds: lane ∈ 1:W and i - bin_lo + 1 ∈ 1:tile_len ≤ B on (W, B) hist_smem
        @inbounds hist_smem[lane, i - bin_lo + 1] += Int32(1)
    end
    return nothing
end

@inline function wg_flush_hist_tile!(
        profile, hist_smem, lane::Int, ::Val{W},
        bin_lo::Int, tile_len::Int, dim::Int, Δ::Float64, weight::Float64, twoV::Float64,
    ) where {W}
    # bounds: l ∈ 1:W, b_idx ∈ 1:tile_len ≤ B; lanes own disjoint bins i ∈ bin_lo:bin_hi
    @inbounds for b_idx in lane:W:tile_len
        cnt = Int32(0)
        for l in 1:W
            cnt += hist_smem[l, b_idx]
        end
        if cnt != 0
            i = bin_lo + b_idx - 1
            PathIntegralMonteCarlo.add_numerator!(
                profile, i,
                Float64(cnt) * weight * (twoV / PathIntegralMonteCarlo.radial_shell_volume(dim, Δ, i)),
            )
        end
    end
    return nothing
end

@inline function wg_bin_observed_slices!(
        hist_smem, s, N::Int, slices, lane::Int, ::Val{W},
        bin_lo::Int, bin_hi::Int, Δ::Float64, rmax2::Float64, cell::PathIntegralMonteCarlo.Box, dim::Int,
    ) where {W}
    first_slice = true
    for j in slices
        first_slice || @synchronize()
        first_slice = false
        if lane == 1
            PathIntegralMonteCarlo.observed_slice(s, j)
        end
        @synchronize()
        x = s.work.slice
        # bounds: p, q ∈ 1:N on x
        @inbounds for p in 1:(N - 1)
            for q in (p + lane):W:N
                rr = PathIntegralMonteCarlo.matrix_pair_squared_distance(x, p, q, cell, dim)
                wg_hist_add!(hist_smem, lane, rr, rmax2, Δ, bin_lo, bin_hi)
            end
        end
    end
    return nothing
end

# Workgroup-per-chain PairCorrelation g(r) observable kernel: accumulates exact integer bin counts
# per lane in bank-conflict-free `@localmem Int32 (W, B)` tiles (16 KB total, single pass for
# `nbins <= B`, e.g. `B = 128` at `W = 32`), then reduces disjoint bins across lanes with zero
# atomics and zero race conditions. Uses `CellList` when `pair_histogram_uses_cells(o.rmax, s)` holds.
# Under `Chin`, `slice_position_weight(s, j)` depends only on `isodd(j)`, so odd and even slices
# are accumulated in two parity passes and flushed once per parity.
@kernel function observe_pair_correlation_workgroup_kernel!(b, observable, ::Val{W}, ::Val{B}) where {W, B}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    hist_smem = @localmem Int32 (W, B)
    iscratch = @localmem Int (1,)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = active ? PathIntegralMonteCarlo.nparticles(s) : 0
    nbins = PathIntegralMonteCarlo.npoints(o.profile)
    Δ = o.rmax / nbins
    rmax2 = nextfloat(o.rmax * o.rmax)
    dim = s.dim
    M = s.M
    cell = s.cell
    twoV = 2.0 * PathIntegralMonteCarlo.volume(cell)
    use_cells = active && PathIntegralMonteCarlo.pair_histogram_uses_cells(o.rmax, s)

    bin_lo = 1
    while bin_lo <= nbins
        bin_hi = min(nbins, bin_lo + B - 1)
        tile_len = bin_hi - bin_lo + 1
        if s.action isa PathIntegralMonteCarlo.Chin
            if N >= 2
                for parity in 1:2
                    wg_zero_hist_tile!(hist_smem, lane, tile_len)
                    wg_bin_observed_slices!(hist_smem, s, N, parity:2:M, lane, Val(W), bin_lo, bin_hi, Δ, rmax2, cell, dim)
                    @synchronize()
                    wp = PathIntegralMonteCarlo.slice_position_weight(s, parity)
                    wg_flush_hist_tile!(o.profile, hist_smem, lane, Val(W), bin_lo, tile_len, dim, Δ, wp, twoV)
                    @synchronize()
                end
            end
        else
            wg_zero_hist_tile!(hist_smem, lane, tile_len)
            if N >= 2
                if use_cells
                    cl = s.cells
                    near = s.work.near
                    rmax_pad = o.rmax * (1 + 1.0e-9)
                    max_rad = cl.max_radius[]
                    for p in 1:(N - 1)
                        p > 1 && @synchronize()
                        if lane == 1
                            # bounds: p ∈ 1:N on s.radius, iscratch has 1 entry
                            @inbounds begin
                                kp = PathIntegralMonteCarlo.cell_halfwidths(cl, rmax_pad + s.radius[p] + max_rad, dim)
                                iscratch[1] = PathIntegralMonteCarlo.collect_pairs_within_cells!(s, p, o.rmax, kp)
                            end
                        end
                        @synchronize()
                        @inbounds n_cand = iscratch[1] # bounds: iscratch has 1 entry
                        total_items = n_cand * M
                        # bounds: k ∈ 1:n_cand, j ∈ 1:M, near[k] ∈ 1:N
                        @inbounds for idx in lane:W:total_items
                            k = (idx - 1) ÷ M + 1
                            j = idx - (k - 1) * M
                            q = near[k]
                            rr = PathIntegralMonteCarlo.bead_squared_distance(s.r, p, q, j, cell, dim)
                            wg_hist_add!(hist_smem, lane, rr, rmax2, Δ, bin_lo, bin_hi)
                        end
                    end
                elseif s.action isa PathIntegralMonteCarlo.Primitive
                    # bounds: p, q ∈ 1:N, j ∈ 1:M
                    @inbounds for p in 1:(N - 1)
                        n_q = N - p
                        total_items = n_q * M
                        for idx in lane:W:total_items
                            k = (idx - 1) ÷ M
                            j = idx - k * M
                            q = p + 1 + k
                            rr = PathIntegralMonteCarlo.bead_squared_distance(s.r, p, q, j, cell, dim)
                            wg_hist_add!(hist_smem, lane, rr, rmax2, Δ, bin_lo, bin_hi)
                        end
                    end
                else
                    wg_bin_observed_slices!(hist_smem, s, N, 1:M, lane, Val(W), bin_lo, bin_hi, Δ, rmax2, cell, dim)
                end
            end

            @synchronize()
            if active
                wg_flush_hist_tile!(o.profile, hist_smem, lane, Val(W), bin_lo, tile_len, dim, Δ, 1.0, twoV)
            end
            @synchronize() # every lane has flushed before lane 1 ends the sample
        end
        bin_lo += B
    end

    if lane == 1 && active
        PathIntegralMonteCarlo.add_denominator!(o.profile, 1, Float64(M * N * (N - 1)))
        PathIntegralMonteCarlo.end_sample!(o.profile)
    end
end

function launch_wg_observable!(backend, b_state, obs::PairCorrelation, n::Int, ::Val{W}, ::Int) where {W}
    observe_pair_correlation_workgroup_kernel!(backend, W)(b_state, obs, Val(W), Val(4096 ÷ W); ndrange = n * W)
    return nothing
end
launch_wg_observable!(backend, b_state, obs, n::Int, ::Val{W}, p::Int) where {W} = (observe_kernel!(backend)(b_state, obs, p; ndrange = n); nothing)

# One workgroup runs `f` on every lane and the leading lane stores the value: the entry point of
# `in_workgroup`.
@kernel function in_workgroup_kernel!(out, f::F, ::Val{W}) where {F, W}
    wg = @workgroup_scratch(W, false, false)
    value = f(wg)
    if wg.lane == 1
        @inbounds out[1] = value # bounds: out has one entry
    end
end

function PathIntegralMonteCarlo.in_workgroup(f::F, ex::KernelEx{<:Backend}; lanes::Integer = max(2, ex.lanes_per_chain)) where {F}
    W = Int(lanes)
    2 <= W <= 64 && ispow2(W) || throw(ArgumentError("a workgroup has a power of two of lanes in 2..64, got $W"))
    backend = ex.backend
    out = allocate(backend, Float64, 1)
    in_workgroup_kernel!(backend, W)(out, f, Val(W); ndrange = W)
    synchronize(backend)
    return Array(out)[1]
end

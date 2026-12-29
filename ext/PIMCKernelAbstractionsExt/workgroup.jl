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
@inline wg_argmin(wg::WorkgroupScratch{W}, val::Float64, idx::Int) where {W} = wg_argmin(wg.smem, wg.imem, val, idx, wg.lane, Val(W))

# Single-barrier lane-1 → all-lanes broadcasts over `wg.iscratch` (8 Int slots) and `wg.fscratch`
# (4 Float64 slots). Each call uses one `@synchronize()`: consecutive broadcasts without an
# intervening barrier must use disjoint slots. Slot layout:
# - `fscratch[1]`: reserved for `move_workgroup_kernel!`'s move-selection draw `u`.
# - `fscratch[2:3]`: move float broadcasts (default `slot = 2`); `MultiTryDisplace` puts `δ_max`
#   in `fscratch[3]` so it is disjoint from `log_sum_y` in `fscratch[2]`.
# - `iscratch[1:7]`: move integer broadcasts; `EventChainDisplace` puts its inner `ncycle` in
#   `iscratch[5]` (disjoint from its outer 4-tuple in `iscratch[1:4]`).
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
    if n <= V   # one term per partial sum
        # bounds: v ≤ m ≤ V ≤ MAX_PARTIALS = length(q)
        @inbounds for v in wg.lane:W:m
            q[v] = @inline f(v)
        end
    else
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
    wg.lane == 1 || return 0.0
    # a term of -Inf is still -Inf after the additions, as on the host
    return PathIntegralMonteCarlo.halve_partials!(q, m)
end

@inline function PathIntegralMonteCarlo.lane_sum_bounded(f::F, wg::WorkgroupScratch{W}, n::Int) where {F, W}
    @synchronize()
    q = wg.partials
    checkbounds(q, 1:n)
    # bounds: checkbounds above on q (1 <= n <= MAX_PARTIALS)
    @inbounds for v in wg.lane:W:n
        q[v] = @inline f(v)
    end
    @synchronize()
    wg.lane == 1 || return 0.0
    return PathIntegralMonteCarlo.halve_partials!(q, n)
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
    elseif n <= V
        # bounds: v ≤ m ≤ V ≤ MAX_PARTIALS = length(q), and checkbounds above on lw
        @inbounds for v in wg.lane:W:m
            ew = exp(lw[v] - maxw)
            write_exp && (lw[v] = ew)
            q[v] = ew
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
        local_sum = 0.0
        for c in 1:ncycle
            # bounds: c ∈ 1:ncycle ≤ N
            @inbounds p = w.cycle[c]
            use_cells = cells_on && p != ph
            c′ = c == ncycle ? 1 : c + 1
            if cached
                if lane == 1
                    if use_cells
                        PathIntegralMonteCarlo.mark_within!(s, view(s.r, :, jc, p), nextfloat(s.radius[p] + δ))
                        n_raw = w.nnear[]
                    else
                        n_raw = N
                    end
                    # bounds: each partner q ∉ cycle is added at most once, so npartners[c] ≤ N - 1
                    @inbounds begin
                        w.npartners[c] = 0
                        for k in 1:n_raw
                            q = use_cells ? w.near[k] : k
                            (w.incycle[q] || PathIntegralMonteCarlo.apart(s, p, q, δ)) && continue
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
                    PathIntegralMonteCarlo.mark_within!(s, view(s.r, :, jc, p), nextfloat(s.radius[p] + δ))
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
                    !cached && (w.incycle[q] || PathIntegralMonteCarlo.apart(s, p, q, δ)) && continue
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
            ε = PathIntegralMonteCarlo.shift_rounding(s, move.step[])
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

# Evaluate a batch of `B <= W` Multi-Try Metropolis displacements in parallel across `W` lanes.
# Lanes are partitioned into `B` groups of `g = W ÷ B` lanes; each group evaluates one trial's
# potential and pair-action change (using `CellList` when active) and reduces into `wg.trial_lw[1:B]`.
@inline function wg_shifted_pos(
        r, j::Int, p::Int, from_chosen::Bool,
        c1::Float64, c2::Float64, c3::Float64,
        s1::Float64, s2::Float64, s3::Float64,
        L::Float64, dim::Int,
    )
    # bounds: d ∈ 1:dim ≤ 3, j ∈ 1:M, p ∈ 1:N on System arrays
    @inbounds begin
        b1 = from_chosen ? PathIntegralMonteCarlo.wrap(r[1, j, p] + c1, L) : r[1, j, p]
        x1 = PathIntegralMonteCarlo.wrap(b1 + s1, L)
        x2 = if dim >= 2
            b2 = from_chosen ? PathIntegralMonteCarlo.wrap(r[2, j, p] + c2, L) : r[2, j, p]
            PathIntegralMonteCarlo.wrap(b2 + s2, L)
        else
            0.0
        end
        x3 = if dim >= 3
            b3 = from_chosen ? PathIntegralMonteCarlo.wrap(r[3, j, p] + c3, L) : r[3, j, p]
            PathIntegralMonteCarlo.wrap(b3 + s3, L)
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
    M, L, τ, dim = s.M, PathIntegralMonteCarlo.box_side(s.cell), s.τ, s.dim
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
            x = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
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
                    a_new = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
                    a′_new = wg_shifted_pos(s.r, j′, p′, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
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
            ε = from_chosen ? 2 * PathIntegralMonteCarlo.shift_rounding(s, step) : PathIntegralMonteCarlo.shift_rounding(s, step)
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
                        a_new = wg_shifted_pos(s.r, j, p, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
                        a′_new = wg_shifted_pos(s.r, j′, p′, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
                        b_new = wg_shifted_pos(s.r, j, q, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
                        b′_new = wg_shifted_pos(s.r, j′, q′, from_chosen, c1, c2, c3, s1, s2, s3, L, dim)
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
    L = PathIntegralMonteCarlo.box_side(s.cell)
    halfL = 0.5 * L
    invL = inv(L)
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
                    is_pruned && PathIntegralMonteCarlo.transverse_apart(s, p, q, α, jc, invL) && continue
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
                        s.r[α, j, p] = PathIntegralMonteCarlo.wrap(s.r[α, j, p] + delta, L)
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

@inline function step_wg!(move, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    if PathIntegralMonteCarlo.is_applicable(move, PathIntegralMonteCarlo.sector(s))
        attempt_wg!(move, s, tune, wg)
    end
    @synchronize()
    return nothing
end

# A move written against the lane primitives runs as it is, with the workgroup as its context.
@inline function step_lanes!(move, s, tune::Bool, wg::WorkgroupScratch{W}) where {W}
    @inline PathIntegralMonteCarlo.step!(move, s, tune, wg)
    W > 1 && @synchronize()
    return nothing
end
@inline step_wg!(move::Reshape, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)
@inline step_wg!(move::Permute, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)
@inline step_wg!(move::Swap, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)
@inline step_wg!(move::OpenClose, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)
@inline step_wg!(move::AdvanceRecede, s, tune::Bool, wg::WorkgroupScratch) = step_lanes!(move, s, tune, wg)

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
        L = PathIntegralMonteCarlo.box_side(s.cell)
        invL = inv(L)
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
                    local_pair += PathIntegralMonteCarlo.centroid_pair_virial(s.interaction, s.r, s.next, delta, p, q, j, M, dim, L, invL, s.τ, s.λ, PathIntegralMonteCarlo.slice_position_weight(s, j))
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
                    local_pair += PathIntegralMonteCarlo.centroid_pair_virial(s.interaction, s.r, s.next, delta, p, q, j, M, dim, L, invL, s.τ, s.λ, PathIntegralMonteCarlo.slice_position_weight(s, j))
                end
            end
        end
    end
    pair_pot = wg_sum(smem, local_pair, lane, Val(W))

    if lane == 1 && active
        if N == 0
            push!(o.acc, 0.0)
        else
            pot = N * M * PathIntegralMonteCarlo.interaction_self_energy(s.interaction) + ext_pot + pair_pot + PathIntegralMonteCarlo.centroid_force_virial(s, delta)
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
        bin_lo::Int, bin_hi::Int, Δ::Float64, rmax2::Float64, L::Float64, invL::Float64, dim::Int,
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
                rr = PathIntegralMonteCarlo.matrix_pair_squared_distance(x, p, q, L, invL, dim)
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
    L = PathIntegralMonteCarlo.box_side(s.cell)
    invL = inv(L)
    twoV = 2.0 * PathIntegralMonteCarlo.volume(s.cell)
    use_cells = active && PathIntegralMonteCarlo.pair_histogram_uses_cells(o.rmax, s)

    bin_lo = 1
    while bin_lo <= nbins
        bin_hi = min(nbins, bin_lo + B - 1)
        tile_len = bin_hi - bin_lo + 1
        if s.action isa PathIntegralMonteCarlo.Chin
            if N >= 2
                for parity in 1:2
                    wg_zero_hist_tile!(hist_smem, lane, tile_len)
                    wg_bin_observed_slices!(hist_smem, s, N, parity:2:M, lane, Val(W), bin_lo, bin_hi, Δ, rmax2, L, invL, dim)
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
                    inv_c_pad = cl.inv_cell * (1 + 1.0e-9)
                    for p in 1:(N - 1)
                        p > 1 && @synchronize()
                        if lane == 1
                            # bounds: p ∈ 1:N on s.radius, iscratch has 1 entry
                            @inbounds begin
                                kp = PathIntegralMonteCarlo.clamped_floor((rmax_pad + s.radius[p] + max_rad) * inv_c_pad, 0, cl.ncells) + 1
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
                            rr = PathIntegralMonteCarlo.bead_squared_distance(s.r, p, q, j, L, invL, dim)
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
                            rr = PathIntegralMonteCarlo.bead_squared_distance(s.r, p, q, j, L, invL, dim)
                            wg_hist_add!(hist_smem, lane, rr, rmax2, Δ, bin_lo, bin_hi)
                        end
                    end
                else
                    wg_bin_observed_slices!(hist_smem, s, N, 1:M, lane, Val(W), bin_lo, bin_hi, Δ, rmax2, L, invL, dim)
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

function PathIntegralMonteCarlo.in_workgroup(f::F, ex::KernelEx{<:Backend}; lanes::Integer = ex.lanes_per_chain) where {F}
    W = Int(lanes)
    2 <= W <= 64 && ispow2(W) || throw(ArgumentError("a workgroup has a power of two of lanes in 2..64, got $W"))
    backend = ex.backend
    out = allocate(backend, Float64, 1)
    in_workgroup_kernel!(backend, W)(out, f, Val(W); ndrange = W)
    synchronize(backend)
    return Array(out)[1]
end

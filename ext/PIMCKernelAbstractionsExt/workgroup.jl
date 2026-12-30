# Workgroup-per-chain move kernel: `W` lanes cooperate on chain `c = @index(Group, Linear)`.
# Lane 1 draws from the chain's PhiloxStreams and writes state updates; all `W` lanes split the
# O(N) / O(nnear * M) particle and pair-action loops and reduce via `@localmem` + `@synchronize()`.

# Workgroup scratch bundle for `move_workgroup_kernel!`: holds the lane index and the 5 `@localmem`
# buffers allocated for a workgroup of `W` lanes. On GPU backends where `@localmem` yields `isbits`
# device views, `WorkgroupScratch` is `isbits`; on `KernelAbstractions.CPU()`, it is fully concrete
# and scalar-replaced with zero boxing.
struct WorkgroupScratch{W, SM, IM, IS, FS, PA} <: PathIntegralMonteCarlo.Lanes
    lane::Int
    smem::SM
    imem::IM
    iscratch::IS
    fscratch::FS
    partials::PA
end

@inline function WorkgroupScratch(
        ::Val{W}, lane::Int, smem::SM, imem::IM, iscratch::IS, fscratch::FS, partials::PA,
    ) where {W, SM, IM, IS, FS, PA}
    return WorkgroupScratch{W, SM, IM, IS, FS, PA}(
        lane, smem, imem, iscratch, fscratch, partials,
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
            total = i == v ? t : total + t
        end
        q[v] = total
    end
    @synchronize()
    wg.lane == 1 || return 0.0
    # a term of -Inf is still -Inf after the additions, as on the host
    return PathIntegralMonteCarlo.halve_partials!(q, m)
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

@kernel function move_workgroup_kernel!(b, cumulative, steps::Int, tune::Bool, ::Val{W}) where {W}
    c = @index(Group, Linear)
    wg = @workgroup_scratch(W)
    lane = wg.lane
    s = PathIntegralMonteCarlo.chain(b, c)
    moves = PathIntegralMonteCarlo.chain_moves(b, c)
    for _ in 1:steps
        u = lane == 1 ? PathIntegralMonteCarlo.uniform(s.choices) : 0.0
        u = lane_broadcast(wg, u, 1)
        PathIntegralMonteCarlo.select_and_step!(moves, cumulative, u, s, tune, wg)
        @synchronize()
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
    wg = @workgroup_scratch(W)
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

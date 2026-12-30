# ---------------------------------------------------------------------------------------------
# Checkerboard spatial domain decomposition kernels (CheckerboardEx).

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

PathIntegralMonteCarlo.to_device(executor::CheckerboardEx{<:Backend}, b::Chains) = adapt(executor.backend, b)
PathIntegralMonteCarlo.to_host(::CheckerboardEx{<:Backend}, b::Chains) = adapt(Array, b)
PathIntegralMonteCarlo.to_device(executor::CheckerboardEx{<:Backend}, cb::PathIntegralMonteCarlo.CheckerboardState) = adapt(executor.backend, cb)
PathIntegralMonteCarlo.to_host(::CheckerboardEx{<:Backend}, cb::PathIntegralMonteCarlo.CheckerboardState) = adapt(Array, cb)
PathIntegralMonteCarlo.to_device(executor::CheckerboardEx{<:Backend}, ts::PathIntegralMonteCarlo.TemperingState) = adapt(executor.backend, ts)
PathIntegralMonteCarlo.to_host(::CheckerboardEx{<:Backend}, ts::PathIntegralMonteCarlo.TemperingState) = adapt(Array, ts)

@kernel function cb_draw_shifts_kernel!(shifts, stream::PathIntegralMonteCarlo.SweepStream, pass_tag::UInt32, L::Float64)
    c = @index(Global, Linear)
    s1, s2, s3 = PathIntegralMonteCarlo.cb_shift_vec(stream, pass_tag, c, L)
    # bounds: shifts has size (3, R) and c ∈ 1:R
    @inbounds begin
        shifts[1, c] = s1
        shifts[2, c] = s2
        shifts[3, c] = s3
    end
end

@kernel function cb_assign_slice_cells_kernel!(b, cb, cap::Int, M::Int, ::Val{D}) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    p = tmp % cap + 1
    tmp ÷= cap
    j = tmp % M + 1
    c = tmp ÷ M + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    p <= PathIntegralMonteCarlo.nparticles(s) || return
    PathIntegralMonteCarlo.cb_worm_open(s, b) && !PathIntegralMonteCarlo.bead_present(s, p, j) && return
    L = PathIntegralMonteCarlo.box_side(s.cell)
    halfL = 0.5 * L
    nc = cb.ncells
    inv_cell = nc / L
    # bounds: p ∈ 1:N ≤ cap, j ∈ 1:M, c ∈ 1:R on CheckerboardState and System.r
    @inbounds begin
        cx = PathIntegralMonteCarlo.cb_cell_coord(s.r[1, j, p], cb.shifts[1, c], halfL, L, inv_cell, nc)
        cy = D >= 2 ? PathIntegralMonteCarlo.cb_cell_coord(s.r[2, j, p], cb.shifts[2, c], halfL, L, inv_cell, nc) : 0
        cz = D == 3 ? PathIntegralMonteCarlo.cb_cell_coord(s.r[3, j, p], cb.shifts[3, c], halfL, L, inv_cell, nc) : 0
        cb.cell_of[p, j, c] = PathIntegralMonteCarlo.cb_linear_cell(cx, cy, cz, nc, Val(D)) % Int32
    end
end

@kernel function cb_link_slice_cells_kernel!(b, cb, M::Int)
    idx = @index(Global, Linear)
    tmp = idx - 1
    j = tmp % M + 1
    c = tmp ÷ M + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    N = PathIntegralMonteCarlo.nparticles(s)
    open = PathIntegralMonteCarlo.cb_worm_open(s, b)
    # bounds: cell_of ∈ 1:nc^D, p ∈ 1:N ≤ cap, j ∈ 1:M, c ∈ 1:R
    @inbounds for p in 1:N
        open && !PathIntegralMonteCarlo.bead_present(s, p, j) && continue
        cell = Int(cb.cell_of[p, j, c])
        cb.next[p, j, c] = cb.head[cell, j, c]
        cb.head[cell, j, c] = p % Int32
    end
end

@kernel function cb_build_slice_forces_kernel!(b, cb, ntotal::Int, M::Int, ::Val{D}) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    cell_linear = tmp % ntotal + 1
    tmp ÷= ntotal
    j = tmp % M + 1
    c = tmp ÷ M + 1
    grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(cb)
    cell = PathIntegralMonteCarlo.cb_cell_from_linear(cell_linear, grid.ncells, Val(D))
    PathIntegralMonteCarlo.cb_build_slice_forces_cell!(
        PathIntegralMonteCarlo.chain(b, c), cb.head, cb.next, cb.grad_buf, j, c, cell, grid,
    )
end

@kernel function cb_bead_color_kernel!(
        b, cb, g::Int, glen::Int, col::Int, stream::PathIntegralMonteCarlo.SweepStream, ::Val{D},
    ) where {D}
    idx = @index(Global, Linear)
    ncells_color = cb.ncells_color
    tmp = idx - 1
    cell_in_col = tmp % ncells_color + 1
    tmp ÷= ncells_color
    k_slice = tmp % glen + 1
    c = tmp ÷ glen + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    j = PathIntegralMonteCarlo.cb_slice_in_group(s.M, g, k_slice)
    grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(cb)
    cell = PathIntegralMonteCarlo.cb_color_cell(cell_in_col, col, grid.ncells, Val(D))
    # bounds: shifts has size (3, R), c ∈ 1:R
    ξ = @inbounds PathIntegralMonteCarlo.cb_load_shift(cb.shifts, c)
    att, acc = PathIntegralMonteCarlo.cb_update_bead_cell!(
        s, cb.head, cb.next, cb.grad_buf, j, c, cell, grid, ξ, stream,
        Val(PathIntegralMonteCarlo.has_worm_moves(b.moves)),
    )
    # bounds: cell_in_col ∈ 1:ncells_color, k_slice ∈ 1:glen ⊆ 1:max(1, M >> 1), c ∈ 1:R, the shape of counts
    att > 0 && @inbounds PathIntegralMonteCarlo.cb_count!(cb.counts, cell_in_col + ncells_color * (k_slice - 1), 1, c, att, acc)
end

@kernel function cb_refresh_radii_kernel!(b, cap::Int)
    idx = @index(Global, Linear)
    tmp = idx - 1
    p = tmp % cap + 1
    c = tmp ÷ cap + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    p <= PathIntegralMonteCarlo.nparticles(s) || return
    jc = PathIntegralMonteCarlo.centre_slice(s)
    # bounds: p ∈ 1:N ≤ cap on s.radius and s.r
    @inbounds s.radius[p] = PathIntegralMonteCarlo.max_distance(view(s.r, :, :, p), view(s.r, :, jc, p), s.cell)
end

@kernel function cb_max_radius_kernel!(b, cb)
    c = @index(Global, Linear)
    s = PathIntegralMonteCarlo.chain(b, c)
    N = PathIntegralMonteCarlo.nparticles(s)
    m = 0.0
    has_one_cycle = false
    # bounds: p ∈ 1:N ≤ cap on s.radius and s.next, c ∈ 1:R on cb.max_radius and cb.wl_mode
    @inbounds begin
        for p in 1:N
            rp = s.radius[p]
            m = ifelse(rp > m, rp, m)
            s.next[p] == p && (has_one_cycle = true)
        end
        cb.max_radius[c] = m
        cb.wl_mode[c] = PathIntegralMonteCarlo.cb_chain_wl_mode(
            PathIntegralMonteCarlo.find_wl_move(b.moves), s, cb, m, has_one_cycle,
            Val(PathIntegralMonteCarlo.has_worm_moves(b.moves)),
        )
    end
end

@kernel function cb_assign_wl_cells_kernel!(b, cb, cap::Int, ::Val{D}) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    p = tmp % cap + 1
    c = tmp ÷ cap + 1
    # bounds: c ∈ 1:R on cb.wl_mode and cb.max_radius
    @inbounds begin
        cb.wl_mode[c] == 1 || return
        max_rad = cb.max_radius[c]
    end
    s = PathIntegralMonteCarlo.chain(b, c)
    p <= PathIntegralMonteCarlo.nparticles(s) || return
    L = PathIntegralMonteCarlo.box_side(s.cell)
    nc_wl = PathIntegralMonteCarlo.cb_wl_ncells(L, cb.r_cut, max_rad, cb.ncells)
    if nc_wl >= 4
        halfL = 0.5 * L
        inv_cell = nc_wl / L
        jc = PathIntegralMonteCarlo.centre_slice(s)
        # bounds: p ∈ 1:N ≤ cap, c ∈ 1:R, jc ∈ 1:M
        @inbounds begin
            cx = PathIntegralMonteCarlo.cb_cell_coord(s.r[1, jc, p], cb.shifts[1, c], halfL, L, inv_cell, nc_wl)
            cy = D >= 2 ? PathIntegralMonteCarlo.cb_cell_coord(s.r[2, jc, p], cb.shifts[2, c], halfL, L, inv_cell, nc_wl) : 0
            cz = D == 3 ? PathIntegralMonteCarlo.cb_cell_coord(s.r[3, jc, p], cb.shifts[3, c], halfL, L, inv_cell, nc_wl) : 0
            cb.wl_cell_of[p, c] = PathIntegralMonteCarlo.cb_linear_cell(cx, cy, cz, nc_wl, Val(D)) % Int32
        end
    end
end

@kernel function cb_link_wl_cells_kernel!(b, cb, L::Float64, ::Val{D}) where {D}
    c = @index(Global, Linear)
    # bounds: c ∈ 1:R on cb.wl_mode and cb.max_radius
    @inbounds begin
        cb.wl_mode[c] == 1 || return
        max_rad = cb.max_radius[c]
    end
    nc_wl = PathIntegralMonteCarlo.cb_wl_ncells(L, cb.r_cut, max_rad, cb.ncells)
    if nc_wl >= 4
        ntotal = nc_wl^D
        N = PathIntegralMonteCarlo.nparticles(PathIntegralMonteCarlo.chain(b, c))
        # bounds: ntotal <= cb.ncells^D == size(wl_head, 1), p ∈ 1:N ≤ cap, c ∈ 1:R
        @inbounds begin
            for i in 1:ntotal
                cb.wl_head[i, c] = Int32(0)
            end
            for p in 1:N
                cell = Int(cb.wl_cell_of[p, c])
                cb.wl_next[p, c] = cb.wl_head[cell, c]
                cb.wl_head[cell, c] = p % Int32
            end
        end
    end
end

@kernel function cb_wl_color_kernel!(
        b, cb, col::Int,
        stream::PathIntegralMonteCarlo.SweepStream, pass_idx::Int, tune::Bool, ::Val{D},
    ) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    ncells_color = cb.ncells_color
    cell_in_col = tmp % ncells_color + 1
    c = tmp ÷ ncells_color + 1
    # bounds: c ∈ 1:R on cb.wl_mode and cb.max_radius
    @inbounds begin
        cb.wl_mode[c] == 1 || return
        max_rad = cb.max_radius[c]
    end
    s = PathIntegralMonteCarlo.chain(b, c)
    nc_wl = PathIntegralMonteCarlo.cb_wl_ncells(PathIntegralMonteCarlo.box_side(s.cell), cb.r_cut, max_rad, cb.ncells)
    if nc_wl >= 4
        ncells_wl_col = (nc_wl^D) ÷ cb.ncolors
        if cell_in_col <= ncells_wl_col
            wl_grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(nc_wl, cb)
            cell = PathIntegralMonteCarlo.cb_color_cell(cell_in_col, col, nc_wl, Val(D))
            # bounds: shifts has size (3, R), step has length R, c ∈ 1:R
            @inbounds begin
                ξ = PathIntegralMonteCarlo.cb_load_shift(cb.shifts, c)
                st = cb.step[c]
            end
            wl_move = PathIntegralMonteCarlo.find_wl_move(b.moves)
            att, acc = PathIntegralMonteCarlo.cb_update_wl_cell!(
                wl_move, s, cb.wl_head, cb.wl_next, cb.grad_buf, c, cell, wl_grid, ξ, stream, pass_idx, st,
            )
            # bounds: cell_in_col ∈ 1:ncells_wl_col ⊆ 1:ncells_color, c ∈ 1:R, the shape of counts
            att > 0 && @inbounds PathIntegralMonteCarlo.cb_count!(cb.counts, cell_in_col, 2, c, att, acc)
            if tune && PathIntegralMonteCarlo.cb_wl_tunable(wl_move)
                # bounds: cell_in_col ∈ 1:ncells_wl_col ≤ ncells_color, c ∈ 1:R; unique per launch
                @inbounds begin
                    cb.tune_att[cell_in_col, c] += att % Int32
                    cb.tune_acc[cell_in_col, c] += acc % Int32
                end
            end
        end
    end
end

@kernel function cb_wl_fallback_kernel!(b, cb, worldline_sweeps::Int, tune::Bool)
    c = @index(Global, Linear)
    @inbounds cb.wl_mode[c] == 0 || return # bounds: c ∈ 1:R on cb.wl_mode
    s = PathIntegralMonteCarlo.chain(b, c)
    wl_move = PathIntegralMonteCarlo.find_wl_move(PathIntegralMonteCarlo.chain_moves(b, c))
    PathIntegralMonteCarlo.cb_wl_fallback_chain!(
        s, wl_move, cb.step, cb.counts, cb.tune_att, cb.tune_acc, c, worldline_sweeps, tune,
    )
end

@kernel function cb_tune_step_kernel!(cb, ncells_active::Int, L::Float64, nc::Int, ::Val{W}) where {W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Int (W,)
    local_att = 0
    local_acc = 0
    # bounds: i ∈ 1:ncells_active ≤ size(cb.tune_att, 1), c ∈ 1:R
    @inbounds for i in lane:W:ncells_active
        local_att += Int(cb.tune_att[i, c])
        local_acc += Int(cb.tune_acc[i, c])
        cb.tune_att[i, c] = Int32(0)
        cb.tune_acc[i, c] = Int32(0)
    end
    att = wg_sum(smem, local_att, lane, Val(W))
    acc = wg_sum(smem, local_acc, lane, Val(W))
    if lane == 1
        # bounds: c ∈ 1:R on cb.wl_mode, cb.wl_attempted, cb.wl_accepted, cb.step
        @inbounds begin
            step_min, step_max = PathIntegralMonteCarlo.cb_wl_step_bounds(cb.wl_mode[c], L, nc)
            PathIntegralMonteCarlo.cb_close_window!(cb, c, att, acc, step_min, step_max)
        end
    end
end

@kernel function cb_worm_kernel!(b, wcum, wsteps::Int, tune::Bool)
    c = @index(Global, Linear)
    s = PathIntegralMonteCarlo.chain(b, c)
    wmoves = PathIntegralMonteCarlo.worm_subtuple(PathIntegralMonteCarlo.chain_moves(b, c))
    PathIntegralMonteCarlo.cb_worm_chain!(s, wmoves, wcum, wsteps, tune)
end

@kernel function cb_energy_cell_kernel!(b, cb, ntotal::Int, M::Int, ::Val{D}) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    cell_linear = tmp % ntotal + 1
    tmp ÷= ntotal
    j = tmp % M + 1
    c = tmp ÷ M + 1
    grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(cb)
    cell = PathIntegralMonteCarlo.cb_cell_from_linear(cell_linear, grid.ncells, Val(D))
    PathIntegralMonteCarlo.cb_energy_cell!(
        cb.e_kin, cb.e_pot, cb.e_pair, cb.e_reach,
        PathIntegralMonteCarlo.chain(b, c), cb.head, cb.next, cb.grad_buf, j, c, cell, grid,
        Val(PathIntegralMonteCarlo.has_worm_moves(b.moves)),
    )
end

@kernel function cb_energy_reduce_kernel!(b, cb, observable, ntotal::Int, M::Int, ::Val{W}) where {W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    local_kin = 0.0
    local_pot = 0.0
    local_pair = 0.0
    local_reach = 0.0
    total_items = ntotal * M
    # bounds: cell ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R on e_kin, e_pot, e_pair, e_reach
    @inbounds for idx in lane:W:total_items
        cell = (idx - 1) % ntotal + 1
        j = (idx - 1) ÷ ntotal + 1
        local_kin += cb.e_kin[cell, j, c]
        local_pot += cb.e_pot[cell, j, c]
        local_pair += cb.e_pair[cell, j, c]
        rk = cb.e_reach[cell, j, c]
        local_reach = ifelse(rk > local_reach, rk, local_reach)
    end
    kin = wg_sum(smem, local_kin, lane, Val(W))
    pot = wg_sum(smem, local_pot, lane, Val(W))
    pair = wg_sum(smem, local_pair, lane, Val(W))
    reach = wg_max(smem, local_reach, lane, Val(W))
    if lane == 1
        s = PathIntegralMonteCarlo.chain(b, c)
        o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
        if PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
            push!(o.acc, PathIntegralMonteCarlo.assemble_thermodynamic_energy(s, kin, pot, pair, reach))
        end
    end
end

@kernel function cb_permute_color_kernel!(
        b, cb, col::Int, pm::Int, stream::PathIntegralMonteCarlo.SweepStream, pass_idx::Int, ::Val{D},
    ) where {D}
    idx = @index(Global, Linear)
    ncells_color = cb.ncells_color
    tmp = idx - 1
    cell_in_col = tmp % ncells_color + 1
    c = tmp ÷ ncells_color + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(cb)
    cell = PathIntegralMonteCarlo.cb_color_cell(cell_in_col, col, grid.ncells, Val(D))
    # bounds: shifts has size (3, R), c ∈ 1:R
    @inbounds ξ = PathIntegralMonteCarlo.cb_load_shift(cb.shifts, c)
    att, acc = PathIntegralMonteCarlo.cb_update_permute_cell!(
        s, cb.head, cb.next, cb.perm_buf, cb.perm_pot, cb.grad_buf,
        cell_in_col, c, cell, grid, pm, ξ, stream, pass_idx,
        Val(PathIntegralMonteCarlo.has_worm_moves(b.moves)),
    )
    # bounds: cell_in_col ∈ 1:ncells_color, c ∈ 1:R, the shape of counts
    att > 0 && @inbounds PathIntegralMonteCarlo.cb_count!(cb.counts, cell_in_col, 3, c, att, acc)
end

@kernel function cb_winding_particle_kernel!(b, cb, cap::Int, ::Val{D}) where {D}
    idx = @index(Global, Linear)
    tmp = idx - 1
    p = tmp % cap + 1
    c = tmp ÷ cap + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    (p <= PathIntegralMonteCarlo.nparticles(s) && !PathIntegralMonteCarlo.cb_worm_open(s, b)) || return
    s1, s2, s3, reach = PathIntegralMonteCarlo.cb_winding_particle(s, p, Val(D))
    # bounds: w_buf has shape (4, cap, R) with p ∈ 1:N ≤ cap, c ∈ 1:R
    @inbounds begin
        cb.w_buf[1, p, c] = s1
        cb.w_buf[2, p, c] = s2
        cb.w_buf[3, p, c] = s3
        cb.w_buf[4, p, c] = reach
    end
end

@kernel function cb_winding_reduce_kernel!(b, cb, observable, ::Val{D}, ::Val{W}) where {D, W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = active ? PathIntegralMonteCarlo.nparticles(s) : 0
    local_s1 = 0.0
    local_s2 = 0.0
    local_s3 = 0.0
    local_reach = 0.0
    # bounds: p ∈ 1:N ≤ cap, c ∈ 1:R on cb.w_buf
    @inbounds for p in lane:W:N
        local_s1 += cb.w_buf[1, p, c]
        D >= 2 && (local_s2 += cb.w_buf[2, p, c])
        D == 3 && (local_s3 += cb.w_buf[3, p, c])
        rk = cb.w_buf[4, p, c]
        local_reach = ifelse(rk > local_reach, rk, local_reach)
    end
    s1 = wg_sum(smem, local_s1, lane, Val(W))
    s2 = D >= 2 ? wg_sum(smem, local_s2, lane, Val(W)) : 0.0
    s3 = D == 3 ? wg_sum(smem, local_s3, lane, Val(W)) : 0.0
    reach = wg_max(smem, local_reach, lane, Val(W))
    if lane == 1 && active
        PathIntegralMonteCarlo.cb_finish_winding!(o, s, s1, s2, s3, reach, Val(D))
    end
end

@kernel function cb_cv_unwrap_kernel!(b, cb, observable)
    c = @index(Global, Linear)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s)) || return
    # bounds: c ∈ 1:R on cb.cv_kin
    @inbounds cb.cv_kin[c] = PathIntegralMonteCarlo.centroid_cycle_kinetic!(o, s)
end

@kernel function cb_cv_cell_kernel!(b, cb, observable, ntotal::Int, M::Int, ::Val{D}, ::Val{W}) where {D, W}
    idx = @index(Global, Linear)
    lane = @index(Local, Linear)
    g_smem = @localmem Float64 (3, W)
    tmp = idx - 1
    cell_linear = tmp % ntotal + 1
    tmp ÷= ntotal
    j = tmp % M + 1
    c = tmp ÷ M + 1
    grid = PathIntegralMonteCarlo.CheckerboardGrid{D}(cb)
    cell = PathIntegralMonteCarlo.cb_cell_from_linear(cell_linear, grid.ncells, Val(D))
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    PathIntegralMonteCarlo.cb_cv_cell!(
        cb.cv_pot, s, o, cb.head, cb.next, j, c, cell, grid,
        view(g_smem, 1:D, lane), Val(PathIntegralMonteCarlo.has_worm_moves(b.moves)),
    )
end

@kernel function cb_cv_reduce_kernel!(b, cb, observable, ntotal::Int, M::Int, ::Val{W}) where {W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    local_pot = 0.0
    total_items = ntotal * M
    # bounds: cell ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R on cb.cv_pot
    @inbounds for idx in lane:W:total_items
        cell = (idx - 1) % ntotal + 1
        j = (idx - 1) ÷ ntotal + 1
        local_pot += cb.cv_pot[cell, j, c]
    end
    pot = wg_sum(smem, local_pot, lane, Val(W))
    if lane == 1
        s = PathIntegralMonteCarlo.chain(b, c)
        o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
        if PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
            N = PathIntegralMonteCarlo.nparticles(s)
            @inbounds kin = cb.cv_kin[c] # bounds: c ∈ 1:R
            push!(o.acc, N == 0 ? 0.0 : kin + N * PathIntegralMonteCarlo.interaction_self_energy(s.interaction) + pot / M)
        end
    end
end

@kernel function cb_gr_tile_kernel!(
        b, cb, observable, ntotal::Int, M::Int, gr_tiles::Int,
        k_span::Int, full_box::Bool, ::Val{D}, ::Val{W}, ::Val{B},
    ) where {D, W, B}
    gid = @index(Group, Linear)
    lane = @index(Local, Linear)
    hist_smem = @localmem Int32 (W, B)
    tmp = gid - 1
    tile = tmp % gr_tiles + 1
    tmp ÷= gr_tiles
    j = tmp % M + 1
    c = tmp ÷ M + 1
    group_slot = (j - 1) * gr_tiles + tile
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    N = PathIntegralMonteCarlo.nparticles(s)
    active = N >= 2 && PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    nbins = PathIntegralMonteCarlo.npoints(o.profile)
    Δ = o.rmax / nbins
    rmax2 = nextfloat(o.rmax * o.rmax)
    L = PathIntegralMonteCarlo.box_side(s.cell)
    nc = cb.ncells
    dx_lo, dx_hi = full_box ? (0, nc - 1) : (-k_span, k_span)
    dy_lo, dy_hi = D >= 2 ? (dx_lo, dx_hi) : (0, 0)
    dz_lo, dz_hi = D == 3 ? (dx_lo, dx_hi) : (0, 0)
    stride = gr_tiles * W
    start_cell = (tile - 1) * W + lane

    bin_lo = 1
    while bin_lo <= nbins
        bin_hi = min(nbins, bin_lo + B - 1)
        tile_len = bin_hi - bin_lo + 1
        # bounds: lane ∈ 1:W, b_idx ∈ 1:tile_len ≤ B on hist_smem
        @inbounds for b_idx in 1:tile_len
            hist_smem[lane, b_idx] = Int32(0)
        end
        if active
            # bounds: cell_linear ∈ 1:ntotal, j ∈ 1:M, c ∈ 1:R, p, q ∈ 1:N, i - bin_lo + 1 ∈ 1:tile_len
            @inbounds for cell_linear in start_cell:stride:ntotal
                p = Int(cb.head[cell_linear, j, c])
                p == 0 && continue
                cell = PathIntegralMonteCarlo.cb_cell_from_linear(cell_linear, nc, Val(D))
                while p != 0
                    pj = PathIntegralMonteCarlo.cb_load_vec(s.r, j, p, Val(D))
                    for dz in dz_lo:dz_hi
                        nz = D == 3 ? (full_box ? dz : mod(cell.cz + dz, nc)) : 0
                        for dy in dy_lo:dy_hi
                            ny = D >= 2 ? (full_box ? dy : mod(cell.cy + dy, nc)) : 0
                            for dx in dx_lo:dx_hi
                                nx = full_box ? dx : mod(cell.cx + dx, nc)
                                nidx = PathIntegralMonteCarlo.cb_linear_cell(nx, ny, nz, nc, Val(D))
                                q = Int(cb.head[nidx, j, c])
                                while q != 0
                                    if q > p
                                        qj = PathIntegralMonteCarlo.cb_load_vec(s.r, j, q, Val(D))
                                        rr = PathIntegralMonteCarlo.cb_reg_sqdist(pj, qj, L, Val(D))
                                        if rr <= rmax2
                                            i = PathIntegralMonteCarlo.clamped_floor(sqrt(rr) / Δ, 0, nbins) + 1
                                            if bin_lo <= i <= bin_hi
                                                hist_smem[lane, i - bin_lo + 1] += Int32(1)
                                            end
                                        end
                                    end
                                    q = Int(cb.next[q, j, c])
                                end
                            end
                        end
                    end
                    p = Int(cb.next[p, j, c])
                end
            end
        end
        @synchronize()
        # bounds: l ∈ 1:W, b_idx ∈ 1:tile_len ≤ B, bin_lo + b_idx - 1 ∈ 1:nbins
        @inbounds for b_idx in lane:W:tile_len
            cnt = Int32(0)
            for l in 1:W
                cnt += hist_smem[l, b_idx]
            end
            cb.gr_hist[bin_lo + b_idx - 1, group_slot, c] = cnt
        end
        @synchronize()
        bin_lo += B
    end
end

@kernel function cb_gr_reduce_kernel!(b, cb, observable, n_groups::Int, ::Val{D}, ::Val{W}) where {D, W}
    c = @index(Group, Linear)
    lane = @index(Local, Linear)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = PathIntegralMonteCarlo.nparticles(s)
    M = s.M
    nbins = PathIntegralMonteCarlo.npoints(o.profile)
    Δ = o.rmax / nbins
    twoV = 2.0 * PathIntegralMonteCarlo.volume(s.cell)
    if active && N >= 2
        # bounds: i ∈ 1:nbins, g ∈ 1:n_groups, c ∈ 1:R; lanes own disjoint bins i
        @inbounds for i in lane:W:nbins
            cnt = Int64(0)
            for g in 1:n_groups
                cnt += Int64(cb.gr_hist[i, g, c])
            end
            if cnt != 0
                PathIntegralMonteCarlo.add_numerator!(o.profile, i, Float64(cnt) * (twoV / PathIntegralMonteCarlo.radial_shell_volume(D, Δ, i)))
            end
        end
    end
    @synchronize()
    if lane == 1 && active
        PathIntegralMonteCarlo.add_denominator!(o.profile, 1, Float64(M * N * (N - 1)))
        PathIntegralMonteCarlo.end_sample!(o.profile)
    end
end

@kernel function cb_itcf_rho_kernel!(
        b, observable, M::Int, V::Int, ::Val{D}, ::Val{W},
    ) where {D, W}
    gid = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    tmp = gid - 1
    v = tmp % V + 1
    tmp ÷= V
    j = tmp % M + 1
    c = tmp ÷ M + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    active = PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))
    N = active ? PathIntegralMonteCarlo.nparticles(s) : 0
    invL = 1.0 / PathIntegralMonteCarlo.box_side(o.cell)
    # bounds: vectors is D × V, r is D × M × cap, N ≤ cap, rho is V × M
    @inbounds begin
        n1 = o.vectors[1, v]
        n2 = D >= 2 ? o.vectors[2, v] : 0
        n3 = D == 3 ? o.vectors[3, v] : 0
        re_acc = 0.0
        im_acc = 0.0
        for p in lane:W:N
            z = cispi(-2.0 * PathIntegralMonteCarlo.cb_itcf_phase(s.r, j, p, n1, n2, n3, Val(D)) * invL)
            re_acc += real(z)
            im_acc += imag(z)
        end
    end
    re = wg_sum(smem, re_acc, lane, Val(W))
    im = wg_sum(smem, im_acc, lane, Val(W))
    if lane == 1 && active && N > 0
        @inbounds o.rho[v, j] = ComplexF64(re, im) # bounds: v ∈ 1:V, j ∈ 1:M
    end
end

@kernel function cb_itcf_corr_kernel!(
        b, observable, M::Int, V::Int, rows::Int, lags::Int, ::Val{W},
    ) where {W}
    gid = @index(Group, Linear)
    lane = @index(Local, Linear)
    smem = @localmem Float64 (W,)
    tmp = gid - 1
    k = tmp % lags
    c = tmp ÷ lags + 1
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    (PathIntegralMonteCarlo.nparticles(s) > 0 && PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s))) || return
    rho = o.rho
    row = o.row
    mult = o.multiplicity
    offset = k * rows
    # bounds: v ∈ 1:V, j, j2 ∈ 1:M, row[v] ∈ 1:rows, offset + i ∈ 1:(rows * lags)
    @inbounds for v in 1:V
        local_acc = 0.0
        for j in lane:W:M
            j2 = j + k
            j2 > M && (j2 -= M)
            z1 = rho[v, j]
            z2 = rho[v, j2]
            local_acc += real(z1) * real(z2) + imag(z1) * imag(z2)
        end
        acc = wg_sum(smem, local_acc, lane, Val(W))
        if lane == 1
            i = row[v]
            PathIntegralMonteCarlo.add_numerator!(o.profile, offset + i, acc / mult[i])
        end
    end
end

@kernel function cb_itcf_finish_kernel!(b, observable)
    c = @index(Global, Linear)
    s = PathIntegralMonteCarlo.chain(b, c)
    o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s)) || return
    N = PathIntegralMonteCarlo.nparticles(s)
    if N > 0
        PathIntegralMonteCarlo.add_denominator!(o.profile, 1, Float64(o.M * N))
    end
    PathIntegralMonteCarlo.end_sample!(o.profile)
end

@kernel function cb_refresh_bounds_cells_kernel!(b)
    c = @index(Global, Linear)
    PathIntegralMonteCarlo.refresh_bounds_and_cells!(PathIntegralMonteCarlo.chain(b, c))
end

@kernel function cb_refresh_pairs_kernel!(b)
    c = @index(Global, Linear)
    PathIntegralMonteCarlo.refresh_pairs!(PathIntegralMonteCarlo.chain(b, c))
end

@kernel function cb_invalidate_forces_kernel!(b)
    c = @index(Global, Linear)
    PathIntegralMonteCarlo.invalidate_forces!(PathIntegralMonteCarlo.chain(b, c))
end

function cb_launch_sync_caches!(backend, b_state, need_pruned::Bool, need_pairs::Bool, need_forces::Bool, R::Int)
    need_pruned && cb_refresh_bounds_cells_kernel!(backend)(b_state; ndrange = R)
    need_pairs && cb_refresh_pairs_kernel!(backend)(b_state; ndrange = R)
    need_forces && cb_invalidate_forces_kernel!(backend)(b_state; ndrange = R)
    return nothing
end

function cb_launch_observable!(backend, b_state, cb, obs::ThermodynamicEnergy, ::Val{D}, ::Int) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    M = b_state.setup.M
    ntotal = size(cb.head, 1)
    cb_energy_cell_kernel!(backend)(b_state, cb, ntotal, M, Val(D); ndrange = R * M * ntotal)
    cb_energy_reduce_kernel!(backend, 64)(b_state, cb, obs, ntotal, M, Val(64); ndrange = R * 64)
    return nothing
end

function cb_launch_observable!(
        backend, b_state, cb, obs::WindingSuperfluidFraction{PathIntegralMonteCarlo.GlobalWinding}, ::Val{D}, ::Int,
    ) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    cap = size(cb.next, 1)
    cap > 0 && cb_winding_particle_kernel!(backend)(b_state, cb, cap, Val(D); ndrange = R * cap)
    cb_winding_reduce_kernel!(backend, 64)(b_state, cb, obs, Val(D), Val(64); ndrange = R * 64)
    return nothing
end

function cb_launch_observable!(backend, b_state, cb, obs::WindingNumber, ::Val{D}, ::Int) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    cap = size(cb.next, 1)
    cap > 0 && cb_winding_particle_kernel!(backend)(b_state, cb, cap, Val(D); ndrange = R * cap)
    cb_winding_reduce_kernel!(backend, 64)(b_state, cb, obs, Val(D), Val(64); ndrange = R * 64)
    return nothing
end

function cb_launch_observable!(backend, b_state, cb, obs::CentroidVirialEnergy, ::Val{D}, p::Int) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    if !cb.is_primitive || obs.window != 0
        observe_kernel!(backend)(b_state, obs, p; ndrange = R)
        return nothing
    end
    M = b_state.setup.M
    ntotal = size(cb.head, 1)
    cb_cv_unwrap_kernel!(backend)(b_state, cb, obs; ndrange = R)
    cb_cv_cell_kernel!(backend, 64)(b_state, cb, obs, ntotal, M, Val(D), Val(64); ndrange = R * M * ntotal)
    cb_cv_reduce_kernel!(backend, 64)(b_state, cb, obs, ntotal, M, Val(64); ndrange = R * 64)
    return nothing
end

function cb_launch_observable!(backend, b_state, cb, obs::PairCorrelation, ::Val{D}, p::Int) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    if !cb.is_primitive
        observe_kernel!(backend)(b_state, obs, p; ndrange = R)
        return nothing
    end
    M = b_state.setup.M
    ntotal = size(cb.head, 1)
    gr_tiles = cb.gr_tiles
    k_span, full_box = PathIntegralMonteCarlo.cb_gr_span(obs.rmax, PathIntegralMonteCarlo.box_side(b_state.setup.cell), cb.ncells)
    cb_gr_tile_kernel!(backend, 64)(
        b_state, cb, obs, ntotal, M, gr_tiles, k_span, full_box, Val(D), Val(64), Val(64);
        ndrange = R * M * gr_tiles * 64,
    )
    cb_gr_reduce_kernel!(backend, 64)(b_state, cb, obs, M * gr_tiles, Val(D), Val(64); ndrange = R * 64)
    return nothing
end

function cb_launch_observable!(backend, b_state, cb, obs::DensityITCF, ::Val{D}, p::Int) where {D}
    R = PathIntegralMonteCarlo.nchains(b_state)
    if !cb.is_primitive
        observe_kernel!(backend)(b_state, obs, p; ndrange = R)
        return nothing
    end
    cap = size(cb.next, 1)
    M = b_state.setup.M
    V = size(obs.vectors, 2)
    rows = length(obs.multiplicity)
    lags = M ÷ 2 + 1
    if cap > 0
        cb_itcf_rho_kernel!(backend, 64)(b_state, obs, M, V, Val(D), Val(64); ndrange = R * M * V * 64)
        cb_itcf_corr_kernel!(backend, 64)(b_state, obs, M, V, rows, lags, Val(64); ndrange = R * lags * 64)
    end
    cb_itcf_finish_kernel!(backend)(b_state, obs; ndrange = R)
    return nothing
end

# Any other observable in the observe kernel, with the observer stream of its position `p` (`sample!`).
function cb_launch_observable!(backend, b_state, cb, obs, ::Val{D}, p::Int) where {D}
    observe_kernel!(backend)(b_state, obs, p; ndrange = PathIntegralMonteCarlo.nchains(b_state))
    return nothing
end

# the copies of an observable that is not measured in a kernel are observed on the host (`cb_observe!`)
cb_launch_observable!(backend, b_state, cb, ::PathIntegralMonteCarlo.ChainCopies, ::Val{D}, ::Int) where {D} = nothing

cb_launch_observables!(backend, b_state, cb, ::Tuple{}, ::Val{D}, ::Int) where {D} = nothing
function cb_launch_observables!(backend, b_state, cb, observables::Tuple, ::Val{D}, p::Int) where {D}
    cb_launch_observable!(backend, b_state, cb, first(observables), Val(D), p)
    return cb_launch_observables!(backend, b_state, cb, Base.tail(observables), Val(D), p + 1)
end

# The observables at a sample time: those measured in a kernel by their kernels, and then the copies of the others
# (`ChainCopies`) on the host, once the device has finished and the batch has been copied to the host. Whenever any
# non-parallel observable (including `ChainCopies`) is present, `cb_launch_sync_caches!` has already synced
# every chain's `radius`, `cells`, `pairs`, and `force_cache` on the device.
function cb_observe!(backend, b_state, cb, observables::Tuple, ::Val{D}) where {D}
    cb_launch_observables!(backend, b_state, cb, observables, Val(D), 1)
    finish_observation!(backend, b_state, observables, false)
    return nothing
end

function cb_wl_mode_flags(backend::Backend, wl_mode)
    synchronize(backend)
    modes = wl_mode isa Array ? wl_mode : adapt(Array, wl_mode)
    any_par = false
    any_fb = false
    # bounds: eachindex(modes)
    @inbounds for i in eachindex(modes)
        m = modes[i]
        any_par |= (m == 1)
        any_fb |= (m == 0)
    end
    return (any_par, any_fb)
end

function cb_sweep_step_backend!(
        executor::CheckerboardEx{<:Backend}, b::Chains, b_state::Chains,
        cb::PathIntegralMonteCarlo.CheckerboardState,
        sw::Int, key::NTuple{2, UInt32}, every::Int, tune::Bool, observe::Bool,
        need_energy::Bool, need_sys_cells::Bool, need_slice_cells_obs::Bool, ::Val{D},
    ) where {D}
    backend = executor.backend
    R = PathIntegralMonteCarlo.nchains(b)
    M = b.setup.M
    L = PathIntegralMonteCarlo.box_side(b.setup.cell)
    cap = size(cb.next, 1)
    nc = cb.ncells
    ntotal = size(cb.head, 1)
    ncolors = cb.ncolors
    ncells_color = cb.ncells_color
    coupled = cb.coupled
    need_pruned = cb.need_pruned
    need_pairs = !isempty(b.arrays.pairs)
    has_worm = PathIntegralMonteCarlo.has_worm_moves(b.moves)
    wcum = has_worm ? PathIntegralMonteCarlo.cumulative_weights(PathIntegralMonteCarlo.worm_subtuple(b.moves)) : ()
    wsteps = has_worm ? PathIntegralMonteCarlo.cb_worm_steps(cap) : 0
    ngroups = PathIntegralMonteCarlo.cb_slice_group_count(M)

    draw_shifts! = cb_draw_shifts_kernel!(backend)
    assign_slice! = cb_assign_slice_cells_kernel!(backend)
    link_slice! = cb_link_slice_cells_kernel!(backend)
    build_forces! = cb_build_slice_forces_kernel!(backend)
    bead_color! = cb_bead_color_kernel!(backend)
    refresh_radii! = cb_refresh_radii_kernel!(backend)
    max_rad! = cb_max_radius_kernel!(backend)
    assign_wl! = cb_assign_wl_cells_kernel!(backend)
    link_wl! = cb_link_wl_cells_kernel!(backend)
    wl_color! = cb_wl_color_kernel!(backend)
    wl_fallback! = cb_wl_fallback_kernel!(backend)
    tune_step! = cb_tune_step_kernel!(backend, 64)
    perm_color! = cb_permute_color_kernel!(backend)
    worm! = cb_worm_kernel!(backend)

    stream = PathIntegralMonteCarlo.SweepStream(key, sw)
    draw_shifts!(cb.shifts, stream, PathIntegralMonteCarlo.CB_SHIFT_BEAD_TAG, L; ndrange = R)
    cap > 0 && assign_slice!(b_state, cb, cap, M, Val(D); ndrange = R * M * cap)
    fill!(cb.head, Int32(0))
    link_slice!(b_state, cb, M; ndrange = R * M)
    coupled && build_forces!(b_state, cb, ntotal, M, Val(D); ndrange = R * M * ntotal)
    rev = iseven(sw)
    for g in 1:ngroups
        glen = PathIntegralMonteCarlo.cb_slice_group_len(M, g)
        for ci in 0:(ncolors - 1)
            col = rev ? (ncolors - 1 - ci) : ci
            bead_color!(b_state, cb, g, glen, col, stream, Val(D); ndrange = R * glen * ncells_color)
        end
    end
    if executor.worldline_sweeps > 0
        tune_wl = tune && PathIntegralMonteCarlo.cb_wl_tunable(PathIntegralMonteCarlo.find_wl_move(b.moves))
        cap > 0 && refresh_radii!(b_state, cap; ndrange = R * cap)
        max_rad!(b_state, cb; ndrange = R)
        any_par, any_fb = cb_wl_mode_flags(backend, cb.wl_mode)
        if any_par
            for wpass in 1:executor.worldline_sweeps
                draw_shifts!(cb.shifts, stream, (wpass % UInt32) | PathIntegralMonteCarlo.CB_SHIFT_WL_MASK, L; ndrange = R)
                cap > 0 && assign_wl!(b_state, cb, cap, Val(D); ndrange = R * cap)
                link_wl!(b_state, cb, L, Val(D); ndrange = R)
                for ci in 0:(ncolors - 1)
                    col = rev ? (ncolors - 1 - ci) : ci
                    wl_color!(
                        b_state, cb, col, stream, wpass, tune_wl, Val(D);
                        ndrange = R * ncells_color,
                    )
                end
            end
        end
        if any_fb
            cb_launch_sync_caches!(backend, b_state, need_pruned, need_pairs, coupled, R)
            wl_fallback!(b_state, cb, executor.worldline_sweeps, tune_wl; ndrange = R)
        end
        if tune_wl
            tune_step!(cb, ncells_color, L, nc, Val(64); ndrange = R * 64)
        end
    end
    if executor.permute_sweeps > 0
        pm = cb.permute_m
        for ppass in 1:executor.permute_sweeps
            draw_shifts!(cb.shifts, stream, (ppass % UInt32) | PathIntegralMonteCarlo.CB_SHIFT_PERM_MASK, L; ndrange = R)
            cap > 0 && assign_slice!(b_state, cb, cap, M, Val(D); ndrange = R * M * cap)
            fill!(cb.head, Int32(0))
            link_slice!(b_state, cb, M; ndrange = R * M)
            coupled && ppass == 1 && executor.worldline_sweeps > 0 && build_forces!(b_state, cb, ntotal, M, Val(D); ndrange = R * M * ntotal)
            for ci in 0:(ncolors - 1)
                col = rev ? (ncolors - 1 - ci) : ci
                perm_color!(b_state, cb, col, pm, stream, ppass, Val(D); ndrange = R * ncells_color)
            end
        end
    end
    if has_worm
        cb_launch_sync_caches!(backend, b_state, need_pruned, need_pairs, coupled, R)
        worm!(b_state, wcum, wsteps, tune; ndrange = R)
    end
    if observe && sw % every == 0
        moved_after_cells = (executor.permute_sweeps == 0 && executor.worldline_sweeps > 0) || has_worm
        if moved_after_cells && need_slice_cells_obs
            cap > 0 && assign_slice!(b_state, cb, cap, M, Val(D); ndrange = R * M * cap)
            fill!(cb.head, Int32(0))
            link_slice!(b_state, cb, M; ndrange = R * M)
            coupled && need_energy && build_forces!(b_state, cb, ntotal, M, Val(D); ndrange = R * M * ntotal)
        end
        if need_sys_cells
            cb_launch_sync_caches!(backend, b_state, need_pruned, need_pairs, coupled, R)
        end
        cb_observe!(backend, b_state, cb, b.observables, Val(D))
    end
    return nothing
end

function sweep_checkerboard_backend!(
        executor::CheckerboardEx{<:Backend}, b::Chains, cb::PathIntegralMonteCarlo.CheckerboardState,
        steps::Int, every::Int, tune::Bool, observe::Bool, ::Val{D},
    ) where {D}
    backend = executor.backend
    key = PathIntegralMonteCarlo.split64(b.key)
    b_state = PathIntegralMonteCarlo.without_observables(b)
    is_prim = cb.is_primitive
    need_energy = observe && any(o -> o isa ThermodynamicEnergy, b.observables)
    need_sys_cells = observe && any(o -> !PathIntegralMonteCarlo.is_checkerboard_parallel(o, is_prim), b.observables)
    need_slice_cells_obs = observe && any(o -> PathIntegralMonteCarlo.uses_slice_cells(o, is_prim), b.observables)
    for sw in 1:steps
        cb_sweep_step_backend!(
            executor, b, b_state, cb, sw, key, every, tune, observe,
            need_energy, need_sys_cells, need_slice_cells_obs, Val(D),
        )
    end
    synchronize(backend)
    return nothing
end

function PathIntegralMonteCarlo.sweep_checkerboard!(
        executor::CheckerboardEx{<:Backend}, b::Chains, cb::PathIntegralMonteCarlo.CheckerboardState,
        steps::Int, every::Int, tune::Bool, observe::Bool,
    )
    D = b.setup.dim
    if D == 2
        sweep_checkerboard_backend!(executor, b, cb, steps, every, tune, observe, Val(2))
    elseif D == 3
        sweep_checkerboard_backend!(executor, b, cb, steps, every, tune, observe, Val(3))
    else
        sweep_checkerboard_backend!(executor, b, cb, steps, every, tune, observe, Val(1))
    end
    return nothing
end

function tempering_checkerboard_backend!(
        executor::CheckerboardEx{<:Backend}, b::Chains, cb::PathIntegralMonteCarlo.CheckerboardState,
        ts::PathIntegralMonteCarlo.TemperingState,
        steps::Int, every::Int, swap_every::Int, tune::Bool, observe::Bool, parity::Int, ::Val{D},
    ) where {D}
    backend = executor.backend
    key = PathIntegralMonteCarlo.split64(b.key)
    b_state = PathIntegralMonteCarlo.without_observables(b)
    is_prim = cb.is_primitive
    coupled = cb.coupled
    need_pruned = cb.need_pruned
    need_pairs = !isempty(b.arrays.pairs)
    need_energy = observe && any(o -> o isa ThermodynamicEnergy, b.observables)
    need_sys_cells = observe && any(o -> !PathIntegralMonteCarlo.is_checkerboard_parallel(o, is_prim), b.observables)
    need_slice_cells_obs = observe && any(o -> PathIntegralMonteCarlo.uses_slice_cells(o, is_prim), b.observables)
    swap! = deo_swap_kernel!(backend)
    R = PathIntegralMonteCarlo.nchains(b)
    for sw in 1:steps
        cb_sweep_step_backend!(
            executor, b, b_state, cb, sw, key, every, tune, observe,
            need_energy, need_sys_cells, need_slice_cells_obs, Val(D),
        )
        if sw % swap_every == 0
            npairs = PathIntegralMonteCarlo.deo_pair_count(ts.K, parity)
            if npairs > 0
                cb_launch_sync_caches!(backend, b_state, need_pruned, need_pairs, coupled, R)
                swap!(b_state, ts, parity, npairs; ndrange = ts.L * npairs)
            end
            parity = 1 - parity
        end
    end
    synchronize(backend)
    return parity
end

function PathIntegralMonteCarlo.tempering_checkerboard_loop!(
        executor::CheckerboardEx{<:Backend}, b::Chains, cb::PathIntegralMonteCarlo.CheckerboardState,
        ts::PathIntegralMonteCarlo.TemperingState,
        steps::Int, every::Int, swap_every::Int, tune::Bool, observe::Bool, parity::Int,
    )
    D = b.setup.dim
    if D == 2
        return tempering_checkerboard_backend!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(2))
    elseif D == 3
        return tempering_checkerboard_backend!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(3))
    end
    return tempering_checkerboard_backend!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(1))
end

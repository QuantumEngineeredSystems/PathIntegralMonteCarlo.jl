# Read-only pair-pruning queries over worldline bounds and the linked cell list.
# Worldline bounds (`refresh_bounds!`), `apart`, and `CellList` state mutations and invariants
# are owned by `system.jl`.

"""
Bound on the change of the torus distance between two beads that one common shift of at most
`step` per coordinate moves. `wrap(x + δ, L)` with |x| ≤ L/2 and |δ| ≤ step rounds each
coordinate by at most 1.5 units in the last place of L + step: half a unit for x + δ, half for
the period L k it subtracts (|L k| ≤ L + step, and the difference is then exact), half for
the period it may add back. The separation of two shifted beads changes by at most 3√dim of
them. The bound holds for every step `Displace` accepts, also before `tune!` clamps it to L/2.
"""
shift_rounding(s::System, step::Float64) = 4 * sqrt(s.dim) * eps(s.L + step)

"""Largest torus distance from `centre` to the first `m + 1` columns of `window`."""
window_radius(s::System, centre::AbstractVector{Float64}, m::Int, window::AbstractMatrix{Float64}) =
    max_distance(view(window, :, 1:(m + 1)), centre, s.L)

# The windows a move marks: one (a regrown gap, or the links a worm removes), an old and a
# new one (Reshape, Swap), or two of each (Permute). A system that does not prune keeps the
# identity list and sets its length to N. The radius is computed after that check, so such a
# system does not measure its windows.
function mark_near!(s::System, centre::AbstractVector{Float64}, m::Int, a::AbstractMatrix{Float64})
    pruned(s) || return mark_all!(s)
    return mark_within!(s, centre, window_radius(s, centre, m, a))
end
function mark_near!(s::System, centre::AbstractVector{Float64}, m::Int, a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64})
    pruned(s) || return mark_all!(s)
    return mark_within!(s, centre, max(window_radius(s, centre, m, a), window_radius(s, centre, m, b)))
end
function mark_near!(
        s::System, centre::AbstractVector{Float64}, m::Int,
        a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}, c::AbstractMatrix{Float64}, d::AbstractMatrix{Float64},
    )
    pruned(s) || return mark_all!(s)
    R = max(window_radius(s, centre, m, a), window_radius(s, centre, m, b), window_radius(s, centre, m, c), window_radius(s, centre, m, d))
    return mark_within!(s, centre, R)
end

"""Every particle is near: `work.near` holds the identity when pairs are not pruned."""
function mark_all!(s::System)
    s.work.nnear[] = nparticles(s)
    return nothing
end

"""
List in `s.work.near`, in ascending order, the particles that may interact with a window of
beads that lies within distance `R` of `centre`, old and new positions included. Every pair
action that a move reads or writes for a particle outside the list is an exact zero, so the
moves sum over the list and `commit_pairs!` writes it alone: the sums keep the order and the
nonzero terms of a scan over all particles, and are bit-identical to it.
"""
function mark_within!(s::System, centre::AbstractVector{Float64}, R::Float64)
    N = nparticles(s)
    if N == 0
        s.work.nnear[] = 0
        return nothing
    end
    if cells_active(s)
        cl = s.cells
        nc = cl.ncells
        D = R + interaction_range(s.interaction) * (1 + 1.0e-9) + cl.max_radius[]
        if D * cl.inv_cell < nc / 2
            k = floor(Int, D * cl.inv_cell * (1 + 1.0e-9)) + 1
            span = 2k + 1
            if span < nc && 4 * span^s.dim <= length(cl.head)
                return mark_within_cells!(s, centre, R, k)
            end
        end
    end
    jc = centre_slice(s)
    rr_buf = s.work.pair_rr
    slice_squared_distances!(rr_buf, centre, s.r, jc, s.L, N, s.dim)
    n = 0
    # bounds: q ∈ 1:N, rr_buf filled over 1:N, and n ≤ q, System shape invariant
    @inbounds for q in 1:N
        gap = sqrt(rr_buf[q]) - R - s.radius[q]
        beyond_range(s, gap) && continue
        n += 1
        s.work.near[n] = q
    end
    s.work.nnear[] = n
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Read-only cell-list queries over worldline centre beads (1 to 3 dimensions).

@inline function insertion_sort!(a::AbstractVector{Int}, n::Int)
    checkbounds(a, 1:n)
    @inbounds for i in 2:n # bounds: checkbounds above
        key = a[i]
        j = i - 1
        while j >= 1 && a[j] > key
            a[j + 1] = a[j]
            j -= 1
        end
        a[j + 1] = key
    end
    return nothing
end

@inline function visit_cell!(
        s::System, idx::Int, centre::AbstractVector{Float64}, R::Float64, jc::Int, invL::Float64, n::Int, ::Val{D},
    ) where {D}
    cl = s.cells
    near = s.work.near
    L = s.L
    # bounds: idx ∈ 1:ncells^dim (from wrap_cell), every particle q in the cell list lies in
    # 1:N ⊆ 1:capacity, centre has D entries, and each present particle appears in at most one cell so n ≤ N
    @inbounds begin
        q = cl.head[idx]
        if D == 3
            cx, cy, cz = centre[1], centre[2], centre[3]
            while q != 0
                dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                dy = min_image_inv(cy - s.r[2, jc, q], L, invL)
                dz = min_image_inv(cz - s.r[3, jc, q], L, invL)
                gap = sqrt((dx * dx + dy * dy) + dz * dz) - R - s.radius[q]
                if !beyond_range(s, gap)
                    n += 1
                    near[n] = q
                end
                q = cl.next[q]
            end
        elseif D == 2
            cx, cy = centre[1], centre[2]
            while q != 0
                dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                dy = min_image_inv(cy - s.r[2, jc, q], L, invL)
                gap = sqrt(dx * dx + dy * dy) - R - s.radius[q]
                if !beyond_range(s, gap)
                    n += 1
                    near[n] = q
                end
                q = cl.next[q]
            end
        else
            cx = centre[1]
            while q != 0
                dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                gap = abs(dx) - R - s.radius[q]
                if !beyond_range(s, gap)
                    n += 1
                    near[n] = q
                end
                q = cl.next[q]
            end
        end
    end
    return n
end

@inline function fold_neighbor_cells(
        f::F, s::System, centre::AbstractVector{Float64}, k::Int, init,
    ) where {F}
    cl = s.cells
    nc, inv_c, halfL = cl.ncells, cl.inv_cell, s.L / 2
    acc = init
    checkbounds(centre, 1:s.dim)
    # bounds: centre has s.dim entries by checkbounds above, s.dim ∈ 1:3 when cells_active(s),
    # and wrap_cell keeps every cell coordinate in 0:(nc - 1) since 2k + 1 < nc
    @inbounds if s.dim == 1
        cx0 = cell_coord(centre[1], halfL, inv_c, nc)
        for dx in -k:k
            wx = wrap_cell(cx0 + dx, nc)
            acc = f(acc, wx + 1, Val(1))
        end
    elseif s.dim == 2
        cx0 = cell_coord(centre[1], halfL, inv_c, nc)
        cy0 = cell_coord(centre[2], halfL, inv_c, nc)
        for dy in -k:k
            wy = wrap_cell(cy0 + dy, nc)
            base = nc * wy + 1
            for dx in -k:k
                wx = wrap_cell(cx0 + dx, nc)
                acc = f(acc, wx + base, Val(2))
            end
        end
    else
        cx0 = cell_coord(centre[1], halfL, inv_c, nc)
        cy0 = cell_coord(centre[2], halfL, inv_c, nc)
        cz0 = cell_coord(centre[3], halfL, inv_c, nc)
        for dz in -k:k
            wz = wrap_cell(cz0 + dz, nc)
            for dy in -k:k
                wy = wrap_cell(cy0 + dy, nc)
                base = nc * (wy + nc * wz) + 1
                for dx in -k:k
                    wx = wrap_cell(cx0 + dx, nc)
                    acc = f(acc, wx + base, Val(3))
                end
            end
        end
    end
    return acc
end

function mark_within_cells!(s::System, centre::AbstractVector{Float64}, R::Float64, k::Int)
    jc, invL = centre_slice(s), inv(s.L)
    n = fold_neighbor_cells(s, centre, k, 0) do acc, idx, valD
        visit_cell!(s, idx, centre, R, jc, invL, acc, valD)
    end
    n > 1 && insertion_sort!(s.work.near, n)
    s.work.nnear[] = n
    return nothing
end

@inline function visit_pair_cell!(
        s::System, idx::Int, p::Int, centre::AbstractVector{Float64}, R_pad::Float64, jc::Int, invL::Float64, n::Int, ::Val{D},
    ) where {D}
    cl = s.cells
    near = s.work.near
    L = s.L
    # bounds: idx ∈ 1:ncells^dim (from wrap_cell), every particle q in the cell list lies in
    # 1:N ⊆ 1:capacity, centre has D entries, and each present particle appears in at most one cell so n ≤ N
    @inbounds begin
        q = cl.head[idx]
        if D == 3
            cx, cy, cz = centre[1], centre[2], centre[3]
            while q != 0
                if q > p
                    dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                    dy = min_image_inv(cy - s.r[2, jc, q], L, invL)
                    dz = min_image_inv(cz - s.r[3, jc, q], L, invL)
                    if sqrt((dx * dx + dy * dy) + dz * dz) <= R_pad + s.radius[q]
                        n += 1
                        near[n] = q
                    end
                end
                q = cl.next[q]
            end
        elseif D == 2
            cx, cy = centre[1], centre[2]
            while q != 0
                if q > p
                    dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                    dy = min_image_inv(cy - s.r[2, jc, q], L, invL)
                    if sqrt(dx * dx + dy * dy) <= R_pad + s.radius[q]
                        n += 1
                        near[n] = q
                    end
                end
                q = cl.next[q]
            end
        else
            cx = centre[1]
            while q != 0
                if q > p
                    dx = min_image_inv(cx - s.r[1, jc, q], L, invL)
                    if abs(dx) <= R_pad + s.radius[q]
                        n += 1
                        near[n] = q
                    end
                end
                q = cl.next[q]
            end
        end
    end
    return n
end

"""
Collect into `s.work.near[1:n]` every particle `q > p` whose worldline can have a bead within
torus distance `rmax` of a bead of particle `p` on any slice, returning `n`.
"""
function collect_pairs_within_cells!(s::System, p::Int, rmax::Float64, k::Int)
    jc, invL = centre_slice(s), inv(s.L)
    centre = view(s.r, :, jc, p)
    R_pad = rmax * (1 + 1.0e-9) + @inbounds(s.radius[p]) # bounds: p ∈ 1:N
    return fold_neighbor_cells(s, centre, k, 0) do acc, idx, valD
        visit_pair_cell!(s, idx, p, centre, R_pad, jc, invL, acc, valD)
    end
end

# ---------------------------------------------------------------------------------------------
# Partner selection of Swap and Permute within a cutoff (ADR 0100, ADR 0122).

# Default cutoff radius in units of σ = √(2λt) for the partner selection of Swap and Permute:
# at 6σ the free propagator exp(-r²/(4λt)) = exp(-18) ≈ 1.5e-8.
const DEFAULT_PARTNER_CUTOFF = 6.0

@inline partner_cutoff(s::System, t::Float64, cutoff::Float64) = cutoff * sqrt(2 * s.λ * t)

@inline function visit_partner_cell!(
        s::System, idx::Int, origin::AbstractVector{Float64}, slice_α::Int, wrap_slice::Bool,
        t::Float64, R_sq::Float64, skip1::Int, skip2::Int, n::Int,
    )
    cl = s.cells
    partner = s.work.cycle
    logw = s.work.logweights
    # bounds: idx ∈ 1:ncells^dim (from wrap_cell), every particle q in the cell list lies in
    # 1:N ⊆ 1:capacity, slice_α ∈ 1:M, and each present particle appears in at most one cell so
    # n ≤ N (with n0 = 0 skipping at most 1 particle, or n0 = 1 skipping 2 particles)
    @inbounds begin
        q = cl.head[idx]
        while q != 0
            k = wrap_slice ? s.prev[q] : q
            if k != skip1 && k != skip2
                xα = view(s.r, :, slice_α, q)
                if squared_distance(origin, xα, s.L) <= R_sq
                    n += 1
                    partner[n] = k
                    logw[n] = free_log_propagator(s, origin, xα, t)
                end
            end
            q = cl.next[q]
        end
    end
    return n
end

"""
Collect into `s.work.cycle[(n0 + 1):n]` and `s.work.logweights[(n0 + 1):n]` every particle
`k ∉ {skip1, skip2}` whose bead `α_k = chain_end(s, k, jm)` lies within torus distance `R_partner`
of `origin`, returning the new count `n`. The set is defined by `squared_distance` alone, so it
is the same whichever way it is found: through the linked cell list when the cells are active
and the conservative neighborhood covers at most 25% of the grid, and by a scan of the slice
otherwise, in which a vectorised pass with a relative slack of 1e-9 selects the beads that
`squared_distance` then decides.
"""
function collect_partner_candidates!(
        s::System, origin::AbstractVector{Float64}, jm::Int, t::Float64, R_partner::Float64,
        skip1::Int, skip2::Int, n0::Int,
    )
    wrap_slice = jm > s.M
    slice_α = wrap_slice ? jm - s.M : jm
    R_sq = R_partner * R_partner
    checkbounds(origin, 1:s.dim)
    checkbounds(s.r, :, slice_α, :)
    if cells_active(s)
        cl = s.cells
        nc, inv_c = cl.ncells, cl.inv_cell
        D = R_partner * (1 + 1.0e-9) + cl.max_radius[]
        k = D * inv_c < nc / 2 ? floor(Int, D * inv_c * (1 + 1.0e-9)) + 1 : nc
        span = 2k + 1
        if span < nc && 4 * span^s.dim <= length(cl.head)
            return fold_neighbor_cells(s, origin, k, n0) do acc, idx, _
                visit_partner_cell!(s, idx, origin, slice_α, wrap_slice, t, R_sq, skip1, skip2, acc)
            end
        end
    end
    N = nparticles(s)
    n = n0
    partner, logw, rr = s.work.cycle, s.work.logweights, s.work.pair_rr
    slice_squared_distances!(rr, origin, s.r, slice_α, s.L, N, s.dim)
    R_slack = R_sq * (1 + 1.0e-9)
    # bounds: q ∈ 1:N ⊆ 1:capacity with rr filled over 1:N, slice_α checked above, and n ≤ N
    @inbounds for q in 1:N
        rr[q] <= R_slack || continue
        cand = wrap_slice ? s.prev[q] : q
        (cand == skip1 || cand == skip2) && continue
        xα = view(s.r, :, slice_α, q)
        squared_distance(origin, xα, s.L) <= R_sq || continue
        n += 1
        partner[n] = cand
        logw[n] = free_log_propagator(s, origin, xα, t)
    end
    return n
end

"""
The partners of `Permute` around the bead `x1` of particle n₁ (ADR 0122, docs/derivations.md
§6.1): every particle k whose end bead `E_k = chain_end(s, k, jm)` lies within `R_partner` of
`x1`, in `s.work.cycle[1:n]`, with ln w(n₁, k) = ln ρ₀(x1, E_k; t) + ln ρ₀(x_k(j0), E1; t) in
`s.work.logweights[1:n]`. Returns `n`.
"""
function collect_permute_candidates!(
        s::System, x1::AbstractVector{Float64}, E1::AbstractVector{Float64}, j0::Int, jm::Int,
        t::Float64, R_partner::Float64,
    )
    checkbounds(s.r, :, j0, :)
    n = collect_partner_candidates!(s, x1, jm, t, R_partner, 0, 0, 0)
    partner, logw = s.work.cycle, s.work.logweights
    # bounds: the call above wrote partner[1:n] and logw[1:n] with labels in 1:N ⊆ 1:capacity, and
    # j0 is checked at entry
    @inbounds for i in 1:n
        logw[i] += free_log_propagator(s, view(s.r, :, j0, partner[i]), E1, t)
    end
    return n
end

"""
The weights of the reverse `Permute` over the same partners `s.work.cycle[1:n]`: after the
exchange the chain n₁ ends at `E2` and the chain n₂ at `E1`, so that
ln w′(n₁, k) = ln ρ₀(x1, E′_k; t) + ln ρ₀(x_k(j0), E2; t) goes to `s.work.logweights[1:n]`.
"""
function permute_reverse_weights!(
        s::System, x1::AbstractVector{Float64}, E1::AbstractVector{Float64}, E2::AbstractVector{Float64},
        n1::Int, n2::Int, j0::Int, jm::Int, t::Float64, n::Int,
    )
    partner, logw = s.work.cycle, s.work.logweights
    for i in 1:n
        k = partner[i]
        Ek = k == n1 ? E2 : (k == n2 ? E1 : chain_end(s, k, jm))
        logw[i] = free_log_propagator(s, x1, Ek, t) + free_log_propagator(s, view(s.r, :, j0, k), E2, t)
    end
    return nothing
end

"""
Fold `f(acc, p, q)` over all unordered particle pairs `1 ≤ p < q ≤ nparticles(s)` whose
worldlines may interact, using the linked cell list when active and `apart` pruning otherwise.
"""
@inline function fold_interacting_pairs(f::F, s::System, init) where {F}
    interacting(s.interaction) || return init
    acc = init
    n = nparticles(s)
    if cells_active(s)
        jc = centre_slice(s)
        near = s.work.near
        # bounds: p ∈ 1:n ≤ capacity and near[1:nnear[]] ⊆ 1:n under the System shape invariant
        @inbounds for p in 1:(n - 1)
            mark_within!(s, view(s.r, :, jc, p), s.radius[p])
            for k in 1:s.work.nnear[]
                q = near[k]
                q > p || continue
                acc = f(acc, p, q)
            end
        end
    else
        # bounds: p, q ∈ 1:n ≤ capacity under the System shape invariant
        @inbounds for p in 1:(n - 1), q in (p + 1):n
            apart(s, p, q, 0.0) && continue
            acc = f(acc, p, q)
        end
    end
    return acc
end

@inline function foreach_interacting_pair(f::F, s::System) where {F}
    fold_interacting_pairs(s, nothing) do _, p, q
        f(p, q)
        nothing
    end
    return nothing
end

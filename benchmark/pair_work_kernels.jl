# EXPERIMENT (ADR 0137, issue #325): candidate kernels for the pair action of the moves, outside the
# hot path of the package. The experiment replaces package methods in its own process by
# versions with a runtime switch `MODE` (0 = a verbatim copy of the package method), so that the
# variants alternate inside one process on the same recorded proposals. It reads package
# internals, so it is not part of the benchmark suite.
#
#   julia --project=benchmark benchmark/pair_work_kernels.jl <helium|contact|gauss_trap> <N> state=<file> [nprop=200] [reps=5] [attempts=3000]
#
# MODE 0 reference · 1 compact (list the links of a neighbour with both ends in the table, evaluate only those;
# the same nonzero terms in the same order, bit-identical) · 2 simd (table interpolation with the four angular
# nodes as one 4-wide accumulator, rounding differences only) · 3 compact + simd.
#
# Parts: A, the pair part of `Displace` on recorded proposals (µs per proposal, value deviation from MODE 0);
# B, the end-to-end `Displace` attempts of the chain under MODE 0 and 1, with a checksum of the positions
# (bit-identical chains give the same checksum); C, the accuracy and sparsity of the pair terms (lever d).
# Lines: `result<TAB>workload<TAB>N<TAB>key<TAB>value`.
using PathIntegralMonteCarlo
using Random

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

const MODE = Ref(0)
const SRC = dirname(pathof(PathIntegralMonteCarlo))

# ---- the replaced methods (He-4 class: exact table propagator, dim 3; others fall through to MODE 0) ----

struct KB
    v::Vector{Vector{Float64}}   # sxn syn szn rrn sxo syo szo rro
    idx::Vector{Int}
end
KB() = KB([zeros(512) for _ in 1:8], zeros(Int, 512))
const KB0 = KB()

@eval P begin
    # MODE 0 copy of pair_action(::PairPotentialPropagator), verbatim
    @inline function pair_action_reference(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
        g = U.grid
        inside_core(g, rr, rr′) && return -Inf
        U.dim == 1 && g.a > 0 && rr + rr′ < dd && return -Inf
        beyond_table(g, rr, rr′) && return 0.0
        r, r′ = sqrt(rr), sqrt(rr′)
        v = interpolate_link(U.action, U, r, r′, rr, rr′, dd)
        g.a > 0 || return v
        return v + wall_log_weight((r - g.a) * (r′ - g.a) / g.σ)
    end

    # the four angular nodes of the cubic stencil as one 4-wide accumulator
    @inline function interpolate_link_simd(table::AbstractArray{Float64, 3}, U::PairPotentialPropagator, r::Float64, r′::Float64, rr, rr′, dd)
        n = size(table, 2)
        i, wi = cubic_stencil((r - U.grid.a) / U.grid.Δr, n)
        j, wj = cubic_stencil((r′ - U.grid.a) / U.grid.Δr, n)
        k, wk, nk = angle_stencil(U, r, r′, rr, rr′, dd)
        checkbounds(table, k, i, j)
        checkbounds(table, k + 3, i + 3, j + 3)
        a1 = a2 = a3 = a4 = 0.0
        @inbounds for b in 1:4, c in 1:4 # bounds: the two corners checked above span the stencil
            wbc = wi[c] * wj[b]
            a1 += wbc * table[k, i + c - 1, j + b - 1]
            a2 += wbc * table[k + 1, i + c - 1, j + b - 1]
            a3 += wbc * table[k + 2, i + c - 1, j + b - 1]
            a4 += wbc * table[k + 3, i + c - 1, j + b - 1]
        end
        return ((wk[1] * a1 + wk[2] * a2) + (wk[3] * a3 + wk[4] * a4))
    end

    function pair_action(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
        (Main.MODE[] & 2 == 0 || U.dim == 1) && return pair_action_reference(U, rr, rr′, dd, τ, λ)
        g = U.grid
        inside_core(g, rr, rr′) && return -Inf
        beyond_table(g, rr, rr′) && return 0.0
        r, r′ = sqrt(rr), sqrt(rr′)
        v = interpolate_link_simd(U.action, U, r, r′, rr, rr′, dd)
        g.a > 0 || return v
        return v + wall_log_weight((r - g.a) * (r′ - g.a) / g.σ)
    end

    # MODE 0 copy of the package method, verbatim
    @inline function displace_links_reference!(
            s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
            open::Bool, logratio::Float64, ::Val{D},
        ) where {D}
        w = s.work
        rr_buf = w.pair_rr
        sx, sy, sz = w.pair_sep
        u_new = w.pair_mutual
        M, L = s.M, s.L
        U = s.interaction
        worldline_separations!(sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, L, M, D)
        @inbounds for j in 1:(M - 1)
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            present || continue
            rr, rr′, dd = worldline_link_geometry(U, sx, sy, sz, rr_buf, w.moved_cycle, c, b, cb, j, L, Val(D))
            u = slice_pair_action(s, rr, rr′, dd, j)
            u == -Inf && return -Inf
            u_new[j] = u
        end
        worldline_separations!(sx, sy, sz, rr_buf, s.r, p, s.r, q, L, M, D)
        @inbounds for j in 1:(M - 1)
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            present || continue
            rr, rr′, dd = worldline_link_geometry(U, sx, sy, sz, rr_buf, s.r, p, s.r, q, j, L, Val(D))
            u_old = slice_pair_action(s, rr, rr′, dd, j)
            logratio += u_new[j] - u_old
        end
        return logratio
    end

    # compact: the links with both ends in the table (or one in the core) of the new and the old
    # worldline, merged in ascending order; the others are exact zeros in both and add nothing
    @inline function displace_links_compact!(
            s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
            logratio::Float64, kb, ::Val{D},
        ) where {D}
        w = s.work
        M, L = s.M, s.L
        U = s.interaction
        g = U.grid
        sxn, syn, szn, rrn, sxo, syo, szo, rro = kb.v
        idx = kb.idx
        worldline_separations!(sxn, syn, szn, rrn, w.moved_cycle, c, b, cb, L, M, D)
        skip_old = Main.MODE[] & 8 != 0  # timing only: the old side is free, as if cached (the chain is then another one)
        skip_old || worldline_separations!(sxo, syo, szo, rro, s.r, p, s.r, q, L, M, D)
        skip_old && fill!(rro, Inf)
        R2, a2 = g.rmax2, g.a2
        nact = 0
        @inbounds for j in 1:(M - 1) # bounds: BUFS and IDX have 512 ≥ M entries (checked by the caller)
            n1, n2, o1, o2 = rrn[j], rrn[j + 1], rro[j], rro[j + 1]
            act = (((n1 <= R2) & (n2 <= R2)) | (n1 < a2) | (n2 < a2)) | (((o1 <= R2) & (o2 <= R2)) | (o1 < a2) | (o2 < a2))
            idx[nact + 1] = j
            nact += act
        end
        @inbounds idx[512] = nact
        @inbounds for t in 1:nact # bounds: idx[1:nact] ⊆ 1:M-1
            j = idx[t]
            rr, rr′, dd = worldline_link_geometry(U, sxn, syn, szn, rrn, w.moved_cycle, c, b, cb, j, L, Val(D))
            u = slice_pair_action(s, rr, rr′, dd, j)
            u == -Inf && return -Inf
            if skip_old
                logratio += u
                continue
            end
            rr, rr′, dd = worldline_link_geometry(U, sxo, syo, szo, rro, s.r, p, s.r, q, j, L, Val(D))
            u_old = slice_pair_action(s, rr, rr′, dd, j)
            logratio += u - u_old
        end
        return logratio
    end

    @inline function displace_worldline_links_uncached_dim!(
            s::System, b::AbstractArray{Float64, 3}, c::Int, cb::Int, p::Int, q::Int,
            open::Bool, logratio::Float64, ::Val{D},
        ) where {D}
        if Main.MODE[] & 1 == 1 && !open && s.interaction isa Union{PairPotentialPropagator, ContactPropagator} && s.M <= 512
            return displace_links_compact!(s, b, c, cb, p, q, logratio, Main.KB0, Val(D))
        end
        return displace_links_reference!(s, b, c, cb, p, q, open, logratio, Val(D))
    end
end


# ---- Reshape and Permute: the same skip of exact zeros in the scalar loops of `pair_sum_trial!` and
# `cached_pair_sum`, patched into a copy of the package source text (MODE & 4) -------------------------

skip_term(U::Union{P.PairPotentialPropagator, P.ContactPropagator}, rr::Float64, rr′::Float64) =
    (rr > U.grid.rmax2 || rr′ > U.grid.rmax2) && !(rr < U.grid.a2 || rr′ < U.grid.a2)
skip_term(U, rr::Float64, rr′::Float64) = false

# MODE & 16: `mark_within!` reads cells whenever the visited box is narrower than the grid (`span < ncells`),
# without the condition 4 span^dim <= ncells^dim that sends a wide query to the scan of all worldlines
function patch_query!()
    src = read(joinpath(SRC, "pruning.jl"), String)
    for name in ("mark_within!", "collect_partner_candidates!")
        a = findfirst("function $name(", src)
        b = findnext("\nend\n", src, first(a))
        text = src[first(a):last(b)]
        old = "span < nc && 4 * span^s.dim <= length(cl.occupancy)"
        occursin(old, text) || error("condition not found in $name")
        Core.eval(P, Meta.parse(replace(text, old => "span < nc && (Main.MODE[] & 16 != 0 || 4 * span^s.dim <= length(cl.occupancy))")))
    end
    return nothing
end

function patch_scalar_loops!()
    src = read(joinpath(SRC, "moves.jl"), String)
    for name in ("pair_sum_trial!", "cached_pair_sum")
        a = findfirst("function $name(", src)
        b = findnext("\nend\n", src, first(a))
        text = src[first(a):last(b)]
        anchor = "                rr, rr′, dd = rr_buf[k], rr′_buf[k], dd_buf[k]\n"
        occursin(anchor, text) || error("anchor not found in $name")
        text = replace(text, anchor => anchor * "                Main.MODE[] & 4 != 0 && !" * (name == "pair_sum_trial!" ? "cached" : "false") * " && Main.skip_term(U, rr, rr′) && continue\n")
        name == "cached_pair_sum" && (text = replace(text, "    total = 0.0\n" => "    Main.MODE[] & 8 != 0 && return 0.0\n    total = 0.0\n"; count = 1))
        Core.eval(P, Meta.parse(text))
    end
    return nothing
end

# ---- proposals ---------------------------------------------------------------------------------

struct Proposal
    p::Int
    shift::Vector{Float64}
end

function draw_proposals(s, step, n, seed)
    rng = Xoshiro(seed)
    return [Proposal(rand(rng, 1:nparticles(s)), step .* (2 .* rand(rng, s.dim) .- 1)) for _ in 1:n]
end

# the preamble of attempt!(::Displace): the cycle of p and its shifted beads in `moved_cycle`
function load!(s, pr::Proposal)
    w = s.work
    ncycle = P.collect_cycle!(w, s, pr.p, true)
    copyto!(w.shift, pr.shift)
    @inbounds for c in 1:ncycle, j in 1:s.M
        q = w.cycle[c]
        for d in 1:s.dim
            w.moved_cycle[d, j, c] = P.wrap(s.r[d, j, q] + w.shift[d], s.L)
        end
    end
    return ncycle
end
unload!(s, ncycle) = P.clear_cycle!(s.work, ncycle)
shift_norm(pr) = sqrt(sum(abs2, pr.shift))

# neighbours of one cycle member as attempt! lists them: the query, then `apart` and the cycle
function neighbours!(out::Vector{Int}, s, c, δ)
    w = s.work
    p = w.cycle[c]
    P.mark_within!(s, view(s.r, :, P.centre_slice(s), p), nextfloat(s.radius[p] + δ))
    empty!(out)
    for k in 1:w.nnear[]
        q = w.near[k]
        (w.incycle[q] || P.apart(s, p, q, δ)) && continue
        push!(out, q)
    end
    return out
end

function pairpart(s, ncycle, δ, nb)
    w = s.work
    total = 0.0
    for c in 1:ncycle
        p = w.cycle[c]
        c′ = c == ncycle ? 1 : c + 1
        neighbours!(nb, s, c, δ)
        for q in nb
            total = P.displace_pair_uncached!(s, s.r, c, c′, q, s.next[q], p, q, false, total)
        end
    end
    return total
end

function query_only(s, ncycle, δ)
    w = s.work
    n = 0
    for c in 1:ncycle
        p = w.cycle[c]
        P.mark_within!(s, view(s.r, :, P.centre_slice(s), p), nextfloat(s.radius[p] + δ))
        n += w.nnear[]
    end
    return n
end

# ---- part C: the size of the terms ------------------------------------------------------------

# per neighbour: Σ_j |u_new,j| + |u_old,j|, the number of links in the table, and the number of links with |u| above `tol`·(Σ|u| of the proposal)
function term_statistics(s, props, nb)
    w = s.work
    M, L = s.M, s.L
    U = s.interaction
    mags = Float64[]          # per neighbour magnitude, pooled over proposals, each divided by its proposal's total
    nlink_table = 0
    nlink_beyond = 0
    nlink_total = 0
    abs_u_all = Float64[]
    per_prop_nn = Int[]
    per_prop_cover = Dict(1.0e-3 => Int[], 1.0e-6 => Int[], 1.0e-9 => Int[], 1.0e-12 => Int[])
    for pr in props
        nc = load!(s, pr)
        δ = shift_norm(pr)
        mp = Float64[]
        for c in 1:nc
            p = w.cycle[c]
            neighbours!(nb, s, c, δ)
            for q in nb
                m = 0.0
                for (a, ca, cb_, aa, pa, qa) in ((w.moved_cycle, c, q, s.r, p, q),)
                    for side in 1:2
                        A, cA, B, cB = side == 1 ? (w.moved_cycle, c, s.r, q) : (s.r, p, s.r, q)
                        for j in 1:(M - 1)
                            rr = P.squared_distance(view(A, :, j, cA), view(B, :, j, cB), L)
                            rr′ = P.squared_distance(view(A, :, j + 1, cA), view(B, :, j + 1, cB), L)
                            nlink_total += 1
                            if rr > U.grid.rmax2 || rr′ > U.grid.rmax2
                                nlink_beyond += 1
                                continue
                            end
                            nlink_table += 1
                            rr_, rr′_, dd = P.link_geometry(U, view(A, :, j, cA), view(A, :, j + 1, cA), view(B, :, j, cB), view(B, :, j + 1, cB), P.NoShift(), L)
                            u = P.pair_action(U, rr_, rr′_, dd, s.τ, s.λ)
                            m += abs(u)
                            push!(abs_u_all, abs(u))
                        end
                    end
                end
                push!(mp, m)
            end
        end
        unload!(s, nc)
        tot = sum(mp)
        sort!(mp; rev = true)
        push!(per_prop_nn, length(mp))
        cs = cumsum(mp) ./ max(tot, floor(1.0e-300))
        for (tol, v) in per_prop_cover
            # the number of neighbours needed to hold (1 - tol) of the total magnitude
            push!(v, something(findfirst(>=(1 - tol), cs), length(mp)))
        end
    end
    return (; nlink_table, nlink_beyond, nlink_total, per_prop_nn, per_prop_cover, abs_u_all)
end


# ---- part D: delayed acceptance (two-stage Metropolis) statistics -------------------------------------
# A surrogate pi~ is any positive function of the configuration. With a symmetric proposal the
# two-stage rule  a1 = min(1, pi~(y)/pi~(x)),  a2 = min(1, [pi(y) pi~(x)] / [pi(x) pi~(y)])  keeps pi
# invariant, and the acceptance is a1 a2 = min(1, e^{Δs}) min(1, e^{Δ - Δs}), with Δ the log ratio of the
# move and Δs that of the surrogate. Two surrogates of the pair part of Displace are measured on the
# recorded proposals: the links whose longer end lies within a fraction f of the table radius (a
# state function: the others are replaced by zero), and every m-th link j ≡ 0 mod m times m.
function da_statistics(s, props, nb, fracs, subs)
    w = s.work
    M, L = s.M, s.L
    U = s.interaction
    R = sqrt(U.grid.rmax2)
    np = length(props)
    Δ = zeros(np); Δrc = zeros(np, length(fracs)); Δsl = zeros(np, length(subs))
    n1 = zeros(np, length(fracs)); nall = zeros(np); nnb = zeros(Int, np)
    for (i, pr) in enumerate(props)
        nc = load!(s, pr)
        δ = shift_norm(pr)
        for c in 1:nc
            p = w.cycle[c]
            c′ = c == nc ? 1 : c + 1
            neighbours!(nb, s, c, δ)
            for q in nb
                nnb[i] += 1
                for j in 1:M
                    jn, cn = j < M ? (j + 1, c) : (1, c′)
                    A, A′ = view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, jn, cn)
                    Ao = view(s.r, :, j, p)
                    Ao′ = j < M ? view(s.r, :, j + 1, p) : view(s.r, :, 1, s.next[p])
                    B = view(s.r, :, j, q)
                    B′ = j < M ? view(s.r, :, j + 1, q) : view(s.r, :, 1, s.next[q])
                    rn = max(P.squared_distance(A, B, L), P.squared_distance(A′, B′, L))
                    ro = max(P.squared_distance(Ao, B, L), P.squared_distance(Ao′, B′, L))
                    (rn > U.grid.rmax2 && ro > U.grid.rmax2) && continue
                    un = rn > U.grid.rmax2 ? 0.0 : P.pair_link(s, A, A′, B, B′, j)
                    uo = ro > U.grid.rmax2 ? 0.0 : P.pair_link(s, Ao, Ao′, B, B′, j)
                    rn, ro = sqrt(rn), sqrt(ro)
                    Δ[i] += un - uo
                    nall[i] += (rn <= R) + (ro <= R)
                    for (k, f) in enumerate(fracs)
                        un_k = rn <= f * R ? un : 0.0
                        uo_k = ro <= f * R ? uo : 0.0
                        Δrc[i, k] += un_k - uo_k
                        n1[i, k] += (rn <= f * R) + (ro <= f * R)
                    end
                    for (k, m) in enumerate(subs)
                        j % m == 0 && (Δsl[i, k] += m * (un - uo))
                    end
                end
            end
        end
        unload!(s, nc)
    end
    return (; Δ, Δrc, Δsl, n1, nall, nnb)
end

acc(Δ) = Δ >= 0 ? 1.0 : exp(Δ)
function da_report(workload, N, name, Δ, Δs, share1)
    a_full = sum(acc, Δ) / length(Δ)
    a1 = [acc(x) for x in Δs]
    a2 = [acc(d - x) for (d, x) in zip(Δ, Δs)]
    a_da = sum(a1 .* a2) / length(Δ)
    pass1 = sum(a1) / length(Δ)
    emit(workload, N, "da_$(name)", "acc_full=$(round(a_full; digits = 4)) acc_da=$(round(a_da; digits = 4)) stage1_pass=$(round(pass1; digits = 4)) stage1_link_share=$(round(share1; digits = 4))")
    return (a_full, a_da, pass1)
end

# cost per neighbour of the compact kernel: a + b * (number of listed links), fitted on neighbours of the first proposals
function fit_cost(s, props, nb)
    w = s.work
    xs, ys = Float64[], Float64[]
    MODE[] = 1
    for pr in props
        nc = load!(s, pr)
        δ = shift_norm(pr)
        for c in 1:nc
            p = w.cycle[c]
            neighbours!(nb, s, c, δ)
            for q in nb
                t = Inf
                for _ in 1:5
                    t0 = time_ns()
                    for _ in 1:4
                        compact_dim(s, c, q, p, KB0)
                    end
                    t = min(t, (time_ns() - t0) / 4)
                end
                push!(xs, KB0.idx[512]); push!(ys, t)
            end
        end
        unload!(s, nc)
    end
    X = [ones(length(xs)) xs]
    coef = X \ ys
    return coef[1], coef[2], length(xs), sum(xs) / length(xs), count(==(0), xs) / length(xs), count(<=(2), xs) / length(xs), sum(ys) / length(ys)
end

# ---- part E: the pair part of one attempt over T tasks ----------------------------------------------

compact_dim(s, c, q, p, kb) =
    s.dim == 3 ? P.displace_links_compact!(s, s.r, c, q, p, q, 0.0, kb, Val(3)) :
    s.dim == 2 ? P.displace_links_compact!(s, s.r, c, q, p, q, 0.0, kb, Val(2)) :
    P.displace_links_compact!(s, s.r, c, q, p, q, 0.0, kb, Val(1))

function item_total(s, c, c′, q, p, kb)
    w = s.work
    M = s.M
    t = compact_dim(s, c, q, p, kb)
    p′, q′ = s.next[p], s.next[q]
    u = P.pair_link(s, view(w.moved_cycle, :, M, c), view(w.moved_cycle, :, 1, c′), view(s.r, :, M, q), view(s.r, :, 1, q′), M)
    uo = P.pair_link(s, view(s.r, :, M, p), view(s.r, :, 1, p′), view(s.r, :, M, q), view(s.r, :, 1, q′), M)
    return t + (u - uo)
end

function pairpart_tasks(s, items, kbs, T)
    n = length(items)
    parts = zeros(T)
    if T == 1
        for (c, c′, q, p) in items
            parts[1] += item_total(s, c, c′, q, p, kbs[1])
        end
    else
        tasks = map(1:T) do t
            Threads.@spawn begin
                acc = 0.0
                for k in t:T:n
                    c, c′, q, p = items[k]
                    acc += item_total(s, c, c′, q, p, kbs[t])
                end
                acc
            end
        end
        for t in 1:T
            parts[t] = fetch(tasks[t])
        end
    end
    return sum(parts)
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    nprop, reps, attempts = parse(Int, get(kv, "nprop", "200")), parse(Int, get(kv, "reps", "5")), parse(Int, get(kv, "attempts", "3000"))
    s = build(workload, N)
    moves = canonical_moves(s)
    restore() = open(io -> read_state!(io, s, moves), kv["state"])
    restore()
    step = move_size(moves[1])
    emit(workload, N, "displace_step", step)
    props = draw_proposals(s, step, nprop, 11)
    nb = Int[]
    parts = get(kv, "parts", Threads.nthreads() > 1 ? "E" : "ABCD")
    if occursin("E", parts)
        MODE[] = 1
        kbs = [KB() for _ in 1:Threads.nthreads()]
        items = Vector{NTuple{4, Int}}[]
        for pr in props
            nc0 = load!(s, pr)
            δ = shift_norm(pr)
            it = NTuple{4, Int}[]
            for c in 1:nc0
                p = s.work.cycle[c]
                neighbours!(nb, s, c, δ)
                for q in nb
                    push!(it, (c, c == nc0 ? 1 : c + 1, q, p))
                end
            end
            push!(items, it)
            # the moved cycle must stay loaded while it is evaluated: evaluate here, once per T
            for T in unique(filter(<=(Threads.nthreads()), (1, 2, 4, 8)))
                Base.invokelatest(pairpart_tasks, s, it, kbs, T)  # warm
            end
            unload!(s, nc0)
        end
        for T in unique(filter(<=(Threads.nthreads()), (1, 2, 4, 8)))
            best = Inf
            for _ in 1:reps
                tot = 0.0
                for (i, pr) in enumerate(props)
                    nc0 = load!(s, pr)
                    t0 = time_ns()
                    Base.invokelatest(pairpart_tasks, s, items[i], kbs, T)
                    tot += (time_ns() - t0) / 1.0e3
                    unload!(s, nc0)
                end
                best = min(best, tot / nprop)
            end
            emit(workload, N, "threads_$(T)_us_per_proposal_pair_part_compact", best)
        end
        emit(workload, N, "nthreads", Threads.nthreads())
        return nothing
    end
    nc = Int[]; nlist = Int[]; nkept = Int[]
    for pr in props
        n = load!(s, pr)
        δ = shift_norm(pr)
        push!(nc, n)
        push!(nlist, query_only(s, n, δ))
        k = 0
        for c in 1:n
            k += length(neighbours!(nb, s, c, δ))
        end
        push!(nkept, k)
        unload!(s, n)
    end
    emit(workload, N, "cycle_length_mean", sum(nc) / nprop)
    emit(workload, N, "listed_by_query_per_member", sum(nlist) / sum(nc))
    emit(workload, N, "kept_after_apart_per_member", sum(nkept) / sum(nc))

    # ---- part A: pair part of Displace on recorded proposals, per mode
    values = Dict{Int, Vector{Float64}}()
    times = Dict{Int, Float64}()
    function run_pairpart!(mode, out)
        MODE[] = mode
        for (i, pr) in enumerate(props)
            n = load!(s, pr)
            out[i] = pairpart(s, n, shift_norm(pr), nb)
            unload!(s, n)
        end
    end
    function time_stage(f)
        t = Inf
        for _ in 1:reps
            t = min(t, timed(f))
        end
        return 1.0e6 * t / nprop
    end
    for mode in 0:3
        values[mode] = zeros(nprop)
        Base.invokelatest(run_pairpart!, mode, values[mode])
    end
    t_load = time_stage(() -> for pr in props
        n = load!(s, pr)
        unload!(s, n)
    end)
    t_query = time_stage(() -> for pr in props
        n = load!(s, pr)
        query_only(s, n, shift_norm(pr))
        unload!(s, n)
    end) - t_load
    emit(workload, N, "us_query", t_query)
    # alternate the modes inside the reps
    best = Dict(m => Inf for m in 0:3)
    scratch = zeros(nprop)
    for rep in 1:reps, mode in (0, 1, 2, 3, 0, 3)
        t = timed(() -> Base.invokelatest(run_pairpart!, mode, scratch))
        best[mode] = min(best[mode], 1.0e6 * t / nprop)
    end
    for mode in 0:3
        dev = maximum(abs.(values[mode] .- values[0]) ./ max.(abs.(values[0]), 1.0e-300))
        emit(workload, N, "pairpart_mode$(mode)_us_per_proposal_incl_query_and_load", best[mode])
        emit(workload, N, "pairpart_mode$(mode)_max_rel_dev", dev)
        emit(workload, N, "pairpart_mode$(mode)_bit_identical", values[mode] == values[0])
    end
    emit(workload, N, "pairpart_reference_us_net_of_query_and_load", best[0] - t_query - t_load)

    # ---- part B: end-to-end Displace attempts under MODE 0 and MODE 1, from the same state
    for (label, mode) in (("0", 0), ("1", 1), ("0b", 0), ("1b", 1))
        restore()
        MODE[] = mode
        Base.invokelatest(measure!, s, (moves[1],), (); steps = 20)
        restore()
        t = Base.invokelatest(() -> timed(() -> measure!(s, (moves[1],), (); steps = attempts)))
        emit(workload, N, "displace_attempt_mode$(label)_us", 1.0e6 * t / attempts)
        emit(workload, N, "displace_attempt_mode$(label)_checksum", sum(s.r))
    end
    MODE[] = 0

    # ---- part B2: end-to-end per move, MODE 0 against MODE 5 (compact Displace and the skip in Reshape and Permute)
    Base.invokelatest(patch_scalar_loops!)
    Base.invokelatest(patch_query!)
    for (mi, m) in enumerate(moves)
        name = string(nameof(typeof(m)))
        for (label, mode) in (("0", 0), ("5", 5), ("13", 13), ("21", 21), ("0b", 0), ("5b", 5), ("13b", 13), ("21b", 21))
            restore()
            MODE[] = mode
            Base.invokelatest(measure!, s, (m,), (); steps = 20)
            restore()
            na = name == "Displace" ? attempts : 5attempts
            t = Base.invokelatest(() -> timed(() -> measure!(s, (m,), (); steps = na)))
            emit(workload, N, "e2e_$(name)_mode$(label)_us_per_attempt", 1.0e6 * t / na)
            emit(workload, N, "e2e_$(name)_mode$(label)_checksum", sum(s.r))
        end
    end
    MODE[] = 0

    # ---- part D: delayed acceptance, cost model
    restore()
    nd = min(nprop, 100)
    fr = [0.5, 0.6, 0.7, 0.8, 0.9]; sb = [2, 4, 8]
    MODE[] = 0
    da = Base.invokelatest(da_statistics, s, props[1:nd], nb, fr, sb)
    a, b, nfit, mean_act, f0, f2, tmean = Base.invokelatest(fit_cost, s, props[1:min(nd, 30)], nb)
    emit(workload, N, "compact_cost_ns_per_neighbour_fixed", a)
    emit(workload, N, "compact_cost_ns_per_listed_link", b)
    emit(workload, N, "compact_cost_fit_neighbours", nfit)
    emit(workload, N, "compact_listed_links_per_neighbour_mean", mean_act)
    emit(workload, N, "compact_neighbours_with_no_listed_link_fraction", f0)
    emit(workload, N, "compact_neighbours_with_at_most_2_listed_links_fraction", f2)
    emit(workload, N, "compact_ns_per_neighbour_mean", tmean)
    emit(workload, N, "da_mean_neighbours_per_proposal", sum(da.nnb) / nd)
    emit(workload, N, "da_mean_active_link_ends_per_proposal", sum(da.nall) / nd)
    nbt = sum(da.nnb); nl = sum(da.nall)
    for (k, f) in enumerate(fr)
        share = sum(da.n1[:, k]) / max(nl, 1)
        a_full, a_da, pass1 = da_report(workload, N, "radius_$(f)", da.Δ[1:nd], da.Δrc[:, k], share)
        # cost relative to the compact kernel: fixed part always, links of stage 1 always, the rest after a pass
        cost = (a * nbt + b * (share * nl) + pass1 * b * ((1 - share) * nl)) / (a * nbt + b * nl)
        emit(workload, N, "da_radius_$(f)_cost_relative_to_compact_per_attempt", cost)
        emit(workload, N, "da_radius_$(f)_efficiency_relative_to_compact", (a_da / a_full) / cost)
    end
    for (k, m) in enumerate(sb)
        a_full, a_da, pass1 = da_report(workload, N, "slices_$(m)", da.Δ[1:nd], da.Δsl[:, k], 1 / m)
        # stage 1 evaluates the 1/m of the links, the geometry of all neighbours is needed in both stages (cached)
        cost = (a * nbt + b * (nl / m) + pass1 * b * (nl * (1 - 1 / m))) / (a * nbt + b * nl)
        emit(workload, N, "da_slices_$(m)_cost_relative_to_compact_per_attempt", cost)
        emit(workload, N, "da_slices_$(m)_efficiency_relative_to_compact", (a_da / a_full) / cost)
    end

    # ---- part C: sparsity of the terms (lever d)
    restore()
    st = term_statistics(s, props[1:min(nprop, 40)], nb)
    emit(workload, N, "links_total_per_proposal", st.nlink_total / min(nprop, 40))
    emit(workload, N, "links_in_table_fraction", st.nlink_table / st.nlink_total)
    sort!(st.abs_u_all)
    n = length(st.abs_u_all)
    total = sum(st.abs_u_all)
    cum = cumsum(st.abs_u_all)
    for tol in (1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12)
        # the share of links (smallest first) whose summed magnitude is below tol of the total
        k = searchsortedlast(cum, tol * total)
        emit(workload, N, "links_in_table_negligible_at_$(tol)_fraction", k / max(n, 1))
    end
    for (tol, v) in sort!(collect(st.per_prop_cover); by = first)
        emit(workload, N, "neighbours_needed_for_$(1 - tol)_of_magnitude_mean", sum(v) / length(v))
    end
    emit(workload, N, "neighbours_per_proposal_mean", sum(st.per_prop_nn) / length(st.per_prop_nn))
    return nothing
end

main(ARGS)

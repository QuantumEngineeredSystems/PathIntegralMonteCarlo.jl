# Exact finite-M equal-time one-body density matrix ρ₁^(M)(x, y) and Green's function
# G_M(k, gτ) at coarse M = 4 and M = 8 (docs/derivations.md §52).
#
# Verifies that single-link equal-time closure with Rao-Blackwellized half-weight reweighting
# removes the O(τ) hole-time and full-endpoint-weight bias across Primitive, TakahashiImada,
# and Chin actions, in Canonical and GrandCanonical ensembles, and for both non-interacting
# and interacting two-boson systems (HarmonicInteraction with coupled total forces and
# LiebLinigerInteraction exact pair propagator). Every testset but the last, on the tail
# correction, includes a negative control: the full-endpoint-weight bias is rejected by more than 10σ.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: I, Symmetric, dot, eigvals, tr
using PathIntegralMonteCarlo: AbstractPairPotential, link_geometry, pair_action, pair_gradient, slice_weights, torus_log_propagator
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "worm_references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "region_matrix.jl"))

# ---------------------------------------------------------------------------------------------
# Exact finite-M 1D single-particle density operators (Primitive, TakahashiImada, Chin)
# and the old biased gap-1 full-endpoint-weight operator for negative controls.

function exact_1d_operators(action, V_fn, grad_V_fn, β, M, L, λ; n = 180)
    τ = β / M
    dx = L / n
    cell = Box(Periodic(L); dim = 1)
    x = [-L / 2 + (a - 0.5) * dx for a in 1:n]
    norm = 1 / sqrt(4 * π * λ * τ)
    K = [exp(torus_log_propagator([x[a]], [x[b]], cell, λ, τ)) * norm * dx for a in 1:n, b in 1:n]
    if action isa Primitive
        D = [exp(-τ * V_fn(y)) for y in x]
        sD = sqrt.(D)
        T = (sD .* K) .* sD'
        T_exact = T^M
        # Old biased gap-1 operator: M - 1 links with full endpoint weights D at both ends.
        T_old = (sD .* (T^(M - 1))) .* sD'
        return (; x, dx, T_exact, T_old)
    elseif action isa TakahashiImada
        w = τ^3 * λ / 12
        D = [exp(-τ * V_fn(y) - w * grad_V_fn(y)^2) for y in x]
        sD = sqrt.(D)
        T = (sD .* K) .* sD'
        T_exact = T^M
        T_old = (sD .* (T^(M - 1))) .* sD'
        return (; x, dx, T_exact, T_old)
    elseif action isa Chin
        c1, d1 = slice_weights(action, 1)
        c2, d2 = slice_weights(action, 2)
        D1 = [exp(-τ * c1 * V_fn(y) - d1 * τ^3 * λ * grad_V_fn(y)^2) for y in x]
        D2 = [exp(-τ * c2 * V_fn(y) - d2 * τ^3 * λ * grad_V_fn(y)^2) for y in x]
        sD1, sD2 = sqrt.(D1), sqrt.(D2)
        G_odd = (sD1 .* K) * (D2 .* K) .* sD1'
        T_exact = G_odd^(M ÷ 2)
        # Old biased gap-1 operator averaged over odd and even head slices with full ends.
        G_even = (sD2 .* K) * (D1 .* K) .* sD2'
        odd_h = (D1 .* K) * ((D2 .* K) * (D1 .* K))^(M ÷ 2 - 1) .* D2'
        even_h = (D2 .* K) * ((D1 .* K) * (D2 .* K))^(M ÷ 2 - 1) .* D1'
        T_old = 0.5 .* (odd_h .+ even_h)
        return (; x, dx, T_exact, T_old)
    end
    error("unsupported action $action")
end

function ideal_boson_cell_reference(action, V_fn, grad_V_fn, β, M, L, λ, N, d, nbins; n = 180)
    op = exact_1d_operators(action, V_fn, grad_V_fn, β, M, L, λ; n)
    P1 = region_projector(cell_member(L, nbins), op.x, op.dx, nbins)
    Z1 = [tr(op.T_exact^k) for k in 1:N]
    Z = canonical_partition_functions(k -> Z1[k]^d, N)
    exact_1d(k) = (P1' * (op.T_exact^k) * P1) .* op.dx
    old_1d(k) = (P1' * (op.T_exact^(k - 1) * op.T_old) * P1) .* op.dx
    rho_exact = sum((Z[N - k + 1] / (N * Z[N + 1])) .* reduce(kron, fill(exact_1d(k), d)) for k in 1:N)
    rho_old = sum((Z[N - k + 1] / (N * Z[N + 1])) .* reduce(kron, fill(old_1d(k), d)) for k in 1:N)
    return 0.5 .* (rho_exact .+ rho_exact'), 0.5 .* (rho_old .+ rho_old')
end

function ideal_boson_obdm_1d(action, V_fn, grad_V_fn, β, M, L, λ, N, nbins; n = 180)
    op = exact_1d_operators(action, V_fn, grad_V_fn, β, M, L, λ; n)
    Z1 = [tr(op.T_exact^k) for k in 1:N]
    Z = canonical_partition_functions(k -> Z1[k], N)
    rho = sum((Z[N - k + 1] / (N * Z[N + 1])) .* (op.T_exact^k) for k in 1:N)
    rho_old = sum((Z[N - k + 1] / (N * Z[N + 1])) .* (op.T_exact^(k - 1) * op.T_old) for k in 1:N)
    @assert mod(n, 2 * nbins) == 0
    m = n ÷ (2 * nbins)
    Δ = (L / 2) / nbins
    bin_average(A) = begin
        out = zeros(nbins)
        for a in 1:n, b in 1:n
            d_raw = abs(a - b)
            d = min(d_raw, n - d_raw)
            if d == 0
                out[1] += A[a, b] * op.dx
            elseif d == n ÷ 2
                out[nbins] += A[a, b] * op.dx
            elseif mod(d, m) == 0
                k = d ÷ m
                out[k] += 0.5 * A[a, b] * op.dx
                out[k + 1] += 0.5 * A[a, b] * op.dx
            else
                k = d ÷ m + 1
                out[k] += A[a, b] * op.dx
            end
        end
        return out ./ (2 * Δ)
    end
    return bin_average(rho), bin_average(rho_old)
end

function ideal_boson_greens_t0_1d(action, V_fn, grad_V_fn, β, M, L, λ, N, nmax; n = 180)
    op = exact_1d_operators(action, V_fn, grad_V_fn, β, M, L, λ; n)
    Z1 = [tr(op.T_exact^k) for k in 1:N]
    Z = canonical_partition_functions(k -> Z1[k], N)
    rho = sum((Z[N - k + 1] / Z[N + 1]) .* (op.T_exact^k) for k in 1:N)
    rho_old = sum((Z[N - k + 1] / Z[N + 1]) .* (op.T_exact^(k - 1) * op.T_old) for k in 1:N)
    proj(A) = [
        begin
            c = [cos(2π * m * y / L) for y in op.x]
            s = [sin(2π * m * y / L) for y in op.x]
            (dot(c, A * c) + dot(s, A * s)) * op.dx / L
        end for m in 0:nmax
    ]
    return proj(rho), proj(rho_old)
end

# ---------------------------------------------------------------------------------------------
# Exact finite-M 2-boson 1D transfer matrix (HarmonicInteraction or LiebLinigerInteraction)

# The one- and two-particle link kernels K1 and K2 on the grid x, and the diagonal weights of a slice.
function two_boson_operators(U, V_fn, grad_V_fn, τ, L, λ; n)
    dx = L / n
    cell = Box(Periodic(L); dim = 1)
    x = [-L / 2 + (a - 0.5) * dx for a in 1:n]
    norm = 1 / sqrt(4 * π * λ * τ)
    K1 = [exp(torus_log_propagator([x[a]], [x[b]], cell, λ, τ)) * norm * dx for a in 1:n, b in 1:n]
    N2 = n * n
    idx(a, b) = (b - 1) * n + a
    min_img(r) = r - L * round(r / L)

    # Free or exact-propagator two-particle link kernel.
    K2 = Matrix{Float64}(undef, N2, N2)
    if U isa LiebLinigerInteraction
        zero_shift = [0.0]
        xa_v, xa2_v, xb_v, xb2_v = [0.0], [0.0], [0.0], [0.0]
        for b2 in 1:n, a2 in 1:n
            col = idx(a2, b2)
            xa2_v[1] = x[a2]
            xb2_v[1] = x[b2]
            for b1 in 1:n, a1 in 1:n
                row = idx(a1, b1)
                xa_v[1] = x[a1]
                xb_v[1] = x[b1]
                rr, rr′, dd = link_geometry(U, xa_v, xa2_v, xb_v, xb2_v, zero_shift, cell)
                K2[row, col] = K1[a1, a2] * K1[b1, b2] * exp(pair_action(U, rr, rr′, dd, τ, λ))
            end
        end
    else
        for b2 in 1:n, a2 in 1:n
            col = idx(a2, b2)
            for b1 in 1:n, a1 in 1:n
                K2[idx(a1, b1), col] = K1[a1, a2] * K1[b1, b2]
            end
        end
    end

    # Diagonal two-particle slice weights D_j(x1, x2), with or without the pair potential.
    function slice_diag(c_j, d_j; pair_potential = true)
        D = Vector{Float64}(undef, N2)
        for b in 1:n, a in 1:n
            r12 = min_img(x[a] - x[b])
            v_ext = V_fn(x[a]) + V_fn(x[b])
            if U isa HarmonicInteraction
                v_pair = -(1.0 / τ) * pair_action(U, r12^2, r12^2, 0.0, τ, λ)
                g_pair = pair_gradient(U, r12^2) * r12
                f1 = grad_V_fn(x[a]) + g_pair
                f2 = grad_V_fn(x[b]) - g_pair
                D[idx(a, b)] = exp(-τ * c_j * (v_ext + pair_potential * v_pair) - d_j * τ^3 * λ * (f1^2 + f2^2))
            else
                f1 = grad_V_fn(x[a])
                f2 = grad_V_fn(x[b])
                D[idx(a, b)] = exp(-τ * c_j * v_ext - d_j * τ^3 * λ * (f1^2 + f2^2))
            end
        end
        return D
    end
    # The same for one particle, which feels the external potential alone.
    single_diag(c_j, d_j) = [exp(-τ * c_j * V_fn(y) - d_j * τ^3 * λ * grad_V_fn(y)^2) for y in x]
    return (; x, dx, K1, K2, idx, min_img, slice_diag, single_diag)
end

function two_boson_exact_cells_1d(action, U, V_fn, grad_V_fn, β, M, L, λ, nbins; n = 36)
    @assert mod(n, nbins) == 0
    τ, N2 = β / M, n * n
    (; x, K1, K2, idx, min_img, slice_diag) = two_boson_operators(U, V_fn, grad_V_fn, τ, L, λ; n)

    if action isa Primitive
        D = slice_diag(1.0, 0.0)
        sD = sqrt.(D)
        T = (sD .* K2) .* sD'
        rho2 = T^M
    elseif action isa TakahashiImada
        D = slice_diag(1.0, 1 / 12)
        sD = sqrt.(D)
        T = (sD .* K2) .* sD'
        rho2 = T^M
    elseif action isa Chin
        c1, d1 = slice_weights(action, 1)
        c2, d2 = slice_weights(action, 2)
        D1, D2 = slice_diag(c1, d1), slice_diag(c2, d2)
        sD1 = sqrt.(D1)
        G_odd = (sD1 .* K2) * (D2 .* K2) .* sD1'
        rho2 = G_odd^(M ÷ 2)
    else
        error("unsupported action $action")
    end

    # Symmetrised partition function and exact one-body density matrix ρ₁(a, a') / 2.
    Z2 = 0.0
    for b in 1:n, a in 1:n
        Z2 += rho2[idx(a, b), idx(a, b)] + rho2[idx(a, b), idx(b, a)]
    end
    rho1 = Matrix{Float64}(undef, n, n)
    for a2 in 1:n, a1 in 1:n
        s = 0.0
        for b in 1:n
            s += rho2[idx(a1, b), idx(a2, b)] + rho2[idx(a1, b), idx(b, a2)]
        end
        rho1[a1, a2] = s / Z2
    end
    @assert isapprox(tr(rho1), 1.0; atol = 1.0e-12)

    # Project onto orthonormal indicator cells of width L / nbins.
    m = n ÷ nbins
    P = zeros(n, nbins)
    for c in 1:nbins, j in ((c - 1) * m + 1):(c * m)
        P[j, c] = 1 / sqrt(m)
    end
    rho_cells = P' * rho1 * P
    rho_cells = 0.5 .* (rho_cells .+ rho_cells')

    # Exact old gap-1 full-endpoint-weight cell matrix (particle 1 missing one link, particle 2
    # closed over all M links) for the >10σ negative control.
    half_pair_adj(c_j) = U isa HarmonicInteraction ?
        vec([exp(-0.5 * c_j * pair_action(U, min_img(x[a] - x[b])^2, min_img(x[a] - x[b])^2, 0.0, τ, λ)) for a in 1:n, b in 1:n]) :
        ones(N2)
    function close_particle2_gap1(A)
        rho1_old = zeros(n, n)
        for a2 in 1:n, a1 in 1:n
            s = 0.0
            for b2 in 1:n, b1 in 1:n
                s += K1[b2, b1] * (A[idx(a1, b1), idx(a2, b2)] + A[idx(b1, a1), idx(a2, b2)])
            end
            rho1_old[a1, a2] = s / Z2
        end
        M_old = P' * rho1_old * P
        return 0.5 .* (M_old .+ M_old')
    end
    rho_old_cells = if action isa Primitive || action isa TakahashiImada
        D = action isa Primitive ? slice_diag(1.0, 0.0) : slice_diag(1.0, 1 / 12)
        sD = sqrt.(D)
        T = (sD .* K2) .* sD'
        adj = half_pair_adj(1.0)
        A = (adj .* ((sD .* (T^(M - 1))) .* sD')) .* adj'
        close_particle2_gap1(A)
    else
        c1, d1 = slice_weights(action, 1)
        c2, d2 = slice_weights(action, 2)
        D1, D2 = slice_diag(c1, d1), slice_diag(c2, d2)
        adj1, adj2 = half_pair_adj(c1), half_pair_adj(c2)
        # Odd-head (gap 1 -> 2, chain 2 -> ... -> 1) and even-head (gap 2 -> 3, chain 3 -> ... -> 2).
        odd_h = (adj2 .* ((D2 .* K2) * ((D1 .* K2) * (D2 .* K2))^(M ÷ 2 - 1) .* D1')) .* adj1'
        even_h = (adj1 .* ((D1 .* K2) * ((D2 .* K2) * (D1 .* K2))^(M ÷ 2 - 1) .* D2')) .* adj2'
        0.5 .* (close_particle2_gap1(odd_h) .+ close_particle2_gap1(even_h))
    end

    return rho_cells, rho_old_cells
end

# Exact G(k, gτ) of two bosons for k = 2πm/L, m = 0..nmax, and g = 0..M - 1: one particle over the g
# links of the gap and two over the other M - g, averaged over the slice of the head. At g = 0 the
# cut lies on an odd slice. The second matrix has the full weight D₂ at the two ends for g ≥ 1, in
# place of D₂^{1/2} D₁^{1/2}, for the >10σ negative control.
function two_boson_greens_1d(action, U, V_fn, grad_V_fn, β, M, L, λ, nmax; n = 36)
    τ = β / M
    (; x, K1, K2, idx, slice_diag, single_diag) = two_boson_operators(U, V_fn, grad_V_fn, τ, L, λ; n)
    weights = action isa Chin ? [slice_weights(action, j) for j in 1:2] : [(1.0, 1 / 12)]
    kinds = length(weights)
    kind(j) = mod1(j, kinds)
    D1, D2 = [single_diag(w...) for w in weights], [slice_diag(w...) for w in weights]
    # the step of one link from a slice of each kind, for one and for two particles
    step(D, K) = [(sqrt.(D[j]) .* K) .* sqrt.(D[kind(j + 1)])' for j in 1:kinds]
    T1, T2 = step(D1, K1), step(D2, K2)
    chain(T, j, links) = foldl(*, (T[kind(j + l)] for l in 0:(links - 1)); init = Matrix(1.0I, size(T[1])...))
    # D₂^{1/2} / D₁^{1/2} of a slice, without the pair potential, which belongs to the links
    excess = [vec(sqrt.(reshape(slice_diag(w...; pair_potential = false), n, n) ./ single_diag(w...)')) for w in weights]
    ring = chain(T2, 1, M)
    Z = sum(ring[idx(a, b), idx(a, b)] + ring[idx(a, b), idx(b, a)] for a in 1:n, b in 1:n)
    G, G_full = zeros(nmax + 1, M), zeros(nmax + 1, M)
    for g in 0:(M - 1), h in 1:(g == 0 ? 1 : kinds)
        hole, rest = chain(T1, h, g), chain(T2, h + g, M - g)
        head, tail = excess[h], excess[kind(h + g)]
        for a in 1:n, a2 in 1:n
            s = s_full = 0.0
            for b in 1:n, b2 in 1:n
                w = hole[b, b2] * (rest[idx(a2, b2), idx(a, b)] + rest[idx(a2, b2), idx(b, a)])
                s += w
                s_full += w * (g == 0 ? 1.0 : tail[idx(a2, b2)] * head[idx(a, b)])
            end
            for m in 0:nmax
                phase = 2 * cospi(2m * (x[a] - x[a2]) / L) / (Z * n * (g == 0 ? 1 : kinds))
                G[m + 1, g + 1] += phase * s
                G_full[m + 1, g + 1] += phase * s_full
            end
        end
    end
    return G, G_full
end

# ---------------------------------------------------------------------------------------------
# 1. Non-interacting bosons in a 1D harmonic trap at coarse M = 4 and M = 8

@testset "1D harmonic trap exact equal-time OBDM: $label, M = $M" for (label, action, base) in (
            ("Primitive", Primitive(), 91_000),
            ("TakahashiImada", TakahashiImada(), 92_000),
            ("Chin(α=0.0)", Chin(; α = 0.0), 93_000),
            ("Chin(α=0.3)", Chin(; α = 0.3), 94_000),
        ), M in (4, 8)
    β, L, λ, N, nbins = 2.0, 3.0, 0.5, 2, 6
    mbar = M - 1
    exact_cells, old_cells = ideal_boson_cell_reference(action, y -> y^2 / 2, y -> y, β, M, L, λ, N, 1, nbins)
    exact_nr, old_nr = ideal_boson_obdm_1d(action, y -> y^2 / 2, y -> y, β, M, L, λ, N, nbins)
    exact_G0, old_G0 = ideal_boson_greens_t0_1d(action, y -> y^2 / 2, y -> y, β, M, L, λ, N, 2)

    seed_offset = base + (M == 8 ? 500 : 0)
    nsteps = M == 8 ? 600_000 : 200_000
    rows = replicas(seed_offset .+ (1:16)) do seed
        s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(L); dim = 1), λ, action, seed)
        moves = (OpenClose(mbar; sector_weight = 0.25), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.6))
        thermalise!(s, moves; steps = 20_000)
        R = RegionDensityMatrix(s, moves, Cells(nbins))
        O = OneBodyDensityMatrix(s, moves; nbins)
        G = GreensFunction(s, moves; nmax = 2)
        measure!(s, moves, (R, O, G); steps = nsteps, every = 2)
        rmat = distribution(R).mean
        vcat(upper(rmat), natural_orbital(R).fraction, tr(rmat), distribution(O).mean, distribution(G).mean[:, 1])
    end

    P = length(upper(exact_cells))
    exact_vec = vcat(upper(exact_cells), largest_eigenvalue(exact_cells), tr(exact_cells), exact_nr, exact_G0)
    μ, σ = replica_estimates(rows)
    pulls = (μ .- exact_vec) ./ σ
    # Negative controls: the old gap-1 full-endpoint-weight bias is rejected by >10σ in both
    # the cell density matrix and the equal-time momentum distribution G(k, 0).
    old_cells_pull = maximum(abs.(μ[1:P] .- upper(old_cells)) ./ σ[1:P])
    old_G0_pull = maximum(abs.(μ[(end - 2):end] .- old_G0) ./ σ[(end - 2):end])
    @info "1D trap exact equal-time ($label, M=$M)" max_pull = round(maximum(abs, pulls); digits = 2) old_cells_pull = round(old_cells_pull; digits = 1) old_G0_pull = round(old_G0_pull; digits = 1)
    @test vanishes(rows[:, 1:P], upper(exact_cells))
    @test agrees((μ[P + 1], σ[P + 1]), largest_eigenvalue(exact_cells))
    @test agrees((μ[P + 2], σ[P + 2]), tr(exact_cells))
    @test vanishes(rows[:, (P + 3):(P + 2 + nbins)], exact_nr)
    @test vanishes(rows[:, (end - 2):end], exact_G0)
    @test old_cells_pull > 10.0
    @test old_G0_pull > 10.0
end

# ---------------------------------------------------------------------------------------------
# 2. Non-interacting bosons in a 2D harmonic trap at coarse M = 4

@testset "2D harmonic trap exact equal-time OBDM: $label, M = 4" for (label, action, base) in (
        ("Primitive", Primitive(), 95_000),
        ("Chin(α=0.3)", Chin(; α = 0.3), 95_500),
    )
    β, M, L, λ, N, nbins = 2.0, 4, 3.0, 0.5, 2, 4
    exact_cells, old_cells = ideal_boson_cell_reference(action, y -> y^2 / 2, y -> y, β, M, L, λ, N, 2, nbins; n = 120)
    rows = replicas(base .+ (1:16)) do seed
        s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(L); dim = 2), λ, action, seed)
        moves = (OpenClose(M - 1; sector_weight = 0.25), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.6))
        thermalise!(s, moves; steps = 20_000)
        R = RegionDensityMatrix(s, moves, Cells(nbins))
        measure!(s, moves, (R,); steps = 250_000, every = 2)
        rmat = distribution(R).mean
        vcat(upper(rmat), natural_orbital(R).fraction, tr(rmat))
    end
    P = length(upper(exact_cells))
    μ, σ = replica_estimates(rows)
    old_tr_pull = abs(μ[P + 2] - tr(old_cells)) / σ[P + 2]
    @info "2D trap exact equal-time ($label, M=4)" frac_pull = round((μ[P + 1] - largest_eigenvalue(exact_cells)) / σ[P + 1]; digits = 2) tr_pull = round((μ[P + 2] - tr(exact_cells)) / σ[P + 2]; digits = 2) old_tr_pull = round(old_tr_pull; digits = 1)
    @test vanishes(rows[:, 1:P], upper(exact_cells))
    @test agrees((μ[P + 1], σ[P + 1]), largest_eigenvalue(exact_cells))
    @test agrees((μ[P + 2], σ[P + 2]), tr(exact_cells))
    @test old_tr_pull > 10.0
end

# ---------------------------------------------------------------------------------------------
# 3. Free bosons on 1D and 2D periodic boxes (Canonical & GrandCanonical) at coarse M = 4

@testset "Free bosons equal-time G(k, 0) and n(r) at M = 4, d = $d, $ens_label" for (d, ens_label, ensemble, base) in (
        (1, "Canonical", Canonical(), 96_000),
        (2, "Canonical", Canonical(), 96_300),
        (1, "GrandCanonical", GrandCanonical(0.0; capacity = 4), 96_600),
        (2, "GrandCanonical", GrandCanonical(0.0; capacity = 4), 96_900),
    )
    β, M, L, λ, N, nbins = 1.0, 4, 2.5, 0.5, 3, 8
    mbar = M - 1
    rows = replicas(base .+ (1:16)) do seed
        s = System(NoPotential(); N = ensemble isa Canonical ? N : 1, M, β, cell = Box(Periodic(L); dim = d), λ, ensemble, seed)
        moves = (OpenClose(mbar; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
        thermalise!(s, moves; steps = 20_000)
        G = GreensFunction(s, moves; nmax = 2)
        O = OneBodyDensityMatrix(s, moves; nbins)
        C = CondensateFraction(s, moves)
        measure!(s, moves, (G, O, C); steps = 200_000, every = 2)
        vcat(vec(distribution(G).mean), distribution(O).mean, estimate(C).mean)
    end

    if ensemble isa Canonical
        exact_G = free_greens_function(β, M, L, λ, d, N; mbar, nmax = 2)
        exact_nr = d == 1 ? free_ring_density_matrix(β, M, L, λ, N; nbins, rmax = L / 2) :
            free_torus_density_matrix(β, M, L, λ, N; nbins, rmax = L / 2)
        exact_cf = exact_G[1, 1] / N
    else
        cap = 4
        Z = canonical_partition_functions(k -> free_cycle(k, β, L, λ).z^d, cap)
        P_n = grand_canonical_weights(Z, β, 0.0)
        N_avg = sum(P_n[k + 1] * k for k in 0:cap)
        exact_G = sum(P_n[k + 1] .* free_greens_function(β, M, L, λ, d, k; mbar, nmax = 2) for k in 1:cap)
        exact_nr = sum(
            P_n[k + 1] * k .* (
                d == 1 ? free_ring_density_matrix(β, M, L, λ, k; nbins, rmax = L / 2) :
                    free_torus_density_matrix(β, M, L, λ, k; nbins, rmax = L / 2)
            ) for k in 1:cap
        ) ./ N_avg
        exact_cf = exact_G[1, 1] / N_avg
    end
    exact_vec = vcat(vec(exact_G), exact_nr, exact_cf)
    μ, σ = replica_estimates(rows)
    # Negative control: G(k_1, 0) vs old G(k_1, τ) (row 2, col 1 vs col 2 of exact_G).
    nrows = size(exact_G, 1)
    old_k1_pull = abs(μ[2] - exact_G[2, 2]) / σ[2]
    @info "Free bosons M=4 (d=$d, $ens_label)" max_pull = round(maximum(abs, (μ .- exact_vec) ./ σ); digits = 2) old_k1_pull = round(old_k1_pull; digits = 1)
    @test vanishes(rows, exact_vec)
    @test old_k1_pull > 10.0
end

# ---------------------------------------------------------------------------------------------
# 4. Interacting two-boson 1D systems at finite M = 4 (exact 2-particle transfer matrix)

@testset "Interacting 2-boson 1D exact finite-M OBDM at M = 4: $label" for (label, action, U, β, L, base) in (
        ("HarmonicInteraction + Primitive", Primitive(), HarmonicInteraction(1.5), 2.0, 3.0, 97_000),
        ("HarmonicInteraction + TakahashiImada", TakahashiImada(), HarmonicInteraction(1.5), 2.0, 3.0, 97_300),
        ("HarmonicInteraction + Chin(α=0.3)", Chin(; α = 0.3), HarmonicInteraction(1.5), 2.0, 3.0, 97_600),
        ("LiebLinigerInteraction + Primitive", Primitive(), LiebLinigerInteraction(2.0), 1.6, 6.0, 98_000),
        ("LiebLinigerInteraction + Chin(α=0.3)", Chin(; α = 0.3), LiebLinigerInteraction(2.0), 1.6, 6.0, 98_300),
    )
    M, λ, N, nbins = 4, 0.5, 2, 6
    n_grid = U isa LiebLinigerInteraction ? 48 : 36
    exact_cells, old_cells = two_boson_exact_cells_1d(action, U, y -> y^2 / 2, y -> y, β, M, L, λ, nbins; n = n_grid)
    rows = replicas(base .+ (1:16)) do seed
        s = System(HarmonicTrap(1.0), U; N, M, β, cell = Box(Periodic(L); dim = 1), λ, action, seed)
        moves = (OpenClose(M - 1; sector_weight = 0.25), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.6))
        thermalise!(s, moves; steps = 25_000)
        R = RegionDensityMatrix(s, moves, Cells(nbins))
        measure!(s, moves, (R,); steps = 250_000, every = 2)
        rmat = distribution(R).mean
        vcat(upper(rmat), natural_orbital(R).fraction, tr(rmat))
    end
    P = length(upper(exact_cells))
    μ, σ = replica_estimates(rows)
    old_tr_pull = abs(μ[P + 2] - tr(old_cells)) / σ[P + 2]
    @info "2-boson interacting ($label)" frac_pull = round((μ[P + 1] - largest_eigenvalue(exact_cells)) / σ[P + 1]; digits = 2) tr_pull = round((μ[P + 2] - tr(exact_cells)) / σ[P + 2]; digits = 2) old_tr_pull = round(old_tr_pull; digits = 1)
    @test vanishes(rows[:, 1:P], upper(exact_cells))
    @test agrees((μ[P + 1], σ[P + 1]), largest_eigenvalue(exact_cells))
    @test agrees((μ[P + 2], σ[P + 2]), tr(exact_cells))
    @test old_tr_pull > 10.0
end

# ---------------------------------------------------------------------------------------------
# 5. G(k, gτ) of two bosons with coupled total forces at every lag. The time step is large, so that
# the force of the trap on the particle that stays, in D₁^{1/2}, is of the order of the rest.

@testset "Interacting 2-boson 1D exact G(k, gτ): $label, M = $M" for (label, action, M, base) in (
        ("TakahashiImada", TakahashiImada(), 4, 98_800),
        ("TakahashiImada", TakahashiImada(), 5, 98_900),
        ("Chin(α=0.3)", Chin(; α = 0.3), 4, 99_000),
    )
    τ, k, L, λ, N, nmax = 0.8, 2.0, 4.0, 0.5, 2, 2
    β, U = M * τ, HarmonicInteraction(1.5)
    exact, full = two_boson_greens_1d(action, U, y -> k * y^2 / 2, y -> k * y, β, M, L, λ, nmax; n = 48)
    rows = replicas(base .+ (1:16)) do seed
        s = System(HarmonicTrap(k), U; N, M, β, cell = Box(Periodic(L); dim = 1), λ, action, seed)
        moves = (OpenClose(M - 1; sector_weight = 0.25), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.6))
        thermalise!(s, moves; steps = 25_000)
        G = GreensFunction(s, moves; nmax)
        measure!(s, moves, (G,); steps = 250_000, every = 2)
        vec(distribution(G).mean)
    end
    μ, σ = replica_estimates(rows)
    lags = (nmax + 2):length(μ)     # g ≥ 1
    full_pull = maximum(abs.(μ .- vec(full))[lags] ./ σ[lags])
    @info "2-boson G(k, gτ) ($label, M=$M)" max_pull = round(maximum(abs, (μ .- vec(exact)) ./ σ); digits = 2) full_pull = round(full_pull; digits = 1)
    @test vanishes(rows, vec(exact))
    @test full_pull > 10.0
end

# ---------------------------------------------------------------------------------------------
# 6. A tail correction in a rectangular box: the pair potential vanishes inside its range, so the
# bosons are free and the tail is a constant energy u per pair. The equal-time values are those of
# free bosons, and G(k, gτ) gains e^{gτ(N - 1)u} from the pairs that the removed particle leaves.

struct OutsideRange <: AbstractPairPotential
    strength::Float64
    range::Float64
end
PathIntegralMonteCarlo.pair_potential(V::OutsideRange, r::Float64) = r < V.range ? 0.0 : V.strength / r^4

@testset "Tail correction in a rectangular box: exact G(k, gτ) and condensate fraction" begin
    β, M, λ, N, nmax = 1.0, 4, 0.5, 3, 1
    τ, sides, V = β / M, (2.5, 3.5), OutsideRange(4.0, 1.2)
    u = π * V.strength / V.range^2 / prod(sides)
    Z = canonical_partition_functions(k -> prod(L -> free_cycle(k, β, L, λ).z, sides), N)
    momenta = [2π .* (nx / sides[1], ny / sides[2]) for ny in (-nmax):nmax for nx in (-nmax):nmax]
    occupation(k) = sum(exp(-λ * sum(abs2, k) * n * β) * Z[N - n + 1] for n in 1:N) / Z[N + 1]
    exact_G = [occupation(k) * exp(λ * sum(abs2, k) * g * τ + g * τ * (N - 1) * u) for k in momenta, g in 0:(M - 1)]
    exact = vcat(vec(exact_G), occupation((0.0, 0.0)) / N)
    rows = replicas(98_600 .+ (1:16)) do seed
        s = System(
            NoPotential(), PrimitivePairInteraction(V; rmax = V.range, cutoff = CutoffMode.TailCorrected);
            N, M, β, cell = Box(Periodic.(sides)...), λ, seed,
        )
        moves = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
        thermalise!(s, moves; steps = 20_000)
        G, C = GreensFunction(s, moves, MomentumGrid(); nmax), CondensateFraction(s, moves)
        measure!(s, moves, (G, C); steps = 200_000, every = 2)
        vcat(vec(distribution(G).mean), estimate(C).mean)
    end
    @test vanishes(rows, exact)
end

# One exact finite-M reference for two particles with any pair action, in a harmonic trap: the
# transfer matrix of the relative coordinate on a grid (one dimension) or in partial waves
# (two and three), built from the public pair-action interface as the package evaluates it:
# `pair_action` on the arguments of `link_geometry`, `core_radius`, `slice_weights`,
# `pair_gradient`. It returns the canonical partition functions and energies of zero, one and
# two bosons and of two distinguishable particles, so the grand-canonical reference is the sum
# over the sectors, `grand_canonical_moments` of references.jl; the including file loads
# references.jl (`richardson`, `grand_canonical_moments`), and transfer_matrix.jl for the ring
# (`grid_axis`, `ring_separation`).
#
# Two particles in V = k|x|²/2 with the kinetic scale λ separate into the centre of mass
# X = (x₁ + x₂)/2, in V = k X² with the link of diffusion λ/2, and the relative coordinate
# r = x₁ - x₂, in V = k r²/4 with the link of diffusion 2λ, with unit Jacobian and the product
# of the free links equal to the product of the two. The sampled weight of one closed path is
#
#     Π_j e^{-τ s_j} ρ₀(link j) e^{u_j},   u_j = `pair_action`,
#
# where s_j is the potential term of slice j. Its coefficients are (c, d) = (1, 0) for
# `Primitive`, (1, 1/12) for `TakahashiImada` and `slice_weights(action, j)` for `Chin`:
# s_j = c V_total + d τ²λ |∇V_total|², with V_total the trap, and, for a primitive pair
# potential (an interaction that is not an exact propagator), also the pair potential U and
# the total force F_p = ∇V(x_p) + Σ_q ∇U(x_p - x_q), which the interaction gives through
# `pair_gradient`: |F|² = k²(2X² + r²/2) + (2k g + 2g²) r² with g = U′(r)/r. An exact
# propagator, or any interaction under `Primitive`, enters through the link term u_j alone
# (a primitive pair potential through -τ/2 (U(r) + U(r′))). The trace is Z = Tr Π_j A_j with
# A_j = e^{-τ s_j} K on the grid; the exchange of two bosons closes the relative chain onto
# -r, which adds Tr(P Π_j A_j).
#
# In partial waves the relative chain is Σ_m deg_m Tr(Π_j D_j k_m), with k_m(r, r′) = h w(r, r′)
# ∫ dΩ Y_m(cos θ) ρ₀ e^{u} on radii a + ih, a = `core_radius(U)`: m = 0..lmax with Legendre
# weights (2m + 1) in three dimensions, cos(mθ) with degeneracy 2 for m ≥ 1 in two; the
# exchange multiplies the term of wave m by (-1)^m.
#
# The energy is -∂ ln Z/∂β at fixed M, by a central difference in τ over interactions prepared
# at τ ± ϵ, so it also checks `pair_action_derivative` of the sampled estimator. Kinks and
# cores make the grid sums converge as h², and the results are extrapolated from n and 2n
# radii (`richardson`).
using PathIntegralMonteCarlo: Primitive, TakahashiImada, Chin, slice_weights, link_geometry, pair_action,
    core_radius, is_exact_propagator, pair_gradient, interaction_terms, interaction_tail_energy, interaction_range
using LinearAlgebra: Symmetric, eigvals, tr

# (c, d) of the potential term of slice j: s_j = c V + d τ²λ|∇V|².
slice_coefficients(::Primitive, j) = (1.0, 0.0)
slice_coefficients(::TakahashiImada, j) = (1.0, 1 / 12)
slice_coefficients(a::Chin, j) = slice_weights(a, j)

# ln Z of one coordinate with link diffusion `σ`, potential term c(j) q(x) + d(j) τ² p(x) per
# slice, on `n` points of [-X, X].
function axis_lnz(σ, τ, M, action, q, p, x)
    h = step(x)
    K = [h * exp(-(xi - xj)^2 / (4σ)) / sqrt(4π * σ) for xi in x, xj in x]
    A(j) = begin
        c, d = slice_coefficients(action, j)
        exp.(-τ .* (c .* q.(x) .+ d * τ^2 .* p.(x))) .* K
    end
    return log(tr(foldl(*, (A(j) for j in 1:M))))
end

"""
    trap_lnz(action, k, λ, τ, M, d; n = 241, X = 9.0) -> (; one, centre)

ln Z of one particle in V = k|x|²/2 in `d` dimensions and of the centre of mass of two, which
is a particle of diffusion λ/2 in V = k X² with total force 2k²X² (see above), per
`axis_lnz`.
"""
function trap_lnz(action, k, λ, τ, M, d; n = 241, X = 9.0)
    x = range(-X, X; length = n)
    one = d * axis_lnz(λ * τ, τ, M, action, x -> k * x^2 / 2, x -> λ * k^2 * x^2, x)
    centre = d * axis_lnz(λ * τ / 2, τ, M, action, x -> k * x^2, x -> 2λ * k^2 * x^2, x)
    return (; one, centre)
end

# The geometry of one relative link as the package reads it: the relative coordinate is the
# displacement of particle A against a fixed particle B at the origin, in a box so large that
# the images are out of reach, so that every term of a sum reads the same (rr, rr′, dd).
const REFERENCE_BOX = 1.0e4
geometry(U, a, a′) = link_geometry(U, a, a′, zeros(length(a)), zeros(length(a)), zeros(length(a)), REFERENCE_BOX)[1:3]

# The same with the ends and the origin in buffers of the caller, for the loops over many links.
struct LinkBuffers
    a::Vector{Float64}
    a′::Vector{Float64}
    origin::Vector{Float64}
end
LinkBuffers(dim) = LinkBuffers(zeros(dim), zeros(dim), zeros(dim))

# Potential term of the relative coordinate at squared separation rr in slice j, without the
# trap's centre of mass: c V_rel + d τ²λ |F|²_rel (+ c U for a primitive pair potential),
# zero for a link-based pair action under `Primitive`, and with the pair term only in `u` for an
# exact propagator.
function relative_slice_term(U, action, k, λ, τ, j, rr)
    c, d = slice_coefficients(action, j)
    trap = c * k * rr / 4 + d * τ^2 * λ * k^2 * rr / 2
    potential = slice_potential(U, action, rr, τ, λ)
    g = slice_gradient(U, action, rr)
    return trap + c * potential + d * τ^2 * λ * (2k * g + 2g^2) * rr
end

# A sum of interactions is read term by term: a term is a link action under `Primitive` and when it is an exact
# propagator, and otherwise a pair potential whose slice term is c U + d τ²λ|F|² with the force of the sum.
link_term(t, action) = action isa Primitive || is_exact_propagator(t)
link_terms(U, action) = filter(t -> link_term(t, action), interaction_terms(U))
slice_terms(U, action) = filter(t -> !link_term(t, action), interaction_terms(U))

# Whether some term of the pair interaction is a link action in this action (the others give the slice term above).
link_based(U, action) = !isempty(link_terms(U, action))
link_action(U, action, rr, rr′, dd, τ, λ) = sum(t -> pair_action(t, rr, rr′, dd, τ, λ), link_terms(U, action); init = 0.0)
# U(r) from the primitive link on a rest link, and the radial gradient g r of the potential terms
slice_potential(U, action, rr, τ, λ) = sum(t -> -pair_action(t, rr, rr, 0.0, τ, λ) / τ, slice_terms(U, action); init = 0.0)
slice_gradient(U, action, rr) = sum(t -> pair_gradient(t, rr), slice_terms(U, action); init = 0.0)

# Relative chain in one dimension on `n` points of [-X, X] (odd n).
function relative_chain_1d(U, action, k, λ, τ, M, n, X)
    x = range(-X, X; length = n)
    σ, h = 2λ * τ, step(x)
    K = zeros(n, n)
    for j in 1:n, i in 1:n
        rr, rr′, dd = geometry(U, [x[i]], [x[j]])
        u = link_action(U, action, rr, rr′, dd, τ, λ)
        K[i, j] = h * exp(-(x[i] - x[j])^2 / (4σ) + u) / sqrt(4π * σ)
    end
    A(j) = exp.(-τ .* relative_slice_term.(Ref(U), Ref(action), k, λ, τ, j, x .^ 2)) .* K
    P = foldl(*, (A(j) for j in 1:M))
    return (; closed = tr(P), exchanged = sum(P[i, n + 1 - i] for i in 1:n))
end

# The relative-link geometry (rr, rr′, dd) of a link from radius r to r′ at the angle θ between
# them, as `link_geometry` reads it, in `dim` dimensions.
function angled_geometry(U, r, r′, θ, dim, buffers = LinkBuffers(dim))
    (; a, a′, origin) = buffers
    a[1], a′[1], a′[2] = r, r′ * cos(θ), r′ * sin(θ)
    return link_geometry(U, a, a′, origin, origin, origin, REFERENCE_BOX)[1:3]
end

# Radial quadrature nodes and weights on (a, R]. When the interaction has a finite cutoff
# `a < r_cut < R` with a non-negligible step discontinuity at `r_cut`, split (a, R] at `r_cut`
# into two midpoint subgrids so no node sits on the jump and `refine = 1, 2` halves both step
# sizes cleanly for O(h^2) Richardson extrapolation. Smooth propagators keep the uniform grid
# `a + i*h`, which preserves O(h^4) trapezoidal accuracy at Dirichlet boundaries (e.g. hard cores).
function radial_grid(U, action, τ, λ, dim, a, R, n, buffers; refine = 1)
    r_cut = interaction_range(U)
    split_cutoff = false
    if a < r_cut < R && link_based(U, action)
        r_in = r_cut - 1.0e-6 * (r_cut - a)
        u_edge = link_action(U, action, angled_geometry(U, r_in, r_in, 0.0, dim, buffers)..., τ, λ)
        split_cutoff = abs(u_edge) > 1.0e-3
    end
    if split_cutoff
        n1_base = max(2, round(Int, n * (r_cut - a) / (R - a)))
        n2_base = max(2, n - n1_base)
        n1, n2 = n1_base * refine, n2_base * refine
        h1, h2 = (r_cut - a) / n1, (R - r_cut) / n2
        r = vcat([a + (i - 0.5) * h1 for i in 1:n1], [r_cut + (i - 0.5) * h2 for i in 1:n2])
        w = vcat(fill(h1, n1), fill(h2, n2))
        return r, w
    end
    m = n * refine
    h = (R - a) / m
    return [a + i * h for i in 1:m], fill(h, m)
end

# Partial-wave kernels k_m(r, r′) of the relative chain on (a, R], m = 0..lmax, without the
# slice terms. Three dimensions:
# k_l = 2π r r′ √(w_i w_j) ∫ dx ρ₀ e^{u} P_l(x) with x = cos θ = 1 - s²/z, z = r r′/(2σ), and the free weight
# e^{-s²}, by Simpson's rule in s on `ny` intervals up to s = min(√(2z), √40). Two dimensions:
# k_m = √(w_i w_j) √(r r′) ∫_{-π}^{π} dθ ρ₀ e^{u} cos(mθ) by Simpson's rule in θ on `ny` intervals
# up to π or to where (r r′/σ) sin²(θ/2) = 40, doubled by the symmetry θ → -θ.
function partial_wave_kernels(U, action, λ, τ, dim, a, R, n, ny, lmax; refine = 1)
    σ = 2λ * τ
    linked = link_based(U, action)
    buffers = LinkBuffers(dim)
    r, wr = radial_grid(U, action, τ, λ, dim, a, R, n, buffers; refine)
    nr = length(r)
    k = [zeros(nr, nr) for _ in 0:lmax]
    P, acc = zeros(lmax + 1), zeros(lmax + 1)
    for j in 1:nr, i in 1:j
        fill!(acc, 0.0)
        z = r[i] * r[j] / (2σ)
        wij = sqrt(wr[i] * wr[j])
        if dim == 3
            ds = sqrt(min(2z, 40.0)) / ny
            for q in 0:ny
                w = (q == 0 || q == ny) ? 1.0 : (isodd(q) ? 4.0 : 2.0)
                s = q * ds
                x = 1 - s^2 / z
                u = linked ? link_action(U, action, angled_geometry(U, r[i], r[j], acos(clamp(x, -1.0, 1.0)), dim, buffers)..., τ, λ) : 0.0
                P[1] = 1.0
                lmax >= 1 && (P[2] = x)
                for l in 2:lmax
                    P[l + 1] = ((2l - 1) * x * P[l] - (l - 1) * P[l - 1]) / l
                end
                acc .+= (w * 2s * exp(u - s^2)) .* P
            end
            c = wij * 4π * σ * (4π * σ)^(-1.5) * exp(-(r[i] - r[j])^2 / (4σ)) * ds / 3
        else
            θmax = 2z > 40 ? 2asin(sqrt(20 / z)) : π
            dθ = θmax / ny
            for q in 0:ny
                w = (q == 0 || q == ny) ? 1.0 : (isodd(q) ? 4.0 : 2.0)
                θ = q * dθ
                u = linked ? link_action(U, action, angled_geometry(U, r[i], r[j], θ, dim, buffers)..., τ, λ) : 0.0
                for l in 0:lmax
                    P[l + 1] = cos(l * θ)
                end
                acc .+= (w * exp(u - 2z * sin(θ / 2)^2)) .* P
            end
            c = wij * sqrt(r[i] * r[j]) * 2 * exp(-(r[i] - r[j])^2 / (4σ)) * dθ / 3 / (4π * σ)
        end
        for l in 0:lmax
            k[l + 1][i, j] = k[l + 1][j, i] = c * acc[l + 1]
        end
    end
    return (r, k)
end

# Σ_m deg_m Tr(Π_j D_j k_m) and its exchange, the same with (-1)^m.
function relative_chain_waves(U, action, k, λ, τ, M, dim, a, R, n, ny, lmax; refine = 1)
    r, kernels = partial_wave_kernels(U, action, λ, τ, dim, a, R, n, ny, lmax; refine)
    closed, exchanged = 0.0, 0.0
    for (l, kl) in enumerate(kernels)
        m = l - 1
        A(j) = exp.(-τ .* relative_slice_term.(Ref(U), Ref(action), k, λ, τ, j, r .^ 2)) .* kl
        t = tr(foldl(*, (A(j) for j in 1:M)))
        deg = dim == 3 ? 2m + 1 : (m == 0 ? 1 : 2)
        closed += deg * t
        exchanged += deg * (-1)^m * t
    end
    return (; closed, exchanged)
end

"""
    pair_reference(prepare, action, β, M; dim, k = 1.0, λ = 0.5, n, X = 10.0, R = 8.0, ny = 60, lmax = 14, d = dim)

Exact finite-M canonical quantities of two particles in `HarmonicTrap(k)` in `dim` dimensions
for the pair action of the interaction `prepare(τ)` (prepared for the time step τ) and the
action `action`, with the weight `System` samples: `Z = [1, Z₁, Z₂]` and `E`, the canonical partition
functions and energies of 0, 1 and 2 bosons (the grand-canonical reference is
`grand_canonical_moments(Z, E, β, μ; V = 1)`), `Zdistinguishable`, `energy_distinguishable` of two
distinguishable particles, and the `exchange` probability of the bosons. The relative chain is
on `n` points of [-X, X] in one dimension (odd `n`), and in `n` radii of (core_radius, R] and
partial waves up to `lmax` with `ny` angular nodes in two and three.
"""
function pair_reference(prepare, action, β, M; dim, k = 1.0, λ = 0.5, n, X = 10.0, R = 8.0, ny = 60, lmax = 14)
    τ, ϵ = β / M, 1.0e-4 * β / M
    prepared = Dict(t => prepare(t) for t in (τ - ϵ, τ + ϵ))
    a = dim == 1 ? 0.0 : core_radius(prepared[τ + ϵ])
    function relative(t, refine)
        return dim == 1 ? relative_chain_1d(prepared[t], action, k, λ, t, M, refine == 1 ? n : 2n - 1, X) :
            relative_chain_waves(prepared[t], action, k, λ, t, M, dim, a, R, n, ny, lmax; refine)
    end
    function lnz(t, refine)
        c = trap_lnz(action, k, λ, t, M, dim)
        chain = relative(t, refine)
        tail = M * t * interaction_tail_energy(prepared[t])
        return (; one = c.one, closed = c.centre + log(chain.closed) - tail, both = c.centre + log(chain.closed + chain.exchanged) - tail, exchange = chain.exchanged / (chain.closed + chain.exchanged))
    end
    # ln Z and the exchange probability at τ are the means of their values at τ ± ϵ, to O(ϵ²)
    function at(refine)
        lo, hi = lnz(τ - ϵ, refine), lnz(τ + ϵ, refine)
        e(f) = -(f(hi) - f(lo)) / (2ϵ * M)
        mean(f) = (f(hi) + f(lo)) / 2
        return (; lnz_closed = mean(x -> x.closed), lnz_both = mean(x -> x.both), energy_closed = e(x -> x.closed), energy_both = e(x -> x.both), exchange = mean(x -> x.exchange))
    end
    coarse, fine = at(1), at(2)
    rel = map(richardson, fine, coarse)
    Zd = exp(rel.lnz_closed)
    Z2 = exp(rel.lnz_both) / 2
    single_lo, single_hi = trap_lnz(action, k, λ, τ - ϵ, M, dim).one, trap_lnz(action, k, λ, τ + ϵ, M, dim).one
    one = (; lnz = (single_lo + single_hi) / 2, energy = -(single_hi - single_lo) / (2ϵ * M))
    return (;
        Z = [1.0, exp(one.lnz), Z2], E = [0.0, one.energy, rel.energy_both],
        Zdistinguishable = Zd, energy_distinguishable = rel.energy_closed, exchange = rel.exchange,
    )
end

"""
    relative_transfer(U, τ; dim, a, R, n, ny, m = 0, k = 1.0, λ = 0.5) -> Matrix

The symmetric one-step transfer matrix of partial wave `m` of the relative coordinate in the
trap of `HarmonicTrap(k)`, e^{-τ V/2} k_m e^{-τ V/2} with V = k r²/4, for the primitive trap
action and the pair action of the prepared interaction `U`, on `n` radii of (a, R] with `ny`
angular nodes (`partial_wave_kernels`).
"""
function relative_transfer(U, τ; dim, a, R, n, ny, m = 0, k = 1.0, λ = 0.5, refine = 1)
    r, kernels = partial_wave_kernels(U, Primitive(), λ, τ, dim, a, R, n, ny, m; refine)
    d = exp.(-τ / 2 .* relative_slice_term.(Ref(U), Ref(Primitive()), k, λ, τ, 1, r .^ 2))
    return d .* kernels[m + 1] .* d'
end

"""
    swave_transfer_levels(U, τ; dim, a, R, n, ny) -> Vector{Float64}

The four lowest s-wave levels -ln(eigenvalue)/τ of the relative transfer matrix
(`relative_transfer`) of two particles in `HarmonicTrap(1.0)` with λ = 1/2 in `dim` = 2 or 3
dimensions, extrapolated in h² from `n` and `2n` radii.
"""
function swave_transfer_levels(U, τ; dim, a, R, n, ny)
    levels(ref) = -log.(sort(eigvals(Symmetric(relative_transfer(U, τ; dim, a, R, n, ny, refine = ref))); rev = true)[1:4]) ./ τ
    return richardson(levels(2), levels(1))
end

# Two particles on a ring of length `L` without an external potential: the pair separates into
# the centre of mass R = (x₁ + x₂)/2 (diffusion λ/2) and the relative coordinate r = x₁ - x₂
# on [-L/2, L/2) (diffusion 2λ). Because the integer winding parity of m₁ + m₂ matches that of
# m₁ - m₂, the trace splits into periodic (even winding) and anti-periodic (odd winding)
# relative-coordinate transfer matrices W_even, W_odd on `n` points, weighted by the exact
# centre-of-mass sums C_even and C_odd; boson exchange (x₁ ↔ x₂) is r → -r (index n + 1 - i).
# Each link term is evaluated with its own convention (joint relative image for an exact
# propagator, minimum-image ends for a primitive pair potential); slice terms under
# `TakahashiImada` or `Chin` enter through c U + d τ²λ 2g²r² (F₁ = -F₂ = g r).
function ring_chain(U, action, λ, τ, M, L, n)
    x = grid_axis(L, n)
    h = L / n
    linked = link_based(U, action)
    terms = linked ? link_terms(U, action) : ()
    reach = max(2, ceil(Int, 0.5 + sqrt(2800 * (2λ) * τ) / L))
    pref = h / sqrt(4π * (2λ) * τ)
    W_even = zeros(n, n)
    W_odd = zeros(n, n)
    for j in 1:n, i in 1:n
        r, r′ = x[i], x[j]
        rr, rr′ = r^2, r′^2
        Δmin = ring_separation(r′ - r, L)
        dd_min = Δmin^2
        we = 0.0
        wo = 0.0
        for m in (-reach):reach
            D = r′ - r + m * L
            g = pref * exp(-D^2 / (4 * (2λ) * τ))
            if linked
                u = 0.0
                for t in terms
                    if is_exact_propagator(t)
                        if m == 0
                            u += pair_action(t, rr, rr′, D^2, τ, λ)
                        elseif rr <= rr′
                            u += pair_action(t, rr, (r + D)^2, D^2, τ, λ)
                        else
                            u += pair_action(t, (r′ - D)^2, rr′, D^2, τ, λ)
                        end
                    else
                        u += pair_action(t, rr, rr′, dd_min, τ, λ)
                    end
                end
                g *= exp(u)
            end
            we += g
            wo += iseven(m) ? g : -g
        end
        W_even[i, j] = we
        W_odd[i, j] = wo
    end
    function slice(j)
        s = zeros(n)
        if !isempty(slice_terms(U, action))
            c, d = slice_coefficients(action, j)
            for i in 1:n
                rr = x[i]^2
                s[i] = c * slice_potential(U, action, rr, τ, λ) + d * τ^2 * λ * 2 * slice_gradient(U, action, rr)^2 * rr
            end
        end
        return exp.(-τ .* s)
    end
    Pe = foldl(*, (slice(j) .* W_even for j in 1:M))
    Po = foldl(*, (slice(j) .* W_odd for j in 1:M))
    tr_e = tr(Pe)
    tr_o = tr(Po)
    ex_e = sum(Pe[n + 1 - i, i] for i in 1:n)
    ex_o = sum(Po[n + 1 - i, i] for i in 1:n)
    β = M * τ
    nmax_cm = max(10, ceil(Int, sqrt(40 * L^2 / (2π^2 * β * λ))))
    C_even = 1.0 + 2 * sum(exp(-2π^2 * β * λ * (2m)^2 / L^2) for m in 1:nmax_cm)
    C_odd = 2 * sum(exp(-2π^2 * β * λ * (2m - 1)^2 / L^2) for m in 1:nmax_cm)
    nmax_1 = max(10, ceil(Int, sqrt(40 * L^2 / (4π^2 * β * λ))))
    Z1 = 1.0 + 2 * sum(exp(-4π^2 * β * λ * m^2 / L^2) for m in 1:nmax_1)
    tail_factor = exp(-β * interaction_tail_energy(U))
    return (; closed = tail_factor * (C_even * tr_e + C_odd * tr_o), exchanged = tail_factor * (C_even * ex_e + C_odd * ex_o), one = log(Z1))
end

"""
    pair_ring_reference(prepare, action, β, M; L, λ = 0.5, n) -> (; Z, E, Zdistinguishable, energy_distinguishable, exchange)

The quantities of [`pair_reference`](@ref) for two particles on a ring of length `L` without an
external potential, for the pair action of the interaction `prepare(τ)` and the action
`action`, from the factored relative-coordinate transfer matrices on `n` and `3n/2` points
(`ring_chain`), extrapolated in h² (`n` even). The pair action of the minimum image has a cusp
at r = L/2 and the exact propagators a kink at contact, so the grid sums converge as h².
"""
function pair_ring_reference(prepare, action, β, M; L, λ = 0.5, n)
    iseven(n) || throw(ArgumentError("n must be even"))
    τ, ϵ = β / M, 1.0e-4 * β / M
    prepared = Dict(t => prepare(t) for t in (τ - ϵ, τ + ϵ))
    function at(m)
        lo, hi = ring_chain(prepared[τ - ϵ], action, λ, τ - ϵ, M, L, m), ring_chain(prepared[τ + ϵ], action, λ, τ + ϵ, M, L, m)
        e(f) = -(f(hi) - f(lo)) / (2ϵ * M)
        mean(f) = (f(hi) + f(lo)) / 2
        both(c) = log(c.closed + c.exchanged)
        return (;
            lnz_closed = mean(c -> log(c.closed)), lnz_both = mean(both), energy_closed = e(c -> log(c.closed)), energy_both = e(both),
            exchange = mean(c -> c.exchanged / (c.closed + c.exchanged)), lnz_one = mean(c -> c.one), energy_one = e(c -> c.one),
        )
    end
    pair = map((fine, coarse) -> (9fine - 4coarse) / 5, at(3n ÷ 2), at(n))
    return (;
        Z = [1.0, exp(pair.lnz_one), exp(pair.lnz_both) / 2], E = [0.0, pair.energy_one, pair.energy_both],
        Zdistinguishable = exp(pair.lnz_closed), energy_distinguishable = pair.energy_closed, pair.exchange,
    )
end

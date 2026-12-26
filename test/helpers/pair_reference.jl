# One exact finite-M reference for two particles with any pair action, in a harmonic trap: the
# transfer matrix of the relative coordinate on a grid (one dimension) or in partial waves
# (two and three), built from the public pair-action interface as the package evaluates it:
# `pair_action` on the arguments of `link_geometry`, `core_radius`, `slice_weights`,
# `pair_gradient`. It returns the canonical partition functions and energies of zero, one and
# two bosons and of two distinguishable particles, so the grand-canonical reference is the sum
# over the sectors, `grand_canonical_moments` of references.jl; the including file loads
# references.jl (`richardson`, `grand_canonical_moments`), and transfer_matrix.jl for the ring
# (`grid_axis`, `link_sum`, `ring_separation`).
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
    core_radius, is_exact_propagator, pair_gradient, interaction_terms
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

# Partial-wave kernels k_m(r, r′) of the relative chain on `n` radii a + ih, i = 1..n, of
# (a, R], m = 0..lmax, without the slice terms. Three dimensions:
# k_l = 2π r r′ h ∫ dx ρ₀ e^{u} P_l(x) with x = cos θ = 1 - s²/z, z = r r′/(2σ), and the free weight
# e^{-s²}, by Simpson's rule in s on `ny` intervals up to s = min(√(2z), √40). Two dimensions:
# k_m = h √(r r′) ∫_{-π}^{π} dθ ρ₀ e^{u} cos(mθ) by Simpson's rule in θ on `ny` intervals
# up to π or to where (r r′/σ) sin²(θ/2) = 40, doubled by the symmetry θ → -θ.
function partial_wave_kernels(U, action, λ, τ, dim, a, R, n, ny, lmax)
    σ, h = 2λ * τ, (R - a) / n
    r = [a + i * h for i in 1:n]
    k = [zeros(n, n) for _ in 0:lmax]
    P, acc = zeros(lmax + 1), zeros(lmax + 1)
    linked = link_based(U, action)
    buffers = LinkBuffers(dim)
    for j in 1:n, i in 1:j
        fill!(acc, 0.0)
        z = r[i] * r[j] / (2σ)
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
            c = h * 4π * σ * (4π * σ)^(-1.5) * exp(-(r[i] - r[j])^2 / (4σ)) * ds / 3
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
            c = h * sqrt(r[i] * r[j]) * 2 * exp(-(r[i] - r[j])^2 / (4σ)) * dθ / 3 / (4π * σ)
        end
        for l in 0:lmax
            k[l + 1][i, j] = k[l + 1][j, i] = c * acc[l + 1]
        end
    end
    return (r, k)
end

# Σ_m deg_m Tr(Π_j D_j k_m) and its exchange, the same with (-1)^m.
function relative_chain_waves(U, action, k, λ, τ, M, dim, a, R, n, ny, lmax)
    r, kernels = partial_wave_kernels(U, action, λ, τ, dim, a, R, n, ny, lmax)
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
    function relative(t, m)
        return dim == 1 ? relative_chain_1d(prepared[t], action, k, λ, t, M, m, X) :
            relative_chain_waves(prepared[t], action, k, λ, t, M, dim, a, R, m, ny, lmax)
    end
    function lnz(t, m)
        c = trap_lnz(action, k, λ, t, M, dim)
        chain = relative(t, m)
        return (; one = c.one, closed = c.centre + log(chain.closed), both = c.centre + log(chain.closed + chain.exchanged), exchange = chain.exchanged / (chain.closed + chain.exchanged))
    end
    # ln Z and the exchange probability at τ are the means of their values at τ ± ϵ, to O(ϵ²)
    function at(m)
        lo, hi = lnz(τ - ϵ, m), lnz(τ + ϵ, m)
        e(f) = -(f(hi) - f(lo)) / (2ϵ * M)
        mean(f) = (f(hi) + f(lo)) / 2
        return (; lnz_closed = mean(x -> x.closed), lnz_both = mean(x -> x.both), energy_closed = e(x -> x.closed), energy_both = e(x -> x.both), exchange = mean(x -> x.exchange))
    end
    coarse, fine = dim == 1 ? (at(n), at(2n - 1)) : (at(n), at(2n))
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
function relative_transfer(U, τ; dim, a, R, n, ny, m = 0, k = 1.0, λ = 0.5)
    r, kernels = partial_wave_kernels(U, Primitive(), λ, τ, dim, a, R, n, ny, m)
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
    levels(m) = -log.(sort(eigvals(Symmetric(relative_transfer(U, τ; dim, a, R, n = m, ny))); rev = true)[1:4]) ./ τ
    return richardson(levels(2n), levels(n))
end

# Two particles on a ring of length `L` without an external potential: the pair is one point
# (x₁, x₂) of a two-dimensional torus on `n` points per coordinate, and a link carries
# ρ_T(x₁, y₁) ρ_T(x₂, y₂) e^{u} with ρ_T the free link summed over the periodic images
# (`link_sum` of transfer_matrix.jl) and u = `pair_action` of the arguments of `link_geometry`
# for the four ends, for each term of a sum its own. A pair potential that is not an exact propagator under `TakahashiImada` or
# `Chin` enters through its slice term c U + d τ²λ 2g²r² instead (F₁ = -F₂ = g r).
function ring_chain(U, action, λ, τ, M, L, n)
    x = grid_axis(L, n)
    K = link_sum(X -> 1.0, L, λ, τ, n)
    linked = link_based(U, action)
    W = zeros(n^2, n^2)
    a, a′, b, b′, δ = ([0.0] for _ in 1:5)
    for i2 in 1:n, i1 in 1:n, j2 in 1:n, j1 in 1:n
        w = K[i1, j1] * K[i2, j2]
        if linked
            a[1], a′[1], b[1], b′[1] = x[i1], x[j1], x[i2], x[j2]
            # each term with the link geometry it has on its own: the joint reading of an exact propagator, the
            # minimum images of a pair potential
            w *= exp(sum(t -> pair_action(t, link_geometry(t, a, a′, b, b′, δ, L)..., τ, λ), link_terms(U, action); init = 0.0))
        end
        W[i1 + (i2 - 1) * n, j1 + (j2 - 1) * n] = w
    end
    function slice(j)
        s = zeros(n^2)
        if !isempty(slice_terms(U, action))
            c, d = slice_coefficients(action, j)
            for i2 in 1:n, i1 in 1:n
                rr = ring_separation(x[i1] - x[i2], L)^2
                s[i1 + (i2 - 1) * n] = c * slice_potential(U, action, rr, τ, λ) + d * τ^2 * λ * 2 * slice_gradient(U, action, rr)^2 * rr
            end
        end
        return exp.(-τ .* s)
    end
    P = foldl(*, (slice(j) .* W for j in 1:M))
    swap = [i2 + (i1 - 1) * n for i2 in 1:n for i1 in 1:n]        # index of (x₂, x₁)
    return (; closed = tr(P), exchanged = sum(P[swap[p], p] for p in 1:(n^2)), one = log(tr(K^M)))
end

"""
    pair_ring_reference(prepare, action, β, M; L, λ = 0.5, n) -> (; Z, E, Zdistinguishable, energy_distinguishable, exchange)

The quantities of [`pair_reference`](@ref) for two particles on a ring of length `L` without an
external potential, for the pair action of the interaction `prepare(τ)` and the action
`action`, from the transfer matrix of the pair on `n` and `3n/2` points per coordinate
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

# Exact finite-M references for two distinguishable particles or two bosons in the harmonic trap
# V(x) = k|x|²/2 with a pair potential U(x₁ - x₂), under the Primitive, TakahashiImada and Chin
# actions (docs/derivations.md §17, §23). With the centre of mass R = (x₁ + x₂)/2 and the
# relative coordinate r = x₁ - x₂, whose kinetic scales are λ/2 and 2λ,
#
#     V(x₁) + V(x₂) = k R² + k r²/4,
#     |F₁|² + |F₂|² = 2k²R² + k²r²/2 + 2|∇U(r)|² + 2k ∇U(r)·r,   F₁ = kx₁ + ∇U(r), F₂ = kx₂ - ∇U(r),
#
# so the weight of a closed path is the product of a chain in R and a chain in r, whose bead j
# carries exp(-τ (c_j V + d_j τ²λ |F|²)) with the weights (c_j, d_j) of the action. The exchange
# of the bosons closes the chain of r onto -r and leaves R alone; the pair potentials used are
# even, U(-r) = U(r), so the exchange commutes with the transfer matrix.
#
# A quadratic pair potential is a sum of one-dimensional chains, one per axis, on a fine grid.
# A general pair potential is one three-dimensional chain of r on a coarse grid, exact because
# the integrand is smooth on the scale of a link and decays inside the grid.
#
# The energy is the one `ThermodynamicEnergy` measures, E = -(1/M) ∂_τ ln Z_M at fixed M, taken by
# a central difference in τ of the exact ln Z_M.
using LinearAlgebra: Diagonal
using PathIntegralMonteCarlo: interaction_self_energy, pair_value_and_gradient_vec

"""The weights (c_j, d_j) of the potential term c V + d τ²λ|F|² of bead `j` of each action."""
primitive_weights(j) = (1.0, 0.0)
takahashi_imada_weights(j) = (1.0, 1 / 12)
chin_weights(α) = j -> isodd(j) ? (2 / 3, 2α / 9) : (4 / 3, 2 * (1 - α) / 9)

grid_points(n, X) = range(-X + X / n; step = 2X / n, length = n)

"""Gaussian link of kinetic scale `λc` on the grid `x`, with the spacing of the grid in it."""
link_kernel(x, λc, τ) = [exp(-(a - b)^2 / (4λc * τ)) / sqrt(4π * λc * τ) * step(x) for a in x, b in x]

# ln Z of the chain through the beads j = 1..M, Tr Π_j (D_j K) for a closed ring or Tr (S Π_j D_j K) with
# S the reflection of the grid for the ring closed onto -x, from the bead weights `D(j)` (vectors).
# For several coordinates the kernel is the Kronecker product of the one-dimensional links.
function ring_trace(D, K, M; exchange::Bool)
    n = size(K, 1)
    if iseven(M)
        Q = Diagonal(D(1)) * K * (Diagonal(D(2)) * K)
        for j in 3:2:(M - 1)
            Q = Q * (Diagonal(D(j)) * K * (Diagonal(D(j + 1)) * K))
        end
    else
        Q = Diagonal(D(1)) * K
        for j in 2:M
            Q = Q * (Diagonal(D(j)) * K)
        end
    end
    exchange || return sum(Q[i, i] for i in 1:n)
    return sum(Q[i, n + 1 - i] for i in 1:n)    # the grid is symmetric, so -x_i is x_{n+1-i}
end

# ln Z of one coordinate: the bead potential is q_j x² with q_j = c_j A + d_j τ² λ B.
function quadratic_chain_lnz(weights, A, B, λ, λc, τ, M; exchange::Bool, n = 240, X = 9.0)
    x = grid_points(n, X)
    D(j) = (w = weights(j); exp.(-τ .* (w[1] * A .+ w[2] * τ^2 * λ * B) .* x .^ 2))
    return log(ring_trace(D, link_kernel(x, λc, τ), M; exchange))
end

central(f, τ) = (ϵ = 1.0e-4τ; (f(τ + ϵ) - f(τ - ϵ)) / 2ϵ)

"""
    quadratic_pair_reference(weights, β, M, curvatures; k = 1.0, λ = 0.5, bosons) -> (; energy, exchange)

Exact finite-M energy and exchange probability of two particles in the trap of spring `k` with
the pair potential Σ_a κ_a r_a²/2 over the axes, `curvatures = (κ₁, …)`. With `pair_force = false`
the force term leaves out the gradient of the pair potential, the action of a code that forgot it.
"""
function quadratic_pair_reference(weights, β, M, curvatures; k = 1.0, λ = 0.5, bosons::Bool, pair_force::Bool = true)
    function lnz(τ, exchange)
        total = 0.0
        for κ in curvatures
            total += quadratic_chain_lnz(weights, k, 2k^2, λ, λ / 2, τ, M; exchange = false)
            total += quadratic_chain_lnz(weights, k / 4 + κ / 2, 2 * (k / 2 + (pair_force ? κ : 0.0))^2, λ, 2λ, τ, M; exchange)
        end
        return total
    end
    return combine_exchange(lnz, β, M, bosons)
end

"""The same for one particle in the trap, the sector of a grand-canonical system with one particle."""
function trapped_particle_reference(weights, β, M, d; k = 1.0, λ = 0.5)
    lnz(τ) = d * quadratic_chain_lnz(weights, k / 2, k^2, λ, λ, τ, M; exchange = false)
    τ = β / M
    return (; lnz = lnz(τ), energy = -central(lnz, τ) / M)
end

# Z = Z₁ + Z_x for bosons and Z₁ for distinguishable particles, from ln Z₁(τ) and ln Z_x(τ) = lnz(τ, true).
function combine_exchange(lnz, β, M, bosons)
    τ = β / M
    z1, zx = exp(lnz(τ, false)), bosons ? exp(lnz(τ, true)) : 0.0
    e1 = -central(t -> lnz(t, false), τ) / M
    ex = bosons ? -central(t -> lnz(t, true), τ) / M : 0.0
    return (; lnz = log(z1 + zx), energy = (z1 * e1 + zx * ex) / (z1 + zx), exchange = zx / (z1 + zx))
end

"""
    pair_potential_reference(weights, U, β, M, L; k = 1.0, λ = 0.5, n, X, bosons, pair_force = true) -> (; energy, exchange)

The same for a pair potential `U`, a prepared interaction of dimension three read through the
public `pair_value_and_gradient_vec` at the separation of minimum image in the box of side `L`,
and the self-energy `interaction_self_energy` of each particle. The relative coordinate is one
chain on an `n × n × n` grid of [-X, X)³, the centre of mass is one chain per axis. With
`pair_force = false` the force term leaves out the gradient of the pair potential, the
action of a code that forgot it.
"""
function pair_potential_reference(weights, U, β, M, L; k = 1.0, λ = 0.5, n = 12, X = 5.0, bosons::Bool, pair_force::Bool = true)
    x = grid_points(n, X)
    points = [(a, b, c) for c in x, b in x, a in x]        # the first coordinate runs fastest
    wrap(r) = r - L * round(r / L)
    sep(p) = (wrap(p[1]), wrap(p[2]), wrap(p[3]))
    values = map(points) do p
        v, gx, gy, gz = pair_value_and_gradient_vec(U, sep(p)...)
        pair_force || ((gx, gy, gz) = (0.0, 0.0, 0.0))
        r2 = p[1]^2 + p[2]^2 + p[3]^2
        # V(x₁) + V(x₂) - k R², the pair potential and the two self-energies, and the relative part of |F|²
        (k * r2 / 4 + v + 2 * interaction_self_energy(U), k^2 * r2 / 2 + 2 * (gx^2 + gy^2 + gz^2) + 2k * (gx * p[1] + gy * p[2] + gz * p[3]))
    end
    potential, force = vec(first.(values)), vec(last.(values))
    function lnz(τ, exchange)
        k1 = link_kernel(x, 2λ, τ)
        K = kron(k1, kron(k1, k1))
        D(j) = (w = weights(j); exp.(-τ .* (w[1] .* potential .+ w[2] * τ^2 * λ .* force)))
        relative = log(ring_trace(D, K, M; exchange))
        centre = 3 * quadratic_chain_lnz(weights, k, 2k^2, λ, λ / 2, τ, M; exchange = false)
        return relative + centre
    end
    return combine_exchange(lnz, β, M, bosons)
end

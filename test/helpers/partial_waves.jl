# Exact finite-M mean square separation of two distinguishable particles in 2D with a tabulated pair
# propagator that vanishes beyond rmax, from the angular-momentum decomposition of the relative-coordinate
# transfer operator in the plane.
#
# The sampled weight of the relative coordinate of M beads on a torus of side L is Π_j K₀(ρ_j, ρ_{j+1}) e^{u_j}
# with K₀ the free propagator of diffusion D = 2λ over τ = β/M and u_j = `pair_action`. Since u_j vanishes unless
# both ends lie in the disc r ≤ rmax, Z = Z_free + ΔZ and ∫r² w = A_free + ΔA, with Z_free = L²/(4πDβ) and
# A_free = L⁴/(6·4πDβ) of the free torus, and ΔZ, ΔA the difference between the interacting and the free
# plane. The plane differences come from Tr and diag of K^M with K = K₀ + K₀(e^u - 1) on the disc, which
# splits into a radial operator per angular mode m, k_m(ρ, ρ′) = ∫dφ k(ρ, ρ′, φ) cos mφ, by Gauss-Legendre in
# ρ (panels at the table nodes inside the disc) and in φ (panels at the angular nodes of the table). Images of
# the interacting part are neglected: the error is of order exp(-(L - 2 rmax)²/(8Dβ)).
using LinearAlgebra, SpecialFunctions

function gauss_legendre(n)
    b = [i / sqrt(4i^2 - 1) for i in 1:(n - 1)]
    E = eigen(SymTridiagonal(zeros(n), b))
    return E.values, 2 .* E.vectors[1, :] .^ 2
end

function composite_rule(breaks, q)
    x, w = gauss_legendre(q)
    nodes = Float64[]
    weights = Float64[]
    for k in 1:(length(breaks) - 1)
        a, b = breaks[k], breaks[k + 1]
        append!(nodes, (a + b) / 2 .+ (b - a) / 2 .* x)
        append!(weights, (b - a) / 2 .* w)
    end
    return nodes, weights
end

function mean_square_separation(U; rmax, ngrid, nangle, L, β, M, λ, q = 8, mmax = 30, panel = 0.25)
    τ, D = β / M, 2λ
    c = 4D * τ
    inner = collect(range(0, rmax; length = ngrid))
    outer = collect(range(rmax, L / 2; length = ceil(Int, (L / 2 - rmax) / panel) + 1))
    ρ, w = composite_rule(vcat(inner, outer[2:end]), q)
    ndisc = count(<=(rmax), ρ)
    φ, wφ = composite_rule([2asin(k / (nangle - 1)) for k in 0:(nangle - 1)], q)
    S = sqrt.(ρ .* w)
    free = [exp(-(ρ[i] - ρ[j])^2 / c) / (2D * τ) * besselix(m, ρ[i] * ρ[j] / (2D * τ)) for i in eachindex(ρ), j in eachindex(ρ), m in 0:mmax]
    cosm = [cos(m * φ[k]) for k in eachindex(φ), m in 0:mmax]
    # correction e^u - 1 on the disc, per angular mode (the angle runs over [0, π], hence the factor 2)
    corr = zeros(ndisc, ndisc, mmax + 1)
    for j in 1:ndisc, i in 1:j, k in eachindex(φ)
        dd = ρ[i]^2 + ρ[j]^2 - 2ρ[i] * ρ[j] * cosm[k, 2]
        g = exp(-(ρ[i]^2 + ρ[j]^2 - 2ρ[i] * ρ[j] * cosm[k, 2]) / c) / (π * c) * expm1(pair_action(U, ρ[i]^2, ρ[j]^2, dd, τ, λ)) * 2 * wφ[k]
        for m in 0:mmax
            corr[i, j, m + 1] += g * cosm[k, m + 1]
            i != j && (corr[j, i, m + 1] += g * cosm[k, m + 1])
        end
    end
    ΔZ, ΔA = 0.0, 0.0
    for m in 0:mmax
        A0 = S .* free[:, :, m + 1] .* S'
        A = copy(A0)
        A[1:ndisc, 1:ndisc] .+= S[1:ndisc] .* corr[:, :, m + 1] .* S[1:ndisc]'
        P0, P = A0^M, A^M
        cm = m == 0 ? 1.0 : 2.0
        ΔZ += cm * (tr(P) - tr(P0))
        ΔA += cm * sum(ρ .^ 2 .* (diag(P) .- diag(P0)))
    end
    Z, A = L^2 / (4π * D * β), L^4 / 6 / (4π * D * β)
    return (A + ΔA) / (Z + ΔZ)
end

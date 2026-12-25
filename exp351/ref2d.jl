# Exact finite-M reference for two distinguishable particles on a 2D torus of side L with an interaction of finite
# range `rmaxU` and a radial hard core `a`: relative coordinate in polar coordinates, angular modes m, radial
# midpoint quadrature. The torus is the plane plus the free gas: Z = Z_free + ΔZ with all corrections local.
using LinearAlgebra, SpecialFunctions
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: pair_action, pair_action_derivative

function polar_ref(U, rmaxU, a, L, λ, β, M; Rd, dr, mmax, nφ = 256, bins = nothing)
    τ = β / M; D = 2λ
    # the grid starts at the origin so that the free kernel is that of the plane; the nodes inside the core carry
    # zero weight in the interacting kernel (pair_action = -Inf there). a/dr should be an integer.
    n = ceil(Int, Rd / dr)
    r = [(i - 0.5) * dr for i in 1:n]
    w = r .* dr
    nin = count(≤(rmaxU), r)
    ms = 0:mmax
    φ = [2π * (k - 1) / nφ for k in 1:nφ]
    # free kernels (matrices K_m[i,j] = t_m(r_i,r_j) w_j) and their τ-derivatives
    function free(m)
        K = zeros(n, n); dK = zeros(n, n)
        for j in 1:n, i in 1:n
            z = r[i] * r[j] / (2D * τ)
            e = exp(-(r[i] - r[j])^2 / (4D * τ)) / (2D * τ)
            t = e * besselix(m, z)
            S = r[i]^2 + r[j]^2
            ip = (besselix(m - 1, z) + besselix(m + 1, z)) / 2
            K[i, j] = t * w[j]
            dK[i, j] = (t * (-1 / τ + S / (4D * τ^2)) + e * ip * (-z / τ)) * w[j]
        end
        return K, dK
    end
    # interaction correction on the block r_i, r_j ≤ rmaxU: the φ-resolved integrands once, projected on cos(mφ) per mode
    F0 = zeros(nin * nin, nφ); F1 = zeros(nin * nin, nφ)
    for k in 1:nφ, j in 1:nin, i in 1:nin
        ri, rj = r[i], r[j]
        dd = ri^2 + rj^2 - 2ri * rj * cos(φ[k])
        G = exp(-dd / (4D * τ)) / (4π * D * τ)
        u = pair_action(U, ri^2, rj^2, dd, τ, λ)
        eu = exp(u)
        du = isfinite(u) ? pair_action_derivative(U, ri^2, rj^2, dd, τ, λ) : 0.0
        F0[i + (j - 1) * nin, k] = G * (eu - 1)
        F1[i + (j - 1) * nin, k] = G * (eu - 1) * (-1 / τ + dd / (4D * τ^2)) + G * eu * du
    end
    COS = [cos(m * φ[k]) for k in 1:nφ, m in 0:mmax]
    P0 = F0 * COS .* (2π / nφ); P1 = F1 * COS .* (2π / nφ)
    ncore = count(<(a), r)
    function interacting(m, K0, dK0)
        K = zeros(n, n); dK = zeros(n, n)
        for j in 1:nin, i in 1:nin
            K[i, j] = P0[i + (j - 1) * nin, m + 1] * w[j]
            dK[i, j] = P1[i + (j - 1) * nin, m + 1] * w[j]
        end
        # a link with one end inside the core has zero weight whatever the other end (`pair_action` is -Inf for
        # a core end even when the other end is beyond the range): remove the free kernel of the links that
        # reach a core node from beyond the range
        for j in 1:ncore, i in (nin + 1):n
            K[i, j] = -K0[i, j]; dK[i, j] = -dK0[i, j]
            K[j, i] = -K0[j, i]; dK[j, i] = -dK0[j, i]
        end
        return K, dK
    end
    wm(m) = m == 0 ? 1.0 : 2.0
    T0diag = 1 / (4π * D * β)
    Δdiag = zeros(n)           # ΔT^M(r_i, r_i)
    ΔZ = 0.0; ΔF = 0.0; Δr2 = 0.0
    for m in ms
        K0, dK0 = free(m)
        dKi, ddKi = interacting(m, K0, dK0)
        K, dK = K0 .+ dKi, dK0 .+ ddKi
        PK = K^M; PK0 = K0^M
        Δdiag .+= wm(m) .* (diag(PK) .- diag(PK0)) ./ w ./ (2π)
        ΔZ += wm(m) * (tr(PK) - tr(PK0))
        ΔF += wm(m) * (tr(K^(M - 1) * dK) - tr(K0^(M - 1) * dK0))
        Δr2 += wm(m) * sum((diag(PK) .- diag(PK0)) .* r .^ 2)
    end
    Zfree = L^2 * T0diag
    norm = 1 + ΔZ / Zfree
    g(i) = (1 + Δdiag[i] / T0diag) / norm
    # r² per slice: free torus L²/6 (min image), plus the local correction
    r2 = (Zfree * L^2 / 6 + Δr2) / (Zfree + ΔZ)
    energy = 2 / (2β) + 2 / (2β) * 0 + ((Zfree * (2 / (2β)) - ΔF) / (Zfree + ΔZ))   # COM + relative, 2 dims each 1/(2β)
    gb = nothing
    if bins !== nothing
        nb, rm = bins
        Δ = rm / nb
        gb = map(1:nb) do q
            lo, hi = (q - 1) * Δ, q * Δ
            # radial integral of g with weight r by fine midpoint on the grid with linear interpolation
            xs = range(lo, hi; length = 41)[1:(end - 1)] .+ Δ / 80
            num = 0.0; den = 0.0
            for x in xs
                gv = x < a ? 0.0 : (x >= r[end] ? 1.0 : begin
                    t = x / dr + 0.5; i = clamp(floor(Int, t), 1, n - 1); f = t - i
                    (1 - f) * g(i) + f * g(i + 1)
                end)
                num += x * gv; den += x
            end
            num / den
        end
    end
    return (; r2, energy, gb, ΔZ, Zfree, norm, g = [g(i) for i in 1:n], r, Δdiag_edge = Δdiag[end] / T0diag)
end

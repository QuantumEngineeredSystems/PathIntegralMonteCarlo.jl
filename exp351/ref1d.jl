# Exact finite-M reference for two distinguishable particles on a ring of side L, from the
# transfer matrix of the relative coordinate rho (ring of side L), using the pair_action of the
# prepared interaction itself. Returns <r^2> per slice and the thermodynamic energy.
using LinearAlgebra
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: pair_action, pair_action_derivative

ring_sep(x, L) = x - L * round(x / L)

function relative_ref(U, L, λ, β, M; n)
    τ = β / M
    h = L / n
    ρ = [(i - 0.5) * h for i in 1:n]            # ring [0, L)
    r2 = [ring_sep(x, L)^2 for x in ρ]
    D = 2λ                                        # relative diffusion
    T = zeros(n, n); dT = zeros(n, n)
    for j in 1:n, i in 1:n
        Δ = ring_sep(ρ[j] - ρ[i], L)
        # sum of images of the free relative link (images of the pair action are not read, as in link_geometry)
        g = exp(-Δ^2 / (4D * τ)) / sqrt(4π * D * τ) * h
        u = pair_action(U, r2[i], r2[j], Δ^2, τ, λ)
        w = g * exp(u)
        T[i, j] = w
        du = isfinite(u) ? pair_action_derivative(U, r2[i], r2[j], Δ^2, τ, λ) : 0.0
        dT[i, j] = w == 0 ? 0.0 : w * (-1 / (2τ) + Δ^2 / (4D * τ^2) + du)
    end
    P = T^(M - 1)
    Z = dot(P, T')                                 # Tr(T^M) = sum_ij P_ij T_ji
    Z = sum(P .* transpose(T))
    diagTM = [dot(view(P, i, :), view(T, :, i)) for i in 1:n]
    r2mean = sum(diagTM .* r2) / sum(diagTM)
    E_rel = -sum(P .* transpose(dT)) / Z
    return (; r2 = r2mean, energy = E_rel + 1 / (2β), ρ, density = diagTM ./ (sum(diagTM) * h))
end

# Exact finite-M reference for two distinguishable particles on a 2D torus with a primitive pair
# potential: the relative coordinate is one particle with λ' = 2λ on the torus (helper transfer_matrix).
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: bead_term
include(joinpath(@__DIR__, "..", "test", "helpers", "transfer_matrix.jl"))

function relative_ref_2dp(U, L, λ, β, M; n)
    τ = β / M
    V(p) = bead_term(U, ring_separation(p[1], L)^2 + ring_separation(p[2], L)^2)
    t = transfer_matrix(V, L, 2λ, τ, M; n, dim = 2)
    x = t.axis
    r2 = sum(t.density[i, j] * (ring_separation(x[i], L)^2 + ring_separation(x[j], L)^2) for i in eachindex(x), j in eachindex(x)) * step(x)^2
    return (; r2, energy = t.energy + 2 / (2β))     # COM: two coordinates, 1/(2β) each
end

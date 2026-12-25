include(joinpath(@__DIR__, "ref2d.jl"))
using SpecialFunctions
L, λ, β, M = 8.0, 0.5, 1.0, 4
τ = β / M; D = 2λ
# free check: build K0 as in polar_ref and compare T0^M(r,r) with 1/(4πDβ)
dr = 0.01; Rd = 5.0; n = round(Int, Rd / dr); r = [(i - 0.5) * dr for i in 1:n]; w = r .* dr
function free(m)
    K = zeros(n, n)
    for j in 1:n, i in 1:n
        z = r[i] * r[j] / (2D * τ)
        K[i, j] = exp(-(r[i] - r[j])^2 / (4D * τ)) / (2D * τ) * besselix(m, z) * w[j]
    end
    K
end
d = zeros(n)
for m in 0:60
    K = free(m); P = K^M
    d .+= (m == 0 ? 1 : 2) .* diag(P) ./ w ./ (2π)
end
println(d[[10, 50, 100, 200, 300]] ./ (1 / (4π * D * β)))

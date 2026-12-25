include(joinpath(@__DIR__, "ref1d.jl"))
L, λ, β, M = 8.0, 0.5, 1.0, 4
r = relative_ref(HardRodInteraction(0.4), L, λ, β, M; n = 800)
println(r.density[1:40:800]')

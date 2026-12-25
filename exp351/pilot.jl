include(joinpath(@__DIR__, "ref1d.jl"))
L, λ, β, M = 8.0, 0.5, 1.0, 4
U = HardRodInteraction(0.4)
for n in (800, 1600, 3200)
    r = relative_ref(U, L, λ, β, M; n)
    println(n, " ", r.r2, " ", r.energy)
end

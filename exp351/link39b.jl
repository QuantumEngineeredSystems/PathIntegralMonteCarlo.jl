include(joinpath(@__DIR__, "cases1d.jl"))
const P = PathIntegralMonteCarlo
c = build_case("hc2")
s = c.mk(5)
ρ = [[-0.796, -0.088], [-1.5285, -0.4049], [-1.78, -0.1831], [-1.6047, 0.2807]]
for j in 1:4
    s.r[:, j, 2] .= 0.0
    s.r[:, j, 1] .= ρ[j]
end
ctx = P.ec_context(s.interaction)
n = 200000
ev = [P.pair_event_distance(s.interaction, s, 1, 2, 1, 1.0, 2.0, s.rng, 1.0, ctx) for _ in 1:n]
svals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
println("combined S ", round.([count(>=(sv), ev) / n for sv in svals], digits = 4))
println("expected product of links ", round.([0.9915*1.0*1.0, 0.9826, 0.9525*0.8543, 0.8903*0.7986, 0.7096*0.6351*0.9945, 0.028*0.0243*0.9725], digits = 4))

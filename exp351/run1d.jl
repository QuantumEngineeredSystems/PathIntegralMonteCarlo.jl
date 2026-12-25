# usage: julia -t T run1d.jl case mover nseeds therm steps every [ecl] [wec]
include(joinpath(@__DIR__, "cases1d.jl"))
case, mover = ARGS[1], ARGS[2]
nseeds, therm, steps, every = parse.(Int, ARGS[3:6])
ecl = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 2.0
wec = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : 10.0
seed0 = length(ARGS) >= 9 ? parse(Int, ARGS[9]) : 1000
const NB, RMAX = 12, 3.0
c = build_case(case)
GEX = haskey(c, :gex) ? c.gex : exact_gbins(c)
println("# gexact ", join(GEX, " "))
println("# case=$case mover=$mover exact r2=$(c.exact.r2) E=$(c.exact.energy) (coarse $(c.exact.r2_coarse) $(c.exact.E_coarse)) ecl=$ecl wec=$wec")
out = Vector{Vector{Float64}}(undef, nseeds)
Threads.@threads for k in 1:nseeds
    s = c.mk(seed0 + k)
    moves = mover == "disponly" ? (Displace(0.8; weight = wec),) :
            mover == "reshape" ? (Displace(0.8; weight = wec), Reshape(3; weight = 1.0)) :
            mover == "ec" ?
        (EventChainDisplace(ecl; weight = wec), Reshape(3; weight = 1.0)) :
        (Displace(0.8; weight = wec), Reshape(3; weight = 1.0))
    thermalise!(s, moves; steps = therm)
    R = PairDistance(s); E = ThermodynamicEnergy(s); G = PairCorrelation(s; nbins = NB, rmax = RMAX)
    measure!(s, moves, (R, E, G); steps, every)
    r, e, g = estimate(R), estimate(E), distribution(G)
    out[k] = vcat([r.mean, r.error, e.mean, e.error], g.mean)
end
for k in 1:nseeds
    println("seed ", seed0 + k, " ", join(out[k], " "))
end

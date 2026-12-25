# usage: julia -t T run1d.jl case mover nseeds therm steps every [ecl] [wec]
include(joinpath(@__DIR__, "cases1d.jl"))
case, mover = ARGS[1], ARGS[2]
nseeds, therm, steps, every = parse.(Int, ARGS[3:6])
ecl = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 2.0
wec = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : 10.0
seed0 = length(ARGS) >= 9 ? parse(Int, ARGS[9]) : 1000
const NB, RMAX = 12, 3.0
c = build_case(case)
# exact g(r) in the same bins: L × bin-average of the relative density at ρ = r and ρ = L - r
let Δ = RMAX / 12, ref = relative_ref(c.U, c.L, c.λ, c.β, c.M; n = 3200), ref2 = relative_ref(c.U, c.L, c.λ, c.β, c.M; n = 1600)
    function gbins(rf)
        h = c.L / length(rf.ρ)
        map(1:12) do i
            # average of the density over the bin, both sides, by fine sampling of the piecewise-constant grid
            vals = Float64[]
            for (k, x) in enumerate(rf.ρ)
                r = abs(ring_sep(x, c.L))
                (i - 1) * Δ <= r < i * Δ && push!(vals, rf.density[k])
            end
            c.L * sum(vals) / length(vals)
        end
    end
    global GEX = let a = gbins(ref2), b = gbins(ref); b .+ (b .- a) ./ 3 end
end
println("# gexact ", join(GEX, " "))
println("# case=$case mover=$mover exact r2=$(c.exact.r2) E=$(c.exact.energy) (coarse $(c.exact.r2_coarse) $(c.exact.E_coarse)) ecl=$ecl wec=$wec")
out = Vector{Vector{Float64}}(undef, nseeds)
Threads.@threads for k in 1:nseeds
    s = c.mk(seed0 + k)
    moves = mover == "ec" ?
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

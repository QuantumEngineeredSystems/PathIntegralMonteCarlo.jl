# N hard discs in 2D (tabulated propagator), bosons with Permute: EC vs Displace, observables r², E, exchange cycles, g(r) bins
# usage: julia -t T run_n2.jl mover N nseeds therm steps every ecl seed0
using PathIntegralMonteCarlo, Statistics
import PathIntegralMonteCarlo: prepare_interaction
mover = ARGS[1]
N, nseeds, therm, steps, every = parse.(Int, ARGS[2:6])
ecl = parse(Float64, ARGS[7]); seed0 = parse(Int, ARGS[8])
L, λ, β, M = 8.0, 0.5, 1.0, 4
U = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 2, β / M, λ)
out = Vector{Vector{Float64}}(undef, nseeds)
Threads.@threads for k in 1:nseeds
    s = System(NoPotential(), U; dim = 2, N, M, β, L, λ, seed = seed0 + k, cache_pairs = false)
    moves = mover == "ec" ? (EventChainDisplace(ecl; weight = 10.0), Reshape(3; weight = 1.0), Permute(3; weight = 2.0)) :
        (Displace(0.8; weight = 10.0), Reshape(3; weight = 1.0), Permute(3; weight = 2.0))
    thermalise!(s, moves; steps = therm)
    E, R, C, G = ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s), PairCorrelation(s; nbins = 12, rmax = 3.0)
    measure!(s, moves, (E, R, C, G); steps, every)
    out[k] = vcat(estimate(E).mean, estimate(E).error, estimate(R).mean, estimate(R).error, 0.0, 0.0, distribution(C).mean, distribution(G).mean)
end
println("# mover=$mover N=$N ecl=$ecl steps=$steps")
for k in 1:nseeds
    println("seed ", seed0 + k, " ", join(out[k], " "))
end

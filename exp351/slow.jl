# segment means of E, R and the exchange fraction of the Displace reference on the #351 system:
# usage: julia -t T slow.jl nseeds therm seglen nseg seed0
using PathIntegralMonteCarlo, Statistics
using PathIntegralMonteCarlo: prepare_interaction
nseeds, therm, seglen, nseg, seed0 = parse.(Int, ARGS[1:5])
const Uec = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8), 2, 2.0 / 8, 0.5)
make(seed) = System(NoPotential(), Uec; dim = 2, N = 24, M = 8, β = 2.0, L = 7.5, seed, cache_pairs = false)
out = Array{Float64}(undef, nseeds, nseg, 3)
Threads.@threads for i in 1:nseeds
    s = make(seed0 + i)
    m = (Displace(0.8; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    thermalise!(s, m; steps = therm)
    for k in 1:nseg
        E, R, C = ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s)
        measure!(s, m, (E, R, C); steps = seglen, every = 10)
        out[i, k, :] = [estimate(E).mean, estimate(R).mean, estimate(C).mean]
    end
end
for i in 1:nseeds, k in 1:nseg
    println("seg ", i, " ", k, " ", join(out[i, k, :], " "))
end

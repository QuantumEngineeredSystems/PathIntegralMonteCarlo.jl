# bosons with Permute: EC vs Displace on N particles in 1D with a soft Gaussian pair potential (table propagator)
# usage: julia -t T run_n.jl mover N nseeds therm steps every ecl seed0 [soft|rod]
using PathIntegralMonteCarlo, Statistics
import PathIntegralMonteCarlo: AbstractPairPotential, pair_potential, prepare_interaction
struct GaussianPotential <: AbstractPairPotential
    V0::Float64
    w::Float64
end
PathIntegralMonteCarlo.pair_potential(V::GaussianPotential, r::Float64) = V.V0 * exp(-r^2 / (2V.w^2))
mover = ARGS[1]
N, nseeds, therm, steps, every = parse.(Int, ARGS[2:6])
ecl = parse(Float64, ARGS[7]); seed0 = parse(Int, ARGS[8])
L, λ, β, M = 6.0, 0.5, 1.5, 6
U = prepare_interaction(PairPotentialInteraction(GaussianPotential(3.0, 0.5); rmax = 2.0, ngrid = 40, nsquare = 8), 1, β / M, λ)
out = Vector{Vector{Float64}}(undef, nseeds)
Threads.@threads for k in 1:nseeds
    s = System(NoPotential(), U; dim = 1, N, M, β, L, λ, seed = seed0 + k, cache_pairs = false)
    moves = mover == "ec" ? (EventChainDisplace(ecl; weight = 10.0), Reshape(3; weight = 1.0), Permute(3; weight = 2.0)) :
        (Displace(0.8; weight = 10.0), Reshape(3; weight = 1.0), Permute(3; weight = 2.0))
    thermalise!(s, moves; steps = therm)
    E, R, C, W = ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s), WindingSuperfluidFraction(s)
    measure!(s, moves, (E, R, C, W); steps, every)
    out[k] = vcat(estimate(E).mean, estimate(E).error, estimate(R).mean, estimate(R).error, estimate(W).mean, estimate(W).error, distribution(C).mean)
end
println("# mover=$mover N=$N ecl=$ecl steps=$steps")
for k in 1:nseeds
    println("seed ", seed0 + k, " ", join(out[k], " "))
end

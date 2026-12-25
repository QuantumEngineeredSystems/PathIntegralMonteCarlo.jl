# reference refinement for hc2: julia p15.jl dr mmax nφ Rd
include(joinpath(@__DIR__, "ref2d.jl"))
import PathIntegralMonteCarlo: prepare_interaction
L, λ, β, M = 8.0, 0.5, 1.0, 4
U = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 2, β / M, λ)
dr, mmax, nφ, Rd = parse(Float64, ARGS[1]), parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse(Float64, ARGS[4])
t = @elapsed r = polar_ref(U, 1.6, 0.4, L, λ, β, M; Rd, dr, mmax, nφ, bins = (12, 3.0))
println("dr=$dr mmax=$mmax nphi=$nφ Rd=$Rd r2=", r.r2, " E=", r.energy, " t=", round(t, digits = 1)); println("  g bins ", round.(r.gb, digits = 6))

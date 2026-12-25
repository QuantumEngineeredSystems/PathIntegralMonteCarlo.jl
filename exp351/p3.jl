using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: prepare_interaction
U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, 0.25, 0.5)
g = U.grid
println(fieldnames(typeof(g)), " ", g.a, " ", g.Δr, " ", g.rmax2, " ", g.σ)
println(size(U.R))
H = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 2, 0.25, 0.5)
println(typeof(H), " ", H.grid.a, " ", H.grid.Δr, " ", size(H.action))

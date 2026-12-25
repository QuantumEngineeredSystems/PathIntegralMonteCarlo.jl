include(joinpath(@__DIR__, "ref2d.jl"))
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: prepare_interaction
L, λ, β, M = 8.0, 0.5, 1.0, 4
for (dr, mmax, Rd) in ((0.004, 50, 4.4),)
U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, β / M, λ)
t = @elapsed r = polar_ref(U, 0.8, U.grid.a, L, λ, β, M; Rd, dr, mmax, bins = (12, 3.0))
println("contact ", dr, " r2=", r.r2, " E=", r.energy, " t=", round(t, digits = 1)); println("  g bins ", r.gb)
H = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 2, β / M, λ)
for (dr, Rd) in ((0.008, 5.0), (0.004, 5.0))
t = @elapsed r = polar_ref(H, 1.6, 0.4, L, λ, β, M; Rd, dr, mmax, bins = (12, 3.0))
println("hc2 ", dr, " r2=", r.r2, " E=", r.energy, " t=", round(t, digits = 1)); println("  g bins ", r.gb)
end
end

include(joinpath(@__DIR__, "ref2d.jl"))
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: prepare_interaction
L, λ, β, M = 8.0, 0.5, 1.0, 4
which = ARGS[1]
if which == "contact"
    U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, β / M, λ)
    a = U.grid.a; rmaxU = 0.8
    cfgs = [(a / 20, 45, 4.2)]
else
    U = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8), 2, β / M, λ)
    a = 0.4; rmaxU = 1.6
    cfgs = [(0.4 / 100, 50, 4.4)]
end
for (dr, mmax, Rd) in cfgs
    t = @elapsed r = polar_ref(U, rmaxU, a, L, λ, β, M; Rd, dr, mmax, bins = (12, 3.0))
    println(which, " dr=", dr, " r2=", r.r2, " E=", r.energy, " t=", round(t, digits = 1)); println("  g bins ", round.(r.gb, digits = 5))
    flush(stdout)
end

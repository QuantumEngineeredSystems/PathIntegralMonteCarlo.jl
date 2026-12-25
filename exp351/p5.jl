include(joinpath(@__DIR__, "ref2d.jl"))
using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: prepare_interaction
L, λ, β, M = 8.0, 0.5, 1.0, 4
U = prepare_interaction(ContactInteraction(2.0; rmax = 0.8, ngrid = 24), 2, β / M, λ)
a = U.grid.a
for (dr, mmax, Rd) in ((0.016, 60, 4.8), (0.008, 60, 4.8), (0.008, 90, 5.6))
    t = @elapsed r = polar_ref(U, 0.8, a, L, λ, β, M; Rd, dr, mmax, bins = (12, 3.0))
    println(dr, " ", mmax, " ", Rd, " r2=", r.r2, " E=", r.energy, " ΔZ/Zf=", r.ΔZ / r.Zfree, " edge=", r.Δdiag_edge, " t=", round(t, digits = 1))
    println("  g bins ", round.(r.gb, digits = 5))
end

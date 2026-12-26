# One exact end-to-end case of the frozen adapted ladder: adapt the interior points of a ladder in β, measure, and compare
# each rung with the exact finite-M energy (docs/derivations.md §21). The ladder is exact for any fixed points (the
# properties of system/tempering); what this adds is that the adaptation leaks nothing into the measurement: a rung
# rebuilt with stale caches, or a schedule that moved during measure!, would bias the rungs it touched. The coordinate
# is irrelevant to that, because the adaptation is coordinate-free (the rebuild is checked on the Gaussian model in
# adaptive_tempering.jl). Each assertion compares with the error bar of the estimate at 5 standard deviations
# (false-failure probability below 6e-7).
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "β ladder with adapted interior points, exact energy at every rung" begin
    M, dim, κ = 8, 2, 1.0
    build(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, L = 16.0, dim, seed, initial_extent = 2.0)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), [0.3, 0.6, 1.2, 2.0]; seed = 41)
    thermalise!(t; steps = 20_000, swap_every = 25, executor = ThreadedEx(), adapt = 3)
    βs = ladder_points(t)
    @test issorted(βs) && βs[1] == 0.3 && βs[end] == 2.0
    obs = [(; E = ThermodynamicEnergy(t[i])) for i in eachindex(t)]
    measure!(t, obs; steps = 40_000, swap_every = 25, every = 10, executor = ThreadedEx())
    @test ladder_points(t) == βs
    for (i, β) in enumerate(βs)
        @test check_invariants(t[i])
        @test agrees(estimate(obs[i].E), exact_energy_2(β, M, dim; κ, bosons = true); nσ = 5)
    end
end

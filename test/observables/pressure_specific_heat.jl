# Pressure and SpecificHeat against exact finite-M results: free bosons on the torus and a
# harmonic pair on a ring (Primitive, Takahashi-Imada, Chin) for the pressure, ideal and
# interacting bosons in a trap and on the torus for the specific heat, and the refusals.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

# -∂E/∂β β² at fixed M for an exact energy E(β), by a central difference
heat_capacity(energy, β, M; h = 1.0e-4) = -β^2 * (energy(β + h) - energy(β - h)) / 2h

# (1/β) ∂_L ln Z / (d L^(d-1)) from ln Z(L), by a central difference
pressure_from(lnz, β, L, d; h = 0.01) = (lnz(L + h) - lnz(L - h)) / 2h / (β * d * L^(d - 1))

@testset "SpecificHeat and Pressure: refusals" begin
    trap = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, L = 12.0, dim = 1, seed = 1)
    box = System(NoPotential(); N = 2, M = 4, β = 1.0, L = 4.0, dim = 1, seed = 1)
    @test SpecificHeat(trap) isa SpecificHeat
    @test Pressure(box) isa Pressure
    # the pressure needs a box without an external potential
    @test_throws ArgumentError Pressure(trap)
    lattice = System(OpticalLattice(4.0, lattice_angles(1); scale = 0.5); N = 2, M = 4, β = 1.0, L = 4.0, seed = 1)
    @test_throws ArgumentError Pressure(lattice)
    # exact pair propagators, which the estimators do not cover
    rods = System(NoPotential(), HardRodInteraction(0.2); N = 2, M = 8, β = 1.0, L = 4.0, dim = 1, seed = 1)
    @test_throws "not supported for exact pair propagators" Pressure(rods)
    @test_throws ArgumentError SpecificHeat(rods)
    contact = System(NoPotential(), ContactInteraction(1.0; rmax = 1.0, ngrid = 16); N = 2, M = 8, β = 1.0, L = 12.0, dim = 2, seed = 1)
    @test_throws ArgumentError Pressure(contact)
    @test_throws ArgumentError SpecificHeat(contact)
    ewald = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 2, M = 4, β = 1.0, L = 6.0, dim = 3, seed = 1)
    @test_throws ArgumentError Pressure(ewald)
    @test_throws ArgumentError SpecificHeat(ewald)
    # a primitive pair potential cut off with a jump has no pair gradient: its volume derivative has a boundary term
    cut = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test_throws ArgumentError Pressure(cut)
    @test SpecificHeat(cut) isa SpecificHeat
    shifted = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce); N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test Pressure(shifted) isa Pressure
    # a primitive pair potential with its gradient is covered
    harmonic = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 4, β = 1.0, L = 4.0, dim = 1, seed = 1)
    @test Pressure(harmonic) isa Pressure
    # the grand-canonical ensemble is refused
    gc = System(NoPotential(); N = 2, M = 4, β = 1.0, L = 4.0, dim = 1, seed = 1, ensemble = GrandCanonical(0.5; capacity = 4))
    @test_throws ArgumentError Pressure(gc)
    @test_throws ArgumentError SpecificHeat(gc)
    # an observable built for another temperature is refused
    other = SpecificHeat(System(HarmonicTrap(1.0); N = 2, M = 4, β = 2.0, L = 12.0, dim = 1, seed = 1))
    @test_throws ArgumentError measure!(trap, (Displace(0.5),), (other,); steps = 10)
end

@testset "SpecificHeat: ideal bosons in a trap, Primitive" begin
    N, M, β, d = 3, 6, 1.0, 2
    s = System(HarmonicTrap(1.0); N, M, β, dim = d, L = 16.0, seed = 11, initial_extent = 1.0)
    c, e = sample!(s, (Displace(0.5), Reshape(4), Permute(3)), (SpecificHeat(s), ThermodynamicEnergy(s)); steps = 200_000)
    exact = heat_capacity(b -> first(trapped_bosons(b, M, d, N)), β, M)
    est = estimate(c)
    @info "specific heat, trapped bosons" exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
    @test agrees(estimate(e), first(trapped_bosons(β, M, d, N)))
end

# κ = 0 has no pair potential, so the force term is that of the trap and goes through the
# per-bead curvature, which at β = 4 shifts C by 20 standard errors; κ > 0 couples the forces and goes through the force sum of the slices
@testset "SpecificHeat: bosons in a trap, $name, κ = $κ" for (name, action, energy, κ, β, seed) in (
        ("Takahashi-Imada", TakahashiImada(), (b, M, d, κ) -> ti_energy_2(b, M, d; κ, bosons = true), 2.0, 2.0, 12),
        ("Chin", Chin(; α = 0.25), (b, M, d, κ) -> chin_energy_2(b, M, d, 0.25; κ, bosons = true), 2.0, 2.0, 13),
        ("Takahashi-Imada", TakahashiImada(), (b, M, d, κ) -> ti_energy_2(b, M, d; κ, bosons = true), 0.0, 4.0, 15),
        ("Chin", Chin(; α = 0.25), (b, M, d, κ) -> chin_energy_2(b, M, d, 0.25; κ, bosons = true), 0.0, 4.0, 16),
    )
    M, d = 4, 1
    interaction = κ == 0 ? NoInteraction() : HarmonicInteraction(κ)
    s = System(HarmonicTrap(1.0), interaction; N = 2, M, β, L = 40.0, dim = d, action, seed, initial_extent = 2.0)
    c, = sample!(s, (Displace(0.5), Reshape(4), Permute(2)), (SpecificHeat(s),); steps = 200_000)
    exact = heat_capacity(b -> energy(b, M, d, κ), β, M)
    est = estimate(c)
    @info "specific heat, $name, κ = $κ" exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

@testset "SpecificHeat: free bosons on a torus with coarse links, images" begin
    # one link reaches half way round the box with probability about 0.1, so the images of a link
    # carry weight and enter the second derivative; the free energy does not depend on M
    N, M, β, L, λ, d = 2, 3, 1.0, 2.0, 0.5, 2
    s = System(NoPotential(); N, M, β, L, λ, dim = d, seed = 14)
    c, = sample!(s, (Displace(0.7), Reshape(2), Permute(2)), (SpecificHeat(s),); steps = 300_000)
    exact = heat_capacity(b -> first(free_bosons(b, L, λ, d, N)), β, M)
    est = estimate(c)
    @info "specific heat, free bosons on the torus" exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

@testset "Pressure: free bosons on a torus, M = $M" for (M, L, seed) in ((8, 3.0, 21), (3, 2.5, 22))
    N, β, λ, d = 3, 1.0, 0.5, 2
    s = System(NoPotential(); N, M, β, L, λ, dim = d, seed)
    p, = sample!(s, (Displace(0.7), Reshape(2), Permute(3)), (Pressure(s),); steps = 300_000)
    lnz(l) = log(canonical_partition_functions(k -> free_cycle(k, β, l, λ).z^d, N)[end])
    exact = pressure_from(lnz, β, L, d)
    est = estimate(p)
    @info "pressure, free bosons on the torus" M exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

# The Chin case at β = 4 has slice weights c_j that change the pressure by many standard errors
@testset "Pressure: harmonic pair on a ring, $name" for (name, action, bosons, seed, β, κ, L) in (
        ("Primitive, distinguishable", Primitive(), false, 31, 2.0, 3.0, 2.0),
        ("Primitive, bosons", Primitive(), true, 32, 2.0, 3.0, 2.0),
        ("Takahashi-Imada, bosons", TakahashiImada(), true, 33, 2.0, 3.0, 2.0),
        ("Chin, bosons", Chin(; α = 0.25), true, 34, 2.0, 3.0, 2.0),
        ("Chin, bosons, β = 4", Chin(; α = 0.25), true, 35, 4.0, 3.0, 2.5),
    )
    M, λ = 4, 0.5
    τ = β / M
    c(j) = action isa Chin ? first(PathIntegralMonteCarlo.slice_weights(action, j)) : 1.0
    f(j) = action isa Chin ? last(PathIntegralMonteCarlo.slice_weights(action, j)) : action isa TakahashiImada ? 1 / 12 : 0.0
    # τ W_j(r) = τ c_j κ r²/2 + τ³λ d_j |F|², with |F|² = 2κ²r² on the ring
    bead(j, r) = τ * c(j) * κ * r^2 / 2 + τ^3 * λ * f(j) * 2κ^2 * r^2
    lnz(l) = pair_ring_lnz(bead, l, λ, τ, M; n = 32, bosons)
    exact = pressure_from(lnz, β, L, 1)
    s = System(NoPotential(), HarmonicInteraction(κ); N = 2, M, β, L, λ, dim = 1, action, seed)
    moves = bosons ? (Displace(0.5), Reshape(3), Permute(2)) : (Displace(0.5), Reshape(3))
    p, = sample!(s, moves, (Pressure(s),); steps = 600_000)
    est = estimate(p)
    @info "pressure, harmonic pair on a ring, $name" exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

@testset "Pressure: a table that ends below the cutoff is refused" begin
    r = collect(0.0:0.05:0.6)
    V = TabulatedPairPotential(r, [3.0 * x^2 / 2 for x in r])
    # the shifted-force cut potential would jump at the end of the table
    @test_throws ArgumentError PrimitivePairInteraction(V; rmax = 0.9, cutoff = CutoffMode.ShiftedForce)
    @test_throws ArgumentError PairPotentialInteraction(V; rmax = 0.9, cutoff = CutoffMode.ShiftedForce)
    # a table that vanishes (with its derivative) at its end is continuous for any cutoff beyond it
    Vz = TabulatedPairPotential(r, zeros(length(r)))
    @test PrimitivePairInteraction(Vz; rmax = 0.9, cutoff = CutoffMode.ShiftedForce) isa PrimitivePairInteraction
    # at the end of the table the cut is continuous
    @test PrimitivePairInteraction(V; rmax = 0.6, cutoff = CutoffMode.ShiftedForce) isa PrimitivePairInteraction
end

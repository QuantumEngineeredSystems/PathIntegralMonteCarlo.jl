# Pressure and SpecificHeat against exact finite-M results: free bosons on the torus and a
# harmonic pair on a ring (Primitive, Takahashi-Imada, Chin) for the pressure, ideal and
# interacting bosons in a trap and on the torus for the specific heat, and the refusals.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: interaction_tail_energy, log_weight, observe!, prepare_interaction
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "hard_rods.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

# -∂E/∂β β² at fixed M for an exact energy E(β), by a central difference
heat_capacity(energy, β, M; h = 1.0e-4) = -β^2 * (energy(β + h) - energy(β - h)) / 2h

# (1/β) ∂_L ln Z / (d L^(d-1)) from ln Z(L), by a central difference
pressure_from(lnz, β, L, d; h = 0.01) = (lnz(L + h) - lnz(L - h)) / 2h / (β * d * L^(d - 1))

@testset "SpecificHeat and Pressure: refusals" begin
    trap = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 1), seed = 1)
    box = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1)
    @test SpecificHeat(trap) isa SpecificHeat
    @test Pressure(box) isa Pressure
    # the pressure needs a box without an external potential
    @test_throws ArgumentError Pressure(trap)
    lattice = System(OpticalLattice(4.0, lattice_angles(1); scale = 0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 1)
    @test_throws ArgumentError Pressure(lattice)
    # exact pair propagators: supported (except tables with outer jump or moving core for Pressure)
    rods = System(NoPotential(), HardRodInteraction(0.2); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1)
    @test Pressure(rods) isa Pressure
    @test SpecificHeat(rods) isa SpecificHeat
    ll = System(NoPotential(), LiebLinigerInteraction(2.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1)
    @test Pressure(ll) isa Pressure
    @test SpecificHeat(ll) isa SpecificHeat
    isq = System(NoPotential(), InverseSquareInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 1)
    @test Pressure(isq) isa Pressure
    @test SpecificHeat(isq) isa SpecificHeat
    contact_cut = System(NoPotential(), ContactInteraction(1.0; rmax = 1.0, ngrid = 16); N = 2, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 1)
    @test_throws "has a discontinuity" Pressure(contact_cut)
    @test SpecificHeat(contact_cut) isa SpecificHeat
    contact_smooth = System(NoPotential(), ContactInteraction(1.0; rmax = 2.5, ngrid = 16); N = 2, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 1)
    @test Pressure(contact_smooth) isa Pressure
    @test SpecificHeat(contact_smooth) isa SpecificHeat
    contact_core = System(NoPotential(), ContactInteraction(2.0; rmax = 2.4, ngrid = 8); N = 2, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 1)
    @test_throws "moves its hard core" Pressure(contact_core)
    @test SpecificHeat(contact_core) isa SpecificHeat
    # Ewald interactions: Coulomb and coreless dipoles support both; hard-core dipoles refuse Pressure (core jump)
    ewald = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1)
    @test Pressure(ewald) isa Pressure
    @test SpecificHeat(ewald) isa SpecificHeat
    dip_core = System(NoPotential(), EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 1)
    @test_throws "not supported for anisotropic interaction" Pressure(dip_core)
    @test SpecificHeat(dip_core) isa SpecificHeat
    dip_ti = System(NoPotential(), EwaldDipolarInteraction(0.5; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 1)
    @test Pressure(dip_ti) isa Pressure
    @test SpecificHeat(dip_ti) isa SpecificHeat
    # InteractionSum inherits Pressure and SpecificHeat by composition
    sum_ewald = System(NoPotential(), InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-4), HarmonicInteraction(0.3)); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.25), seed = 1)
    @test Pressure(sum_ewald) isa Pressure
    @test SpecificHeat(sum_ewald) isa SpecificHeat
    sum_exact = System(NoPotential(), InteractionSum(LiebLinigerInteraction(2.0), HarmonicInteraction(0.3)); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 1)
    @test Pressure(sum_exact) isa Pressure
    @test SpecificHeat(sum_exact) isa SpecificHeat
    # a primitive pair potential cut off with a jump has no pair gradient: its volume derivative has a boundary term
    cut = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, seed = 1)
    @test_throws ArgumentError Pressure(cut)
    @test SpecificHeat(cut) isa SpecificHeat
    shifted = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce); N = 2, M = 20, β = 0.5, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, seed = 1)
    @test Pressure(shifted) isa Pressure
    # a primitive pair potential with its gradient is covered
    harmonic = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1)
    @test Pressure(harmonic) isa Pressure
    # the heat capacity at fixed N needs the canonical ensemble
    gc = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1, ensemble = GrandCanonical(0.5; capacity = 4))
    @test_throws ArgumentError SpecificHeat(gc)
    # an observable built for another temperature is refused
    other = SpecificHeat(System(HarmonicTrap(1.0); N = 2, M = 4, β = 2.0, cell = Box(Periodic(12.0); dim = 1), seed = 1))
    @test_throws ArgumentError measure!(trap, (Displace(0.5),), (other,); steps = 10)
end

@testset "SpecificHeat: ideal bosons in a trap, Primitive" begin
    N, M, β, d = 3, 6, 1.0, 2
    s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(16.0); dim = d), seed = 11, initial_extent = 1.0)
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
    s = System(HarmonicTrap(1.0), interaction; N = 2, M, β, cell = Box(Periodic(40.0); dim = d), action, seed, initial_extent = 2.0)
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
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed = 14)
    c, = sample!(s, (Displace(0.7), Reshape(2), Permute(2)), (SpecificHeat(s),); steps = 300_000)
    exact = heat_capacity(b -> first(free_bosons(b, L, λ, d, N)), β, M)
    est = estimate(c)
    @info "specific heat, free bosons on the torus" exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

# In the grand-canonical ensemble the derivative is that of ln Ξ at fixed μ, with the empty box among the samples
@testset "Pressure: free bosons on a torus, M = $M, $(nameof(typeof(ensemble)))" for (M, L, seed, ensemble) in (
        (8, 3.0, 21, Canonical()), (3, 2.5, 22, Canonical()), (3, 2.5, 23, GrandCanonical(-0.5; capacity = 5)),
    )
    N, β, λ, d = 3, 1.0, 0.5, 2
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed, ensemble)
    grand = ensemble isa GrandCanonical
    moves = grand ? (Displace(0.7), Reshape(2), OpenClose(2; sector_weight = 0.3), AdvanceRecede(2), Swap(2)) : (Displace(0.7), Reshape(2), Permute(3))
    p, = sample!(s, moves, (Pressure(s),); steps = 300_000)
    lnz(l) = grand ? log(evalpoly(exp(β * -0.5), canonical_partition_functions(k -> free_cycle(k, β, l, λ).z^d, 5))) :
        log(canonical_partition_functions(k -> free_cycle(k, β, l, λ).z^d, N)[end])
    exact = pressure_from(lnz, β, L, d)
    est = estimate(p)
    @info "pressure, free bosons on the torus" M exact est pull = (est.mean - exact) / est.error
    @test agrees(est, exact)
end

# The Chin case at β = 4 has slice weights c_j that change the pressure by many standard errors
# The self energy enters the pressure once per particle and the tail once per pair, at the particle number of the
# configuration: the worm moves take a system of three particles to two and to four, and the sample of both is the finite
# difference of `log_weight` under the scaling of the beads and the cell. The tail is that of a cutoff that scales with
# the cell (docs/derivations.md §55.4), while `log_weight` keeps the cutoff, so its derivative with respect to it is added.
@testset "Pressure: $name at a particle number other than the first" for (name, U, L, β, λ, μ, tail) in (
        ("Ewald self energy", EwaldCoulombInteraction(1.0; tol = 1.0e-4), 6.0, 1.0, 0.5, -1.5, x -> 0.0),
        (
            "tail correction", PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 12, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected), 12.0, 0.5, 6.0596, -1.8,
            x -> interaction_tail_energy(prepare_interaction(PrimitivePairInteraction(AzizPotential(); rmax = 3.0 * x, cutoff = CutoffMode.TailCorrected), 3, 0.5 / 6, 6.0596, Box(Periodic(12.0); dim = 3))),
        ),
    )
    d, M, h = 3, 6, 2.0e-5
    s = System(NoPotential(), U; N = 3, M, β, cell = Box(Periodic(L); dim = d), λ, seed = 24, ensemble = GrandCanonical(μ; capacity = 6))
    moves = worm_moves(s)
    derivative(f) = (4 * (f(1 + h / 2) - f(1 - h / 2)) / h - (f(1 + h) - f(1 - h)) / 2h) / 3
    checked = Set{Int}()
    for _ in 1:2_000
        checked == Set((2, 4)) && break
        thermalise!(s, moves; steps = 20)
        n = nparticles(s)
        sector(s) == Sector.Z && n in (2, 4) && !(n in checked) || continue
        p = Pressure(s)
        observe!(p, s)
        observe!(p, s)
        flow = derivative(x -> log_weight(s; U, scale = x, scale_cell = true)) - β * n * (n - 1) / 2 * derivative(tail)
        @test estimate(p).mean ≈ (d * n * M + flow) / (d * β * L^d) atol = 1.0e-6 * (d * n * M + abs(flow)) / (d * β * L^d)
        push!(checked, n)
    end
    @test checked == Set((2, 4))
end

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
    s = System(NoPotential(), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ, action, seed)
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

@testset "Pressure and SpecificHeat: two hard rods on a ring (exact propagator)" begin
    a, M, β, L, λ = 0.4, 6, 1.0, 5.2, 0.5
    s = System(NoPotential(), HardRodInteraction(a); N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 41)
    moves = worm_moves(s)
    p, c = sample!(s, moves, (Pressure(s), SpecificHeat(s)); steps = 250_000)
    exact_p = pressure_from(l -> log(hard_rod_pair(a, β, l; λ).Z), β, L, 1)
    exact_c = heat_capacity(b -> hard_rod_pair(a, b, L; λ).energy, β, M)
    ep, ec = estimate(p), estimate(c)
    @info "hard rods on a ring" exact_p ep pull_p = (ep.mean - exact_p) / ep.error exact_c ec pull_c = (ec.mean - exact_c) / ec.error
    @test agrees(ep, exact_p)
    @test agrees(ec, exact_c)
end

@testset "SpecificHeat: two Lieb-Liniger bosons in a trap (exact propagator)" begin
    g, M, β = 2.0, 4, 1.0
    s = System(HarmonicTrap(1.0), LiebLinigerInteraction(g); N = 2, M, β, cell = Box(Periodic(24.0); dim = 1), seed = 42, initial_extent = 1.5)
    c, = sample!(s, (Displace(0.5), Reshape(3), Permute(2)), (SpecificHeat(s),); steps = 200_000)
    exact = heat_capacity(b -> trapped_pair(g, b, M; n = 81, X = 7.0, bosons = true).energy, β, M)
    ec = estimate(c)
    @info "Lieb-Liniger trapped pair specific heat" exact ec pull = (ec.mean - exact) / ec.error
    @test agrees(ec, exact)
end

# Short-distance order composition for InteractionSum (issue #422): a user pair potential whose
# repulsive divergence strictly beats -2D/r³ (e.g. r⁻¹²) or a hard core bounds coreless dipoles.
struct RepulsivePowerPotential <: PathIntegralMonteCarlo.AbstractPairPotential
    c::Float64
    p::Float64
end
PathIntegralMonteCarlo.pair_potential(V::RepulsivePowerPotential, r::Float64) = r == 0.0 ? Inf : V.c / r^V.p
PathIntegralMonteCarlo.has_gradient(::RepulsivePowerPotential) = true
PathIntegralMonteCarlo.pair_potential_derivative(V::RepulsivePowerPotential, r::Float64) = -V.p * V.c / r^(V.p + 1)
PathIntegralMonteCarlo.repulsion_order(V::RepulsivePowerPotential) = V.p

@testset "InteractionSum: has_unbounded_attraction short-distance orders (#422)" begin
    dip = EwaldDipolarInteraction(0.5; tol = 1.0e-4)
    r12 = PrimitivePairInteraction(RepulsivePowerPotential(1.0e-3, 12.0); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    r3 = PrimitivePairInteraction(RepulsivePowerPotential(1.0e-3, 3.0); rmax = 2.5)
    coulomb = EwaldCoulombInteraction(1.0; tol = 1.0e-4)
    hc = PairPotentialInteraction(HardCorePotential(0.3); rmax = 2.0, ngrid = 8, nangle = 4, nsquare = 2)
    # r⁻¹² strictly dominates -2D/r³: bounded on a slice without a force term
    sum_r12 = InteractionSum(dip, r12)
    @test !PathIntegralMonteCarlo.has_unbounded_attraction(PathIntegralMonteCarlo.prepare_interaction(sum_r12, 3, 0.2, 0.5, Box(Periodic(6.0); dim = 3)))
    @test System(NoPotential(), sum_r12; N = 2, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Primitive(), seed = 1) isa System
    @test System(NoPotential(), sum_r12; N = 2, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.0), seed = 1) isa System
    @test System(NoPotential(), sum_r12; N = 2, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 1.0), seed = 1) isa System
    # A hard core excludes r → 0 completely and bounds coreless dipoles
    sum_hc = InteractionSum(dip, hc)
    @test !PathIntegralMonteCarlo.has_unbounded_attraction(PathIntegralMonteCarlo.prepare_interaction(sum_hc, 3, 0.2, 0.5, Box(Periodic(6.0); dim = 3)))
    @test System(NoPotential(), sum_hc; N = 2, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Primitive(), seed = 1) isa System
    # r⁻³ (equal power), Coulomb r⁻¹ (weaker power), and ScaledInteraction(r12, 0) do not bound -2D/r³
    for bad in (InteractionSum(dip, r3), InteractionSum(dip, coulomb), InteractionSum(dip, ScaledInteraction(r12, 0.0)))
        @test PathIntegralMonteCarlo.has_unbounded_attraction(PathIntegralMonteCarlo.prepare_interaction(bad, 3, 0.2, 0.5, Box(Periodic(6.0); dim = 3)))
        @test_throws "has_unbounded_attraction" System(NoPotential(), bad; N = 2, M = 4, β = 0.8, cell = Box(Periodic(6.0); dim = 3), action = Primitive(), seed = 1)
    end
end

@testset "Hard-core second derivative: large-b stability and PairPotentialPropagator" begin
    # Overflow-free evaluation of wall_log_second_operator across b ∈ (355, 700] where expm1(b)^2 overflows.
    U_rod = HardRodInteraction(0.3)
    τ, λ = 0.1, 0.5
    σ = 2λ * τ
    for b in (1.0e-4, 360.0, 698.0, 700.0, 1000.0)
        r = 0.3 + sqrt(b * σ)
        val = PathIntegralMonteCarlo.pair_action_second_derivative(U_rod, r^2, r^2, 0.0, τ, λ)
        @test isfinite(val)
        b >= 698.0 && @test abs(val) < 1.0e-290
    end
    # PairPotentialPropagator(HardCorePotential) at nsquare = 4 hits b ∈ (696.68, 700] on stage 0 of matrix squaring.
    U_hc = PairPotentialInteraction(HardCorePotential(0.3); rmax = 2.5, ngrid = 16, nangle = 8, nsquare = 4)
    M, β, L = 4, 0.4, 6.0
    s = System(NoPotential(), U_hc; N = 2, M, β, cell = Box(Periodic(L); dim = 3), λ, seed = 7)
    x = copy(positions(s))
    x .= 0.0
    for j in 1:M
        x[1, j, 2] = 0.85 + 0.05 * j
        x[2, j, 2] = 0.1 * j
    end
    PathIntegralMonteCarlo.copy_configuration!(s, x, [1, 2])
    c = SpecificHeat(s)
    PathIntegralMonteCarlo.observe!(c, s)
    PathIntegralMonteCarlo.observe!(c, s)
    est = estimate(c).mean
    @test isfinite(est)
    h = 1.0e-4 * τ
    function energy_at_τ(t)
        st = System(NoPotential(), U_hc; N = 2, M, β = M * t, cell = Box(Periodic(L); dim = 3), λ, seed = 7)
        PathIntegralMonteCarlo.copy_configuration!(st, s)
        return first(PathIntegralMonteCarlo.observable_sample_and_derivative(ThermodynamicEnergy(st), st, Parameter.ChemicalPotential))
    end
    ref = -M * τ^2 * (energy_at_τ(τ + h) - energy_at_τ(τ - h)) / (2h)
    @test est ≈ ref rtol = 1.0e-5
end

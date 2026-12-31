# The two-particle reference of test/helpers/pair_reference.jl against the exact results that
# were derived independently of the package's pair action: the Gaussian modes of the harmonic
# pair under each action, the Bethe ansatz and the image-method propagators of the contact and
# the hard rod, the closed-form spectrum of the inverse square, and the grand-canonical ladder.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: prepare_interaction
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger.jl"))
include(joinpath(@__DIR__, "..", "helpers", "hard_rods.jl"))
include(joinpath(@__DIR__, "..", "helpers", "inverse_square.jl"))
include(joinpath(@__DIR__, "..", "helpers", "contact.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

@testset "Harmonic pair, $name, d = $d" for (name, action, exchange, energy) in (
            ("Primitive", Primitive(), exchange_probability, (d, b) -> exact_energy_2(1.0, 8, d; κ = 1.5, bosons = b)),
            ("TakahashiImada", TakahashiImada(), ti_exchange_probability, (d, b) -> ti_energy_2(1.0, 8, d; κ = 1.5, bosons = b)),
            ("Chin", Chin(; α = 0.3), (β, M, d, κ) -> chin_pair_exchange_probability(β, M, d, 0.3, κ), (d, b) -> chin_energy_2(1.0, 8, d, 0.3; κ = 1.5, bosons = b)),
        ), d in 1:3
    ref = pair_reference(τ -> HarmonicInteraction(1.5), action, 1.0, 8; dim = d, n = d == 1 ? 101 : 60, ny = 60, lmax = d == 1 ? 0 : 10)
    # the radial grid converges as h² and the origin is singular in two and three dimensions
    tol = d == 1 ? 1.0e-7 : 2.0e-4
    @test ref.energy_distinguishable ≈ energy(d, false) atol = tol
    @test ref.E[3] ≈ energy(d, true) atol = tol
    @test ref.exchange ≈ exchange(1.0, 8, d, 1.5) atol = tol
end

@testset "Grand-canonical ladder of the harmonic pair" begin
    Z, E = pair_ladder(1.0, 8, 2, 2; κ = 1.5)
    ref = pair_reference(τ -> HarmonicInteraction(1.5), Primitive(), 1.0, 8; dim = 2, n = 60, ny = 60, lmax = 10)
    @test ref.Z ≈ Z rtol = 1.0e-4
    @test ref.E ≈ E atol = 2.0e-4
    μ = 0.3
    @test grand_canonical_weights(ref.Z, 1.0, μ) ≈ grand_canonical_weights(Z, 1.0, μ) rtol = 1.0e-4
end

@testset "Pair actions with independent references in one dimension" begin
    β, M, λ = 1.0, 10, 0.5
    reference(U) = pair_reference(τ -> prepare_interaction(U, 1, τ, λ, Box(Periodic(16.0); dim = 1)), Primitive(), β, M; dim = 1, n = 201, X = 10.0)
    ll = reference(LiebLinigerInteraction(2.0))
    @test ll.energy_distinguishable ≈ trapped_pair(2.0, β, M; n = 201, X = 10.0, bosons = false).energy atol = 1.0e-7
    @test ll.E[3] ≈ trapped_pair(2.0, β, M; n = 201, X = 10.0, bosons = true).energy atol = 1.0e-7
    @test ll.exchange ≈ trapped_pair(2.0, β, M; n = 201, X = 10.0, bosons = true).exchange atol = 1.0e-7
    rods = reference(HardRodInteraction(0.4))
    @test rods.E[3] ≈ trapped_hard_rod_pair(0.4, β, M; n = 100, X = 10.0).energy atol = 1.0e-6
    @test rods.exchange == 0
    sq = reference(InverseSquareInteraction(1.0))
    @test sq.energy_distinguishable ≈ trapped_inverse_square_pair(1.0, β, M, 1; bosons = false).energy atol = 1.0e-6
    @test sq.E[3] ≈ trapped_inverse_square_pair(1.0, β, M, 1; bosons = true).energy atol = 1.0e-6
end

# The values of the three-dimensional hard-sphere pair (a = 0.5, β = 1, M = 8, n = 80 radii, 60
# angle nodes, partial waves up to 14) of the partial-wave helper that this one replaced.
@testset "Hard spheres in three dimensions" begin
    a, β, M, λ = 0.5, 1.0, 8, 0.5
    U = PairPotentialInteraction(HardCorePotential(a); rmax = 2.6, ngrid = 60, nangle = 24)
    ref = pair_reference(τ -> prepare_interaction(U, 3, τ, λ), Primitive(), β, M; dim = 3, n = 80, ny = 60, lmax = 14)
    @test ref.energy_distinguishable ≈ 6.786868245929435 atol = 1.0e-6
    @test ref.E[3] ≈ 6.726929728097158 atol = 1.0e-6
    @test ref.exchange ≈ 0.01575909050922517 atol = 1.0e-7
end

@testset "Contact in two dimensions approaches the continuum spectrum" begin
    β, M, λ = 1.0, 20, 0.5
    U = ContactInteraction(1.0; rmax = 2.5, ngrid = 160)
    ref = pair_reference(τ -> prepare_interaction(U, 2, τ, λ, Box(Periodic(16.0); dim = 2)), Primitive(), β, M; dim = 2, n = 60, ny = 40, lmax = 8)
    # M = 20 differs from the continuum by the O(τ²) error of the trap action, about 10⁻³
    @test ref.energy_distinguishable ≈ exact_contact_energy(β, 1.0; bosons = false) atol = 3.0e-3
    @test ref.E[3] ≈ exact_contact_energy(β, 1.0; bosons = true) atol = 3.0e-3
    @test ref.exchange ≈ exact_contact_exchange(β, 1.0) atol = 1.0e-3
end

@testset "Ring: $name" for (name, U, pair) in (
        ("Lieb-Liniger g = 2", LiebLinigerInteraction(2.0), ring_pair(2.0, 1.0, 5.0)),
        ("hard rods a = 0.4", HardRodInteraction(0.4), hard_rod_pair(0.4, 1.0, 5.0)),
    )
    # without an external potential the pair propagator is exact, so the Bethe ansatz holds at
    # every M up to the images of the links beyond the minimum image, e^{-L²/8σ} = 4·10⁻⁶
    L, β, M, λ = 5.0, 1.0, 4, 0.5
    ref = pair_ring_reference(τ -> prepare_interaction(U, 1, τ, λ, Box(Periodic(L); dim = 1)), Primitive(), β, M; L, n = 24)
    free = free_cycle(1, β, L, λ)
    @test ref.Z[2] ≈ free.z rtol = 1.0e-7
    @test ref.E[2] ≈ free.energy atol = 1.0e-7
    @test ref.Z[3] ≈ pair.Z rtol = 1.0e-4
    @test ref.E[3] ≈ pair.energy atol = 1.0e-4
end

@testset "Ring: harmonic pair equals the primitive diagonal reference" begin
    κ, L, β, M, λ = 1.5, 3.0, 1.0, 6, 0.5
    ref = pair_ring_reference(τ -> HarmonicInteraction(κ), Primitive(), β, M; L, n = 24)
    for bosons in (false, true)
        exact = pair_on_ring(x -> 0.0, r -> κ * r^2 / 2, L, λ, β / M, M; n = 32, bosons)
        @test (bosons ? ref.E[3] : ref.energy_distinguishable) ≈ exact.energy atol = 1.0e-5
    end
    @test ref.exchange ≈ pair_on_ring(x -> 0.0, r -> κ * r^2 / 2, L, λ, β / M, M; n = 32, bosons = true).exchange atol = 1.0e-5
end

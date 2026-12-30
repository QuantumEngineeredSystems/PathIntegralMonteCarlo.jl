# The Lieb-Liniger reference problem (docs/architecture/decisions/0125-reference-problems.md):
# N bosons on a ring with H = -λ Σ ∂² + g Σ δ, whose canonical energy at inverse temperature β
# is exact from the Bethe ansatz (`ring_gas` in test/helpers/lieb_liniger_bethe.jl). The
# solver is checked against four independent results, and two chains of the package against
# its canonical energy at finite β, the table of benchmark/reference_problems/lieb_liniger.jl
# in miniature.
#
# Units: H = λ H_LL with H_LL = -Σ∂² + 2c Σδ, so c = g/(2λ), γ = c/ρ = g/(2λρ), and every
# energy is λ times its Lieb-Liniger value.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "luttinger.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger_bethe.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger_ed.jl"))

@testset "Units: g, λ and c" begin
    # First-order perturbation theory in g, in the units of `System`: ⟨H⟩ = g N(N - 1)/(2L) for
    # the uniform state. A factor 2 in c = g/(2λ) shows as a factor 2 here.
    for (N, L, λ) in ((2, 3.0, 0.5), (4, 6.0, 0.5), (3, 2.0, 1.3))
        g = 1.0e-4
        E = ring_gas_ground_energy(N, L, g; λ)
        @test E ≈ g * N * (N - 1) / (2L) rtol = 1.0e-3
        @test !isapprox(E, 2g * N * (N - 1) / (2L); rtol = 0.1)
        @test !isapprox(E, g * N * (N - 1) / (4L); rtol = 0.1)
        # the first correction is second order and negative, E - E₁ = O(g²)
        @test abs(E - g * N * (N - 1) / (2L)) < g^2 * N^2 * L
    end
    # E depends on g and λ through c = g/(2λ) and the prefactor λ alone
    @test ring_gas_ground_energy(5, 4.0, 3.0; λ = 1.0) ≈ 2 * ring_gas_ground_energy(5, 4.0, 1.5; λ = 0.5) rtol = 1.0e-13
    # the package's own kinetic scale: two particles at g = 0, the free ground state energy 0
    @test ring_gas_ground_energy(2, 3.0, 1.0e-12) < 1.0e-11
    # the reference is for a repulsive interaction: an attractive or vanishing g is refused where it enters
    for g in (0.0, -1.0)
        @test_throws ArgumentError ring_gas_ground_energy(3, 3.0, g)
        @test_throws ArgumentError ring_gas(3, 2.0, 3.0, g)
        @test_throws ArgumentError ring_gas_sectors(3, 2.0, 3.0, g)
        @test_throws ArgumentError bethe_rapidities([-1.0, 0.0, 1.0], 3.0, g)
    end
end

@testset "Ground state: Tonks-Girardeau, thermodynamic limit, two bodies" begin
    # g = Inf: λ (2π/L)² N(N² - 1)/12, free fermions with the boundary condition of the parity of N
    for N in 2:8, λ in (0.5, 1.0)
        @test ring_gas_ground_energy(N, 5.0, Inf; λ) ≈ λ * (2π / 5.0)^2 * N * (N^2 - 1) / 12 rtol = 1.0e-13
    end
    # large coupling: 1/γ expansion E ≈ E_TG (1 - 4/(cL))... only the limit is tested
    @test ring_gas_ground_energy(6, 6.0, 1.0e7) ≈ ring_gas_ground_energy(6, 6.0, Inf) rtol = 1.0e-6
    # N → ∞ at fixed γ = g/(2λρ): E/N = λρ² e(γ) with e(γ) of the Lieb-Liniger integral equation. The
    # finite-N error is O(1/N²), removed by Richardson extrapolation from N = 100 and 200.
    for γ in (0.1, 1.0, 10.0, 100.0)
        f(N) = ring_gas_ground_energy(N, Float64(N), 2 * 0.5 * γ; λ = 0.5) / N / 0.5
        e = lieb_liniger_bethe(γ).e
        @test (4f(200) - f(100)) / 3 ≈ e rtol = 1.0e-6
        @test (f(100) - e) / (f(200) - e) ≈ 4 rtol = 0.01
    end
    # two bodies: the relative-momentum equation of `ring_pair`, an independent solver, in energy and in Z
    for (g, β, L, λ) in ((2.0, 1.0, 4.0, 0.5), (0.3, 2.0, 5.0, 0.5), (5.0, 1.5, 3.0, 0.5), (2.0, 1.0, 4.0, 1.0))
        pair, gas = ring_pair(g, β, L; λ), ring_gas(2, β, L, g; λ)
        @test gas.energy ≈ pair.energy rtol = 1.0e-12
        @test gas.Z ≈ pair.Z rtol = 1.0e-12
    end
end

@testset "Thermal state: canonical energy at finite β" begin
    # the free-fermion partition function by the cycle recursion, independent of the Bethe equations
    for (N, β, L) in ((3, 1.0, 3.0), (4, 2.0, 4.0), (6, 2.0, 6.0), (8, 2.0, 8.0))
        @test ring_gas(N, β, L, Inf).energy ≈ tonks_gas_energy(N, β, L) rtol = 1.0e-11
    end
    # the sum over states is converged in its window: 40/β above the ground state against 50/β
    a, b = ring_gas(4, 2.0, 4.0, 3.0), ring_gas(4, 2.0, 4.0, 3.0; window = 50.0)
    @test a.energy ≈ b.energy rtol = 1.0e-13
    # the thermal correction is not negligible at the β of the table, and goes to zero at large β
    @test ring_gas(4, 2.0, 4.0, 1.0).energy - ring_gas_ground_energy(4, 4.0, 1.0) > 0.05
    @test ring_gas(4, 30.0, 4.0, 1.0).energy ≈ ring_gas_ground_energy(4, 4.0, 1.0) rtol = 1.0e-9
end

# N = 3 at finite coupling against a method that shares nothing with the Bethe equations: exact
# diagonalisation in a plane-wave basis, extrapolated in its cutoff (the error of a contact
# interaction is a/n + b/n², and 1.4·10⁻⁶ and 1.6·10⁻⁵ remain at nmax = 10, g = 1 and 10).
@testset "Three bosons: Bethe ansatz against plane-wave diagonalisation" for g in (1.0, 10.0)
    @test plane_wave_extrapolated(3, 2.0, 3.0, g, 10) ≈ ring_gas(3, 2.0, 3.0, g).energy rtol = 5.0e-5
end

# The winding sectors from the twisted Bethe equations (θ added to every Iⱼ, Fourier transform over θ).
@testset "Winding sectors of the exact ensemble" begin
    for (N, g) in ((3, Inf), (3, 100.0), (6, 100.0))
        r = ring_gas_sectors(N, 2.0, Float64(N), g)
        @test r.full ≈ ring_gas(N, 2.0, Float64(N), g).energy rtol = 1.0e-12
        @test sum(r.probability) ≈ 1 atol = 1.0e-8
        @test r.probability ≈ reverse(r.probability)
        @test r.w2 ≈ sum(W^2 * p for (W, p) in zip(r.windings, r.probability)) rtol = 1.0e-12
        @test r.confined > r.full   # the sector W = 0 alone is hotter
    end
    # the numbers of ADR 0125: N = 6, γ = 100, β = 2
    r = ring_gas_sectors(6, 2.0, 6.0, 100.0)
    @test r.probability[r.windings .== 1][1] ≈ 0.15351 atol = 2.0e-5
    @test r.w2 ≈ 0.32062 atol = 2.0e-5
    @test r.confined ≈ 9.48674 atol = 2.0e-5
    @test r.full ≈ 9.2439 atol = 2.0e-5
    # free fermions on a ring have the same sectors at g = Inf and at g = 10⁴ to the accuracy of c⁻¹
    t = ring_gas_sectors(3, 2.0, 3.0, 1.0e4)
    @test t.w2 ≈ ring_gas_sectors(3, 2.0, 3.0, Inf).w2 rtol = 1.0e-3
end

# One chain at density N/L = 1 and λ = 1/2 (γ = g), measured with the centroid virial energy,
# whose variance does not grow with M, and with the thermodynamic energy.
function reference_chain(N, g, β, M, build, seed; steps)
    L = Float64(N)
    s = System(NoPotential(), LiebLinigerInteraction(g); N, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed)
    E, T = CentroidVirialEnergy(s), ThermodynamicEnergy(s)
    sample!(s, build(s), (E, T); steps)
    return estimate(E), estimate(T)
end

@testset "Two bosons on a ring, g = 1, β = 1: exact at any M, factor 2 in c is seen" begin
    N, g, β, M = 2, 1.0, 1.0, 16
    E, T = reference_chain(N, g, β, M, canonical_moves, 71; steps = 1_000_000)
    exact = ring_gas(N, β, Float64(N), g).energy
    @info "Lieb-Liniger reference, N = 2" exact E T
    @test agrees(E, exact)
    @test agrees(T, exact)
    # the energies of c twice and half as large are far outside the error
    @test !agrees(E, ring_gas(N, β, Float64(N), 2g).energy)
    @test !agrees(E, ring_gas(N, β, Float64(N), g / 2).energy)
end

# Three hard-core bosons on a ring, ρ = 1, β = 1, M = 16 (τ = 1/16). In one dimension every
# permutation but the identity and the cyclic one has crossing worldlines, of zero weight at a
# hard core, so `canonical_moves` never leave the winding sector W = 0 and sample its energy,
# which lies above the canonical one by 0.49; `worm_moves` sample all sectors (ADR 0125).
# The pair-product three-body error at τ = 1/16 is far below the errors here.
@testset "Winding sectors: three hard-core bosons, $name moves" for (name, build, seed) in (("canonical", canonical_moves, 74), ("worm", worm_moves, 75))
    β, M, L = 1.0, 16, 3.0
    exact = ring_gas_sectors(3, β, L, Inf)
    s = System(NoPotential(), HardRodInteraction(0); N = 3, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed)
    E, W = ThermodynamicEnergy(s), WindingNumber(s)
    sample!(s, build(s), (E, W); steps = 1_000_000)
    @info "three hard-core bosons, $name moves" exact.full exact.confined exact.w2 estimate(E) estimate(W)
    if name == "canonical"
        @test estimate(W).mean < 1.0e-6                       # never winds
        @test agrees(estimate(E), exact.confined)            # the energy of the sector W = 0
        @test !agrees(estimate(E), exact.full)
    else
        @test agrees(estimate(W), exact.w2)
        @test agrees(estimate(E), exact.full)
        @test !agrees(estimate(E), exact.confined)
    end
end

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
        @test (4f(200) - f(100)) / 3 ≈ lieb_liniger_bethe(γ).e rtol = 1.0e-6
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

# One chain at density N/L = 1 and λ = 1/2 (γ = g), measured with the centroid virial energy,
# whose variance does not grow with M, and with the thermodynamic energy.
function reference_chain(N, g, β, M, build, seed; steps)
    L = Float64(N)
    s = System(NoPotential(), LiebLinigerInteraction(g); N, M, β, L, λ = 0.5, dim = 1, seed)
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

# Three or more bosons: the pair-product action has a three-body error of order τ², which is
# 2·10⁻³ of E at τ = 1/16, N = 4, γ = 10 and far below the error here; ADR 0125 and
# benchmark/reference_problems/lieb_liniger.jl measure it. The worm moves are used because
# canonical_moves do not reach the cyclic-permutation sector of strongly coupled bosons
# on a ring for N ≥ 6 (ADR 0125).
@testset "Strongly coupled bosons on a ring, worm moves: N = $N, γ = $g" for (N, g, seed, steps) in ((3, 10.0, 72, 1_000_000), (6, 100.0, 73, 3_000_000))
    β, M = 2.0, 32
    E, T = reference_chain(N, g, β, M, worm_moves, seed; steps)
    exact = ring_gas(N, β, Float64(N), g).energy
    @info "Lieb-Liniger reference, N = $N, γ = $g" exact E T
    @test agrees(E, exact)
    @test agrees(T, exact)
end

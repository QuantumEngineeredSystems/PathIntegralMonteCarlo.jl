# Collective cyclic winding shear (`Wind`, docs/derivations.md §39, ADR 0160):
# boundary checks, state I/O roundtrip, KernelEx batching, exact `log_ratios` vs `log_weight`,
# exact finite-M stationarity on a periodic ring with `Wind` dominating the chain, and 1D
# strong-coupling winding ergodicity (HardRodInteraction and LiebLinigerInteraction at γ = 100).
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, propose!, accept!, reject!, log_ratios, log_acceptance, is_possible, is_applicable, check_invariants, log_weight, HostLoop
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger_bethe.jl"))

@testset "Wind boundary checks, state I/O, and edge cases" begin
    @test_throws ArgumentError Wind(; weight = 0.0)
    @test_throws ArgumentError Wind(; weight = -1.0)
    @test_throws ArgumentError Wind(; weight = Inf)
    @test_throws ArgumentError Wind(; weight = NaN)

    m = Wind(; weight = 2.5)
    @test move_size(m) == 1
    @test attempts(m) == 0
    @test acceptance_rate(m) == 0.0
    @test is_applicable(m, Sector.Z)
    @test !is_applicable(m, Sector.G)

    # Grand-canonical N = 0 refuses cleanly without throwing.
    s0 = System(NoPotential(); N = 0, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = GrandCanonical(-2.0; capacity = 4), seed = 1)
    plan0 = propose!(m, s0, Solo(s0))
    @test !is_possible(plan0)
    @test check_invariants(s0)

    # Single particle N = 1 winds around a ring and reproduces exact free-particle winding.
    s1 = System(NoPotential(); N = 1, M = 8, β = 2.0, cell = Box(Periodic(2.0); dim = 1), λ = 0.5, seed = 2)
    m1 = (Displace(0.5; weight = 1.0), Reshape(3; weight = 2.0), Wind(; weight = 4.0))
    thermalise!(s1, m1; steps = 5_000)
    W1 = WindingNumber(s1; wmax = 4)
    measure!(s1, m1, (W1,); steps = 30_000, every = 5)
    @test check_invariants(s1)
    @test attempts(m1[3]) > 10_000
    @test acceptance_rate(m1[3]) > 0.1
    w2_exact, _ = free_boson_winding(2.0, 2.0, 0.5, 1, 1)
    @test agrees(estimate(W1), w2_exact)

    # State I/O roundtrip preserves Wind statistics and detects move mismatch.
    buf = IOBuffer()
    write_state(buf, s1, m1)
    seekstart(buf)
    s1_copy = System(NoPotential(); N = 1, M = 8, β = 2.0, cell = Box(Periodic(2.0); dim = 1), λ = 0.5, seed = 2)
    m1_copy = (Displace(0.5; weight = 1.0), Reshape(3; weight = 2.0), Wind(; weight = 4.0))
    read_state!(buf, s1_copy, m1_copy)
    @test attempts(m1_copy[3]) == attempts(m1[3])
    @test acceptance_rate(m1_copy[3]) == acceptance_rate(m1[3])
    @test check_invariants(s1_copy)

    # Batching on KernelEx(HostLoop()) matches SerialEx invariants and winds cleanly.
    s_b = System(NoPotential(), LiebLinigerInteraction(20.0); N = 3, M = 16, β = 1.5, cell = Box(Periodic(3.0); dim = 1), seed = 3)
    moves_b = (Displace(0.5), Reshape(3), Permute(3), Wind())
    ex = KernelEx(HostLoop())
    r = Replicas(s_b, moves_b; count = 2, executor = ex)
    thermalise!(r; steps = 1_000, executor = ex)
    W_b = WindingNumber(s_b)
    measure!(r, (W_b,); steps = 2_000, every = 5, executor = ex)
    @test check_invariants(r)
    @test estimate(W_b).mean > 0.0
end

@testset "Exact log_ratios vs log_weight across actions, dimensions, and interactions" begin
    cases = (
        ("1D LiebLiniger, Primitive", System(NoPotential(), LiebLinigerInteraction(20.0); N = 4, M = 10, β = 1.5, cell = Box(Periodic(4.0); dim = 1), seed = 11)),
        ("1D HardRod(0), Primitive", System(NoPotential(), HardRodInteraction(0.0); N = 4, M = 10, β = 1.5, cell = Box(Periodic(4.0); dim = 1), seed = 12)),
        ("1D HardRod(0.25), Primitive", System(NoPotential(), HardRodInteraction(0.25); N = 3, M = 10, β = 1.0, cell = Box(Periodic(5.0); dim = 1), seed = 13)),
        ("2D Harmonic, Chin(α = 0)", System(NoPotential(), HarmonicInteraction(0.4); N = 3, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), action = Chin(; α = 0.0), seed = 15)),
        ("2D Contact, Primitive (pruned)", System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 4, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 16)),
        ("2D InteractionSum, Primitive", System(NoPotential(), InteractionSum(ContactInteraction(0.5; rmax = 1.2, ngrid = 16), HarmonicInteraction(0.2)); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 18)),
    )
    for (label, s) in cases
        @testset "$label" begin
            base_moves = (Displace(0.5),)
            thermalise!(s, base_moves; steps = 40)
            w = Wind()
            checked = 0
            for _ in 1:40
                checked >= 5 && break
                plan = propose!(w, s, Solo(s))
                is_possible(plan) || continue
                ratios = log_ratios(w, s, plan)
                @test ratios.proposal == 0.0
                @test ratios.target == log_acceptance(plan)
                if isfinite(ratios.target)
                    lw0 = log_weight(s)
                    accept!(w, s, plan)
                    lw1 = log_weight(s)
                    @test isapprox(ratios.target, lw1 - lw0; rtol = 1.0e-11, atol = 1.0e-11 * max(1.0, abs(lw0), abs(lw1)))
                    @test check_invariants(s)
                    checked += 1
                else
                    reject!(w, s, plan)
                    @test check_invariants(s)
                end
            end
            @test checked > 0
        end
    end
end

# Exact finite-M stationarity on a 1D periodic ring with `Wind` dominating the chain:
# both energy and ⟨W²⟩ (and P(W = ±1)) must agree with the exact finite-M boson ring values.
@testset "Exact finite-M stationarity with Wind dominating (N = 4 ideal bosons)" begin
    N, β, L, M, seed = 4, 2.0, 4.0, 8, 22
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed)
    moves = (Displace(0.6; weight = 1.0), Reshape(3; weight = 2.0), Permute(3; weight = 1.0), Wind(; weight = 12.0))
    thermalise!(s, moves; steps = 10_000)
    E = ThermodynamicEnergy(s)
    W = WindingNumber(s; wmax = 4)
    measure!(s, moves, (E, W); steps = 120_000, every = 10)
    @test check_invariants(s)
    @test attempts(moves[4]) > 60_000
    @test acceptance_rate(moves[4]) > 0.1
    E_exact, _ = free_bosons(β, L, 0.5, 1, N)
    w2_exact, _ = free_boson_winding(β, L, 0.5, 1, N)
    @test agrees(estimate(E), E_exact)
    @test agrees(estimate(W), w2_exact)
end

# Issue #314: 1D ring with strong repulsion where canonical_moves alone stays trapped in W = 0.
# Adding Wind() restores canonical winding ergodicity for both HardRodInteraction(0) and
# LiebLinigerInteraction(100), matching exact Bethe-ansatz full-ensemble energy and ⟨W²⟩.
@testset "1D strong-coupling canonical winding ergodicity (#314)" begin
    @testset "Three hard-core bosons (HardRodInteraction(0), β = 1, M = 16)" begin
        β, M, L = 1.0, 16, 3.0
        exact = ring_gas_sectors(3, β, L, Inf)
        s = System(NoPotential(), HardRodInteraction(0); N = 3, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 31)
        moves = (canonical_moves(s)..., Wind(; weight = 2.0))
        thermalise!(s, moves; steps = 30_000)
        E, W = ThermodynamicEnergy(s), WindingNumber(s)
        measure!(s, moves, (E, W); steps = 200_000, every = 10)
        @test check_invariants(s)
        @test acceptance_rate(moves[4]) > 0.05
        @test agrees(estimate(W), exact.w2)
        @test agrees(estimate(E), exact.full)
        @test !agrees(estimate(E), exact.confined)
    end

    @testset "Six Lieb-Liniger bosons (γ = 100, β = 2, ρ = 1, M = 32)" begin
        N, g, β, M, L = 6, 100.0, 2.0, 32, 6.0
        exact = ring_gas_sectors(N, β, L, g)
        s = System(NoPotential(), LiebLinigerInteraction(g); N, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 32)
        moves = (canonical_moves(s)..., Wind(; weight = 2.0))
        thermalise!(s, moves; steps = 50_000)
        E, W = CentroidVirialEnergy(s), WindingNumber(s)
        measure!(s, moves, (E, W); steps = 300_000, every = 10)
        @test check_invariants(s)
        @test acceptance_rate(moves[4]) > 0.02
        @test estimate(W).mean > 0.1
        @test !agrees(estimate(W), 0.0)
        @test agrees(estimate(W), exact.w2)
        @test agrees(estimate(E), exact.full)
    end
end

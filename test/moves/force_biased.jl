# Force-biased worldline displacement (`ForceBiasedDisplace`, Smart Monte Carlo / MALA;
# docs/derivations.md §49, ADR 0174): boundary validation, exact `log_ratios` vs `log_weight`
# and manual Hastings ratio checks (including torus wrapping, drift capping, fourth-order
# actions, exact propagators, anisotropic Ewald sums, and open worms), exact finite-M
# stationarity with `ForceBiasedDisplace` dominating the chain, adaptive step tuning and
# measurement freeze, state I/O, executors (`SerialEx`, `ThreadedEx`, `KernelEx(HostLoop())`,
# `Tempering`, `TemperingBatch`), and efficiency comparison against plain `Displace`.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, attempt!, propose!, accept!, reject!, log_ratios, log_acceptance,
    is_possible, is_applicable, check_invariants, log_weight, HostLoop
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))
include(joinpath(@__DIR__, "..", "helpers", "worm_references.jl"))

struct NoGradPotential <: PathIntegralMonteCarlo.AbstractPotential end
PathIntegralMonteCarlo.potential(::NoGradPotential, x::AbstractVector{Float64}) = 0.5 * sum(abs2, x)
PathIntegralMonteCarlo.virial(::NoGradPotential, x::AbstractVector{Float64}) = sum(abs2, x)

# Inversion-symmetric anisotropic pair potential, tabulated at two time steps.
struct AnisotropicGaussian <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential
    ay::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisotropicGaussian, x::Float64, y::Float64, z::Float64) = 1.5 * exp(-(x^2 + V.ay * y^2 + 2 * z^2))
anisotropic(ay) = AnisotropicPairInteraction(AnisotropicGaussian(ay); rmax = 2.5, ngrid = 24, cutoff = CutoffMode.ShiftedForce, tau_factors = (1.0, 2.0))

@testset "ForceBiasedDisplace construction and boundary validation" begin
    @test_throws ArgumentError ForceBiasedDisplace(0.0)
    @test_throws ArgumentError ForceBiasedDisplace(-0.5)
    @test_throws ArgumentError ForceBiasedDisplace(Inf)
    @test_throws ArgumentError ForceBiasedDisplace(NaN)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; bias = -0.1)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; bias = Inf)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; bias = NaN)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; weight = 0.0)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; weight = -1.0)
    @test_throws ArgumentError ForceBiasedDisplace(0.5; weight = Inf)

    m = ForceBiasedDisplace(0.75; bias = 0.8, weight = 2.5)
    @test move_size(m) == 0.75
    @test attempts(m) == 0
    @test acceptance_rate(m) == 0.0
    @test is_applicable(m, Sector.Z)
    @test is_applicable(m, Sector.G)

    # Refuses potentials without gradients.
    s_ng = System(NoGradPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 1)
    @test_throws ArgumentError thermalise!(s_ng, (ForceBiasedDisplace(0.5),); steps = 10)
    @test_throws ArgumentError measure!(s_ng, (ForceBiasedDisplace(0.5),), (); steps = 10)

    # Refuses interactions without pair gradients: CutoffMode.Hard primitive pair potential and
    # EwaldDipolarInteraction with a finite core radius.
    U_hard = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.Hard)
    s_hard = System(NoPotential(), U_hard; N = 2, M = 6, β = 0.5, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 2)
    @test_throws ArgumentError thermalise!(s_hard, (ForceBiasedDisplace(0.5),); steps = 10)

    U_dip = EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4)
    s_dip = System(NoPotential(), U_dip; N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 3)
    @test_throws ArgumentError thermalise!(s_dip, (ForceBiasedDisplace(0.5),); steps = 10)

    # An unshifted cutoff jumps, with or without its tail, and a two-stage move has no screen for the drift.
    U_tail = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.TailCorrected)
    s_tail = System(NoPotential(), U_tail; N = 2, M = 6, β = 0.5, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 2)
    @test_throws ArgumentError thermalise!(s_tail, (ForceBiasedDisplace(0.5),); steps = 10)
    @test_throws ArgumentError DelayedAcceptance(ForceBiasedDisplace(0.5), ShortRangeScreen())

    # Empty grand-canonical system refuses cleanly without throwing.
    s0 = System(HarmonicTrap(1.0); N = 0, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), ensemble = GrandCanonical(-2.0; capacity = 4), seed = 4)
    plan0 = propose!(m, s0, Solo())
    @test !is_possible(plan0)
    @test check_invariants(s0)
end

@testset "ForceBiasedDisplace exact log_ratios vs log_weight and manual Hastings ratio" begin
    # Verify exact Δlog_weight == log_ratios.target and exact manual Hastings ratio across
    # potentials, interactions, actions, torus wrapping, drift capping, and open worms.
    function check_exact_ratios(s, move; nchecks = 25, sector_weight = 1.0)
        checked = 0
        for _ in 1:(10 * nchecks)
            checked >= nchecks && break
            plan = propose!(move, s, Solo())
            is_possible(plan) || continue
            r = log_ratios(move, s, plan)
            @test r.target + r.proposal ≈ log_acceptance(plan) atol = 1.0e-12 rtol = 1.0e-12
            if isfinite(r.target)
                lw0 = log_weight(s; sector_weight)
                accept!(move, s, plan)
                lw1 = log_weight(s; sector_weight)
                @test r.target ≈ lw1 - lw0 atol = 1.0e-11 * max(1.0, abs(lw0)) rtol = 1.0e-11
                checked += 1
            else
                @test r.proposal == 0.0
                reject!(move, s, plan)
            end
        end
        @test checked == nchecks
        @test check_invariants(s)
    end

    # 1. HarmonicTrap + HarmonicInteraction across Primitive, TakahashiImada, and Chin.
    for action in (Primitive(), TakahashiImada(), Chin(; α = 0.35))
        s = System(HarmonicTrap(1.5), HarmonicInteraction(0.8); N = 3, M = 6, β = 1.2, cell = Box(Periodic(12.0); dim = 2), action, seed = 10, initial_extent = 1.5)
        thermalise!(s, (Displace(0.5), Reshape(3), Permute(3)); steps = 200)
        check_exact_ratios(s, ForceBiasedDisplace(0.6))
    end

    # 2. Independent manual check of log_proposal on 1-particle HarmonicTrap (analytical force F = -τ k Σ_j x_j).
    let k = 2.0, σ = 0.4, bias = 1.0, L = 20.0
        s = System(HarmonicTrap(k); N = 1, M = 6, β = 1.2, cell = Box(Periodic(L); dim = 2), seed = 11, initial_extent = 1.5)
        m = ForceBiasedDisplace(σ; bias)
        τ = timestep(s)
        for _ in 1:15
            pos0 = copy(positions(s))
            F0 = -τ * k .* vec(sum(pos0; dims = 2))
            b0 = 0.5 * bias * σ^2 .* F0
            b_max = min(2.5 * σ * sqrt(2.0), 0.5 * L)
            n0 = sqrt(sum(abs2, b0))
            n0 > b_max && (b0 .*= b_max / n0)

            plan = propose!(m, s, Solo())
            r = log_ratios(m, s, plan)
            accept!(m, s, plan)
            pos1 = copy(positions(s))

            # Recover unwrapped shift δ on a large box where |δ| < L/2 with overwhelming probability.
            δ = [pos1[d, 1, 1] - pos0[d, 1, 1] for d in 1:2]
            δ = [x - L * round(x / L) for x in δ]
            F1 = -τ * k .* vec(sum(pos1; dims = 2))
            b1 = 0.5 * bias * σ^2 .* F1
            n1 = sqrt(sum(abs2, b1))
            n1 > b_max && (b1 .*= b_max / n1)

            manual_prop = (sum(abs2, δ .- b0) - sum(abs2, δ .+ b1)) / (2 * σ^2)
            @test r.proposal ≈ manual_prop atol = 1.0e-12 rtol = 1.0e-12
        end
    end

    # 3. Large Gaussian shifts wrapping across the periodic boundary (|δ| > L/2 and |δ| > L):
    # proves the torus involution holds with zero truncation error.
    let V = StandingWaves(2.0, [0.0, π / 2]; spacing = 1.5)
        s = System(V, HarmonicInteraction(0.4); N = 3, M = 6, β = 1.0, cell = Box(Periodic(3.0); dim = 2), seed = 12)
        check_exact_ratios(s, ForceBiasedDisplace(4.5))
    end

    # 4. Very stiff potential triggering drift capping (‖b_0‖ ≫ b_max): finite, exact ratios.
    let s = System(HarmonicTrap(200.0), HarmonicInteraction(50.0); N = 2, M = 6, β = 2.0, cell = Box(Periodic(20.0); dim = 2), seed = 13, initial_extent = 1.0)
        check_exact_ratios(s, ForceBiasedDisplace(0.8))
    end

    # 5. bias = 0 reduces to symmetric Gaussian displacement with log_proposal == 0 identically.
    let s = System(HarmonicTrap(1.5), HarmonicInteraction(0.8); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 14, initial_extent = 1.5)
        m0 = ForceBiasedDisplace(0.5; bias = 0.0)
        for _ in 1:10
            plan = propose!(m0, s, Solo())
            r = log_ratios(m0, s, plan)
            @test r.proposal == 0.0
            lw0 = log_weight(s)
            accept!(m0, s, plan)
            @test r.target ≈ log_weight(s) - lw0 atol = 1.0e-11 rtol = 1.0e-11
        end
    end

    # 6. Exact propagator with CellList pruning (ContactInteraction in OpticalLattice).
    let U = ContactInteraction(1.0; rmax = 1.5, ngrid = 24), V = OpticalLattice(2.0, lattice_angles(1); scale = 0.5)
        s = System(V, U; N = 6, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 15)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end

    # 7. Shifted-force PrimitivePairInteraction (AzizPotential) in 3D.
    let U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
        s = System(NoPotential(), U; N = 4, M = 6, β = 0.5, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 16)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end

    # 8. Anisotropic EwaldCoulombInteraction in 3D (vector gradient) and InteractionSum.
    let U = EwaldCoulombInteraction(1.0; tol = 1.0e-5)
        s = System(NoPotential(), U; N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 17)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end
    let r_tab = collect(range(0.4, 3.0; length = 40)),
            U = InteractionSum(
            ContactInteraction(1.0; rmax = 2.0, ngrid = 24),
            PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 2.5, cutoff = CutoffMode.ShiftedForce),
        )
        s = System(HarmonicTrap(1.0), U; N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 18, initial_extent = 1.5)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end

    # 9. Open worm (Sector.G) in GrandCanonical ensemble.
    let s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), ensemble = GrandCanonical(0.8; capacity = 6), seed = 19, initial_extent = 1.5)
        oc = OpenClose(3; sector_weight = 0.5)
        to_sector!(s, (oc, ForceBiasedDisplace(0.5), Reshape(3)), Sector.G)
        @test sector(s) == Sector.G
        check_exact_ratios(s, ForceBiasedDisplace(0.5); nchecks = 15, sector_weight = 0.5)
    end

    # 10. Rectangular and open cells, open paths with a trial wavefunction, anisotropic pair propagators, and the
    # cycle of an open worm under a pair propagator with a finite range.
    trap, pair = HarmonicTrap(1.0), HarmonicInteraction(0.5)
    for cell in (Box(Periodic(6.0), Periodic(11.0)), Box(Periodic(6.0), Open()), Box(Open(); dim = 2))
        s = System(trap, pair; N = 3, M = 6, β = 1.0, cell, seed = 20, initial_extent = 1.5)
        check_exact_ratios(s, ForceBiasedDisplace(cell == Box(Open(); dim = 2) ? 0.5 : 4.0))
    end
    for (trial, action) in ((GaussianTrial(0.5), Primitive()), (JastrowTrial(0.4), TakahashiImada()), (GaussianTrial(0.5), Chin()))
        s = System(trap, pair; N = 3, M = 7, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action, time = OpenTime(trial), seed = 25, initial_extent = 1.5)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end
    let s = System(trap, anisotropic(1.6); N = 3, M = 6, β = 1.2, cell = Box(Periodic(12.0); dim = 2), λ = 0.5, seed = 26, initial_extent = 1.5)
        check_exact_ratios(s, ForceBiasedDisplace(0.5))
    end
    let U = ContactInteraction(1.0; rmax = 1.5, ngrid = 24)
        s = System(trap, U; N = 3, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), ensemble = GrandCanonical(0.8; capacity = 6), seed = 27, initial_extent = 1.5)
        to_sector!(s, (OpenClose(3; sector_weight = 0.5), Reshape(3)), Sector.G)
        check_exact_ratios(s, ForceBiasedDisplace(0.5); nchecks = 15, sector_weight = 0.5)
    end
end

@testset "the drift follows the gradient of the log-weight" begin
    # For σ → 0 the drift is b = σ² F / 2, so the proposal ratio is -F·δ and cancels the change of the
    # log-weight, F·δ, to first order when F is its gradient. The change is that of `log_weight`, checked above.
    trap = HarmonicTrap(1.0)
    square(L) = Box(Periodic(L); dim = 2)
    helium = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 24, nangle = 8, nsquare = 6, cutoff = CutoffMode.TailCorrected)
    for (name, s) in (
            ("rectangular cell", System(trap, HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0), Open()), seed = 61, initial_extent = 1.5)),
            ("Primitive, open paths", System(trap, HarmonicInteraction(0.5); N = 3, M = 7, β = 1.0, cell = square(12.0), time = OpenTime(ConstantTrial()), seed = 62, initial_extent = 1.5)),
            ("contact, open paths", System(trap, ContactInteraction(1.0; rmax = 2.0, ngrid = 24); N = 3, M = 7, β = 1.0, cell = square(12.0), time = OpenTime(ConstantTrial()), seed = 63, initial_extent = 1.0)),
            ("anisotropic propagator, 2D", System(trap, anisotropic(1.6); N = 3, M = 6, β = 1.2, cell = square(12.0), λ = 0.5, seed = 64, initial_extent = 1.0)),
            ("anisotropic propagator, 3D", System(NoPotential(), anisotropic(1.0); N = 3, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 3), λ = 0.5, seed = 65)),
            ("Lieb-Liniger across the antipode", System(NoPotential(), LiebLinigerInteraction(2.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 1), λ = 0.5, seed = 66)),
            ("Ewald Coulomb and harmonic", System(NoPotential(), InteractionSum(EwaldCoulombInteraction(1.0), HarmonicInteraction(0.3)); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 67)),
            ("helium with its tail", System(NoPotential(), helium; N = 4, M = 6, β = 0.3, cell = Box(Periodic(9.0); dim = 3), λ = 6.0596, seed = 68)),
        )
        thermalise!(s, (Displace(0.5), Reshape(3)); steps = 500)
        move, largest = ForceBiasedDisplace(1.0e-4), 0.0
        for _ in 1:40
            plan = propose!(move, s, Solo())
            r = log_ratios(move, s, plan)
            reject!(move, s, plan)
            largest = max(largest, abs(r.target))
            @test r.target + r.proposal ≈ 0 atol = 1.0e-9 + 1.0e-3 * abs(r.target)
            measure!(s, (Displace(0.5), Reshape(3)), (); steps = 20)
        end
        @test largest > 1.0e-6   # the forces of $name do not vanish
    end
end

@testset "ForceBiasedDisplace exact finite-M stationarity" begin
    # 1. Periodic 1D StandingWaves (exact finite-M transfer matrix energy & density) with
    # ForceBiasedDisplace dominating the chain and large steps wrapping the torus.
    let L = 3.0, β = 2.0, M = 6, λ = 0.5
        V = StandingWaves([3.0 => [π / 1.5]])
        ref = transfer_matrix(V, L, λ, β / M, M; n = 64, dim = 1, action = Primitive())
        s = System(V; N = 1, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 21)
        moves = (ForceBiasedDisplace(0.8; weight = 9), Reshape(3; weight = 1))
        thermalise!(s, moves; steps = 15_000)
        E = ThermodynamicEnergy(s)
        D = Density(s; nbins = 12)
        measure!(s, moves, (E, D); steps = 200_000, every = 10)
        @test agrees(estimate(E), ref.energy)
        exact_bins = bin_average(ref.density, 12)
        d_est = distribution(D)
        z_max = maximum(abs.(d_est.mean .- exact_bins) ./ d_est.error)
        @test z_max < 4.5
        @test check_invariants(s)
    end

    # 2. 2D OpticalLattice under TakahashiImada (exact finite-M transfer matrix energy) with
    # ForceBiasedDisplace dominating the chain.
    let L = 2.0, β = 1.5, M = 4, λ = 0.5
        V = OpticalLattice(3.0, lattice_angles(1); scale = 0.5)
        ref = transfer_matrix(V, L, λ, β / M, M; n = 32, dim = 2, action = TakahashiImada())
        s = System(V; N = 1, M, β, cell = Box(Periodic(L); dim = 2), λ, action = TakahashiImada(), seed = 22)
        moves = (ForceBiasedDisplace(0.6; weight = 9), Reshape(2; weight = 1))
        thermalise!(s, moves; steps = 15_000)
        E = ThermodynamicEnergy(s)
        measure!(s, moves, (E,); steps = 150_000, every = 10)
        @test agrees(estimate(E), ref.energy)
        @test check_invariants(s)
    end

    # 3. 2D HarmonicTrap + HarmonicInteraction under Chin(; α = 0.3) (exact finite-M pair
    # energy via normal modes of the fourth-order Chin action, compared against Displace).
    let β = 1.0, M = 6, κ = 1.5
        s_fb = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(100.0); dim = 2), λ = 0.5, action = Chin(; α = 0.3), seed = 23, initial_extent = 1.5)
        s_dp = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(100.0); dim = 2), λ = 0.5, action = Chin(; α = 0.3), seed = 24, initial_extent = 1.5)
        m_fb = (ForceBiasedDisplace(0.8; weight = 9), Reshape(3), Permute(3))
        m_dp = (Displace(0.8; weight = 9), Reshape(3), Permute(3))
        thermalise!(s_fb, m_fb; steps = 15_000)
        thermalise!(s_dp, m_dp; steps = 15_000)
        E_fb, G_fb = ThermodynamicEnergy(s_fb), PairDistance(s_fb)
        E_dp, G_dp = ThermodynamicEnergy(s_dp), PairDistance(s_dp)
        measure!(s_fb, m_fb, (E_fb, G_fb); steps = 200_000, every = 10)
        measure!(s_dp, m_dp, (E_dp, G_dp); steps = 200_000, every = 10)
        efb, edp = estimate(E_fb), estimate(E_dp)
        gfb, gdp = estimate(G_fb), estimate(G_dp)
        @test abs(efb.mean - edp.mean) < 4 * hypot(efb.error, edp.error)
        @test abs(gfb.mean - gdp.mean) < 4 * hypot(gfb.error, gdp.error)
    end
end

@testset "ForceBiasedDisplace tuning freeze, state I/O, and executors" begin
    # 1. Step tunes during thermalise! and stays strictly frozen during measure!.
    s = System(HarmonicTrap(4.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 1.0)
    m = ForceBiasedDisplace(0.05)
    moves = (m, Reshape(4))
    thermalise!(s, moves; steps = 6_000)
    tuned = move_size(m)
    @test tuned != 0.05
    measure!(s, moves, (ThermodynamicEnergy(s),); steps = 4_000, every = 10)
    @test move_size(m) === tuned
    @test check_invariants(s)

    # 2. State I/O round-trip preserves tuned step, statistics, and rejects bias mismatch.
    buf = IOBuffer()
    write_state(buf, s, moves)
    seekstart(buf)
    s2 = System(HarmonicTrap(4.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 1.0)
    m2 = ForceBiasedDisplace(0.1)
    read_state!(buf, s2, (m2, Reshape(4)))
    @test move_size(m2) === tuned
    @test attempts(m2) == attempts(m)
    @test acceptance_rate(m2) == acceptance_rate(m)
    @test positions(s2) == positions(s)
    @test check_invariants(s2)

    seekstart(buf)
    @test_throws ArgumentError read_state!(buf, s2, (ForceBiasedDisplace(0.1; bias = 0.5), Reshape(4)))

    # 3. Replicas on SerialEx, ThreadedEx, and KernelEx(HostLoop()), plus Tempering and TemperingBatch.
    for ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop()))
        sb = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 32, initial_extent = 1.5)
        mb = (ForceBiasedDisplace(0.6), Reshape(3), Permute(3))
        r = Replicas(sb, mb; count = 2, executor = ex)
        thermalise!(r; steps = 1_000, executor = ex)
        E = ThermodynamicEnergy(sb)
        measure!(r, (E,); steps = 2_000, every = 10, executor = ex)
        @test check_invariants(r)
        @test sample_count(E) == 400
        @test isfinite(estimate(E).mean)
    end

    rung(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β, cell = Box(Periodic(12.0); dim = 2), seed, initial_extent = 1.5)
    t = Tempering(rung, (ForceBiasedDisplace(0.6), Reshape(3)), [0.8, 1.2]; seed = 33)
    thermalise!(t; steps = 400, swap_every = 10, executor = KernelEx(HostLoop()))
    @test all(i -> check_invariants(t[i]), eachindex(t))

    tb = TemperingBatch(rung, (ForceBiasedDisplace(0.6), Reshape(3)), [0.8, 1.2]; ladders = 2, seed = 34)
    thermalise!(tb; steps = 400, swap_every = 10, executor = KernelEx(HostLoop()))
    obs_tb = [(ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb, k)),) for k in 1:2]
    measure!(tb, obs_tb; steps = 400, every = 10, swap_every = 10, executor = KernelEx(HostLoop()))
    @test all(c -> check_invariants(PathIntegralMonteCarlo.chain(tb, c)), 1:PathIntegralMonteCarlo.nchains(tb))
end

@testset "ForceBiasedDisplace improves acceptance at matched step size vs Displace" begin
    # On a stiff harmonic trap + repulsive shifted-force Aziz pair potential, at a matched bare
    # RMS displacement width σ = 0.20 (Displace half-width σ √3 has identical bare variance per
    # coordinate), ForceBiasedDisplace maintains substantially higher acceptance than both
    # uniform Displace and unbiased Gaussian displacement (bias = 0) while sampling the same energy.
    U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    build(seed) = System(HarmonicTrap(12.0), U; N = 4, M = 8, β = 0.5, cell = Box(Periodic(12.0); dim = 3), λ = 6.0596, seed, initial_extent = 1.2)
    σ = 0.2
    s_fb, s_dp, s_rw = build(41), build(42), build(43)
    for s in (s_fb, s_dp, s_rw)
        thermalise!(s, (Displace(0.3), Reshape(4)); steps = 5_000)
    end
    fb = ForceBiasedDisplace(σ; bias = 1.0, weight = 4)
    dp = Displace(σ * sqrt(3.0); weight = 4)
    rw = ForceBiasedDisplace(σ; bias = 0.0, weight = 4)
    E_fb, E_dp, E_rw = ThermodynamicEnergy(s_fb), ThermodynamicEnergy(s_dp), ThermodynamicEnergy(s_rw)
    measure!(s_fb, (fb, Reshape(4)), (E_fb,); steps = 20_000, every = 10)
    measure!(s_dp, (dp, Reshape(4)), (E_dp,); steps = 20_000, every = 10)
    measure!(s_rw, (rw, Reshape(4)), (E_rw,); steps = 20_000, every = 10)
    @test acceptance_rate(fb) > acceptance_rate(dp)
    @test acceptance_rate(fb) > acceptance_rate(rw)
    efb, edp, erw = estimate(E_fb), estimate(E_dp), estimate(E_rw)
    @test abs(efb.mean - edp.mean) < 4 * hypot(efb.error, edp.error)
    @test abs(efb.mean - erw.mean) < 4 * hypot(efb.error, erw.error)
end

@testset "ForceBiasedDisplace move protocol" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 45)
    thermalise!(s, (Displace(1.0), Reshape(4)); steps = 50)
    move = ForceBiasedDisplace(0.4)
    # propose! then accept!/reject! matches attempt! on identical state and RNG.
    s1, s2 = deepcopy(s), deepcopy(s)
    decision = attempt!(move, s2, Solo())
    plan = propose!(move, s1, Solo())
    @test is_possible(plan)
    decision ? accept!(move, s1, plan) : reject!(move, s1, plan)
    @test positions(s1) == positions(s2)
    @test permutation(s1) == permutation(s2)
    @test check_invariants(s1) && check_invariants(s2)
    # Stale, rejected, and accepted plans throw on reuse.
    t = deepcopy(s)
    p1 = propose!(move, t, Solo())
    propose!(move, t, Solo())
    @test_throws ArgumentError accept!(move, t, p1)
    @test_throws ArgumentError reject!(move, t, p1)
    @test_throws ArgumentError log_ratios(move, t, p1)
    t = deepcopy(s)
    p2 = propose!(move, t, Solo())
    reject!(move, t, p2)
    @test_throws ArgumentError accept!(move, t, p2)
    @test_throws ArgumentError reject!(move, t, p2)
    @test positions(t) == positions(s)
    t = deepcopy(s)
    p3 = propose!(move, t, Solo())
    accept!(move, t, p3)
    @test_throws ArgumentError accept!(move, t, p3)
    @test_throws ArgumentError reject!(move, t, p3)
end

# compile-bound
# Two-stage delayed acceptance (`DelayedAcceptance`, docs/derivations.md §57, ADR 0183):
# boundary checks, diagnostics, state I/O, KernelEx batching, zero allocations, exact
# `log_ratios` vs `log_weight` (< 1e-12) and two-stage detailed-balance ratio verification
# (< 1e-12) across all four supported moves (`Displace`, `Reshape`, `Permute`, `Swap`), all
# three screening policies (`ShortRangeScreen`, `CoarseSliceScreen`, `CoarseInteractionScreen`),
# and all three actions (`Primitive`, `TakahashiImada`, `Chin`), plus exact finite-M
# stationarity tests and 3D long-range Ewald / InteractionSum verification.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, propose!, accept!, reject!, log_ratios, log_acceptance,
    is_possible, is_applicable, check_invariants, log_weight, HostLoop, thermalise_sweeps!,
    check_thermalise, copy_configuration!, box_length, AbstractInteraction, is_anisotropic,
    has_bead_terms, bead_term_vec
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger_bethe.jl"))

# Minimal user-defined anisotropic interaction that does not override `prepare_interaction`,
# used to verify that `CoarseInteractionScreen` / `check_screen` enforces `check_bead_terms` (`dim == 3`).
struct DummyAnisotropicScreenInteraction <: AbstractInteraction end
PathIntegralMonteCarlo.is_anisotropic(::DummyAnisotropicScreenInteraction) = true
PathIntegralMonteCarlo.has_bead_terms(::DummyAnisotropicScreenInteraction) = true
PathIntegralMonteCarlo.bead_term_vec(::DummyAnisotropicScreenInteraction, ::Float64, ::Float64, ::Float64) = 0.0

@testset "Boundary checks, diagnostics, state I/O, batching, and allocations" begin
    # Screening policy validation
    @test_throws ArgumentError ShortRangeScreen(0.0)
    @test_throws ArgumentError ShortRangeScreen(-1.0)
    @test_throws ArgumentError ShortRangeScreen(NaN)
    @test_throws ArgumentError CoarseSliceScreen(1)
    @test_throws ArgumentError CoarseSliceScreen(0)
    @test_throws ArgumentError CoarseSliceScreen(-2)
    @test_throws ArgumentError CoarseInteractionScreen(HarmonicInteraction(1.0); stride = 0)
    @test_throws ArgumentError CoarseInteractionScreen(EwaldCoulombInteraction(1.0; tol = 1.0e-4))
    @test_throws ArgumentError CoarseInteractionScreen(ContactInteraction(1.0; rmax = 1.2, ngrid = 8))

    # Unsupported inner moves and invalid weights
    sc = CoarseSliceScreen(2)
    @test_throws ArgumentError DelayedAcceptance(Wind(), sc)
    @test_throws ArgumentError DelayedAcceptance(OpenClose(4), sc)
    @test_throws ArgumentError DelayedAcceptance(AdvanceRecede(2), sc)
    @test_throws ArgumentError DelayedAcceptance(MultiTryDisplace(0.5), sc)
    @test_throws ArgumentError DelayedAcceptance(EventChainDisplace(0.5), sc)
    @test_throws ArgumentError DelayedAcceptance(DelayedAcceptance(Displace(0.5), sc), sc)
    @test_throws ArgumentError DelayedAcceptance(Displace(0.5), sc; weight = 0.0)
    @test_throws ArgumentError DelayedAcceptance(Displace(0.5), sc; weight = -1.0)
    @test_throws ArgumentError DelayedAcceptance(Displace(0.5), sc; weight = Inf)

    # Boundary validation against system M, dim, and per-rung TemperingBatch τ
    s_small = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 1)
    @test_throws ArgumentError thermalise!(s_small, (DelayedAcceptance(Displace(0.5), CoarseSliceScreen(8)),); steps = 10)
    @test_throws ArgumentError thermalise!(s_small, (DelayedAcceptance(Displace(0.5), CoarseInteractionScreen(HarmonicInteraction(0.5); stride = 4)),); steps = 10)
    @test_throws ArgumentError CoarseInteractionScreen(s_small, HarmonicInteraction(0.5); stride = 4)
    @test_throws ArgumentError CoarseInteractionScreen(s_small, DummyAnisotropicScreenInteraction())
    @test_throws ArgumentError check_thermalise(
        s_small, (DelayedAcceptance(Displace(0.5), CoarseInteractionScreen(DummyAnisotropicScreenInteraction())),),
    )

    # TemperingBatch must reject a τ-dependent CoarseInteractionScreen at construction when betas differ from s.β
    sc_tau = CoarseInteractionScreen(s_small, ContactInteraction(1.0; rmax = 1.2, ngrid = 8); stride = 1)
    @test_throws ArgumentError TemperingBatch(s_small, (DelayedAcceptance(Displace(0.5), sc_tau),), [0.8, 1.2])

    # Accessors and applicability
    da_d = DelayedAcceptance(Displace(0.6; weight = 2.0), ShortRangeScreen())
    da_p = DelayedAcceptance(Permute(3), CoarseSliceScreen(2))
    da_sw = DelayedAcceptance(Swap(3), CoarseSliceScreen(2))
    @test move_size(da_d) == 0.6
    @test attempts(da_d) == 0
    @test acceptance_rate(da_d) == 0.0
    @test stage1_acceptance_rate(da_d) == 0.0
    @test stage2_acceptance_rate(da_d) == 0.0
    @test stage2_attempts(da_d) == 0
    @test is_applicable(da_d, Sector.Z) && is_applicable(da_d, Sector.G)
    @test is_applicable(da_p, Sector.Z) && !is_applicable(da_p, Sector.G)
    @test !is_applicable(da_sw, Sector.Z) && is_applicable(da_sw, Sector.G)

    # Grand-canonical N = 0 refuses cleanly without throwing
    s0 = System(NoPotential(); N = 0, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = GrandCanonical(-2.0; capacity = 4), seed = 2)
    plan0 = propose!(da_d, s0, Solo(s0))
    @test !is_possible(plan0)
    @test check_invariants(s0)

    # Diagnostics, tuning, state I/O roundtrip, and zero allocations
    s_ew = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 3)
    m_ew = (
        DelayedAcceptance(Displace(1.0; weight = 2.0), ShortRangeScreen()),
        DelayedAcceptance(Reshape(4; weight = 1.0), CoarseSliceScreen(2)),
        DelayedAcceptance(Permute(4; weight = 1.0), CoarseInteractionScreen(s_ew, EwaldCoulombInteraction(1.0; tol = 1.0e-2); stride = 2)),
    )
    thermalise!(s_ew, m_ew; steps = 800)
    @test check_invariants(s_ew)
    for m in m_ew
        @test attempts(m) > 0
        @test 0 <= stage2_attempts(m) <= attempts(m)
        if stage2_attempts(m) > 0
            @test acceptance_rate(m) ≈ stage1_acceptance_rate(m) * stage2_acceptance_rate(m) atol = 1.0e-14
        end
    end
    @test stage2_attempts(m_ew[1]) < attempts(m_ew[1])

    # Zero allocations in steady-state sweep
    check_thermalise(s_ew, m_ew)
    thermalise_sweeps!(s_ew, m_ew, 20)
    allocs = @allocated thermalise_sweeps!(s_ew, m_ew, 50)
    @test allocs == 0

    # State I/O roundtrip preserves all three stats and detects mismatched screen
    buf = IOBuffer()
    write_state(buf, s_ew, m_ew)
    seekstart(buf)
    s_copy = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 3)
    m_copy = (
        DelayedAcceptance(Displace(1.0; weight = 2.0), ShortRangeScreen()),
        DelayedAcceptance(Reshape(4; weight = 1.0), CoarseSliceScreen(2)),
        DelayedAcceptance(Permute(4; weight = 1.0), CoarseInteractionScreen(s_copy, EwaldCoulombInteraction(1.0; tol = 1.0e-2); stride = 2)),
    )
    read_state!(buf, s_copy, m_copy)
    for k in 1:3
        @test attempts(m_copy[k]) == attempts(m_ew[k])
        @test acceptance_rate(m_copy[k]) == acceptance_rate(m_ew[k])
        @test stage1_acceptance_rate(m_copy[k]) == stage1_acceptance_rate(m_ew[k])
        @test stage2_acceptance_rate(m_copy[k]) == stage2_acceptance_rate(m_ew[k])
        @test stage2_attempts(m_copy[k]) == stage2_attempts(m_ew[k])
        @test move_size(m_copy[k]) == move_size(m_ew[k])
    end
    @test check_invariants(s_copy)

    # Mismatched screen stride throws ArgumentError on read_state!
    seekstart(buf)
    m_bad = (
        DelayedAcceptance(Displace(1.0; weight = 2.0), ShortRangeScreen()),
        DelayedAcceptance(Reshape(4; weight = 1.0), CoarseSliceScreen(4)),
        DelayedAcceptance(Permute(4; weight = 1.0), CoarseInteractionScreen(s_copy, EwaldCoulombInteraction(1.0; tol = 1.0e-2); stride = 2)),
    )
    @test_throws ArgumentError read_state!(buf, s_copy, m_bad)

    # Corrupt DelayedAcceptance stage-counter checkpoint is rejected without mutating destination move
    let
        buf_sys = IOBuffer()
        write_state(buf_sys, s_ew)
        n_sys = length(take!(buf_sys))
        buf_one = IOBuffer()
        write_state(buf_one, s_ew, (m_ew[1],))
        bytes = take!(buf_one)
        # Offset: system bytes + section header (4 + 8) + move count (8) + hashes of the type and the 6 fields (56) + step and stats of the inner move (8 + 32) + stats (32)
        off = n_sys + 12 + 8 + 56 + 40 + 32
        s1_att = reinterpret(Int64, bytes[(off + 1):(off + 8)])[1]
        bytes[(off + 1):(off + 8)] = reinterpret(UInt8, [s1_att + 1])
        m_fresh = DelayedAcceptance(Displace(1.0; weight = 2.0), ShortRangeScreen())
        @test_throws ArgumentError read_state!(IOBuffer(bytes), s_copy, (m_fresh,))
        @test attempts(m_fresh) == 0
        @test stage2_attempts(m_fresh) == 0
    end

    # KernelEx(HostLoop()) batching on Replicas and TemperingBatch (KA backend parity is in test/gpu/delayed_acceptance.jl)
    s_b = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 4, initial_extent = 1.5)
    moves_b = (
        DelayedAcceptance(Displace(0.8), CoarseSliceScreen(2)),
        DelayedAcceptance(Reshape(4), ShortRangeScreen(3.0)),
        DelayedAcceptance(Permute(4), CoarseInteractionScreen(s_b, HarmonicInteraction(0.5); stride = 2)),
    )
    ex = KernelEx(HostLoop())
    r = Replicas(s_b, moves_b; count = 2, executor = ex)
    thermalise!(r; steps = 200, executor = ex)
    E_b = ThermodynamicEnergy(s_b)
    measure!(r, (E_b,); steps = 200, every = 5, executor = ex)
    @test check_invariants(r)
    @test isfinite(estimate(E_b).mean)

    tb = TemperingBatch(s_b, moves_b, [0.8, 1.2]; ladders = 2)
    thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
    obs_tb = [(ThermodynamicEnergy(s_b),) for _ in 1:2]
    measure!(tb, obs_tb; steps = 200, every = 10, swap_every = 10, executor = ex)
    @test isfinite(estimate(obs_tb[1][1]).mean)

    # Large finite rcut > sqrt(floatmax(Float64)) must stay finite rather than overflowing rcut^2 to Inf
    let
        s_huge = System(NoPotential(), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 7)
        da_huge = DelayedAcceptance(Displace(0.6), ShortRangeScreen(1.0e200))
        seen_nonzero = 0
        for _ in 1:50
            plan = propose!(da_huge, s_huge, Solo(s_huge))
            is_possible(plan) || continue
            ratios = log_ratios(da_huge, s_huge, plan)
            @test abs(log_acceptance(plan)) <= 1.0e-12
            abs(ratios.proposal) > 1.0e-6 && (seen_nonzero += 1)
            reject!(da_huge, s_huge, plan)
            seen_nonzero >= 3 && break
        end
        @test seen_nonzero >= 3
    end

    # ShortRangeScreen() evaluates finite-cutoff PrimitivePairInteraction terms inside InteractionSum
    # even though interaction_range(PrimitivePairInteraction) == Inf (has_bead_terms == true)
    r_tab = collect(range(0.0, 2.5; length = 33))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 20.0 .* exp.(-2.5 .* r_tab)); rmax = 2.0, cutoff = CutoffMode.ShiftedForce)
    s_sum_tab = System(NoPotential(), InteractionSum(U_tab, HarmonicInteraction(0.0)); N = 3, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 3), seed = 6)
    da_sr_tab = DelayedAcceptance(Displace(0.8), ShortRangeScreen())
    checked_sr = 0
    nonzero_s1 = 0
    for _ in 1:100
        plan = propose!(da_sr_tab, s_sum_tab, Solo(s_sum_tab))
        is_possible(plan) || continue
        ratios = log_ratios(da_sr_tab, s_sum_tab, plan)
        # Stage 1 evaluated the exact PrimitivePairInteraction term, so Δ_full - Δ_1 == 0
        @test abs(log_acceptance(plan)) <= 1.0e-12
        abs(ratios.proposal) > 1.0e-6 && (nonzero_s1 += 1)
        reject!(da_sr_tab, s_sum_tab, plan)
        checked_sr += 1
        (checked_sr >= 5 && nonzero_s1 >= 3) && break
    end
    @test checked_sr >= 5
    @test nonzero_s1 >= 3
end

@testset "Exact log_ratios vs log_weight and two-stage detailed balance ratio" begin
    r_tab = collect(range(0.0, 2.5; length = 33))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.5 .* r_tab)); rmax = 2.2, cutoff = CutoffMode.ShiftedForce)

    # Helper that checks `log_ratios` against `log_weight` to < 1e-12 AND, for inversion-symmetric
    # `Displace` proposals, directly verifies stage-1 antisymmetry Δ_1(x′ → x) == -Δ_1(x → x′)
    # and the exact two-stage detailed-balance ratio using an independent reverse proposal on -x′:
    # applying the identical shift +δ from the saved RNG state to -x′ moves -x′ → -(x′ - δ) = -x.
    function check_oracle(s, move; target_sector = Sector.Z, sector_w = 0.3, ncheck = 6, symmetric_proposal = false)
        checked = 0
        rev_checked = 0
        for _ in 1:300
            checked >= ncheck && (!symmetric_proposal || rev_checked >= 2) && break
            sector(s) == target_sector || break
            s_rev = symmetric_proposal ? deepcopy(s) : s
            plan = propose!(move, s, Solo(s))
            is_possible(plan) || continue
            ratios = log_ratios(move, s, plan)
            Δ2 = log_acceptance(plan)
            @test isapprox(ratios.target + ratios.proposal, Δ2; atol = 1.0e-12, rtol = 1.0e-12)
            if isfinite(ratios.target)
                lw0 = log_weight(s; sector_weight = sector_w)
                accept!(move, s, plan)
                lw1 = log_weight(s; sector_weight = sector_w)
                @test isapprox(ratios.target, lw1 - lw0; rtol = 1.0e-12, atol = 1.0e-12 * max(1.0, abs(lw0), abs(lw1)))
                @test check_invariants(s)
                if symmetric_proposal
                    Δ1 = -ratios.proposal
                    Δfull = ratios.target
                    r_neg = copy(positions(s))
                    c_box = cell(s)
                    for d in axes(r_neg, 1)
                        h = 0.5 * box_length(c_box, d)
                        for p in axes(r_neg, 3), j in axes(r_neg, 2)
                            x = r_neg[d, j, p]
                            r_neg[d, j, p] = x == -h ? -h : -x
                        end
                    end
                    copy_configuration!(s_rev, r_neg, copy(permutation(s)))
                    plan_rev = propose!(move, s_rev, Solo(s_rev))
                    if is_possible(plan_rev)
                        ratios_rev = log_ratios(move, s_rev, plan_rev)
                        Δ1_rev = -ratios_rev.proposal
                        Δ2_rev = log_acceptance(plan_rev)
                        @test isapprox(Δ1_rev, -Δ1; rtol = 1.0e-11, atol = 1.0e-11 * max(1.0, abs(Δ1)))
                        @test isapprox(Δ2_rev, -Δ2; rtol = 1.0e-11, atol = 1.0e-11 * max(1.0, abs(Δ2)))
                        if abs(Δ1) < 30.0 && abs(Δ2) < 30.0 && abs(Δfull) < 30.0
                            lhs = (min(1.0, exp(Δ1)) * min(1.0, exp(Δ2))) / (min(1.0, exp(Δ1_rev)) * min(1.0, exp(Δ2_rev)))
                            @test isapprox(lhs, exp(Δfull); rtol = 1.0e-11, atol = 1.0e-11)
                        end
                        reject!(move, s_rev, plan_rev)
                        rev_checked += 1
                    end
                end
                checked += 1
            else
                reject!(move, s, plan)
                @test check_invariants(s)
            end
        end
        @test checked > 0
        symmetric_proposal && @test rev_checked > 0
    end

    # Closed-sector Z cases across actions, interactions, caching modes, moves, and screens
    z_cases = (
        (
            "3D EwaldCoulomb, Primitive",
            System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6); N = 3, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 11),
            s -> (ShortRangeScreen(), ShortRangeScreen(2.5), CoarseSliceScreen(2), CoarseInteractionScreen(s, EwaldCoulombInteraction(1.0; tol = 1.0e-2); stride = 2)),
        ),
        (
            "3D EwaldCoulomb, TakahashiImada",
            System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 3, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 3), action = TakahashiImada(), seed = 12, initial_extent = 1.2),
            s -> (ShortRangeScreen(), CoarseSliceScreen(2)),
        ),
        (
            "3D EwaldDipolar(rcore = 0.3) + Tabulated, Primitive",
            System(NoPotential(), InteractionSum(U_tab, EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-5)); N = 3, M = 8, β = 1.5, cell = Box(Periodic(4.5); dim = 3), seed = 13, initial_extent = 1.2),
            s -> (ShortRangeScreen(), CoarseSliceScreen(2)),
        ),
        (
            "2D Harmonic, Chin(α = 0.3), cached & uncached",
            System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action = Chin(; α = 0.3), seed = 14, initial_extent = 1.2),
            s -> (ShortRangeScreen(3.0), CoarseSliceScreen(2), CoarseInteractionScreen(s, HarmonicInteraction(0.5); stride = 1), CoarseInteractionScreen(s, HarmonicInteraction(0.5); stride = 2)),
        ),
        (
            "2D Harmonic, Chin(α = 0.3), uncached",
            System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action = Chin(; α = 0.3), seed = 15, initial_extent = 1.2, cache_pairs = false),
            s -> (CoarseSliceScreen(2), CoarseInteractionScreen(s, HarmonicInteraction(0.5); stride = 2)),
        ),
        (
            "1D LiebLiniger, Primitive, 2τ coarse exact propagator",
            System(NoPotential(), LiebLinigerInteraction(4.0); N = 3, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 16),
            s -> (CoarseSliceScreen(2), CoarseInteractionScreen(s, LiebLinigerInteraction(4.0); stride = 2)),
        ),
        (
            "1D HardRod(0.3), Primitive, coarse chord floor safety",
            System(NoPotential(), HardRodInteraction(0.3); N = 3, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 17),
            s -> (ShortRangeScreen(1.5), CoarseSliceScreen(2), CoarseInteractionScreen(s, HardRodInteraction(0.3); stride = 2)),
        ),
        (
            "2D NoInteraction, Primitive",
            System(HarmonicTrap(1.0); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 18, initial_extent = 1.2),
            s -> (ShortRangeScreen(), CoarseSliceScreen(2), CoarseInteractionScreen(NoInteraction(); stride = 2)),
        ),
    )

    for (label, s0, make_screens) in z_cases
        @testset "$label" begin
            thermalise!(s0, (Displace(0.5), Reshape(3)); steps = 30)
            for sc in make_screens(s0)
                for base in (Displace(0.5), Reshape(3), Permute(3))
                    # HardRod in 1D rejects every 2-body Permute with weight 0
                    (base isa Permute && label == "1D HardRod(0.3), Primitive, coarse chord floor safety") && continue
                    s = deepcopy(s0)
                    check_oracle(s, DelayedAcceptance(base, sc); ncheck = 4, symmetric_proposal = base isa Displace)
                end
            end
        end
    end

    # Open-sector G cases (Displace, Reshape, Swap in Sector.G)
    @testset "Open-sector G oracle (Displace, Reshape, Swap)" begin
        s_g = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), action = TakahashiImada(), seed = 19, initial_extent = 1.2)
        wm = (Displace(0.6), Reshape(3), OpenClose(4; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
        thermalise!(s_g, wm; steps = 200)
        to_sector!(s_g, wm, Sector.G)
        @test sector(s_g) == Sector.G
        for sc in (ShortRangeScreen(3.0), CoarseSliceScreen(2), CoarseInteractionScreen(s_g, HarmonicInteraction(0.5); stride = 1), CoarseInteractionScreen(s_g, HarmonicInteraction(0.5); stride = 2))
            for base in (Displace(0.5), Reshape(3), Swap(3))
                s = deepcopy(s_g)
                check_oracle(s, DelayedAcceptance(base, sc); target_sector = Sector.G, sector_w = 0.3, ncheck = 4, symmetric_proposal = base isa Displace)
            end
        end
    end
end

# Exact finite-M stationarity tests with DelayedAcceptance dominating the chain.
@testset "Exact finite-M stationarity with DelayedAcceptance dominating" begin
    @testset "2D trapped harmonic pair: Displace + Reshape + Permute" begin
        β, M, κ = 1.0, 10, 2.0
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(200.0); dim = 2), λ = 0.5, seed = 21, initial_extent = 2.0)
        moves = (
            DelayedAcceptance(Displace(1.0; weight = 6), CoarseSliceScreen(2)),
            DelayedAcceptance(Reshape(5; weight = 4), CoarseInteractionScreen(s, HarmonicInteraction(κ); stride = 2)),
            DelayedAcceptance(Permute(5; weight = 6), CoarseSliceScreen(2)),
        )
        thermalise!(s, moves; steps = 20_000)
        E, Ev, C = ThermodynamicEnergy(s), VirialEnergy(s), PermutationCycles(s)
        measure!(s, moves, (E, Ev, C); steps = 300_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), exact_energy_2(β, M, 2; κ, bosons = true))
        @test agrees(estimate(Ev), exact_energy_2(β, M, 2; κ, bosons = true))
        @test agrees(estimate(C), exchange_probability(β, M, 2, κ))
    end

    @testset "2D trapped harmonic pair: Swap in Sector.G (CoarseInteractionScreen stride = 2)" begin
        β, M, κ = 1.0, 8, 1.5
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(200.0); dim = 2), λ = 0.5, seed = 22, initial_extent = 2.0)
        sc = CoarseInteractionScreen(s, HarmonicInteraction(κ); stride = 2)
        moves = (
            OpenClose(M - 1; sector_weight = 0.3),
            AdvanceRecede(3),
            DelayedAcceptance(Swap(4; weight = 6), sc),
            DelayedAcceptance(Reshape(4; weight = 2), CoarseSliceScreen(2)),
            DelayedAcceptance(Displace(1.0; weight = 2), ShortRangeScreen(4.0)),
        )
        thermalise!(s, moves; steps = 30_000)
        E, C = ThermodynamicEnergy(s), PermutationCycles(s)
        measure!(s, moves, (E, C); steps = 300_000, every = 10)
        @test check_invariants(s)
        @test agrees(estimate(E), exact_energy_2(β, M, 2; κ, bosons = true))
        @test agrees(estimate(C), exchange_probability(β, M, 2, κ))
    end

    @testset "1D Lieb-Liniger N = 2: 2τ coarse exact propagator screening (#324 item 7)" begin
        β, M, L, g = 1.0, 16, 4.0, 2.0
        s = System(NoPotential(), LiebLinigerInteraction(g); N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 23)
        sc_2tau = CoarseInteractionScreen(s, LiebLinigerInteraction(g); stride = 2)
        moves = (
            DelayedAcceptance(Displace(0.8; weight = 4), CoarseSliceScreen(4)),
            DelayedAcceptance(Reshape(6; weight = 8), sc_2tau),
            DelayedAcceptance(Permute(6; weight = 4), CoarseSliceScreen(4)),
        )
        thermalise!(s, moves; steps = 20_000)
        E = CentroidVirialEnergy(s)
        measure!(s, moves, (E,); steps = 300_000, every = 10)
        @test check_invariants(s)
        @test stage2_attempts(moves[1]) < attempts(moves[1])
        @test agrees(estimate(E), ring_gas(2, β, L, g).energy)
    end
end

@testset "3D Ewald and InteractionSum unbiasedness with active screening (#324 item 8)" begin
    @testset "3D EwaldCoulomb (Primitive): ShortRangeScreen & CoarseSliceScreen vs plain" begin
        build(seed) = System(NoPotential(), EwaldCoulombInteraction(2.0; tol = 1.0e-6); N = 4, M = 8, β = 1.0, cell = Box(Periodic(5.0); dim = 3), λ = 0.5, seed)
        s_ref = build(31)
        m_ref = (Displace(0.8; weight = 2), Reshape(4; weight = 2), Permute(4; weight = 1))
        thermalise!(s_ref, m_ref; steps = 3_000)
        E_ref = ThermodynamicEnergy(s_ref)
        measure!(s_ref, m_ref, (E_ref,); steps = 30_000, every = 5)

        s_sr = build(32)
        m_sr = (
            DelayedAcceptance(Displace(0.8; weight = 2), ShortRangeScreen()),
            DelayedAcceptance(Reshape(4; weight = 2), ShortRangeScreen()),
            DelayedAcceptance(Permute(4; weight = 1), CoarseSliceScreen(4)),
        )
        thermalise!(s_sr, m_sr; steps = 3_000)
        E_sr = ThermodynamicEnergy(s_sr)
        measure!(s_sr, m_sr, (E_sr,); steps = 30_000, every = 5)
        @test check_invariants(s_sr)
        @test 0.0 < stage1_acceptance_rate(m_sr[1]) < 1.0
        @test stage2_attempts(m_sr[1]) < attempts(m_sr[1])
        e1, e2 = estimate(E_ref), estimate(E_sr)
        @test abs(e1.mean - e2.mean) < 3.5 * hypot(e1.error, e2.error)

        s_cs = build(33)
        m_cs = (
            DelayedAcceptance(Displace(0.8; weight = 2), CoarseSliceScreen(4)),
            DelayedAcceptance(Reshape(4; weight = 2), CoarseSliceScreen(4)),
            Permute(4; weight = 1),
        )
        thermalise!(s_cs, m_cs; steps = 3_000)
        E_cs = ThermodynamicEnergy(s_cs)
        measure!(s_cs, m_cs, (E_cs,); steps = 30_000, every = 5)
        @test check_invariants(s_cs)
        @test 0.0 < stage1_acceptance_rate(m_cs[1]) < 1.0
        @test stage2_attempts(m_cs[1]) < attempts(m_cs[1])
        e3 = estimate(E_cs)
        @test abs(e1.mean - e3.mean) < 3.5 * hypot(e1.error, e3.error)
    end

    @testset "3D InteractionSum(Tabulated + EwaldDipolar(rcore = 0.3)): ShortRangeScreen" begin
        r_tab = collect(range(0.0, 2.5; length = 33))
        U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-2.5 .* r_tab)); rmax = 2.2, cutoff = CutoffMode.ShiftedForce)
        U_sum = InteractionSum(U_tab, EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-5))
        build(seed) = System(NoPotential(), U_sum; N = 4, M = 8, β = 0.8, cell = Box(Periodic(6.0); dim = 3), λ = 0.5, seed)

        s_ref = build(41)
        m_ref = (Displace(0.8; weight = 2), Reshape(4; weight = 2))
        thermalise!(s_ref, m_ref; steps = 2_000)
        E_ref = ThermodynamicEnergy(s_ref)
        measure!(s_ref, m_ref, (E_ref,); steps = 20_000, every = 5)

        s_da = build(42)
        m_da = (
            DelayedAcceptance(Displace(0.8; weight = 2), ShortRangeScreen()),
            DelayedAcceptance(Reshape(4; weight = 2), ShortRangeScreen()),
        )
        thermalise!(s_da, m_da; steps = 2_000)
        E_da = ThermodynamicEnergy(s_da)
        measure!(s_da, m_da, (E_da,); steps = 20_000, every = 5)
        @test check_invariants(s_da)
        @test stage2_attempts(m_da[1]) < attempts(m_da[1])
        e1, e2 = estimate(E_ref), estimate(E_da)
        @test abs(e1.mean - e2.mean) < 3.5 * hypot(e1.error, e2.error)
    end
end

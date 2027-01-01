# Population annealing on Replicas (docs/derivations.md §25, ADR 0090):
# exact finite-M free-energy difference Δ(βF) = -ln(Z_M(β_f)/Z_M(β_0)) and final equilibrium
# energy on a 2D harmonic oscillator and a 2D interacting harmonic boson pair, SerialEx/ThreadedEx
# parity, family-size diagnostics, invariants, and boundary validation.
# (KernelAbstractions.CPU() parity is in test/gpu/extras.jl and test/gpu/tempering_general_*.jl.)
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, check_invariants, log_weight, log_weight_ratio, replica_moves
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "contact.jl"))

# A user anisotropic interaction whose strength, and with it the bead terms and the self energy, depends on the time step
# it is prepared for, as an effective potential does.
struct EffectiveAnisotropic <: PathIntegralMonteCarlo.AbstractInteraction
    κ::Float64
    strength::Float64
end
PathIntegralMonteCarlo.prepare_interaction(U::EffectiveAnisotropic, ::Int, τ::Float64, ::Float64) = EffectiveAnisotropic(U.κ, U.κ * (1 + τ))
PathIntegralMonteCarlo.is_anisotropic(::EffectiveAnisotropic) = true
PathIntegralMonteCarlo.has_bead_terms(::EffectiveAnisotropic) = true
PathIntegralMonteCarlo.interaction_self_energy(U::EffectiveAnisotropic) = U.strength / 4
PathIntegralMonteCarlo.bead_term_vec(U::EffectiveAnisotropic, dx::Float64, dy::Float64, dz::Float64) = U.strength * (dx^2 + 2dy^2 + 3dz^2) / 2
PathIntegralMonteCarlo.bead_pair_action(::EffectiveAnisotropic, g, g′, τ) = -τ / 2 * (g + g′)
PathIntegralMonteCarlo.bead_pair_action_derivative(::EffectiveAnisotropic, g, g′, τ) = -(g + g′) / 2

# Exact finite-M log partition function for N = 1 in a d-dimensional harmonic trap (ω = 1).
exact_lnZ_1(β, M, d) = d * mode_lnz(periodic(M), β / M, 1.0)

# Exact finite-M log partition function for N = 2 bosons in a d-dimensional harmonic trap
# with pair interaction κ r²/2.
exact_lnZ_2bosons(β, M, d; κ) = log(pair_ladder(β, M, d, 2; κ)[1][3])

@testset "2D harmonic oscillator: exact finite-M Δ(βF) and final energy" begin
    M, d = 8, 2
    β0, βf = 0.5, 2.0
    schedule = collect(range(β0, βf; length = 10))
    exact_dβF = -(exact_lnZ_1(βf, M, d) - exact_lnZ_1(β0, M, d))
    exact_E = exact_energy_1(βf, M, d)

    nruns = 4
    dβFs = Float64[]
    ex = KernelEx(HostLoop())
    local last_r
    for run in 1:nruns
        s = System(HarmonicTrap(1.0); N = 1, M, β = β0, cell = Box(Periodic(24.0); dim = d), seed = 200 + run, initial_extent = 2.0)
        moves = (Displace(1.0), Reshape(4))
        r = Replicas(s, moves; count = 64, executor = ex)
        res = anneal!(r, schedule; steps_per_stage = 200, thermalise_initial = 500, executor = ex)
        @test res isa AnnealingResult
        @test res.schedule == schedule
        @test isapprox(res.log_Z_ratio, sum(res.stage_log_Q); rtol = 1.0e-12)
        @test res.free_energy_diff == -res.log_Z_ratio
        @test check_invariants(r)
        push!(dβFs, res.free_energy_diff)
        last_r = r
    end
    mean_dβF = sum(dβFs) / nruns
    se_dβF = sqrt(sum(x -> (x - mean_dβF)^2, dβFs) / (nruns * (nruns - 1)))
    @info "PA 2D harmonic oscillator Δ(βF)" exact_dβF mean_dβF se_dβF
    @test abs(mean_dβF - exact_dβF) < 4 * max(se_dβF, 1.0e-3)

    sf = System(HarmonicTrap(1.0); N = 1, M, β = βf, cell = Box(Periodic(24.0); dim = d), seed = 1)
    obs = (E = ThermodynamicEnergy(sf),)
    measure!(last_r, obs; steps = 1_500, every = 10, executor = ex)
    e = estimate(obs.E)
    @info "PA 2D harmonic oscillator final energy" exact_E e replica_error(obs.E)
    @test agrees(e, exact_E)
    @test abs(e.mean - exact_E) < 4 * replica_error(obs.E)
end

@testset "2D interacting harmonic boson pair (N = 2): exact finite-M Δ(βF) and energy" begin
    M, d, κ = 8, 2, 2.0
    β0, βf = 0.5, 1.5
    schedule = collect(range(β0, βf; length = 10))
    exact_dβF = -(exact_lnZ_2bosons(βf, M, d; κ) - exact_lnZ_2bosons(β0, M, d; κ))
    exact_E = exact_energy_2(βf, M, d; κ, bosons = true)

    nruns = 4
    dβFs = Float64[]
    ex = KernelEx(HostLoop())
    local last_r
    for run in 1:nruns
        s = System(
            HarmonicTrap(1.0), HarmonicInteraction(κ);
            N = 2, M, β = β0, cell = Box(Periodic(20.0); dim = d), seed = 300 + run, initial_extent = 2.0,
        )
        moves = (Displace(1.0), Reshape(4), Permute(4))
        r = Replicas(s, moves; count = 64, executor = ex)
        res = anneal!(r, schedule; steps_per_stage = 250, thermalise_initial = 800, executor = ex)
        @test check_invariants(r)
        push!(dβFs, res.free_energy_diff)
        last_r = r
    end
    mean_dβF = sum(dβFs) / nruns
    se_dβF = sqrt(sum(x -> (x - mean_dβF)^2, dβFs) / (nruns * (nruns - 1)))
    @info "PA 2D interacting harmonic pair Δ(βF)" exact_dβF mean_dβF se_dβF
    @test abs(mean_dβF - exact_dβF) < 4 * max(se_dβF, 1.0e-3)

    sf = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β = βf, cell = Box(Periodic(20.0); dim = d), seed = 1)
    obs = (E = ThermodynamicEnergy(sf),)
    measure!(last_r, obs; steps = 2_000, every = 10, executor = ex)
    e = estimate(obs.E)
    @info "PA 2D interacting harmonic pair final energy" exact_E e replica_error(obs.E)
    @test agrees(e, exact_E)
    @test abs(e.mean - exact_E) < 4 * replica_error(obs.E)
end

@testset "SerialEx and ThreadedEx agreement and TakahashiImada invariants" begin
    M, d, κ = 6, 2, 1.0
    β0, βf = 0.5, 1.2
    schedule = [0.5, 0.8, 1.2]
    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(κ);
        N = 2, M, β = β0, cell = Box(Periodic(20.0); dim = d), action = TakahashiImada(), seed = 501, initial_extent = 2.0,
    )
    moves = (Displace(1.0), Reshape(3), Permute(3))
    r_serial = Replicas(s, moves; count = 8, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 8, executor = ThreadedEx())
    res_serial = anneal!(r_serial, schedule; steps_per_stage = 50, thermalise_initial = 100, executor = SerialEx())
    res_threaded = anneal!(r_threaded, schedule; steps_per_stage = 50, thermalise_initial = 100, executor = ThreadedEx())
    @test check_invariants(r_serial)
    @test check_invariants(r_threaded)
    @test res_serial.log_Z_ratio == res_threaded.log_Z_ratio
    @test res_serial.entropic_family_size == res_threaded.entropic_family_size
    @test res_serial.mean_square_family_size == res_threaded.mean_square_family_size
end

@testset "family-size diagnostics: bounds, ordering, and identity schedule" begin
    R = 64
    s = System(HarmonicTrap(1.0); N = 1, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 1), seed = 601)
    moves = (Displace(1.0), Reshape(4))
    ex = KernelEx(HostLoop())

    # Identity schedule [0.5, 0.5]: all weights are 1, log_Q = 0, rho_s = rho_t = 1
    r_id = Replicas(s, moves; count = R, executor = ex)
    res_id = anneal!(r_id, [0.5, 0.5]; steps_per_stage = 0, executor = ex)
    @test res_id.log_Z_ratio == 0.0
    @test res_id.free_energy_diff == 0.0
    @test isapprox(res_id.entropic_family_size[1], 1.0; atol = 1.0e-12)
    @test isapprox(res_id.mean_square_family_size[1], 1.0; atol = 1.0e-12)
    @test check_invariants(r_id)

    # Cooling schedule: 1 <= rho_s <= rho_t <= R at every stage
    schedule = collect(range(0.5, 2.0; length = 8))
    r = Replicas(s, moves; count = R, executor = ex)
    res = anneal!(r, schedule; steps_per_stage = 100, thermalise_initial = 500, executor = ex)
    @test length(res.stage_log_Q) == length(schedule) - 1
    @test length(res.entropic_family_size) == length(schedule) - 1
    @test length(res.mean_square_family_size) == length(schedule) - 1
    for k in eachindex(res.entropic_family_size)
        rs = res.entropic_family_size[k]
        rt = res.mean_square_family_size[k]
        @test 1.0 - 1.0e-12 <= rs <= rt + 1.0e-12
        @test rt <= R + 1.0e-12
    end
    @test res.entropic_family_size[end] >= res.entropic_family_size[1] - 1.0e-12
    @test res.mean_square_family_size[end] >= res.mean_square_family_size[1] - 1.0e-12
end

@testset "boundary ArgumentError validation" begin
    s = System(HarmonicTrap(1.0); N = 1, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 1), seed = 701)
    moves = (Displace(1.0), Reshape(4))
    ex = KernelEx(HostLoop())
    r = Replicas(s, moves; count = 4, executor = ex)

    # Fewer than 2 stages
    @test_throws ArgumentError anneal!(r, [0.5]; steps_per_stage = 10, executor = ex)
    @test_throws ArgumentError anneal!(r, Float64[]; steps_per_stage = 10, executor = ex)
    # Non-positive or non-finite β
    @test_throws ArgumentError anneal!(r, [0.5, 0.0]; steps_per_stage = 10, executor = ex)
    @test_throws ArgumentError anneal!(r, [0.5, -1.0]; steps_per_stage = 10, executor = ex)
    @test_throws ArgumentError anneal!(r, [0.5, Inf]; steps_per_stage = 10, executor = ex)
    @test_throws ArgumentError anneal!(r, [0.5, NaN]; steps_per_stage = 10, executor = ex)
    # Mismatched starting β
    @test_throws ArgumentError anneal!(r, [1.0, 2.0]; steps_per_stage = 10, executor = ex)
    # Negative steps
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = -1, executor = ex)
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = 10, thermalise_initial = -1, executor = ex)

    # Grand-canonical system without OpenClose rejected
    sgc = System(HarmonicTrap(1.0); N = 1, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 1), ensemble = GrandCanonical(0.0; capacity = 4), seed = 702)
    rgc_bad = Replicas(sgc, (Displace(1.0), Reshape(4)); count = 2, executor = SerialEx())
    @test_throws ArgumentError anneal!(rgc_bad, [0.5, 1.0]; steps_per_stage = 10, executor = SerialEx())

    # Unsupported executors rejected
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = 10, executor = MPIEx(nothing))
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = 10, executor = DistributedEx())
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = 10, executor = KernelEx(HostLoop(), identity, [1, 2]))
    @test_throws ArgumentError anneal!(r, [0.5, 1.0]; steps_per_stage = 10, executor = KernelEx(Val(:fake_backend)))

    # CheckerboardEx accepts GrandCanonical and refuses infinite-range interactions
    rgc = Replicas(sgc, worm_moves(sgc); count = 2, executor = SerialEx())
    res_cb_gc = anneal!(rgc, [0.5, 1.0]; steps_per_stage = 10, executor = CheckerboardEx())
    @test isfinite(res_cb_gc.free_energy_diff)
    @test check_invariants(rgc)
    sh = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 2), seed = 703)
    rh = Replicas(sh, (Displace(1.0), Reshape(4)); count = 2, executor = SerialEx())
    @test_throws ArgumentError anneal!(rh, [0.5, 1.0]; steps_per_stage = 10, executor = CheckerboardEx())

    # τ-tabulated interaction rejected when τ changes without `interaction`, and mismatched `interaction` rejected
    U_c1 = ContactInteraction(1.0; rmax = 2.0, ngrid = 8)
    U_c2 = ContactInteraction(2.0; rmax = 2.0, ngrid = 8)
    sc = System(NoPotential(), U_c1; N = 2, M = 8, β = 0.5, cell = Box(Periodic(16.0); dim = 2), seed = 704)
    rc = Replicas(sc, (Displace(1.0), Reshape(4)); count = 2, executor = SerialEx())
    @test_throws ArgumentError anneal!(rc, [0.5, 1.0]; steps_per_stage = 10, executor = SerialEx())
    @test_throws ArgumentError anneal!(rc, [0.5, 1.0]; steps_per_stage = 10, executor = SerialEx(), interaction = U_c2)
end

@testset "Anisotropic interaction (EwaldDipolar) annealing invariants" begin
    s = System(
        NoPotential(), EwaldDipolarInteraction(0.5; axis = (0.0, 0.0, 1.0), rcore = 0.3);
        N = 2, M = 4, β = 0.4, cell = Box(Periodic(6.0); dim = 3), seed = 706,
    )
    moves = (Displace(0.5), Reshape(2))
    r = Replicas(s, moves; count = 4, executor = SerialEx())
    res = anneal!(r, [0.4, 0.6, 0.8]; steps_per_stage = 20, thermalise_initial = 20, executor = SerialEx())
    @test isfinite(res.log_Z_ratio)
    @test check_invariants(r)
end

# Under Chin the incremental weight of a stage carries the parity-dependent potential term of
# every slice, so Δ(βF) is compared with the exact Chin partition function (docs/derivations.md
# §23). On four beads from β = 1 to 4 it lies 0.15 (one particle, about four standard errors)
# and 0.80 (the pair, about fifteen) above the primitive one.
@testset "Chin action: exact finite-M Δ(βF), $label" for (label, U, N, moves, executor) in (
        ("one particle, HostLoop", NoInteraction(), 1, () -> (Displace(1.0), Reshape(3)), KernelEx(HostLoop())),
        ("interacting boson pair, HostLoop", HarmonicInteraction(1.0), 2, () -> (Displace(1.0), Reshape(3), Permute(3)), KernelEx(HostLoop())),
        ("interacting boson pair, SerialEx", HarmonicInteraction(1.0), 2, () -> (Displace(1.0), Reshape(3), Permute(3)), SerialEx()),
    )
    M, d, α, κ = 4, 2, 0.3, 1.0
    β0, βf = 1.0, 4.0
    schedule = collect(range(β0, βf; length = 13))
    lnZ(β) = N == 1 ? d * chin_mode_lnz(chin_cell_angles(M, true), β / M, 1.0, α) :
        log(chin_pair_ladder(β, M, d, 2, α; κ)[1][3])
    exact_dβF = -(lnZ(βf) - lnZ(β0))
    nruns = 8
    dβFs = Float64[]
    for run in 1:nruns
        s = System(HarmonicTrap(1.0), U; N, M, β = β0, cell = Box(Periodic(20.0); dim = d), action = Chin(; α), seed = 700 + run, initial_extent = 2.0)
        r = Replicas(s, moves(); count = 64, executor = SerialEx())
        res = anneal!(r, schedule; steps_per_stage = 250, thermalise_initial = 800, executor)
        @test check_invariants(r)
        push!(dβFs, res.free_energy_diff)
    end
    mean_dβF = sum(dβFs) / nruns
    se_dβF = sqrt(sum(x -> (x - mean_dβF)^2, dβFs) / (nruns * (nruns - 1)))
    @info "PA Chin Δ(βF), $label" exact_dβF mean_dβF se_dβF
    @test abs(mean_dβF - exact_dβF) < 4 * max(se_dβF, 1.0e-3)
end

@testset "Zero-step anneal! stage weight matches log_weight oracle (GrandCanonical, worms, per-τ tables)" begin
    # Grand-canonical Z-sector and mixed Z/G-sector (open worm + Z-sector projection)
    sgc = System(HarmonicTrap(1.0); N = 2, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.7; capacity = 6), seed = 801)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.6), AdvanceRecede(2), Swap(3))
    thermalise!(sgc, wm; steps = 200)
    to_sector!(sgc, wm, Sector.Z)
    τ_new = 1.2 / 6
    exact_z = log_weight(sgc; τ = τ_new) - log_weight(sgc)
    rz = Replicas(sgc, wm; count = 1, executor = SerialEx())
    res_z = anneal!(rz, [0.8, 1.2]; steps_per_stage = 0, thermalise_initial = 0, executor = SerialEx())
    @test isapprox(res_z.log_Z_ratio, exact_z; rtol = 1.0e-12, atol = 1.0e-12)

    for ex_mix in (SerialEx(), KernelEx(HostLoop()))
        rmix = Replicas(sgc, wm; count = 6, executor = ex_mix)
        for i in 1:3
            to_sector!(rmix[i], replica_moves(rmix, i), Sector.Z)
        end
        for i in 4:6
            thermalise!(rmix[i], replica_moves(rmix, i); steps = 40)
            to_sector!(rmix[i], replica_moves(rmix, i), Sector.G)
        end
        w = sector_weight(wm[3])
        β_step = 1.4
        τ_step = β_step / 6
        n_z_before = count(i -> sector(rmix[i]) == Sector.Z, 1:6)
        @test n_z_before == 3
        exact_lw = [log_weight(rmix[i]; τ = τ_step, sector_weight = w) - log_weight(rmix[i]; sector_weight = w) for i in 1:6]
        log_Q_ext = log(sum(exp.(exact_lw)) / 6)
        res_mix = anneal!(rmix, [0.8, β_step]; steps_per_stage = 0, thermalise_initial = 0, executor = ex_mix)
        n_z_after = count(i -> sector(rmix[i]) == Sector.Z, 1:6)
        @test 0 < n_z_after != n_z_before
        @test isapprox(res_mix.log_Z_ratio, log_Q_ext + log(n_z_after / 6) - log(n_z_before / 6); rtol = 1.0e-12, atol = 1.0e-12)
    end

    # Per-τ ContactInteraction table
    U_c = ContactInteraction(1.0; rmax = 2.4, ngrid = 8)
    sc = System(HarmonicTrap(1.0), U_c; N = 2, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), seed = 802, initial_extent = 1.5)
    exact_c = log_weight(sc; τ = τ_new, U = U_c) - log_weight(sc)
    rc = Replicas(sc, (Displace(1.0), Reshape(3)); count = 1, executor = SerialEx())
    res_c = anneal!(rc, [0.8, 1.2]; steps_per_stage = 0, thermalise_initial = 0, executor = SerialEx(), interaction = U_c)
    @test isapprox(res_c.log_Z_ratio, exact_c; rtol = 1.0e-12, atol = 1.0e-12)

    # Per-τ PairPotentialInteraction table
    U_p = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.6, ngrid = 8, nangle = 4, nsquare = 4)
    sp = System(NoPotential(), U_p; N = 2, M = 6, β = 0.8, cell = Box(Periodic(10.0); dim = 3), seed = 803, initial_extent = 2.0)
    exact_p = log_weight(sp; τ = τ_new, U = U_p) - log_weight(sp)
    rp = Replicas(sp, (Displace(1.0), Reshape(3)); count = 1, executor = SerialEx())
    res_p = anneal!(rp, [0.8, 1.2]; steps_per_stage = 0, thermalise_initial = 0, executor = SerialEx(), interaction = U_p)
    @test isapprox(res_p.log_Z_ratio, exact_p; rtol = 1.0e-12, atol = 1.0e-12)

    # Bead terms and a self energy that depend on the τ of the preparation: the old action takes those of the old τ
    for cache_pairs in (true, false)
        sa = System(HarmonicTrap(1.0), EffectiveAnisotropic(1.0, 1.0); N = 3, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 3), seed = 804, cache_pairs)
        exact_a = log_weight(sa; τ = τ_new) - log_weight(sa)
        @test log_weight_ratio(sa, τ_new) ≈ exact_a rtol = 1.0e-12
        ra = Replicas(sa, (Displace(1.0), Reshape(3)); count = 1, executor = SerialEx())
        res_a = anneal!(ra, [0.8, 1.2]; steps_per_stage = 0, thermalise_initial = 0, executor = SerialEx())
        @test res_a.log_Z_ratio ≈ exact_a rtol = 1.0e-12
    end
end

@testset "GrandCanonical population annealing: exact finite-M Δ(βΩ), ⟨E⟩, ⟨N⟩" begin
    M, d, μ, cap = 6, 2, 0.7, 8
    β0, βf = 0.5, 1.5
    schedule = collect(range(β0, βf; length = 8))
    function exact_gc(β)
        τ = β / M
        z(k) = exp(d * mode_lnz(periodic(k * M), τ, 1.0))
        ε(k) = d * k * mode_energy(periodic(k * M), τ, 1.0, k * M)
        Z, E_canon = ideal_boson_ladder(z, ε, cap)
        Ξ = sum(exp(β * μ * n) * Z[n + 1] for n in 0:cap)
        mom = grand_canonical_moments(Z, E_canon, β, μ; V = 16.0^d)
        return log(Ξ), mom
    end
    lnΞ0, _ = exact_gc(β0)
    lnΞf, mom_f = exact_gc(βf)
    exact_dβΩ = -(lnΞf - lnΞ0)

    nruns = 4
    dβΩs = Float64[]
    ex = KernelEx(HostLoop())
    local last_r
    for run in 1:nruns
        s = System(
            HarmonicTrap(1.0);
            N = 2, M, β = β0, cell = Box(Periodic(16.0); dim = d), ensemble = GrandCanonical(μ; capacity = cap), seed = 820 + run,
        )
        r = Replicas(s, worm_moves(s); count = 48, executor = ex)
        res = anneal!(r, schedule; steps_per_stage = 220, thermalise_initial = 700, executor = ex)
        @test isapprox(res.log_Z_ratio, sum(res.stage_log_Q); rtol = 1.0e-12)
        @test res.free_energy_diff == -res.log_Z_ratio
        @test check_invariants(r)
        push!(dβΩs, res.free_energy_diff)
        last_r = r
    end
    mean_dβΩ = sum(dβΩs) / nruns
    se_dβΩ = sqrt(sum(x -> (x - mean_dβΩ)^2, dβΩs) / (nruns * (nruns - 1)))
    @info "PA GrandCanonical Δ(βΩ)" exact_dβΩ mean_dβΩ se_dβΩ
    @test abs(mean_dβΩ - exact_dβΩ) < 4 * max(se_dβΩ, 1.0e-3)

    sf = System(HarmonicTrap(1.0); N = 2, M, β = βf, cell = Box(Periodic(16.0); dim = d), ensemble = GrandCanonical(μ; capacity = cap), seed = 1)
    obs = (E = ThermodynamicEnergy(sf), N = ParticleNumber(sf))
    measure!(last_r, obs; steps = 2_000, every = 10, executor = ex)
    eE, eN = estimate(obs.E), estimate(obs.N)
    @info "PA GrandCanonical final ⟨E⟩, ⟨N⟩" exact_E = mom_f.energy eE exact_N = mom_f.N eN
    @test agrees(eE, mom_f.energy)
    @test agrees(eN, mom_f.N)

    # SerialEx and ThreadedEx bit-identical agreement in GrandCanonical
    sg = System(HarmonicTrap(1.0); N = 2, M, β = β0, cell = Box(Periodic(16.0); dim = d), ensemble = GrandCanonical(μ; capacity = cap), seed = 830)
    rs = Replicas(sg, worm_moves(sg); count = 4, executor = SerialEx())
    rt = Replicas(sg, worm_moves(sg); count = 4, executor = ThreadedEx())
    res_s = anneal!(rs, [0.5, 0.8, 1.1]; steps_per_stage = 10, thermalise_initial = 40, executor = SerialEx())
    res_t = anneal!(rt, [0.5, 0.8, 1.1]; steps_per_stage = 10, thermalise_initial = 40, executor = ThreadedEx())
    @test check_invariants(rs) && check_invariants(rt)
    @test res_s.log_Z_ratio == res_t.log_Z_ratio
    @test res_s.stage_log_Q == res_t.stage_log_Q
end

@testset "Per-τ ContactInteraction population annealing: Δ(βF) and final energy" begin
    M, d, g0 = 12, 2, 1.0
    β0, βf = 0.5, 1.5
    schedule = collect(range(β0, βf; length = 6))
    U_spec = ContactInteraction(g0; rmax = 3.5, ngrid = 16)
    # 2D trapped contact bosons: exact CoM finite-M lnZ + Busch s-wave relative lnZ (at M = 12, τ = 0.125)
    ze0, _, _, _ = contact_relative_sums(β0, g0)
    zef, _, _, _ = contact_relative_sums(βf, g0)
    exact_dβF = -((exact_lnZ_1(βf, M, d) + log(zef)) - (exact_lnZ_1(β0, M, d) + log(ze0)))
    exact_E = exact_contact_energy(βf, g0; bosons = true)

    nruns = 4
    dβFs = Float64[]
    ex = KernelEx(HostLoop())
    local last_r
    for run in 1:nruns
        s = System(HarmonicTrap(1.0), U_spec; N = 2, M, β = β0, cell = Box(Periodic(16.0); dim = d), seed = 850 + run, initial_extent = 2.0)
        moves = (Displace(1.0), Reshape(4), Permute(4))
        r = Replicas(s, moves; count = 32, executor = ex)
        res = anneal!(r, schedule; steps_per_stage = 120, thermalise_initial = 300, executor = ex, interaction = U_spec)
        @test check_invariants(r)
        @test isapprox(res.log_Z_ratio, sum(res.stage_log_Q); rtol = 1.0e-12)
        push!(dβFs, res.free_energy_diff)
        last_r = r
    end
    mean_dβF = sum(dβFs) / nruns
    se_dβF = sqrt(sum(x -> (x - mean_dβF)^2, dβFs) / (nruns * (nruns - 1)))
    @info "PA 2D ContactInteraction Δ(βF)" exact_dβF mean_dβF se_dβF
    @test abs(mean_dβF - exact_dβF) < max(4 * se_dβF, 0.03)

    sf = System(HarmonicTrap(1.0), U_spec; N = 2, M, β = βf, cell = Box(Periodic(16.0); dim = d), seed = 1)
    obs = (E = ThermodynamicEnergy(sf),)
    measure!(last_r, obs; steps = 800, every = 10, executor = ex)
    e = estimate(obs.E)
    @info "PA 2D ContactInteraction final energy" exact_E e replica_error(obs.E)
    @test abs(e.mean - exact_E) < max(4 * max(e.error, replica_error(obs.E)), 0.03)
end

@testset "CheckerboardEx population annealing: exact finite-M Δ(βF) and ContactInteraction" begin
    M, d = 8, 2
    β0, βf = 0.5, 1.5
    schedule = collect(range(β0, βf; length = 8))
    exact_dβF = -(exact_lnZ_2bosons(βf, M, d; κ = 0.0) - exact_lnZ_2bosons(β0, M, d; κ = 0.0))
    exact_E = exact_energy_2bosons(βf, M, d)
    ex = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 3)

    nruns = 4
    dβFs = Float64[]
    local last_r
    for run in 1:nruns
        s = System(HarmonicTrap(1.0); N = 2, M, β = β0, cell = Box(Periodic(20.0); dim = d), seed = 870 + run, initial_extent = 2.0)
        moves = (Displace(1.0), Reshape(4), Permute(4))
        r = Replicas(s, moves; count = 32, executor = ex)
        res = anneal!(r, schedule; steps_per_stage = 15, thermalise_initial = 35, executor = ex)
        @test check_invariants(r)
        @test isapprox(res.log_Z_ratio, sum(res.stage_log_Q); rtol = 1.0e-12)
        @test res.mean_square_family_size[end] < 16.0
        push!(dβFs, res.free_energy_diff)
        last_r = r
    end
    mean_dβF = sum(dβFs) / nruns
    se_dβF = sqrt(sum(x -> (x - mean_dβF)^2, dβFs) / (nruns * (nruns - 1)))
    @info "PA CheckerboardEx 2D ideal bosons Δ(βF)" exact_dβF mean_dβF se_dβF
    @test se_dβF < 0.5
    @test abs(mean_dβF - exact_dβF) < 4 * max(se_dβF, 1.0e-3)

    sf = System(HarmonicTrap(1.0); N = 2, M, β = βf, cell = Box(Periodic(20.0); dim = d), seed = 1)
    obs = (E = ThermodynamicEnergy(sf),)
    measure!(last_r, obs; steps = 120, every = 2, executor = ex)
    e = estimate(obs.E)
    @info "PA CheckerboardEx final energy" exact_E e replica_error(obs.E)
    @test agrees(e, exact_E)

    # CheckerboardEx + per-τ ContactInteraction (and verify equilibration updates configurations)
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 8)
    sc = System(NoPotential(), U_c; N = 3, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), seed = 880)
    rc = Replicas(sc, (Displace(0.5), Reshape(3)); count = 4, executor = CheckerboardEx(HostLoop()))
    r0 = copy(positions(rc[1]))
    res_c = anneal!(rc, [0.6, 0.9, 1.2]; steps_per_stage = 4, thermalise_initial = 0, executor = CheckerboardEx(HostLoop()), interaction = U_c)
    @test isfinite(res_c.log_Z_ratio)
    @test check_invariants(rc)
    @test any(i -> positions(rc[i]) != r0, 1:length(rc))
end

# GPU-resident batched non-reversible parallel tempering (DEO, ADR 0092): exact finite-M
# energies at every temperature of a 4-temperature ladder, KernelAbstractions CPU (PoCL/SPIR-V)
# agreement with HostLoop, positive swap rates and round trips, configuration invariants across
# Primitive and TakahashiImada actions, and boundary ArgumentError checks.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: AbstractMove, ChainFirst, ChainLast, HostLoop, chain, nchains, check_invariants, pool!, prepare_interaction, BinningAccumulator
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "4-temperature harmonic-pair ladder matches exact finite-M energies" begin
    M = 10
    κ = 2.0
    betas = [0.6, 0.9, 1.3, 1.8]
    L = 16
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 41, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    tb = TemperingBatch(s, moves, betas; ladders = L)
    @test length(tb) == L * length(betas)
    @test nchains(tb) == L * length(betas)

    thermalise!(tb; steps = 5_000, swap_every = 20, executor = ex)
    obs = [(ThermodynamicEnergy(s), VirialEnergy(s)) for _ in eachindex(betas)]
    measure!(tb, obs; steps = 20_000, every = 10, swap_every = 20, executor = ex)

    rates = swap_rates(tb)
    @test length(rates) == length(betas) - 1
    @test all(r -> 0.05 < r < 1.0, rates)
    @test round_trips(tb) > 0

    for (k, β) in enumerate(betas)
        exact = exact_energy_2(β, M, 2; κ, bosons = true)
        e_th = estimate(obs[k][1])
        e_vi = estimate(obs[k][2])
        @test sample_count(obs[k][1]) == L * 2_000
        @test abs(e_th.mean - exact) < 4 * max(e_th.error, replica_error(obs[k][1]))
        @test abs(e_vi.mean - exact) < 4 * max(e_vi.error, replica_error(obs[k][2]))
    end

    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
end

# The chain of ladder l at temperature k goes on with chain l of the observables of that temperature.
@testset "calls of measure! on a tempering batch go on with the same chains" begin
    betas, L = [0.6, 1.0, 1.6], 8
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 43, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    tb = TemperingBatch(s, moves, betas; ladders = L)
    thermalise!(tb; steps = 3_000, swap_every = 20, executor = ex)
    obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
    measure!(tb, obs; steps = 4_000, every = 10, swap_every = 20, executor = ex)
    measure!(tb, obs; steps = 2_000, every = 10, swap_every = 20, executor = ex)
    # the chain of ladder l at temperature k, of the stream of batch chain c = (l - 1) K + k, starts with 10 l samples:
    # a ladder that starts from, or stores into, another chain changes the total
    pre_obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
    for l in 1:L, k in eachindex(betas)
        pre = (ThermodynamicEnergy(s),)
        offset = (l - 1) * length(betas) + k - 1
        measure!(Replicas(s, moves; count = 1, offset, executor = SerialEx()), pre; steps = 100l, every = 10, executor = SerialEx())
        pool!(pre_obs[k], pre)
    end
    measure!(tb, pre_obs; steps = 2_000, every = 10, swap_every = 20, executor = ex)
    for k in eachindex(betas)
        @test sample_count(pre_obs[k][1]) == L * 200 + 10 * sum(1:L)
    end
    for (k, β) in enumerate(betas)
        @test sample_count(obs[k][1]) == L * 600
        @test replica_error(obs[k][1]) > 0
    end
end

@testset "KernelAbstractions CPU matches HostLoop and NamedTuple observables" begin
    betas = [0.7, 1.0, 1.4, 1.9]
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 42, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    tb_host = TemperingBatch(s, moves, betas; ladders = 4)
    tb_ka = TemperingBatch(s, moves, betas; ladders = 4)
    thermalise!(tb_host; steps = 300, swap_every = 15, executor = host_ex)
    thermalise!(tb_ka; steps = 300, swap_every = 15, executor = ka_ex)

    obs_host = [(energy = ThermodynamicEnergy(s), virial = VirialEnergy(s)) for _ in eachindex(betas)]
    obs_ka = [(energy = ThermodynamicEnergy(s), virial = VirialEnergy(s)) for _ in eachindex(betas)]
    measure!(tb_host, obs_host; steps = 600, every = 10, swap_every = 15, executor = host_ex)
    measure!(tb_ka, obs_ka; steps = 600, every = 10, swap_every = 15, executor = ka_ex)

    @test swap_rates(tb_host) == swap_rates(tb_ka)
    @test round_trips(tb_host) == round_trips(tb_ka)
    for k in eachindex(betas)
        @test isapprox(estimate(obs_host[k].energy).mean, estimate(obs_ka[k].energy).mean; rtol = 1.0e-10)
        @test isapprox(estimate(obs_host[k].virial).mean, estimate(obs_ka[k].virial).mean; rtol = 1.0e-10)
    end
    for c in 1:nchains(tb_ka)
        @test check_invariants(chain(tb_ka, c))
    end
end

@testset "TakahashiImada invariants (coupled and uncoupled forces)" begin
    betas = [0.8, 1.2, 1.6]
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    for U in (NoInteraction(), HarmonicInteraction(0.5))
        s = System(HarmonicTrap(1.0), U; N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 43, initial_extent = 2.0)
        moves = canonical_moves(s)
        tb = TemperingBatch(s, moves, betas; ladders = 2)
        thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
        obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
        measure!(tb, obs; steps = 200, every = 10, swap_every = 10, executor = ex)
        for c in 1:nchains(tb)
            @test check_invariants(chain(tb, c))
        end
    end
end

# An observable of the user's own that holds the inverse temperature it is made for, measured on the host.
struct BetaOffset{A}
    β::Float64
    acc::A
end
PathIntegralMonteCarlo.observe!(o::BetaOffset, s::System) = (push!(o.acc, o.β - nslices(s) * timestep(s)); nothing)
PathIntegralMonteCarlo.estimate(o::BetaOffset) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::BetaOffset) = length(o.acc)

@testset "observables at each temperature on KernelAbstractions.CPU() match HostLoop" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    function run(ex)
        tb = TemperingBatch(s, canonical_moves(s), [1.0, 2.0]; ladders = 2)
        thermalise!(tb; steps = 100, executor = ex)
        obs = [(BetaOffset(β, BinningAccumulator()), SpecificHeat(chain(tb, k)), ThermodynamicEnergy(chain(tb, k)), DensityITCF(chain(tb, k); nmax = 1)) for (k, β) in enumerate((1.0, 2.0))]
        measure!(tb, obs; steps = 200, every = 5, executor = ex)
        return obs
    end
    host = run(KernelEx(HostLoop()))
    ka = run(KernelEx(KernelAbstractions.CPU()))
    for k in 1:2
        @test sample_count(ka[k][1]) == 2 * 40 && estimate(ka[k][1]).mean == 0
        @test isapprox(estimate(ka[k][2]).mean, estimate(host[k][2]).mean; rtol = 1.0e-10)
        @test isapprox(estimate(ka[k][3]).mean, estimate(host[k][3]).mean; rtol = 1.0e-10)
        @test isapprox(distribution(ka[k][4]).mean, distribution(host[k][4]).mean; rtol = 1.0e-10)
        @test distribution(ka[k][4]).axis[2] == range(0.0; step = k / 8, length = 5)
    end
end

struct NonBatchableGpuMove <: AbstractMove
    weight::Float64
end

@testset "boundary ArgumentError checks" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    moves = canonical_moves(s)
    ex = KernelEx(HostLoop())

    # fewer than 2 temperatures
    @test_throws ArgumentError TemperingBatch(s, moves, Float64[])
    @test_throws ArgumentError TemperingBatch(s, moves, [1.0])
    # non-positive or non-finite betas
    @test_throws ArgumentError TemperingBatch(s, moves, [0.0, 1.0])
    @test_throws ArgumentError TemperingBatch(s, moves, [-0.5, 1.0])
    @test_throws ArgumentError TemperingBatch(s, moves, [1.0, Inf])
    # ladders < 1
    @test_throws ArgumentError TemperingBatch(s, moves, [0.5, 1.0]; ladders = 0)
    @test_throws ArgumentError TemperingBatch(s, moves, [0.5, 1.0]; ladders = -2)
    # grand-canonical system without OpenClose
    g = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.0; capacity = 3), seed = 45)
    @test_throws ArgumentError TemperingBatch(g, (Displace(1.0),), [0.5, 1.0])
    # non-batchable move
    @test_throws ArgumentError TemperingBatch(s, (NonBatchableGpuMove(1.0),), [0.5, 1.0])
    # Chin action is supported
    s_chin = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 6, β = 0.8, cell = Box(Periodic(16.0); dim = 2), action = Chin(), seed = 47)
    tb_chin = TemperingBatch(s_chin, canonical_moves(s_chin), [0.8, 1.2])
    thermalise!(tb_chin; steps = 20, swap_every = 5, executor = ex)
    @test all(c -> check_invariants(chain(tb_chin, c)), 1:nchains(tb_chin))
    # tabulated propagator tied to a single τ in template form
    sc = System(NoPotential(), ContactInteraction(0.5; rmax = 1.0, ngrid = 16); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 46)
    @test_throws ArgumentError TemperingBatch(sc, canonical_moves(sc), [0.8, 1.2])

    # invalid thermalise! / measure! arguments and unsupported executors
    tb = TemperingBatch(s, moves, [0.8, 1.2]; ladders = 2)
    @test_throws ArgumentError thermalise!(tb; steps = -1, executor = ex)
    @test_throws ArgumentError thermalise!(tb; steps = 10, swap_every = 0, executor = ex)
    for bad_ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop(), identity, [1, 2]))
        @test_throws ArgumentError thermalise!(tb; steps = 10, executor = bad_ex)
        @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, executor = bad_ex)
    end
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),)]; steps = 10, executor = ex)
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, every = 0, executor = ex)
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, swap_every = 0, executor = ex)
end

@testset "CellList invariants preserved after swaps" begin
    s = System(NoPotential(), HardRodInteraction(0.1); N = 8, M = 4, β = 0.5, cell = Box(Periodic(16.0); dim = 1), seed = 48)
    moves = (Displace(0.5), Reshape(2))
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, moves, [0.4, 0.6, 0.9]; ladders = 2)
    thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
    @test all(>(0.0), swap_rates(tb))
end

@testset "General-coordinate TemperingBatch: KernelAbstractions.CPU() matches HostLoop" begin
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    ka_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    function check_ka_parity(build, moves, points, make_obs; seed, therm_steps = 200, meas_steps = 200)
        tb_host = TemperingBatch(build, moves, points; ladders = 2, seed)
        tb_ka = TemperingBatch(build, moves, points; ladders = 2, seed)
        thermalise!(tb_host; steps = therm_steps, swap_every = 10, executor = host_ex)
        thermalise!(tb_ka; steps = therm_steps, swap_every = 10, executor = ka_ex)
        obs_host = [make_obs(chain(tb_host, k)) for k in eachindex(points)]
        obs_ka = [make_obs(chain(tb_ka, k)) for k in eachindex(points)]
        measure!(tb_host, obs_host; steps = meas_steps, every = 10, swap_every = 10, executor = host_ex)
        measure!(tb_ka, obs_ka; steps = meas_steps, every = 10, swap_every = 10, executor = ka_ex)
        @test swap_rates(tb_ka) == swap_rates(tb_host)
        @test round_trips(tb_ka) == round_trips(tb_host)
        @test all(>(0.0), swap_rates(tb_ka))
        for k in eachindex(points)
            for (oh, ok) in zip(obs_host[k], obs_ka[k])
                @test sample_count(ok) == sample_count(oh)
                @test isapprox(estimate(ok).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
            end
        end
        @test all(c -> check_invariants(chain(tb_ka, c)), 1:nchains(tb_ka))
        return nothing
    end

    # (a) β ladder with per-τ ContactPropagator tables (including SpecificHeat and Pressure)
    build_contact(β, seed) = System(
        NoPotential(), ContactInteraction(1.0; rmax = 3.0, ngrid = 16);
        N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed,
    )
    check_ka_parity(
        build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.6, 1.0, 1.5],
        s -> (ThermodynamicEnergy(s), SpecificHeat(s), Pressure(s));
        seed = 101,
    )

    # (b) interaction-strength ladder with ScaledInteraction over an InteractionSum with a shared ContactPropagator
    U_prep = prepare_interaction(ContactInteraction(1.0; rmax = 2.4, ngrid = 16), 2, 1.0 / 6, 0.5)
    U_sum = InteractionSum(HarmonicInteraction(0.5), U_prep)
    build_scaled(α, seed) = System(HarmonicTrap(1.0), ScaledInteraction(U_sum, α); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    check_ka_parity(build_scaled, canonical_moves(build_scaled(0.5, Int128(1))), [0.0, 0.5, 1.0], s -> (ThermodynamicEnergy(s),); seed = 102)

    # (c) external-potential-depth ladder with OpticalLattice
    angles = lattice_angles(1)
    build_lat(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    check_ka_parity(build_lat, canonical_moves(build_lat(2.0, Int128(1))), [0.0, 2.0, 4.0], s -> (ThermodynamicEnergy(s),); seed = 103)

    # (d) grand-canonical μ ladder with worm moves and G-sector CondensateFraction
    build_mu(μ, seed) = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 6), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    check_ka_parity(
        build_mu, wm, [-1.2, -0.5, -0.15],
        s -> (ThermodynamicEnergy(s), ParticleNumber(s), CondensateFraction(s, wm));
        seed = 104, therm_steps = 400, meas_steps = 400,
    )
end

@testset "Tempering on KernelEx(CPU) and CheckerboardEx(CPU) matches HostLoop" begin
    host_k = KernelEx(HostLoop(); layout = ChainFirst())
    ka_k = KernelEx(KernelAbstractions.CPU(); layout = ChainFirst())

    # Grand-canonical μ Tempering on KernelEx(CPU) vs HostLoop
    build_mu(μ, seed) = System(NoPotential(); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 6), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    t_h = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    t_d = Tempering(build_mu, wm, [-1.0, -0.5, -0.15]; seed = 201)
    thermalise!(t_h; steps = 300, swap_every = 10, executor = host_k)
    thermalise!(t_d; steps = 300, swap_every = 10, executor = ka_k)
    obs_h = [(ThermodynamicEnergy(t_h[i]), ParticleNumber(t_h[i])) for i in eachindex(t_h)]
    obs_d = [(ThermodynamicEnergy(t_d[i]), ParticleNumber(t_d[i])) for i in eachindex(t_d)]
    measure!(t_h, obs_h; steps = 300, every = 10, swap_every = 10, executor = host_k)
    measure!(t_d, obs_d; steps = 300, every = 10, swap_every = 10, executor = ka_k)
    @test swap_rates(t_d) == swap_rates(t_h)
    @test round_trips(t_d) == round_trips(t_h)
    @test all(i -> check_invariants(t_d[i]), eachindex(t_d))
    for i in eachindex(t_h), (oh, od) in zip(obs_h[i], obs_d[i])
        @test sample_count(od) == sample_count(oh)
        @test isapprox(estimate(od).mean, estimate(oh).mean; rtol = 1.0e-10, atol = 1.0e-12)
    end

    # Per-τ ContactInteraction Tempering on CheckerboardEx(CPU) vs HostLoop
    host_cb = CheckerboardEx(HostLoop())
    ka_cb = CheckerboardEx(KernelAbstractions.CPU())
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    build_c(β, seed) = System(NoPotential(), U_c; N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed)
    cm = (Displace(0.5), Reshape(3))
    tc_h = Tempering(build_c, cm, [0.6, 1.0, 1.5]; seed = 202)
    tc_d = Tempering(build_c, cm, [0.6, 1.0, 1.5]; seed = 202)
    thermalise!(tc_h; steps = 40, swap_every = 4, executor = host_cb)
    thermalise!(tc_d; steps = 40, swap_every = 4, executor = ka_cb)
    oc_h = [(ThermodynamicEnergy(tc_h[i]),) for i in eachindex(tc_h)]
    oc_d = [(ThermodynamicEnergy(tc_d[i]),) for i in eachindex(tc_d)]
    measure!(tc_h, oc_h; steps = 40, every = 2, swap_every = 4, executor = host_cb)
    measure!(tc_d, oc_d; steps = 40, every = 2, swap_every = 4, executor = ka_cb)
    @test swap_rates(tc_d) == swap_rates(tc_h)
    @test round_trips(tc_d) == round_trips(tc_h)
    @test all(i -> check_invariants(tc_d[i]), eachindex(tc_d))
    for i in eachindex(tc_h)
        @test isapprox(estimate(oc_d[i][1]).mean, estimate(oc_h[i][1]).mean; rtol = 1.0e-10)
    end

    # Population annealing (GrandCanonical + per-τ ContactInteraction) on KernelEx(CPU) and CheckerboardEx(CPU)
    sg = build_mu(-0.5, Int128(203))
    rg_h = Replicas(sg, wm; count = 8, executor = host_k)
    rg_d = Replicas(sg, wm; count = 8, executor = ka_k)
    res_gh = anneal!(rg_h, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = host_k)
    res_gd = anneal!(rg_d, [1.5, 1.8]; steps_per_stage = 40, thermalise_initial = 200, executor = ka_k)
    @test isapprox(res_gd.log_Z_ratio, res_gh.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rg_d)

    sc = build_c(0.6, Int128(204))
    rc_h = Replicas(sc, cm; count = 4, executor = host_k)
    rc_d = Replicas(sc, cm; count = 4, executor = ka_k)
    res_ch = anneal!(rc_h, [0.6, 0.9, 1.2]; steps_per_stage = 20, thermalise_initial = 20, executor = host_k, interaction = U_c)
    res_cd = anneal!(rc_d, [0.6, 0.9, 1.2]; steps_per_stage = 20, thermalise_initial = 20, executor = ka_k, interaction = U_c)
    @test isapprox(res_cd.log_Z_ratio, res_ch.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rc_d)

    rcb_h = Replicas(sc, cm; count = 4, executor = host_cb)
    rcb_d = Replicas(sc, cm; count = 4, executor = ka_cb)
    res_cbh = anneal!(rcb_h, [0.6, 0.9]; steps_per_stage = 10, thermalise_initial = 10, executor = host_cb, interaction = U_c)
    res_cbd = anneal!(rcb_d, [0.6, 0.9]; steps_per_stage = 10, thermalise_initial = 10, executor = ka_cb, interaction = U_c)
    @test isapprox(res_cbd.log_Z_ratio, res_cbh.log_Z_ratio; rtol = 1.0e-10)
    @test check_invariants(rcb_d)
end

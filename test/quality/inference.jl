# No runtime dispatch or inference failure on the Monte Carlo path. Every workload is
# analysed through its public entry points: construction, thermalise!, measure!, each observable
# and its estimate.
using PathIntegralMonteCarlo, JET, Test
using PathIntegralMonteCarlo: Chains, HostLoop, observe!
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))
# CI splits this gate over jobs (Quality.yml): the shard `PIMC_SHARD` keeps every n-th workload,
# and shard 1 also the checks of single features.
include(joinpath(@__DIR__, "..", "helpers", "shard.jl"))
selected = [(name, build) for (i, (name, build)) in enumerate(pairs(WORKLOADS)) if in_shard(i)]

@testset "inference: $name" for (name, build) in selected
    s, moves, measurements = build()
    @test_opt target_modules = (PathIntegralMonteCarlo,) build()
    @test_call target_modules = (PathIntegralMonteCarlo,) build()
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, measurements; steps = 10)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, measurements; steps = 10)
    target = 1.0e-3
    done = observables -> estimate(first(observables)).error < target
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, measurements, Until(done; chunk = 10, min_steps = 10); steps = 30)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, measurements, Until(done; chunk = 10, min_steps = 10); steps = 30)
    r = Replicas(s, moves; count = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) Replicas(s, moves; count = 2, offset = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) Replicas(s, moves; count = 2, offset = 2)
    for executor in (SerialEx(), ThreadedEx())
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, measurements; steps = 10, executor)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, measurements; steps = 10, executor)
    end
    s2, moves2, measurements2 = build(; seed = 2)
    t = Tempering([s, s2], [moves, moves2])
    @test_opt target_modules = (PathIntegralMonteCarlo,) Tempering([s, s2], [moves, moves2])
    @test_call target_modules = (PathIntegralMonteCarlo,) Tempering([s, s2], [moves, moves2])
    @test_opt target_modules = (PathIntegralMonteCarlo,) swap_rates(t)
    @test_call target_modules = (PathIntegralMonteCarlo,) swap_rates(t)
    @test_opt target_modules = (PathIntegralMonteCarlo,) round_trips(t)
    @test_call target_modules = (PathIntegralMonteCarlo,) round_trips(t)
    for executor in (SerialEx(), ThreadedEx())
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 10, swap_every = 5, executor)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 10, swap_every = 5, executor)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(t, [measurements, measurements2]; steps = 10, swap_every = 5, executor)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(t, [measurements, measurements2]; steps = 10, swap_every = 5, executor)
    end
    for m in measurements
        @test_opt target_modules = (PathIntegralMonteCarlo,) sample_count(m)
        @test_call target_modules = (PathIntegralMonteCarlo,) sample_count(m)
        @test_opt target_modules = (PathIntegralMonteCarlo,) observe!(m, s)
        @test_call target_modules = (PathIntegralMonteCarlo,) observe!(m, s)
        if hasmethod(estimate, Tuple{typeof(m)})
            @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(m)
            @test_call target_modules = (PathIntegralMonteCarlo,) estimate(m)
        end
        if hasmethod(replica_error, Tuple{typeof(m)})
            @test_opt target_modules = (PathIntegralMonteCarlo,) replica_error(m)
            @test_call target_modules = (PathIntegralMonteCarlo,) replica_error(m)
        end
        if hasmethod(covariance, Tuple{typeof(m)})
            @test_opt target_modules = (PathIntegralMonteCarlo,) covariance(m; points = 1:2)
            @test_call target_modules = (PathIntegralMonteCarlo,) covariance(m; points = 1:2)
        end
        if hasmethod(frequency_moments, Tuple{typeof(m)})
            @test_opt target_modules = (PathIntegralMonteCarlo,) frequency_moments(m)
            @test_call target_modules = (PathIntegralMonteCarlo,) frequency_moments(m)
        end
    end
    buf = IOBuffer()
    @test_opt target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, measurements)
    @test_call target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, measurements)
    seekstart(buf)
    @test_opt target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, measurements)
    @test_call target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, measurements)
    seekstart(buf)
    @test_opt target_modules = (PathIntegralMonteCarlo,) read_observables!(buf, measurements)
    @test_call target_modules = (PathIntegralMonteCarlo,) read_observables!(buf, measurements)
    seekstart(buf)
    @test_opt target_modules = (PathIntegralMonteCarlo,) pool_state!(measurements, buf)
    @test_call target_modules = (PathIntegralMonteCarlo,) pool_state!(measurements, buf)
    mktempdir() do dir
        path = joinpath(dir, "checkpoint.bin")
        @test_opt target_modules = (PathIntegralMonteCarlo,) run_checkpointed!(path, s, moves, measurements; total_steps = 20, chunk_steps = 10, every = 5, wall_seconds = 60.0)
        @test_call target_modules = (PathIntegralMonteCarlo,) run_checkpointed!(path, s, moves, measurements; total_steps = 20, chunk_steps = 10, every = 5, wall_seconds = 60.0)
    end
end

SHARD == 1 && @testset "inference: next_allocation" begin
    errs = [0.2, 0.5, 0.1]
    cnts = [2, 2, 2]
    tgts = [0.1, 0.4, 0.2]
    @test_opt target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts)
    @test_call target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts)
    @test_opt target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts, 0.3)
    @test_call target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts, 0.3)
    @test_opt target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts, tgts)
    @test_call target_modules = (PathIntegralMonteCarlo,) next_allocation(errs, cnts, tgts)
end

SHARD == 1 && @testset "inference: trotter_order, extrapolate_tau and converge" begin
    τs = [0.4, 0.2, 0.1]
    means = [1.0, 1.1, 1.12]
    errs = [0.02, 0.015, 0.01]
    for act in (Primitive(), TakahashiImada(), Chin())
        @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.trotter_order(act)
        @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.trotter_order(act)
        @test_opt target_modules = (PathIntegralMonteCarlo,) extrapolate_tau(act, τs, means, errs)
        @test_call target_modules = (PathIntegralMonteCarlo,) extrapolate_tau(act, τs, means, errs)
    end
    @test_opt target_modules = (PathIntegralMonteCarlo,) extrapolate_tau(τs, means, errs; order = 2, terms = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) extrapolate_tau(τs, means, errs; order = 2, terms = 1)

    build_M(M, seed) = System(HarmonicTrap(1.0); N = 1, M, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5)
    build_τ(τ, seed) = System(HarmonicTrap(1.0); N = 1, τ, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5)
    @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.trotter_order(build_M(4, Int128(1)))
    @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.trotter_order(build_M(4, Int128(1)))
    for ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop()))
        @test_opt target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, every = 5, replicas = 2, executor = ex, seed = 1)
        @test_call target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, every = 5, replicas = 2, executor = ex, seed = 1)
    end
    build_cb(M, seed) = System(NoPotential(), NoInteraction(); N = 2, M, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    ex_cb = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) converge(build_cb, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, replicas = 2, executor = ex_cb, seed = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) converge(build_cb, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, replicas = 2, executor = ex_cb, seed = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8], canonical_moves, s -> (ThermodynamicEnergy(s), VirialEnergy(s)); thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8], canonical_moves, s -> (ThermodynamicEnergy(s), VirialEnergy(s)); thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8], canonical_moves, s -> (E = ThermodynamicEnergy(s), Ev = VirialEnergy(s)); thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) converge(build_M, [4, 8], canonical_moves, s -> (E = ThermodynamicEnergy(s), Ev = VirialEnergy(s)); thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) converge(build_τ, [0.4, 0.2], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) converge(build_τ, [0.4, 0.2], canonical_moves, ThermodynamicEnergy; thermalise_steps = 20, measure_steps = 40, every = 5, seed = 1)
end

SHARD == 1 && @testset "inference: ScaledInteraction tempering" begin
    base = HarmonicInteraction(1.5)
    for action in (Primitive(), TakahashiImada())
        systems = [
            System(HarmonicTrap(1.0), ScaledInteraction(base, α); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action, seed = i, initial_extent = 2.0)
                for (i, α) in enumerate((0.0, 0.5, 1.0))
        ]
        moves = [canonical_moves(s) for s in systems]
        obs = [(ThermodynamicEnergy(s),) for s in systems]
        t = Tempering(systems, moves)
        @test_opt target_modules = (PathIntegralMonteCarlo,) Tempering(systems, moves)
        @test_call target_modules = (PathIntegralMonteCarlo,) Tempering(systems, moves)
        for executor in (SerialEx(), ThreadedEx())
            @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 10, swap_every = 5, executor)
            @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 10, swap_every = 5, executor)
            @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(t, obs; steps = 10, swap_every = 5, executor)
            @test_call target_modules = (PathIntegralMonteCarlo,) measure!(t, obs; steps = 10, swap_every = 5, executor)
        end
    end
end

SHARD == 1 && @testset "inference: adaptive tempering" begin
    rung(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 6, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    moves = canonical_moves(rung(1.0, Int128(1)))
    points = [0.6, 0.9, 1.5]
    t = Tempering(rung, moves, points; seed = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) Tempering(rung, moves, points; seed = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) Tempering(rung, moves, points; seed = 1)
    for executor in (SerialEx(), ThreadedEx())
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 200, swap_every = 10, executor, adapt = 2)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(t; steps = 200, swap_every = 10, executor, adapt = 2)
    end
    for f in (rejection_rates, communication_barrier, round_trip_rate, PathIntegralMonteCarlo.predicted_round_trip_rate, replica_round_trips, ladder_points)
        @test_opt target_modules = (PathIntegralMonteCarlo,) f(t)
        @test_call target_modules = (PathIntegralMonteCarlo,) f(t)
    end
    s = rung(1.0, Int128(2))
    betas = [0.8, 1.2, 1.6]
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, canonical_moves(s), betas; ladders = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tb; steps = 200, swap_every = 10, executor = ex, adapt = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tb; steps = 200, swap_every = 10, executor = ex, adapt = 2)
    for f in (rejection_rates, communication_barrier, round_trip_rate, PathIntegralMonteCarlo.predicted_round_trip_rate, replica_round_trips, ladder_points)
        @test_opt target_modules = (PathIntegralMonteCarlo,) f(tb)
        @test_call target_modules = (PathIntegralMonteCarlo,) f(tb)
    end
end

# The replicas of every workload that a batch takes, run by KernelEx on the CPU threads.
@testset "inference, KernelEx of $name" for (name, build) in selected
    s, moves, measurements = build()
    observables = Tuple(measurements)
    ex = KernelEx(HostLoop())
    r = Replicas(s, moves; count = 2, executor = ex)
    batchable = try
        thermalise!(r; steps = 10, executor = ex)
        true
    catch e
        e isa ArgumentError || rethrow()
        false
    end
    if batchable
        @test_opt target_modules = (PathIntegralMonteCarlo,) Chains(r, observables, ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) Chains(r, observables, ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, observables; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, observables; steps = 10, executor = ex)
    end
end

SHARD == 1 && @testset "inference, TemperingBatch" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0)
    moves = canonical_moves(s)
    betas = [0.8, 1.2]
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, moves, betas; ladders = 2)
    obs = [(ThermodynamicEnergy(s), VirialEnergy(s)) for _ in eachindex(betas)]
    @test_opt target_modules = (PathIntegralMonteCarlo,) TemperingBatch(s, moves, betas; ladders = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) TemperingBatch(s, moves, betas; ladders = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tb; steps = 10, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tb; steps = 10, swap_every = 5, executor = ex)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(tb, obs; steps = 10, every = 5, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(tb, obs; steps = 10, every = 5, swap_every = 5, executor = ex)
    @test_opt target_modules = (PathIntegralMonteCarlo,) swap_rates(tb)
    @test_call target_modules = (PathIntegralMonteCarlo,) swap_rates(tb)
    @test_opt target_modules = (PathIntegralMonteCarlo,) round_trips(tb)
    @test_call target_modules = (PathIntegralMonteCarlo,) round_trips(tb)

    # General-coordinate TemperingBatch: per-τ contact tables, ScaledInteraction, OpticalLattice, GrandCanonical μ
    build_contact(β, seed) = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 16); N = 2, M = 6, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    tb_c = TemperingBatch(build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.8, 1.2]; ladders = 2, seed = 2)
    obs_c = [(ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_c, k)),) for k in 1:2]
    @test_opt target_modules = (PathIntegralMonteCarlo,) TemperingBatch(build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.8, 1.2]; ladders = 2, seed = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) TemperingBatch(build_contact, canonical_moves(build_contact(1.0, Int128(1))), [0.8, 1.2]; ladders = 2, seed = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_c; steps = 10, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_c; steps = 10, swap_every = 5, executor = ex)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(tb_c, obs_c; steps = 10, every = 5, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(tb_c, obs_c; steps = 10, every = 5, swap_every = 5, executor = ex)

    angles = lattice_angles(1)
    build_lat(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), ScaledInteraction(HarmonicInteraction(1.0), 0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    tb_l = TemperingBatch(build_lat, canonical_moves(build_lat(1.0, Int128(1))), [0.5, 1.5, 3.0]; ladders = 2, seed = 3)
    obs_l = [(ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_l, k)),) for k in 1:3]
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_l; steps = 80, swap_every = 10, executor = ex, adapt = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_l; steps = 80, swap_every = 10, executor = ex, adapt = 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(tb_l, obs_l; steps = 10, every = 5, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(tb_l, obs_l; steps = 10, every = 5, swap_every = 5, executor = ex)

    build_mu(μ, seed) = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 8), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    tb_mu = TemperingBatch(build_mu, wm, [0.3, 1.0]; ladders = 2, seed = 4)
    obs_mu = [
        (
            ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_mu, k)),
            ParticleNumber(PathIntegralMonteCarlo.chain(tb_mu, k)),
            OneBodyDensityMatrix(PathIntegralMonteCarlo.chain(tb_mu, k), wm; nbins = 6, rmax = 3.0, regrowths = 1),
        ) for k in 1:2
    ]
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_mu; steps = 10, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tb_mu; steps = 10, swap_every = 5, executor = ex)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(tb_mu, obs_mu; steps = 10, every = 5, swap_every = 5, executor = ex)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(tb_mu, obs_mu; steps = 10, every = 5, swap_every = 5, executor = ex)
end

SHARD == 1 && @testset "inference, unified Tempering and anneal! executors" begin
    ex_k = KernelEx(HostLoop())
    ex_cb = CheckerboardEx(HostLoop())
    # Tempering on KernelEx (canonical + GrandCanonical) and CheckerboardEx (ContactInteraction + adaptive)
    build_c(β, seed) = System(NoPotential(), ContactInteraction(1.0; rmax = 1.5, ngrid = 16); N = 2, M = 6, β, cell = Box(Periodic(8.0); dim = 2), seed)
    cm = (Displace(0.5), Reshape(3))
    tc = Tempering(build_c, cm, [0.6, 0.9, 1.2]; seed = 5)
    obs_tc = [(ThermodynamicEnergy(tc[i]),) for i in eachindex(tc)]
    for ex in (ex_k, ex_cb)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(tc; steps = 40, swap_every = 5, executor = ex, adapt = 1)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(tc; steps = 40, swap_every = 5, executor = ex, adapt = 1)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(tc, obs_tc; steps = 10, swap_every = 5, every = 5, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(tc, obs_tc; steps = 10, swap_every = 5, every = 5, executor = ex)
    end
    build_mu(μ, seed) = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 8), seed)
    wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    t_mu = Tempering(build_mu, wm, [0.3, 1.0]; seed = 6)
    obs_tmu = [(ThermodynamicEnergy(t_mu[i]), ParticleNumber(t_mu[i])) for i in eachindex(t_mu)]
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(t_mu; steps = 10, swap_every = 5, executor = ex_k)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(t_mu; steps = 10, swap_every = 5, executor = ex_k)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(t_mu, obs_tmu; steps = 10, swap_every = 5, every = 5, executor = ex_k)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(t_mu, obs_tmu; steps = 10, swap_every = 5, every = 5, executor = ex_k)

    # anneal! in GrandCanonical, with per-τ ContactInteraction, and on CheckerboardEx
    sg = build_mu(0.5, Int128(7))
    rg = Replicas(sg, wm; count = 4, executor = ex_k)
    for ex in (SerialEx(), ex_k)
        @test_opt target_modules = (PathIntegralMonteCarlo,) anneal!(rg, [1.0, 1.2]; steps_per_stage = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) anneal!(rg, [1.0, 1.2]; steps_per_stage = 10, executor = ex)
    end
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    sc = build_c(0.6, Int128(8))
    rc = Replicas(sc, cm; count = 4, executor = ex_k)
    for ex in (SerialEx(), ex_k, ex_cb)
        @test_opt target_modules = (PathIntegralMonteCarlo,) anneal!(rc, [0.6, 0.9]; steps_per_stage = 5, executor = ex, interaction = U_c)
        @test_call target_modules = (PathIntegralMonteCarlo,) anneal!(rc, [0.6, 0.9]; steps_per_stage = 5, executor = ex, interaction = U_c)
    end
end

SHARD == 1 && @testset "inference: MultiTryDisplace" begin
    for cache_pairs in (false, true)
        s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0, cache_pairs)
        moves = (MultiTryDisplace(1.0; trials = 4), Reshape(4), Permute(4))
        obs = (ThermodynamicEnergy(s),)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
        ex = KernelEx(HostLoop())
        r = Replicas(s, moves; count = 2, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, executor = ex)
        buf = IOBuffer()
        @test_opt target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
        @test_call target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
        seekstart(buf)
        @test_opt target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
        @test_call target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
    end
end

SHARD == 1 && @testset "inference: EventChainDisplace" begin
    for cache_pairs in (false, true)
        s = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 1, cache_pairs)
        moves = (EventChainDisplace(2.0), Reshape(2), Permute(2))
        obs = (ThermodynamicEnergy(s),)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
        ex = KernelEx(HostLoop())
        r = Replicas(s, moves; count = 2, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, executor = ex)
        buf = IOBuffer()
        @test_opt target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
        @test_call target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
        seekstart(buf)
        @test_opt target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
        @test_call target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
    end
    r_tab = collect(range(0.4, 3.0; length = 20))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    ec_cases = (
        System(HarmonicTrap(1.0), NoInteraction(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 2, initial_extent = 1.5),
        System(OpticalLattice(2.0, lattice_angles(1)), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 3),
        System(StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5), NoInteraction(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 4),
        System(HarmonicTrap(1.0), LiebLinigerInteraction(2.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 5, initial_extent = 1.5),
        System(HarmonicTrap(1.0), InverseSquareInteraction(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 6, initial_extent = 1.5),
        System(NoPotential(), U_tab; N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 7),
        System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 8),
        System(NoPotential(), EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 9),
        System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 10, initial_extent = 1.5),
        System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 1.5, ngrid = 16); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.4), seed = 11, initial_extent = 1.5),
        System(OpticalLattice(2.0, lattice_angles(1)), NoInteraction(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), action = TakahashiImada(), seed = 12),
        System(PotentialSum(HarmonicTrap(1.0, 0.0), StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5)), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.0), seed = 13),
        System(NoPotential(), U_tab; N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 14),
        System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = 15),
        System(NoPotential(), EwaldDipolarInteraction(0.4; tol = 1.0e-4); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 16),
    )
    for sc in ec_cases
        moves = (EventChainDisplace(1.0), Reshape(2))
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(sc, moves; steps = 5)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(sc, moves; steps = 5)
    end
    for act in (TakahashiImada(), Chin(; α = 0.4))
        s4 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = act, seed = 17, initial_extent = 1.5, cache_pairs = false)
        moves4 = (EventChainDisplace(1.0), Reshape(2))
        obs4 = (ThermodynamicEnergy(s4),)
        ex4 = KernelEx(HostLoop())
        r4 = Replicas(s4, moves4; count = 2, executor = ex4)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r4; steps = 5, executor = ex4)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r4; steps = 5, executor = ex4)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r4, obs4; steps = 5, executor = ex4)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r4, obs4; steps = 5, executor = ex4)
    end
end

SHARD == 1 && @testset "inference: CheckerboardEx fourth-order and GrandCanonical" begin
    r_tab = collect(range(0.1, 1.5; length = 20))
    U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    for act in (TakahashiImada(), Chin())
        s = System(NoPotential(), U_soft; N = 3, M = 6, β = 1.0, cell = Box(Periodic(10.5); dim = 2), action = act, seed = 1)
        r = Replicas(s, (Displace(0.5), Reshape(2), Permute(2)); count = 2, executor = ex)
        obs = (ThermodynamicEnergy(s), CentroidVirialEnergy(s))
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 4, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 4, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 4, every = 2, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 4, every = 2, executor = ex)
    end
    s_gc = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = GrandCanonical(-0.5; capacity = 8), seed = 1)
    ex_gc = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
    wm = worm_moves(s_gc)
    r_gc = Replicas(s_gc, wm; count = 2, executor = ex_gc)
    obs_gc = (ThermodynamicEnergy(s_gc), ParticleNumber(s_gc), Compressibility(s_gc), CondensateFraction(s_gc, wm), GreensFunction(s_gc, wm; nmax = 1))
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r_gc; steps = 4, executor = ex_gc)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r_gc; steps = 4, executor = ex_gc)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r_gc, obs_gc; steps = 4, every = 2, executor = ex_gc)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r_gc, obs_gc; steps = 4, every = 2, executor = ex_gc)

    for wl_move in (MultiTryDisplace(0.5; trials = 3), EventChainDisplace(0.8))
        s_wl = System(HarmonicTrap(1.0), U_soft; N = 3, M = 6, β = 0.5, cell = Box(Periodic(14.0); dim = 2), seed = 2, initial_extent = 1.0)
        r_wl = Replicas(s_wl, (wl_move, Reshape(2)); count = 2, executor = ex_gc)
        obs_wl = (ThermodynamicEnergy(s_wl),)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r_wl; steps = 4, executor = ex_gc)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r_wl; steps = 4, executor = ex_gc)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r_wl, obs_wl; steps = 4, every = 2, executor = ex_gc)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r_wl, obs_wl; steps = 4, every = 2, executor = ex_gc)
    end
end

SHARD == 1 && @testset "inference: CanonicalFreeEnergy and CanonicalProjection" begin
    s = System(HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 1), ensemble = GrandCanonical(0.5; capacity = 4), seed = 7)
    fe = CanonicalFreeEnergy(s)
    pe = CanonicalProjection(s, ThermodynamicEnergy(s))
    pc = CanonicalProjection(s, PermutationCycles(s))
    pv = CanonicalProjection(s, CentroidVirialEnergy(s))
    @test_opt target_modules = (PathIntegralMonteCarlo,) CanonicalFreeEnergy(s)
    @test_call target_modules = (PathIntegralMonteCarlo,) CanonicalFreeEnergy(s)
    @test_opt target_modules = (PathIntegralMonteCarlo,) CanonicalProjection(s, ThermodynamicEnergy(s))
    @test_call target_modules = (PathIntegralMonteCarlo,) CanonicalProjection(s, ThermodynamicEnergy(s))
    for o in (fe, pe, pc, pv)
        @test_opt target_modules = (PathIntegralMonteCarlo,) observe!(o, s)
        @test_call target_modules = (PathIntegralMonteCarlo,) observe!(o, s)
        @test_opt target_modules = (PathIntegralMonteCarlo,) distribution(o)
        @test_call target_modules = (PathIntegralMonteCarlo,) distribution(o)
        @test_opt target_modules = (PathIntegralMonteCarlo,) covariance(o; points = 1:2)
        @test_call target_modules = (PathIntegralMonteCarlo,) covariance(o; points = 1:2)
    end
    @test_opt target_modules = (PathIntegralMonteCarlo,) free_energy(fe)
    @test_call target_modules = (PathIntegralMonteCarlo,) free_energy(fe)
    @test_opt target_modules = (PathIntegralMonteCarlo,) free_energy(fe, 1; reference = 0)
    @test_call target_modules = (PathIntegralMonteCarlo,) free_energy(fe, 1; reference = 0)
    @test_opt target_modules = (PathIntegralMonteCarlo,) chemical_potential(fe)
    @test_call target_modules = (PathIntegralMonteCarlo,) chemical_potential(fe)
    @test_opt target_modules = (PathIntegralMonteCarlo,) chemical_potential(fe, 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) chemical_potential(fe, 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(pe, 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) estimate(pe, 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(pc, 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) estimate(pc, 1)
end

SHARD == 1 && @testset "inference: analytic continuation (MaxEnt)" begin
    β = 2.0
    τ = collect(range(0.0, β / 2; length = 9))
    F = [exp(-t * 2.0) + exp(-(β - t) * 2.0) for t in τ]
    C = [1.0e-6 * (0.8^abs(i - j)) + (i == j ? 1.0e-7 : 0.0) for i in eachindex(τ), j in eachindex(τ)]
    ω_sym = collect(range(0.0, 10.0; length = 41))
    D_sym = fill(0.1, length(ω_sym))
    m = MaxEnt(; n_alpha = 12)
    @test_opt target_modules = (PathIntegralMonteCarlo,) MaxEnt(; n_alpha = 12)
    @test_call target_modules = (PathIntegralMonteCarlo,) MaxEnt(; n_alpha = 12)
    @test_opt target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, F, C; β)
    @test_call target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, F, C; β)
    @test_opt target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, F, C; β, ω = ω_sym, default_model = D_sym)
    @test_call target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, F, C; β, ω = ω_sym, default_model = D_sym)
    samples = [F[i] + 1.0e-4 * sin(3.0 * i + b) for i in eachindex(τ), b in 1:6]
    @test_opt target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, samples; β)
    @test_call target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, τ, samples; β)
    s_ac = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 31)
    F_ac = DensityITCF(s_ac; nmax = 1)
    F_grid = DensityITCF(s_ac, MomentumGrid(); nmax = 1)
    measure!(s_ac, (Displace(0.5), Reshape(3)), (F_ac, F_grid); steps = 200, every = 5)
    @test_opt target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, F_ac; momentum = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, F_ac; momentum = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, F_grid; momentum = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) analytic_continue(m, F_grid; momentum = 1)
    io = IOBuffer()
    @test_opt target_modules = (PathIntegralMonteCarlo,) write_itcf(io, τ, F, C; β, q = 1.0)
    @test_call target_modules = (PathIntegralMonteCarlo,) write_itcf(io, τ, F, C; β, q = 1.0)
    @test_opt target_modules = (PathIntegralMonteCarlo,) write_itcf(io, F_ac; momentum = 2)
    @test_call target_modules = (PathIntegralMonteCarlo,) write_itcf(io, F_ac; momentum = 2)
    @test_opt target_modules = (PathIntegralMonteCarlo,) write_itcf(io, F_grid; momentum = 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) write_itcf(io, F_grid; momentum = 1)
    truncate(io, 0)
    write_itcf(io, F_ac; momentum = 2)
    seekstart(io)
    @test_opt target_modules = (PathIntegralMonteCarlo,) read_itcf(io)
    @test_call target_modules = (PathIntegralMonteCarlo,) read_itcf(io)
end

SHARD == 1 && @testset "inference: ControlVariateEnergy" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 1.5)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    thermalise!(s, moves; steps = 40)
    et, ev, ec = ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)
    @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.is_energy_estimator(et)
    @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.is_energy_estimator(et)
    @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.energy_sample(ec, s)
    @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.energy_sample(ec, s)
    @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.optimal_control_variate_weights([4.0 1.0; 1.0 2.0])
    @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.optimal_control_variate_weights([4.0 1.0; 1.0 2.0])
    @test_opt target_modules = (PathIntegralMonteCarlo,) ControlVariateEnergy(s)
    @test_call target_modules = (PathIntegralMonteCarlo,) ControlVariateEnergy(s)
    @test_opt target_modules = (PathIntegralMonteCarlo,) ControlVariateEnergy(s, (et, ev, ec); weights = (0.1, 0.2, 0.7))
    @test_call target_modules = (PathIntegralMonteCarlo,) ControlVariateEnergy(s, (et, ev, ec); weights = (0.1, 0.2, 0.7))
    cv = ControlVariateEnergy(s, (et, ev, ec))
    @test_opt target_modules = (PathIntegralMonteCarlo,) calibrate!(cv, s, moves; steps = 40, every = 5)
    @test_call target_modules = (PathIntegralMonteCarlo,) calibrate!(cv, s, moves; steps = 40, every = 5)
    @test_opt target_modules = (PathIntegralMonteCarlo,) control_variate_weights(cv)
    @test_call target_modules = (PathIntegralMonteCarlo,) control_variate_weights(cv)
    measure!(s, moves, (cv,); steps = 40, every = 5)
    @test_opt target_modules = (PathIntegralMonteCarlo,) component_estimates(cv)
    @test_call target_modules = (PathIntegralMonteCarlo,) component_estimates(cv)
    @test_opt target_modules = (PathIntegralMonteCarlo,) variance_reduction(cv)
    @test_call target_modules = (PathIntegralMonteCarlo,) variance_reduction(cv)
    r = Replicas(s, moves; count = 2, executor = SerialEx())
    cv_r = ControlVariateEnergy(s)
    @test_opt target_modules = (PathIntegralMonteCarlo,) calibrate!(cv_r, r; steps = 40, every = 5, executor = SerialEx())
    @test_call target_modules = (PathIntegralMonteCarlo,) calibrate!(cv_r, r; steps = 40, every = 5, executor = SerialEx())
    @test_opt target_modules = (PathIntegralMonteCarlo,) calibrate!(cv_r, r; steps = 40, every = 5)
    @test_call target_modules = (PathIntegralMonteCarlo,) calibrate!(cv_r, r; steps = 40, every = 5)
end

SHARD == 1 && @testset "inference: TimeSeries, reweight, and MBAR" begin
    t, mid = reweighting_tempering(; seed = 41)
    thermalise!(t; steps = 40, swap_every = 10, executor = SerialEx())
    all_targets = [t[1], t[2], mid]
    bufs = [IOBuffer() for _ in eachindex(t)]
    obs = [
        (TimeSeries(bufs[i], (ThermodynamicEnergy(t[i]), VirialEnergy(t[i]), ThermodynamicEnergy(mid) => mid); targets = all_targets),)
            for i in eachindex(t)
    ]
    @test_opt target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(t[1]),); targets = all_targets)
    @test_call target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(t[1]),); targets = all_targets)
    @test_opt target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(t[1]),); targets = (mid,))
    @test_call target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(t[1]),); targets = (mid,))
    @test_opt target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(mid) => mid, s -> sum(abs2, positions(s))); targets = t)
    @test_call target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(mid) => mid, s -> sum(abs2, positions(s))); targets = t)
    # Heterogeneous 4-element target tuple (exceeds Julia's union-splitting limit if not statically unrolled).
    s_het1 = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 42)
    s_het2 = System(HarmonicTrap(1.0), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 43)
    s_het3 = System(NoPotential(), HarmonicInteraction(0.2); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44)
    s_het4 = System(HarmonicTrap(1.0), HarmonicInteraction(0.2); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 45)
    het_targets = (s_het1, s_het2, s_het3, s_het4)
    ts_het = TimeSeries(IOBuffer(), (ThermodynamicEnergy(s_het1),); targets = het_targets)
    @test_opt target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(s_het1),); targets = het_targets)
    @test_call target_modules = (PathIntegralMonteCarlo,) TimeSeries(IOBuffer(), (ThermodynamicEnergy(s_het1),); targets = het_targets)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s_het1, canonical_moves(s_het1), (ts_het,); steps = 10, every = 5)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s_het1, canonical_moves(s_het1), (ts_het,); steps = 10, every = 5)
    @test_opt target_modules = (PathIntegralMonteCarlo,) observe!(obs[1][1], t[1])
    @test_call target_modules = (PathIntegralMonteCarlo,) observe!(obs[1][1], t[1])
    for executor in (SerialEx(), ThreadedEx())
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(t, obs; steps = 40, swap_every = 10, every = 5, executor)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(t, obs; steps = 40, swap_every = 10, every = 5, executor)
    end
    measure!(t, obs; steps = 40, swap_every = 10, every = 5, executor = SerialEx())
    series = [read_series(seekstart(b)) for b in bufs]
    @test_opt target_modules = (PathIntegralMonteCarlo,) read_series(seekstart(bufs[1]))
    @test_call target_modules = (PathIntegralMonteCarlo,) read_series(seekstart(bufs[1]))
    o1 = view(series[1].observables, 2, :)
    o2 = view(series[1].observables, 1, :)
    lw1 = view(series[1].log_weights, 3, :)
    @test_opt target_modules = (PathIntegralMonteCarlo,) reweight(o1, lw1)
    @test_call target_modules = (PathIntegralMonteCarlo,) reweight(o1, lw1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) reweight(o1, o2, lw1)
    @test_call target_modules = (PathIntegralMonteCarlo,) reweight(o1, o2, lw1)
    o_chains = [view(s.observables, 2, :) for s in series]
    lw_chains = [view(s.log_weights, 3, :) for s in series]
    @test_opt target_modules = (PathIntegralMonteCarlo,) reweight(o_chains, lw_chains)
    @test_call target_modules = (PathIntegralMonteCarlo,) reweight(o_chains, lw_chains)
    lw_mats = [view(s.log_weights, 1:2, :) for s in series]
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar(lw_mats; nblocks = 4)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar(lw_mats; nblocks = 4)
    res = mbar(lw_mats; nblocks = 4)
    u_mid = vcat((-vec(view(s.log_weights, 3, :)) for s in series)...)
    o_all = vcat((vec(view(s.observables, 2, :)) for s in series)...)
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar_weights(res, 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar_weights(res, 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar_weights(res, u_mid)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar_weights(res, u_mid)
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, 1)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, 1)
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, u_mid)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, u_mid)
    @test_opt target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, o_all, u_mid)
    @test_call target_modules = (PathIntegralMonteCarlo,) mbar_expectation(res, o_all, o_all, u_mid)
end

SHARD == 1 && @testset "inference: AdaptiveTail" begin
    s = System(StandingWaves([4.0 => [π]]); N = 2, M = 6, β = 1.0, cell = Box(Periodic(2.0); dim = 1), λ = 1 / π^2, seed = 1, ensemble = GrandCanonical(1.5; capacity = 6))
    moves = worm_moves(s; tail = AdaptiveTail(s; nbins = 16))
    obs = (ParticleNumber(s), ThermodynamicEnergy(s))
    x = [0.25]
    @test_opt target_modules = (PathIntegralMonteCarlo,) AdaptiveTail(s; nbins = 16)
    @test_call target_modules = (PathIntegralMonteCarlo,) AdaptiveTail(s; nbins = 16)
    @test_opt target_modules = (PathIntegralMonteCarlo,) OpenClose(4; tail = AdaptiveTail(1; nbins = 16))
    @test_call target_modules = (PathIntegralMonteCarlo,) OpenClose(4; tail = AdaptiveTail(1; nbins = 16))
    @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.tail_density(moves[3], s, x)
    @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.tail_density(moves[3], s, x)
    @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
    @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(s, moves; steps = 10)
    @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
    @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s, moves, obs; steps = 10)
    for ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop()), CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1))
        r = Replicas(s, moves; count = 2, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(r; steps = 10, executor = ex)
        @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, every = 2, executor = ex)
        @test_call target_modules = (PathIntegralMonteCarlo,) measure!(r, obs; steps = 10, every = 2, executor = ex)
    end
    buf = IOBuffer()
    @test_opt target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
    @test_call target_modules = (PathIntegralMonteCarlo,) write_state(buf, s, moves, obs)
    seekstart(buf)
    @test_opt target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
    @test_call target_modules = (PathIntegralMonteCarlo,) read_state!(buf, s, moves, obs)
end

SHARD == 1 && @testset "inference: Renyi entanglement entropy" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    hs = HalfSpace()
    so1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 61, initial_extent = 1.0)
    so2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 62, initial_extent = 1.0)
    mo1, mo2 = canonical_moves(so1), canonical_moves(so2)
    sp1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = cell1, seed = 63, initial_extent = 1.0)
    sp2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = cell1, seed = 64, initial_extent = 1.0)
    mp1 = (Displace(0.5), Reshape(2), Permute(2), Wind())
    mp2 = (Displace(0.5), Reshape(2), Permute(2), Wind())

    for (s1, s2, m1, m2) in ((so1, so2, mo1, mo2), (sp1, sp2, mp1, mp2))
        for part in (ParticlePartition(1), SpatialPartition(hs))
            @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.swap_log_weight(s1, s2, part)
            @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.swap_log_weight(s1, s2, part)
            est = SwapEstimator(s1, part)
            @test_opt target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.record_swap!(est, s1, s2)
            @test_call target_modules = (PathIntegralMonteCarlo,) PathIntegralMonteCarlo.record_swap!(est, s1, s2)
            @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(s1, m1, s2, m2, est; steps = 10, every = 2)
            @test_call target_modules = (PathIntegralMonteCarlo,) measure!(s1, m1, s2, m2, est; steps = 10, every = 2)
            @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(est)
            @test_call target_modules = (PathIntegralMonteCarlo,) estimate(est)
            rs = RenyiSwap(s1, m1, part; seed = 65)
            @test_opt target_modules = (PathIntegralMonteCarlo,) thermalise!(rs; steps = 10, swap_every = 1)
            @test_call target_modules = (PathIntegralMonteCarlo,) thermalise!(rs; steps = 10, swap_every = 1)
            @test_opt target_modules = (PathIntegralMonteCarlo,) measure!(rs; steps = 10, every = 1, swap_every = 1)
            @test_call target_modules = (PathIntegralMonteCarlo,) measure!(rs; steps = 10, every = 1, swap_every = 1)
            @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(rs)
            @test_call target_modules = (PathIntegralMonteCarlo,) estimate(rs)
        end
    end
    rs = RenyiSwap(sp1, canonical_moves(sp1), ParticlePartition(2); log_weights = zeros(3, 5))
    @test_opt target_modules = (PathIntegralMonteCarlo,) estimate(rs, ParticlePartition(1))
    @test_call target_modules = (PathIntegralMonteCarlo,) estimate(rs, ParticlePartition(1))
end

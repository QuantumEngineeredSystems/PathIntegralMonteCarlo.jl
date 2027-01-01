# The calls TrimTrace records and compiles with --trim=safe (`make trim`). Every shared
# workload goes through every public entry point once, and so does a pairwise cover of the
# factors a `System` is specialised on: potential, prepared interaction (one per type, built
# once), action, and ensemble with its default moves. Every pair of values of two factors
# meets in some system, which is where one factor's code is called with another's types
# (the total force of TakahashiImada on a pair potential, a worm move on a pair table); the
# dimension, the couplings and the table sizes are data and change no signature. A run of a
# thousand steps makes the same calls as a long one, so this file takes seconds of running
# where the test suite takes minutes. A new public feature enters through a workload
# (workloads/workloads.jl), `INTERACTIONS` or a call below.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: BinningAccumulator, RatioAccumulator, HistogramAccumulator, add_numerator!, add_denominator!, end_sample!, pool!, replica_seed, observe!, check_invariants, levy_bridge!, torus_log_propagator, prepare_interaction, is_applicable, propose!, accept!, reject!, log_ratios, is_possible, log_acceptance, Solo, lane_sum, lane_logsumexp, lane_logsumexp!, once, share
using PathIntegralMonteCarlo: potential, virial, potential_and_gradient!, hessian!, has_gradient, has_hessian, is_confining, is_rotation_invariant, cloud_size,
    check_dimension, periods, is_inversion_symmetric
using PathIntegralMonteCarlo: pair_action, pair_action_derivative, pair_virial, pair_action_virial, has_pair_action_virial, pair_action_gradients, has_pair_action_gradients, pair_gradient, pair_hessian, link_geometry, interaction_range, has_virial, has_hessian, is_exact_propagator,
    pair_potential, pair_potential_derivative, pair_potential_second_derivative, core_radius
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop, PhiloxStream, CellStream, philox4x32, uniform, normal, draw_uniform2, draw_normal2
using PathIntegralMonteCarlo: system_facts, check_thermalise, per_particle_accumulator
using PathIntegralMonteCarlo: box_length, is_periodic, is_all_periodic, is_cubic, volume, parameter_hash, sum_pair_squared_distances!
using PathIntegralMonteCarlo: is_energy_estimator, energy_sample, optimal_control_variate_weights
using PathIntegralMonteCarlo: AbstractTimeBoundary, AbstractTrialWavefunction, log_trial, trial_gradient, trial_gradient!, trial_laplacian, local_energy
using PathIntegralMonteCarlo: CellPath, cells_ready, cell_window, near_worldlines, slab_candidates
using PathIntegralMonteCarlo: AbstractTailDensity, tail_density
using PathIntegralMonteCarlo: AbstractPartition, AbstractSpatialRegion, in_region, swap_log_weight, record_swap!
using Random: Xoshiro
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))
include(joinpath(@__DIR__, "pairwise_cover.jl"))
# CI splits the gate over jobs (TrimTrace.yml): the shard `PIMC_SHARD` splits `WORKLOADS`,
# `REPLICA_WORKLOADS`, the pairwise cover, and each standalone section below across shards, so
# that the shards together record every signature of the whole file with minimal overlap.
include(joinpath(@__DIR__, "..", "helpers", "shard.jl"))

# The read-out `f(o)`, or nothing when it refuses with an `ArgumentError` the samples taken so
# far: fewer than two, or none in the sector of its denominator. A short chain on a system
# that rarely closes its worm meets that refusal, which is the contract and not a failure.
function read_out(f, o)
    try
        return f(o)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

# Canonical systems have no chemical potential, and one round rarely converges.
function exercise_tuning(s, moves)
    try
        chemical_potential(s)
        tune_chemical_potential!(s, moves; target = 1.0, steps = 200, every = 5, max_rounds = 1)
    catch e
        e isa Union{ArgumentError, ErrorException} || rethrow()
    end
    return nothing
end

# Every public call on a system with its moves and observables. A system at a tuned μ is another
# system to its observables, so a caller that goes on with them passes `tune_mu = false` and calls
# `exercise_tuning` last.
function exercise(s, moves, observables; steps = 2_000, until::Bool = false, tune_mu::Bool = true)
    thermalise!(s, moves; steps)
    # a sector weight that has not settled is tuned on until measure! accepts it
    for _ in 1:400
        try
            measure!(s, moves, (); steps = 0)
            break
        catch e
            e isa ArgumentError || rethrow()
            thermalise!(s, moves; steps)
        end
    end
    measure!(s, moves, observables; steps, every = 5)
    measure!(s, moves, (); steps = 10)
    # the move protocol: every Metropolis move in the current sector, rejected and accepted by force
    for move in moves
        move isa EventChainDisplace && continue
        is_applicable(move, sector(s)) || continue
        plan = propose!(move, s, Solo(s))
        if is_possible(plan)
            log_acceptance(plan)
            log_ratios(move, s, plan)
            reject!(move, s, plan)
        end
        plan = propose!(move, s, Solo(s))
        # a forced accept stands in for the acceptance test, so it takes only a proposal of
        # nonzero weight; a proposal of weight zero is released
        if is_possible(plan)
            isfinite(log_acceptance(plan)) ? accept!(move, s, plan) : reject!(move, s, plan)
        end
    end
    # the rule reads the move counters, which exist whatever the samples of the observables
    until && measure!(s, moves, observables, Until(o -> attempts(first(moves)) > 0; chunk = 100, min_steps = 100); steps = 300, every = 5)
    for o in observables
        sample_count(o)
        observe!(o, s)
        hasmethod(estimate, Tuple{typeof(o)}) && read_out(estimate, o)
        hasmethod(distribution, Tuple{typeof(o)}) && read_out(distribution, o)
        hasmethod(frequency_moments, Tuple{typeof(o)}) && read_out(frequency_moments, o)
        hasmethod(covariance, Tuple{typeof(o)}) && read_out(o -> covariance(o; points = 1:2), o)
        hasmethod(natural_orbital, Tuple{typeof(o)}) && read_out(natural_orbital, o)
        hasmethod(occupations, Tuple{typeof(o)}) && read_out(occupations, o)
        hasmethod(coherence, Tuple{typeof(o), Int, Int}) && read_out(o -> coherence(o, 1, 2), o)
        if o isa CanonicalFreeEnergy
            read_out(free_energy, o)
            read_out(x -> free_energy(x, 1; reference = 0), o)
            read_out(chemical_potential, o)
            read_out(x -> chemical_potential(x, 1), o)
        end
        o isa CanonicalProjection && read_out(x -> estimate(x, 1), o)
        if o isa ControlVariateEnergy
            control_variate_weights(o)
            read_out(component_estimates, o)
            read_out(variance_reduction, o)
        end
    end
    # a function of two observables: it refuses a fixed particle number or a dimension above one
    for n in filter(o -> o isa ParticleNumber, observables), w in filter(o -> o isa WindingNumber, observables)
        read_out(_ -> luttinger_parameter(n, w), nothing)
    end
    for m in moves
        move_size(m), acceptance_rate(m), attempts(m)
        m isa OpenClose && sector_weight(m)
        if m isa DelayedAcceptance
            stage1_acceptance_rate(m), stage2_acceptance_rate(m), stage2_attempts(m)
        end
    end
    nparticles(s), nslices(s), timestep(s), rng_seed(s), sector(s), positions(s), permutation(s), worm_gap(s), sampling_interval(s), cell(s)
    check_invariants(s)
    for m in moves
        is_applicable(m, Sector.Z), is_applicable(m, Sector.G)
    end
    if any(m -> m isa OpenClose, moves)
        to_sector!(s, moves, Sector.G)
        worm_head(s), worm_tail(s), worm_gap(s)
        to_sector!(s, moves, Sector.Z; max_steps = 100_000_000)
        tune_mu && exercise_tuning(s, moves)
    end
    if any(o -> o isa FidelitySusceptibility || o isa OperatorITCF, observables)
        ParameterOperator()(s, 1)
        ParameterOperator(Parameter.Potential)(s, 1)
        ParameterOperator(Parameter.ChemicalPotential)(s, 1)
        ParameterOperator(Parameter.InteractionTerm(1))(s, 1)
    end
    return nothing
end

# Replicas on both executors, the pooling of every observable and the error between replicas.
function exercise_replicas(s, moves, observables)
    for executor in (SerialEx(), ThreadedEx())
        r = Replicas(s, moves; count = 2)
        thermalise!(r; steps = 200, executor)
        measure!(r, observables; steps = 200, every = 5, executor)
        length(r)
        for o in observables
            sample_count(o)
            hasmethod(estimate, Tuple{typeof(o)}) && read_out(estimate, o)
            hasmethod(distribution, Tuple{typeof(o)}) && read_out(distribution, o)
            hasmethod(replica_error, Tuple{typeof(o)}) && read_out(replica_error, o)
        end
    end
    replica_seed(rng_seed(s), 1)
    Replicas(s, moves; count = 2, offset = 2, executor = SerialEx())
    next_allocation([0.2, 0.5, 0.1], [2, 2, 2])
    next_allocation([0.2, 0.5, 0.1], [2, 2, 2], 0.3)
    next_allocation([0.2, 0.5, 0.1], [2, 2, 2], [0.1, 0.4, 0.2])
    return nothing
end

# Continuum τ → 0 extrapolation (`extrapolate_tau`), `trotter_order`, and `converge`.
if in_shard(17)
    let
        PathIntegralMonteCarlo.trotter_order(Primitive())
        PathIntegralMonteCarlo.trotter_order(TakahashiImada())
        PathIntegralMonteCarlo.trotter_order(Chin())
        extrapolate_tau([0.5, 0.25], [1.0, 1.1], [0.02, 0.01]; order = 2)
        extrapolate_tau([0.4, 0.2, 0.1], [1.0, 1.1, 1.12], [0.02, 0.015, 0.01]; order = 2, terms = 1)
        extrapolate_tau([0.4, 0.2, 0.1, 0.05], [1.0, 1.1, 1.12, 1.125], [0.02, 0.015, 0.01, 0.008]; order = 2, terms = 2)
        extrapolate_tau(Primitive(), [0.4, 0.2, 0.1], [1.0, 1.1, 1.12], [0.02, 0.015, 0.01])
        extrapolate_tau(TakahashiImada(), [0.4, 0.2, 0.1], [1.0, 1.01, 1.011], [0.02, 0.015, 0.01])
        extrapolate_tau(Chin(), [0.4, 0.2, 0.1], [1.0, 1.01, 1.011], [0.02, 0.015, 0.01])
        build_M(M, seed) = System(HarmonicTrap(1.0); N = 1, M, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5)
        build_τ(τ, seed) = System(HarmonicTrap(1.0); N = 1, τ, β = 1.6, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.5)
        build_cb(M, seed) = System(NoPotential(), NoInteraction(); N = 2, M, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
        PathIntegralMonteCarlo.trotter_order(build_M(4, Int128(1)))
        converge(build_M, [4, 8, 16], canonical_moves, ThermodynamicEnergy; thermalise_steps = 40, measure_steps = 80, every = 5, executor = SerialEx(), seed = 1)
        converge(build_M, [4, 8, 16], canonical_moves, s -> (ThermodynamicEnergy(s), VirialEnergy(s)); thermalise_steps = 40, measure_steps = 80, every = 5, executor = ThreadedEx(), seed = 1)
        converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 40, measure_steps = 80, replicas = 2, executor = SerialEx(), seed = 1)
        converge(build_M, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 40, measure_steps = 80, replicas = 2, executor = ThreadedEx(), seed = 1)
        converge(build_M, [4, 8], canonical_moves, s -> (E = ThermodynamicEnergy(s), Ev = VirialEnergy(s)); thermalise_steps = 40, measure_steps = 80, replicas = 2, executor = KernelEx(HostLoop()), seed = 1)
        converge(build_cb, [4, 8], canonical_moves, ThermodynamicEnergy; thermalise_steps = 40, measure_steps = 80, replicas = 2, executor = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1), seed = 1)
        converge(build_τ, [0.4, 0.2], canonical_moves, ThermodynamicEnergy; thermalise_steps = 40, measure_steps = 80, every = 5, seed = 1)
    end
end

# `blank()` makes observables of the shape of `observables` without samples, to pool the state into: the chains of a
# state are not pooled into the observables that hold them already.
function exercise_state_io(s, moves, observables, blank)
    buf = IOBuffer()
    write_state(buf, s, moves, observables)
    seekstart(buf)
    read_state!(buf, s, moves, observables)
    seekstart(buf)
    read_observables!(buf, observables)
    seekstart(buf)
    pool_state!(blank(), buf)
    mktempdir() do dir
        path = joinpath(dir, "state.bin")
        save_state(path, s, moves, observables)
        load_state!(path, s, moves, observables)
        pool_state!(blank(), path)
        run_checkpointed!(path, s, moves, observables; total_steps = 20, chunk_steps = 10, every = 5, wall_seconds = 60.0)
    end
    return nothing
end

# The checkpoint of a tempering ladder: stream and file, with and without observables, and a checkpointed run.
function exercise_ladder_state(o, obs; swap_every, every, executor)
    buf = IOBuffer()
    write_state(buf, o, obs)
    seekstart(buf)
    read_state!(buf, o)
    seekstart(buf)
    read_state!(buf, o, obs)
    mktempdir() do dir
        path = joinpath(dir, "ladder.bin")
        save_state(path, o)
        load_state!(path, o)
        run_checkpointed!(path, o, obs; total_steps = 20, chunk_steps = 10, swap_every, every, executor)
        load_state!(path, o, obs)
    end
    return nothing
end

# Representative workloads for `Until` and `Replicas` (`SerialEx`/`ThreadedEx`), covering every
# ensemble, action and observable accumulator family without multiplying every workload's
# `measure!` signature across executors.
const REPLICA_WORKLOADS = (
    :pair_N2_M10, :grand_canonical_N2_M10, :worm_N4_M16,
    :takahashi_worm_pair_N3_M8, :chin_grand_canonical_pair_N2_M8, :ewald_coulomb_N4_M8,
)
for (i, name) in enumerate(REPLICA_WORKLOADS)
    in_shard(i) || continue
    build = getproperty(WORKLOADS, name)
    s, moves, observables = build(; seed = 1)
    exercise(s, moves, observables; until = true, tune_mu = name !== :grand_canonical_N2_M10)
    exercise_replicas(build(; seed = 1)...)
    if name === :pair_N2_M10
        blank() = pair_N2_M10(; seed = 2)[3]
        # a pool of replicas, which `measure!` of a system refuses, in observables of its own
        pooled = blank()
        measure!(Replicas(s, moves; count = 2), NamedTuple{(:E, :C)}((pooled[1], pooled[4])); steps = 100)
        exercise_state_io(s, moves, observables, blank)
        exercise_state_io(s, moves, NamedTuple{(:E, :C)}((observables[1], observables[4])), () -> (o = blank(); NamedTuple{(:E, :C)}((o[1], o[4]))))
    elseif name === :grand_canonical_N2_M10
        exercise_state_io(s, moves, observables, () -> grand_canonical_N2_M10(; seed = 2)[3])
        exercise_tuning(s, moves)
    end
end
let idx = 0
    for (name, build) in pairs(WORKLOADS)
        name in REPLICA_WORKLOADS && continue
        idx += 1
        in_shard(idx) || continue
        exercise(build(; seed = 1)...; until = false)
    end
end

# The replicas run as a batch of chains by KernelEx on the CPU threads, in both layouts, with
# shared choices and with choices of its own, and the counter-based streams of its chains.
for (k, layout) in enumerate((ChainLast(), ChainFirst()))
    in_shard(k) || continue
    for shared_choices in (true, false)
        s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 6, initial_extent = 2.0)
        ex = KernelEx(HostLoop(); layout, shared_choices)
        r = Replicas(s, (Displace(1.0), Reshape(4), Permute(4)); count = 3, executor = ex)
        o = (ThermodynamicEnergy(s),)
        thermalise!(r; steps = 500, executor = ex)
        measure!(r, o; steps = 500, every = 5, executor = ex)
        estimate(o[1]), replica_error(o[1])
    end
end
rung(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
# Parallel tempering on KernelEx (TemperingBatch and adapted Tempering ladder).
if in_shard(3)
    let
        s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 7, initial_extent = 2.0)
        ex = KernelEx(HostLoop(); layout = ChainFirst())
        tb = TemperingBatch(s, (Displace(1.0), Reshape(4), Permute(4)), [0.8, 1.2]; ladders = 2)
        thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
        obs = [(ThermodynamicEnergy(s),) for _ in 1:2]
        measure!(tb, obs; steps = 200, every = 10, swap_every = 10, executor = ex)
        swap_rates(tb), round_trips(tb)
        estimate(obs[1][1]), replica_error(obs[1][1])
    end
    let executor = KernelEx(HostLoop())
        t = Tempering(rung, (Displace(1.0), Reshape(4), Permute(4)), [0.6, 0.9, 1.5]; seed = 21)
        thermalise!(t; steps = 400, swap_every = 10, executor, adapt = 2)
        obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
        measure!(t, obs; steps = 200, every = 10, swap_every = 10, executor)
        ladder_points(t), rejection_rates(t), communication_barrier(t), round_trip_rate(t), PathIntegralMonteCarlo.predicted_round_trip_rate(t), replica_round_trips(t)
        PathIntegralMonteCarlo.swap_uniform(t, 1)
        exercise_ladder_state(t, obs; swap_every = 10, every = 10, executor)
    end
    let
        tb = TemperingBatch(rung(1.0, Int128(22)), (Displace(1.0), Reshape(4), Permute(4)), [0.6, 0.9, 1.5]; ladders = 2)
        thermalise!(tb; steps = 400, swap_every = 10, adapt = 2)
        obs = [(ThermodynamicEnergy(rung(1.0, Int128(22))),) for _ in 1:3]
        measure!(tb, obs; steps = 100, every = 10, swap_every = 10)
        ladder_points(tb), rejection_rates(tb), communication_barrier(tb), round_trip_rate(tb), PathIntegralMonteCarlo.predicted_round_trip_rate(tb), replica_round_trips(tb)
        exercise_ladder_state(tb, obs; swap_every = 10, every = 10, executor = KernelEx(HostLoop()))
    end
end
# Parallel tempering on SerialEx and ThreadedEx.
for (shard, executor) in ((4, SerialEx()), (5, ThreadedEx()))
    in_shard(shard) || continue
    systems = [
        System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), seed = 10 + i, initial_extent = 2.0)
            for (i, β) in enumerate((0.8, 1.2))
    ]
    t = Tempering(systems, (Displace(1.0), Reshape(4), Permute(4)))
    length(t), eachindex(t), t[1]
    thermalise!(t; steps = 200, swap_every = 10, executor)
    obs = [(ThermodynamicEnergy(si),) for si in systems]
    measure!(t, obs; steps = 200, every = 10, swap_every = 10, executor)
    swap_rates(t), round_trips(t)
    estimate(obs[1][1])

    t_ad = Tempering(rung, (Displace(1.0), Reshape(4), Permute(4)), [0.6, 0.9, 1.5]; seed = 21)
    thermalise!(t_ad; steps = 400, swap_every = 10, executor, adapt = 2)
    obs_ad = [(ThermodynamicEnergy(t_ad[i]),) for i in eachindex(t_ad)]
    measure!(t_ad, obs_ad; steps = 200, every = 10, swap_every = 10, executor)
    ladder_points(t_ad), rejection_rates(t_ad), communication_barrier(t_ad), round_trip_rate(t_ad), PathIntegralMonteCarlo.predicted_round_trip_rate(t_ad), replica_round_trips(t_ad)
    PathIntegralMonteCarlo.swap_uniform(t_ad, 1)
    exercise_ladder_state(t_ad, obs_ad; swap_every = 10, every = 10, executor)
end
# Unified Tempering on CheckerboardEx (adaptive, per-τ ContactInteraction, and checkpointing).
if in_shard(4)
    let
        ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
        rung_cb(β, seed) = System(NoPotential(), U_c; N = 3, M = 6, β, cell = Box(Periodic(10.0); dim = 2), seed)
        t_cb = Tempering(rung_cb, (Displace(0.5), Reshape(3), Permute(3)), [0.6, 0.9, 1.3]; seed = 26)
        thermalise!(t_cb; steps = 20, swap_every = 5, executor = ex, adapt = 1)
        obs_cb = [(ThermodynamicEnergy(t_cb[i]),) for i in eachindex(t_cb)]
        measure!(t_cb, obs_cb; steps = 20, every = 5, swap_every = 5, executor = ex)
        exercise_ladder_state(t_cb, obs_cb; swap_every = 5, every = 5, executor = ex)
    end
end
# Potential-depth TemperingBatch.
if in_shard(5)
    let
        ex = KernelEx(HostLoop())
        angles = lattice_angles(1)
        build_l(V0, seed) = System(OpticalLattice(V0, angles; scale = 0.5), ScaledInteraction(HarmonicInteraction(1.0), 0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
        tb_l = TemperingBatch(build_l, (Displace(0.5), Reshape(3), Permute(3)), [0.0, 2.0, 4.0]; ladders = 2, seed = 24)
        thermalise!(tb_l; steps = 80, swap_every = 10, executor = ex, adapt = 1)
        obs_l = [(ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_l, k)),) for k in 1:3]
        measure!(tb_l, obs_l; steps = 40, every = 10, swap_every = 10, executor = ex)
    end
end
# General-coordinate TemperingBatch: per-τ contact tables and grand-canonical μ.
if in_shard(6)
    let
        ex = KernelEx(HostLoop())
        build_c(β, seed) = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 16); N = 2, M = 6, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
        tb_c = TemperingBatch(build_c, (Displace(1.0), Reshape(3), Permute(3)), [0.6, 1.0, 1.5]; ladders = 2, seed = 23)
        thermalise!(tb_c; steps = 80, swap_every = 10, executor = ex, adapt = 1)
        obs_c = [(ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_c, k)),) for k in 1:3]
        measure!(tb_c, obs_c; steps = 40, every = 10, swap_every = 10, executor = ex)
        exercise_ladder_state(tb_c, obs_c; swap_every = 10, every = 10, executor = ex)

        build_mu(μ, seed) = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(μ; capacity = 8), seed)
        wm = (Displace(1.0), Reshape(3), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
        tb_mu = TemperingBatch(build_mu, wm, [0.3, 1.0]; ladders = 2, seed = 25)
        thermalise!(tb_mu; steps = 40, swap_every = 10, executor = ex)
        obs_mu = [
            (
                ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_mu, k)),
                ParticleNumber(PathIntegralMonteCarlo.chain(tb_mu, k)),
                CanonicalFreeEnergy(PathIntegralMonteCarlo.chain(tb_mu, k)),
                CanonicalProjection(PathIntegralMonteCarlo.chain(tb_mu, k), ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_mu, k))),
                OneBodyDensityMatrix(PathIntegralMonteCarlo.chain(tb_mu, k), wm; nbins = 6, rmax = 3.0, regrowths = 1),
            ) for k in 1:2
        ]
        measure!(tb_mu, obs_mu; steps = 40, every = 10, swap_every = 10, executor = ex)
    end
end
# Population annealing across executors (canonical, GrandCanonical, and per-τ ContactInteraction).
for (shard, executor) in ((7, SerialEx()), (8, ThreadedEx()), (8, KernelEx(HostLoop())))
    in_shard(shard) || continue
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 0.5, cell = Box(Periodic(16.0); dim = 2), seed = 12, initial_extent = 2.0)
    r = Replicas(s, (Displace(1.0), Reshape(4), Permute(4)); count = 3, executor)
    anneal!(r, [0.5, 0.8, 1.0]; steps_per_stage = 50, thermalise_initial = 50, executor)
end
for (shard, executor) in ((7, SerialEx()), (8, KernelEx(HostLoop())))
    in_shard(shard) || continue
    sgc = System(HarmonicTrap(1.0); N = 2, M = 6, β = 0.5, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.7; capacity = 6), seed = 27)
    rgc = Replicas(sgc, worm_moves(sgc); count = 4, executor)
    anneal!(rgc, [0.5, 0.8, 1.0]; steps_per_stage = 20, thermalise_initial = 40, executor)
end
for (shard, executor) in (
        (7, CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)),
        (8, KernelEx(HostLoop())),
    )
    in_shard(shard) || continue
    U_c = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    sc = System(NoPotential(), U_c; N = 3, M = 6, β = 0.6, cell = Box(Periodic(10.0); dim = 2), seed = 28)
    rc = Replicas(sc, (Displace(0.5), Reshape(3), Permute(3)); count = 3, executor)
    anneal!(rc, [0.6, 0.9, 1.2]; steps_per_stage = 10, thermalise_initial = 20, executor, interaction = U_c)
end
# CheckerboardEx: free bosons, GrandCanonical worm moves, and TakahashiImada fourth-order paths.
if in_shard(9)
    let
        s = System(NoPotential(), NoInteraction(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 13)
        ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        r = Replicas(s, (Displace(1.0), Reshape(4), Permute(4)); count = 2, executor = ex)
        o = (ThermodynamicEnergy(s), WindingNumber(s))
        thermalise!(r; steps = 40, executor = ex)
        measure!(r, o; steps = 40, every = 4, executor = ex)
        estimate(o[1]), replica_error(o[1])

        r_tab = collect(range(0.1, 1.5; length = 20))
        U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
        s4 = System(NoPotential(), U_soft; N = 3, M = 6, β = 1.0, cell = Box(Periodic(10.5); dim = 2), action = TakahashiImada(), seed = 13)
        r4 = Replicas(s4, (Displace(0.5), Reshape(2), Permute(2)); count = 2, executor = ex)
        o4 = (ThermodynamicEnergy(s4), CentroidVirialEnergy(s4))
        thermalise!(r4; steps = 10, executor = ex)
        measure!(r4, o4; steps = 10, every = 2, executor = ex)

        ex_gc = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
        s_gc = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = GrandCanonical(-0.5; capacity = 8), seed = 13)
        wm = worm_moves(s_gc)
        r_gc = Replicas(s_gc, wm; count = 2, executor = ex_gc)
        o_gc = (ThermodynamicEnergy(s_gc), ParticleNumber(s_gc), Compressibility(s_gc), CondensateFraction(s_gc, wm), GreensFunction(s_gc, wm; nmax = 1))
        thermalise!(r_gc; steps = 20, executor = ex_gc)
        measure!(r_gc, o_gc; steps = 20, every = 2, executor = ex_gc)

        r4_mt = Replicas(s4, (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 2, executor = ex_gc)
        thermalise!(r4_mt; steps = 6, executor = ex_gc)
        measure!(r4_mt, (ThermodynamicEnergy(s4),); steps = 6, every = 2, executor = ex_gc)
    end
end
# CheckerboardEx: Chin fourth-order, MultiTryDisplace and EventChainDisplace. The width of a worldline is data, so the
# fallback of wide worldlines is compiled with every system. EventChainDisplace meets the fourth-order actions below,
# without the cells.
if in_shard(10)
    let
        ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        ex_gc = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
        r_tab = collect(range(0.1, 1.5; length = 20))
        U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)

        s4 = System(NoPotential(), U_soft; N = 3, M = 6, β = 1.0, cell = Box(Periodic(10.5); dim = 2), action = Chin(), seed = 13)
        r4 = Replicas(s4, (Displace(0.5), Reshape(2), Permute(2)); count = 2, executor = ex)
        o4 = (ThermodynamicEnergy(s4), CentroidVirialEnergy(s4))
        thermalise!(r4; steps = 10, executor = ex)
        measure!(r4, o4; steps = 10, every = 2, executor = ex)

        s_mt = System(HarmonicTrap(1.0), U_soft; N = 3, M = 6, β = 0.5, cell = Box(Periodic(14.0); dim = 2), seed = 13, initial_extent = 1.0)
        r_mt = Replicas(s_mt, (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 2, executor = ex_gc)
        o_mt = (ThermodynamicEnergy(s_mt),)
        thermalise!(r_mt; steps = 10, executor = ex_gc)
        measure!(r_mt, o_mt; steps = 10, every = 2, executor = ex_gc)

        s_ec = System(HarmonicTrap(1.0), U_soft; N = 3, M = 6, β = 0.5, cell = Box(Periodic(14.0); dim = 2), seed = 13, initial_extent = 1.0)
        r_ec = Replicas(s_ec, (EventChainDisplace(0.8), Reshape(2)); count = 2, executor = ex_gc)
        o_ec = (ThermodynamicEnergy(s_ec),)
        thermalise!(r_ec; steps = 10, executor = ex_gc)
        measure!(r_ec, o_ec; steps = 10, every = 2, executor = ex_gc)

        r4_mt = Replicas(s4, (MultiTryDisplace(0.5; trials = 3), Reshape(2)); count = 2, executor = ex_gc)
        thermalise!(r4_mt; steps = 6, executor = ex_gc)
        measure!(r4_mt, (ThermodynamicEnergy(s4),); steps = 6, every = 2, executor = ex_gc)
    end
end
# Observables of the user's own on the batch executors: one measured on the host from a copy per chain, one declaring
# `kernel_observable`, next to one of the package measured on the host.
if in_shard(11)
    let ex = KernelEx(HostLoop())
        s = System(NoPotential(), NoInteraction(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 16)
        r = Replicas(s, (Displace(1.0), Reshape(4), Permute(4)); count = 2, executor = ex)
        o = (SquaredCoordinates(), ParticleCount(), SpecificHeat(s))
        thermalise!(r; steps = 40, executor = ex)
        measure!(r, o; steps = 40, every = 4, executor = ex)
        estimate(o[1]), estimate(o[2]), estimate(o[3])
    end
    let
        s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 17, initial_extent = 2.0)
        tb = TemperingBatch(s, (Displace(1.0), Reshape(4), Permute(4)), [0.8, 1.2]; ladders = 2)
        thermalise!(tb; steps = 100, swap_every = 10)
        obs = [(SquaredCoordinates(), ParticleCount(), SpecificHeat(PathIntegralMonteCarlo.chain(tb, k))) for k in 1:2]
        measure!(tb, obs; steps = 100, every = 10, swap_every = 10)
        estimate(obs[1][1]), estimate(obs[2][2])
    end
end
if in_shard(12)
    let ex = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        s = System(NoPotential(), NoInteraction(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 16)
        r = Replicas(s, (Displace(1.0), Reshape(4), Permute(4)); count = 2, executor = ex)
        o = (SquaredCoordinates(), ParticleCount(), SpecificHeat(s))
        thermalise!(r; steps = 40, executor = ex)
        measure!(r, o; steps = 40, every = 4, executor = ex)
        estimate(o[1]), estimate(o[2]), estimate(o[3])
    end
end
if in_shard(13)
    let
        s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 14, initial_extent = 2.0)
        moves = (MultiTryDisplace(1.0; trials = 4), Reshape(4), Permute(4))
        exercise(s, moves, (ThermodynamicEnergy(s),); steps = 200)
    end
    let stream = PhiloxStream(1, 2, Ref(UInt64(0)))
        uniform(stream), normal(stream), draw_uniform2(stream), draw_normal2(stream), rand(stream, UInt64), rand(stream, Bool), rand(stream, 1:5)
        cstream = CellStream((0x00000001, 0x00000002), 0x00000003, 0x00000004, 0x00000005, 0x00000000)
        _, _, cstream = draw_uniform2(cstream)
        draw_normal2(cstream)
        philox4x32((0x00000001, 0x00000002, 0x00000003, 0x00000004), (0x00000005, 0x00000006))
    end
    # A combination validated from its axes without a system: its facts, the checks of the run and observables on them.
    let f = system_facts(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2))
        check_thermalise(f, (Displace(1.0), Reshape(4), Permute(4)))
        ThermodynamicEnergy(f), VirialEnergy(f), PairDistance(f, per_particle_accumulator(Canonical())), ControlVariateEnergy(f)
    end
end
if in_shard(14)
    let
        s = System(NoPotential(), HarmonicInteraction(0.5); N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 15)
        moves = (EventChainDisplace(1.0), Reshape(4), Permute(4))
        exercise(s, moves, (ThermodynamicEnergy(s), StructureFactor(s; nmax = 2)); steps = 200)
    end
    # Simulation cells (`Box`, `Periodic`, `Open`) and their public queries, hashing, geometry, and display.
    let io = IOBuffer()
        for b in (
                Box(Periodic(4.0)),
                Box(Periodic(4.0); dim = 2),
                Box(Periodic(4.0); dim = 3),
                Box(Open(); dim = 2),
                Box(Periodic(4.0), Periodic(6.0)),
                Box(Periodic(4.0), Open()),
                Box(Periodic(4.0), Periodic(6.0), Open()),
            )
            ndims(b)
            is_all_periodic(b), is_cubic(b), volume(b), parameter_hash(b, UInt64(0))
            for d in 1:ndims(b)
                box_length(b, d), is_periodic(b, d)
            end
            show(io, b)
            truncate(io, 0)
        end
        buf = zeros(3)
        x2 = [0.0 1.0 2.0; -1.0 0.5 1.5]
        bridge2 = zeros(2, 5)
        bridge2[:, 1] .= (0.2, -0.3)
        bridge2[:, 5] .= (-0.4, 0.7)
        for b in (Box(Open(); dim = 2), Box(Periodic(6.0), Open()))
            sum_pair_squared_distances!(buf, x2, 3, b)
            torus_log_propagator(view(bridge2, :, 1), view(bridge2, :, 5), b, 0.5, 0.4)
            levy_bridge!(Xoshiro(1), bridge2, b, 0.1, 0.5)
        end
    end
end
let
    r_tab = collect(range(0.4, 3.0; length = 20))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    ec_cases = (
        (HarmonicTrap(1.0), LiebLinigerInteraction(2.0), 1, 16.0, 16, 1.5),
        (OpticalLattice(2.0, lattice_angles(1)), InverseSquareInteraction(1.0), 2, 8.0, 17, 0.0),
        (StandingWaves(1.0, [0.0, π / 2]; spacing = 1.5), NoInteraction(), 2, 6.0, 18, 0.0),
        (HarmonicTrap(1.0), U_tab, 3, 16.0, 19, 1.5),
        (NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4), 3, 6.0, 20, 0.0),
        (NoPotential(), EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-4), 3, 6.0, 21, 0.0),
    )
    for (k, (V, U_spec, dim, L, seed, ext)) in enumerate(ec_cases)
        in_shard(k) || continue
        U_prep = prepare_interaction(U_spec, dim, 0.25, 0.5, Box(Periodic(L); dim))
        sc = ext > 0 ?
            System(V, U_prep; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L); dim), seed, initial_extent = ext) :
            System(V, U_prep; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L); dim), seed)
        thermalise!(sc, (EventChainDisplace(1.0), Reshape(2)); steps = 40)
        PathIntegralMonteCarlo.pair_event_distance(U_prep, sc, 1, 2, 1, 1.0, 1.0, UInt64(1), 1.0)
        PathIntegralMonteCarlo.external_event_distance(V, sc, 1, 1, 1.0, 1.0, UInt64(1))
        PathIntegralMonteCarlo.force_event_distance(sc, 1, 1, 1.0, 1.0, UInt64(1))
        PathIntegralMonteCarlo.force_thinning_step(sc, 1, 2, 1, 1.0, 0.0, 0.5)
        PathIntegralMonteCarlo.force_thinning_rate(sc, 1, 2, 1, 1.0, 0.0)
    end
    ec_fourth_cases = (
        (HarmonicTrap(1.0), HarmonicInteraction(0.5), 2, 16.0, TakahashiImada(), 22, 1.5),
        (HarmonicTrap(1.0), U_tab, 3, 16.0, Chin(; α = 0.4), 23, 1.5),
        (OpticalLattice(2.0, lattice_angles(1)), ContactInteraction(1.0; rmax = 1.5, ngrid = 12), 2, 8.0, Chin(; α = 0.0), 24, 0.0),
        (NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-4), 3, 6.0, TakahashiImada(), 25, 0.0),
    )
    for (k, (V, U_spec, dim, L, action, seed, ext)) in enumerate(ec_fourth_cases)
        in_shard(k) || continue
        U_prep = prepare_interaction(U_spec, dim, 0.25, 0.5, Box(Periodic(L); dim))
        sc = ext > 0 ?
            System(V, U_prep; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L); dim), action, seed, initial_extent = ext) :
            System(V, U_prep; N = 2, M = 4, β = 1.0, cell = Box(Periodic(L); dim), action, seed)
        thermalise!(sc, (EventChainDisplace(1.0), Reshape(2)); steps = 20)
        PathIntegralMonteCarlo.pair_event_distance(U_prep, sc, 1, 2, 1, 1.0, 1.0, UInt64(1), 1.0)
        PathIntegralMonteCarlo.external_event_distance(V, sc, 1, 1, 1.0, 1.0, UInt64(1))
        PathIntegralMonteCarlo.force_event_distance(sc, 1, 1, 1.0, 1.0, UInt64(1))
        PathIntegralMonteCarlo.force_thinning_step(sc, 1, 2, 1, 1.0, 0.0, 0.5)
        PathIntegralMonteCarlo.force_thinning_rate(sc, 1, 2, 1, 1.0, 0.0)
    end
end
# Control-variate energy calibration, fixed weights and helpers.
if in_shard(17)
    let (s, moves, _) = pair_N2_M10(; seed = 29)
        thermalise!(s, moves; steps = 200)
        et, ev, ec = ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s)
        is_energy_estimator(et), is_energy_estimator(ev), is_energy_estimator(ec), is_energy_estimator(Density(s; nbins = 4))
        energy_sample(et, s), energy_sample(ev, s), energy_sample(ec, s)
        optimal_control_variate_weights([4.0 1.0; 1.0 2.0])
        cv = ControlVariateEnergy(s, (et, ev, ec))
        calibrate!(cv, s, moves; steps = 200, every = 5)
        ControlVariateEnergy(s, (et, ec); weights = (0.2, 0.8))
        ControlVariateEnergy(s; weights = [0.3, 0.7])
        r = Replicas(s, moves; count = 2, executor = SerialEx())
        cv_r = ControlVariateEnergy(s)
        calibrate!(cv_r, r; steps = 100, every = 5, executor = SerialEx())
        cv_r_threaded = ControlVariateEnergy(s)
        calibrate!(cv_r_threaded, r; steps = 100, every = 5)
    end
end

# PIGS (OpenTime) public API: trial wavefunctions, EndReshape, MixedEnergy, PotentialEnergy, projection_convergence.
let
    cell2 = Box(Periodic(16.0); dim = 2)
    if in_shard(1)
        R2 = [0.2 -0.3; 0.1 0.4]
        g2 = zeros(2, 2)
        for ψ in (ConstantTrial(), GaussianTrial(0.5), JastrowTrial(0.3; power = 4.0, rcut = 6.0))
            log_trial(ψ, R2, cell2)
            trial_gradient(ψ, R2, cell2)
            trial_gradient!(g2, ψ, R2, cell2)
            trial_laplacian(ψ, R2, cell2)
            local_energy(ψ, HarmonicTrap(1.0), HarmonicInteraction(0.5), R2, cell2, 0.5)
        end
        JastrowTrial(0.3; power = 5.0)
        PeriodicTime()
        EndReshape(3; weight = 2, target = (0.3, 0.5), scale = 1.25)
        e1, e2 = let
            s1 = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 31, initial_extent = 1.5)
            s2 = System(HarmonicTrap(1.0); N = 2, M = 9, β = 2.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 32, initial_extent = 1.5)
            m1, m2 = canonical_moves(s1), canonical_moves(s2)
            o1, o2 = MixedEnergy(s1), MixedEnergy(s2)
            p1, p2 = PotentialEnergy(s1), PotentialEnergy(s2)
            thermalise!(s1, m1; steps = 50)
            measure!(s1, m1, (o1, p1); steps = 50, every = 5)
            thermalise!(s2, m2; steps = 50)
            measure!(s2, m2, (o2, p2); steps = 50, every = 5)
            local_energy(s1, 1)
            # State IO round-trip on OpenTime
            buf = IOBuffer()
            write_state(buf, s1, m1, (o1, p1))
            s1_io = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 31, initial_extent = 1.5)
            seekstart(buf)
            read_state!(buf, s1_io, canonical_moves(s1_io), (MixedEnergy(s1_io), PotentialEnergy(s1_io)))
            # Tempering on OpenTime (SerialEx and KernelEx(HostLoop()))
            s_t2 = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.5, cell = cell2, time = OpenTime(GaussianTrial(0.4)), seed = 34, initial_extent = 1.5)
            t_open = Tempering([s1_io, s_t2], canonical_moves(s1_io))
            for ex in (SerialEx(), KernelEx(HostLoop()))
                thermalise!(t_open; steps = 20, swap_every = 5, executor = ex)
                measure!(t_open, [(MixedEnergy(t_open[1]),), (MixedEnergy(t_open[2]),)]; steps = 20, every = 5, swap_every = 5, executor = ex)
            end
            (o1, o2)
        end
        projection_convergence([1.0, 2.0], [e1, e2])
    end
    for (idx, (act, ψ)) in enumerate(((Primitive(), ConstantTrial()), (TakahashiImada(), JastrowTrial(0.2; power = 4.0, rcut = 6.0)), (Chin(; α = 0.3), GaussianTrial(0.5))))
        in_shard(idx + 1) || continue
        sp = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, action = act, time = OpenTime(ψ), seed = 33, initial_extent = 1.5)
        exercise(sp, canonical_moves(sp), (MixedEnergy(sp), PotentialEnergy(sp), ThermodynamicEnergy(sp)); steps = 100)
    end
end
# Renyi entanglement entropy (S_2) by two-replica swap: partitions, regions, SwapEstimator, RenyiSwap.
if in_shard(18)
    cell1 = Box(Periodic(16.0); dim = 1)
    cell2 = Box(Periodic(16.0); dim = 2)
    hs = HalfSpace(1; position = 0.0, above = true)
    br = BoxRegion([-1.0, -1.0], [1.0, 1.0])
    sh = Shell([0.0, 0.0]; rmax = 1.5)
    in_region(hs, [0.2], cell1), in_region(br, [0.2, -0.3], cell2), in_region(sh, [0.2, -0.3], cell2)
    # OpenTime (PIGS): ParticlePartition and SpatialPartition with SwapEstimator and RenyiSwap
    so1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 41, initial_extent = 1.0)
    so2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 42, initial_extent = 1.0)
    mo1, mo2 = canonical_moves(so1), canonical_moves(so2)
    thermalise!(so1, mo1; steps = 40)
    thermalise!(so2, mo2; steps = 40)
    for part in (ParticlePartition(1), SpatialPartition(hs))
        swap_log_weight(so1, so2, part)
        est = SwapEstimator(so1, part)
        record_swap!(est, so1, so2)
        measure!(so1, mo1, so2, mo2, est; steps = 40, every = 2)
        sample_count(est)
        estimate(est)
        rs = RenyiSwap(so1, mo1, part; seed = 43)
        thermalise!(rs; steps = 40, swap_every = 1)
        measure!(rs; steps = 40, every = 1, swap_every = 1)
        sample_count(rs), swap_log_weights(rs), acceptance_rate(rs), attempts(rs)
        estimate(rs)
    end
    # PeriodicTime (finite T): ParticlePartition, SpatialPartition, and Wind
    sp_t = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = cell1, seed = 44, initial_extent = 1.0)
    mp_t = canonical_moves(sp_t)
    rs_pp = RenyiSwap(sp_t, mp_t, ParticlePartition(2); seed = 45)
    thermalise!(rs_pp; steps = 40)
    measure!(rs_pp; steps = 40)
    estimate(rs_pp), estimate(rs_pp, ParticlePartition(1))
    rs_sp = RenyiSwap(sp_t, mp_t, SpatialPartition(hs); seed = 49)
    thermalise!(rs_sp; steps = 40, swap_every = 1)
    measure!(rs_sp; steps = 40, every = 1, swap_every = 1)
    estimate(rs_sp)
    s_ring = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 50)
    rs_w = RenyiSwap(s_ring, (Displace(0.5), Reshape(2), Permute(2), Wind()), ParticlePartition(1); seed = 51)
    thermalise!(rs_w; steps = 40, swap_every = 1)
    measure!(rs_w; steps = 40, every = 1, swap_every = 1)
    estimate(rs_w)
    # Pooling independent SwapEstimator and RenyiSwap runs
    est_a = SwapEstimator(so1, ParticlePartition(1); stream = 101)
    est_b = SwapEstimator(so1, ParticlePartition(1); stream = 102)
    for _ in 1:10
        record_swap!(est_a, so1, so2)
        record_swap!(est_b, so1, so2)
    end
    pool!(est_a, est_b)
    rs_a = RenyiSwap(so1, mo1, ParticlePartition(1); seed = 47)
    rs_b = RenyiSwap(so1, mo1, ParticlePartition(1); seed = 48)
    thermalise!(rs_a; steps = 20, tune_weights = false)
    thermalise!(rs_b; steps = 20, tune_weights = false)
    measure!(rs_a; steps = 20, every = 1)
    measure!(rs_b; steps = 20, every = 1)
    pool!(rs_a, rs_b)
    mktempdir() do dir
        path = joinpath(dir, "renyi.state")
        save_state(path, rs_a)
        load_state!(path, rs_a)
        rs_c = RenyiSwap(so1, mo1, ParticlePartition(1); seed = 52)
        pool_state!(rs_c, path)
    end
end

# The observables of `builders` that the system accepts with the moves.
function accepted(builders, s)
    built = Any[]
    for builder in builders
        try
            push!(built, builder(s))
        catch e
            e isa ArgumentError || rethrow()
        end
    end
    return Tuple(built)
end

# One builder per observable, and the keyword and argument shapes of the constructors.
# Observables are specialised on the system, but a keyword is a value of one signature, so the
# shapes run on two systems below and the plain builders on every system of the cover.
# Observables whose `observe!` dispatches on the potential, interaction or action of a system;
# exercised on every system of the pairwise cover, while the full observable set runs on
# `WORKLOADS` and on the canonical and grand-canonical systems below.
cover_builders(moves) = (
    ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy, PairCorrelation, s -> GreensFunction(s, moves),
)
plain_builders(moves) = (
    ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy, ControlVariateEnergy, PotentialEnergy, PermutationCycles, WindingNumber, WindingSuperfluidFraction, SuperfluidTensor, RotationalSuperfluidFraction,
    Density, PairDistance, PairCorrelation, StructureFactor, DensityITCF, ParticleNumber, Compressibility, CanonicalFreeEnergy,
    s -> CanonicalProjection(s, ThermodynamicEnergy(s)), s -> CanonicalProjection(s, PermutationCycles(s)), s -> CanonicalProjection(s, CentroidVirialEnergy(s)),
    Pressure, SpecificHeat, FidelitySusceptibility, s -> OperatorITCF(s, ParameterOperator(Parameter.Potential)),
    s -> GreensFunction(s, moves), s -> CondensateFraction(s, moves),
    s -> OneBodyDensityMatrix(s, moves), s -> RegionDensityMatrix(s, moves),
)
keyword_builders(moves) = (
    s -> CentroidVirialEnergy(s; window = 2),
    s -> ControlVariateEnergy(s; weights = (0.25, 0.75)),
    s -> WindingNumber(s; wmax = 3), s -> Density(s; nbins = 16), s -> PairDistance(s; nbins = 20),
    s -> PairDistance(s; rmax = 2.0), s -> PairDistance(s; nbins = 20, rmax = 2.0),
    s -> PairCorrelation(s; nbins = 20), s -> PairCorrelation(s; rmax = 2.0), s -> PairCorrelation(s; nbins = 20, rmax = 2.0),
    s -> StructureFactor(s; nmax = 2), s -> StructureFactor(s, MomentumGrid(); nmax = 2),
    s -> WindingSuperfluidFraction(s, Cells(8)),
    s -> LocalEnergyProfile(s, Cells(4)), s -> LocalPressureProfile(s, Cells(4)),
    s -> RotationalSuperfluidFraction(s; nbins = 10), s -> RotationalSuperfluidFraction(s; rmax = 2.0),
    s -> RotationalSuperfluidFraction(s; nbins = 10, rmax = 2.0),
    s -> GreensFunction(s, moves; nmax = 2), s -> GreensFunction(s, moves; nmax = 2, regrowths = 0),
    s -> GreensFunction(s, moves, MomentumGrid(); nmax = 2), s -> GreensFunction(s, moves, MomentumGrid(); nmax = 2, regrowths = 0),
    s -> DensityITCF(s; nmax = 0), s -> DensityITCF(s; nmax = 2), s -> DensityITCF(s, MomentumGrid(); nmax = 2),
    s -> OneBodyDensityMatrix(s, moves; nbins = 10), s -> OneBodyDensityMatrix(s, moves; rmax = 2.0),
    s -> OneBodyDensityMatrix(s, moves; nbins = 10, rmax = 2.0), s -> OneBodyDensityMatrix(s, moves; regrowths = 0),
    s -> RegionDensityMatrix(s, moves, Cells(4)), s -> RegionDensityMatrix(s, moves, [Shell(zeros(size(positions(s), 1)); rmax = 1.0), Shell(fill(2.0, size(positions(s), 1)); rmax = 1.0)]),
    s -> FidelitySusceptibility(s; parameter = Parameter.Potential),
    s -> FidelitySusceptibility(s; parameter = Parameter.ChemicalPotential),
    s -> OperatorITCF(s, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential)),
)

# The interactions of `INTERACTIONS` as `System` holds them: prepared once at the time step and
# kinetic scale of the cover (β/M = 1/4, λ = 1/2), one per prepared type. Dimension, coupling,
# core and table are values of a type, so the first entry of each type stands for the others
# (the helium and hard-core tables are one `PairPotentialPropagator`).
const COVER_STEP, COVER_λ = 0.25, 0.5
specified_cases = []
prepared_cases = []
for (specified, dim) in INTERACTIONS
    any(c -> typeof(c[1]) === typeof(specified), specified_cases) && continue
    U = prepare_interaction(specified, dim, COVER_STEP, COVER_λ, Box(Periodic(8.0); dim))
    push!(specified_cases, (specified, dim, U))
    any(c -> typeof(c[3]) === typeof(U), prepared_cases) || push!(prepared_cases, (specified, dim, U))
end

# The box of 8 holds four periods of the lattice, six cloud sizes of the trap on each side and
# twice the range of the contact and the pair-potential tables.
potentials = (NoPotential(), HarmonicTrap(1.0), OpticalLattice(4.0, lattice_angles(1); scale = 0.5), PotentialSum(HarmonicTrap(1.0), StandingWaves(4.0, [0.0]; spacing = 2.0)))
actions = (Primitive(), TakahashiImada(), Chin())
modes = ((Canonical(), canonical_moves), (Canonical(), worm_moves), (GrandCanonical(0.5; capacity = 4), worm_moves))
cover_kwargs(dim, action, ensemble) = (; N = 3, M = 8, β = 2.0, cell = Box(Periodic(8.0); dim), action, ensemble, seed = 3)
cover_system(V, U, dim, action, ensemble) = System(V, U; cover_kwargs(dim, action, ensemble)...)

chosen = pairwise_cover((length(potentials), length(prepared_cases), length(actions), length(modes))) do (v, u, a, m)
    ensemble, _ = modes[m]
    try
        system_facts(potentials[v], prepared_cases[u][3]; cover_kwargs(prepared_cases[u][2], actions[a], ensemble)...)
        return true
    catch e
        e isa ArgumentError || rethrow()
        return false
    end
end
for (i, (v, u, a, m)) in enumerate(chosen)
    in_shard(i) || continue
    ensemble, default = modes[m]
    s = cover_system(potentials[v], prepared_cases[u][3], prepared_cases[u][2], actions[a], ensemble)
    moves = default(s)
    exercise(s, moves, accepted(cover_builders(moves), s); steps = 200)
end

# The keyword and argument shapes of the observables, on a canonical and a grand-canonical system.
# Exercised in two groups so no observable tuple exceeds Julia's 32-element `Base.tail` splat limit.
for (k, ensemble) in enumerate((Canonical(), GrandCanonical(0.5; capacity = 4)))
    in_shard(k) || continue
    s = cover_system(HarmonicTrap(1.0), HarmonicInteraction(0.5), 2, Primitive(), ensemble)
    moves = worm_moves(s)
    for builders in (plain_builders(moves), keyword_builders(moves))
        exercise(s, moves, accepted(builders, s); steps = 500)
    end
    order_obs = (
        BondOrientationalOrder(s; rmax = 2.0),
        BondOrientationalOrder(s; rmax = 2.0, order = 4),
        BondOrientationalOrder(s; rmax = 2.0, nbins = 16, rmax_corr = 2.5),
        BondOrientationalOrder(s; rmax = 2.0, order = 6, nbins = 16, rmax_corr = 2.5),
    )
    exercise(s, moves, order_obs; steps = 200)
end
# Keyword shapes and state I/O of 3D SteinhardtOrder in canonical and grand-canonical ensembles.
for (k, ensemble) in enumerate((Canonical(), GrandCanonical(0.5; capacity = 4)))
    in_shard(k + 1) || continue
    s3 = cover_system(NoPotential(), NoInteraction(), 3, Primitive(), ensemble)
    moves3 = worm_moves(s3)
    obs3 = (SteinhardtOrder(s3; rmax = 2.5), SteinhardtOrder(s3; rmax = 2.5, l = 4), SteinhardtOrder(s3; rmax = 2.5, l = 6))
    exercise(s3, moves3, obs3; steps = 200, tune_mu = false)
    exercise_state_io(s3, moves3, obs3, () -> (SteinhardtOrder(s3; rmax = 2.5), SteinhardtOrder(s3; rmax = 2.5, l = 4), SteinhardtOrder(s3; rmax = 2.5, l = 6)))
    exercise_tuning(s3, moves3)
end

# The remaining shapes of the constructors: the time step in place of the bead count, the
# keywords of a system, of the moves and of the interactions.
if in_shard(15)
    System(HarmonicTrap(1.0); N = 2, β = 1.0, τ = 0.125, cell = Box(Periodic(16.0); dim = 3), λ = 0.5, seed = 4, initial_extent = 1.0)
    System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1))
    System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = Canonical())
    System(NoPotential(); N = 0, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = GrandCanonical(-1; capacity = 3))
    Displace(1.0; weight = 2), Displace(1.0; weight = 2.0), MultiTryDisplace(1.0; trials = 4, weight = 2), EventChainDisplace(1.0; weight = 2), Reshape(4; weight = 2), Reshape(4; target = (0.3, 0.5), scale = 1.25), Permute(4; weight = 2), Permute(4; weight = 2.0), Wind(), Wind(; weight = 2), Wind(; weight = 2.0)
    ShortRangeScreen(), ShortRangeScreen(2.0), CoarseSliceScreen(2), CoarseInteractionScreen(HarmonicInteraction(0.5); stride = 2)
    DelayedAcceptance(Displace(1.0), ShortRangeScreen()), DelayedAcceptance(Reshape(4), CoarseSliceScreen(2); weight = 2), DelayedAcceptance(Permute(4), CoarseInteractionScreen(HarmonicInteraction(0.5); stride = 2))
    let
        s_da = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 2.0)
        sc_da1 = CoarseInteractionScreen(s_da, HarmonicInteraction(0.5); stride = 1)
        sc_da2 = CoarseInteractionScreen(s_da, HarmonicInteraction(0.5); stride = 2)
        # Canonical moves covering ShortRangeScreen, CoarseSliceScreen, and CoarseInteractionScreen (stride = 1 and 2)
        # across Displace, Reshape, and Permute.
        m_da_z = (
            DelayedAcceptance(Displace(1.0), ShortRangeScreen(3.0)),
            DelayedAcceptance(Reshape(4), CoarseSliceScreen(2)),
            DelayedAcceptance(Reshape(4), ShortRangeScreen(3.0)),
            DelayedAcceptance(Reshape(4), sc_da1),
            DelayedAcceptance(Reshape(4), sc_da2),
            DelayedAcceptance(Permute(4), ShortRangeScreen(3.0)),
            DelayedAcceptance(Permute(4), CoarseSliceScreen(2)),
            DelayedAcceptance(Permute(4), sc_da1),
            DelayedAcceptance(Permute(4), sc_da2),
        )
        exercise(s_da, m_da_z, (ThermodynamicEnergy(s_da),); steps = 200)
    end
    OpenClose(4), OpenClose(4; sector_weight = 0.3, weight = 2), OpenClose(4; tail = AnalyticTail()), OpenClose(4; tail = AdaptiveTail(2; nbins = 8)), AdvanceRecede(3; weight = 2), Swap(4; weight = 2)
    # Adaptive tail density across SerialEx, KernelEx(HostLoop()), CheckerboardEx(HostLoop()), and state I/O.
    let
        s = System(StandingWaves([4.0 => [π]]); N = 2, M = 6, β = 1.0, cell = Box(Periodic(2.0); dim = 1), λ = 1 / π^2, seed = 31, ensemble = GrandCanonical(1.5; capacity = 6))
        moves = worm_moves(s; tail = AdaptiveTail(s; nbins = 16, floor = 0.05, smoothing = 0.25))
        obs = (ParticleNumber(s), ThermodynamicEnergy(s))
        exercise(s, moves, obs; steps = 600, tune_mu = false)
        tail_density(moves[3], s, [0.5])
        exercise_state_io(s, moves, obs, () -> (ParticleNumber(s), ThermodynamicEnergy(s)))
        for ex in (SerialEx(), KernelEx(HostLoop()), CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1))
            r = Replicas(s, moves; count = 2, executor = ex)
            st = ex isa CheckerboardEx ? 20 : 200
            thermalise!(r; steps = st, executor = ex)
            ro = (ParticleNumber(s),)
            measure!(r, ro; steps = st, every = 5, executor = ex)
        end
        exercise_tuning(s, moves)
    end
    ContactInteraction(1.0; rmax = 1.0), ContactInteraction(1.0; rmax = 1.0, rtol = 1.0e-6)
    OpticalLattice(4.0, [2π, 0.0, -2π], [0.0, 2π, 0.0])

    # The extension interface: what a user potential or interaction implements, on the shipped ones.
    let x = [0.3, -0.2], g = zeros(2), H = zeros(2, 2)
        for V in (NoPotential(), HarmonicTrap(1.0), OpticalLattice(4.0, lattice_angles(25)), OpticalLattice(4.0, [2π * k / 3 for k in 0:2]), PotentialSum(HarmonicTrap(1.0, 0.0), StandingWaves(4.0, (0:3) .* (π / 4))))
            potential(V, x), virial(V, x), is_confining(V, 1), is_rotation_invariant(V), cloud_size(V, 0.5, 1.0), check_dimension(V, 2), periods(V)
            has_gradient(V) && potential_and_gradient!(g, V, x)
            has_hessian(V) && hessian!(H, V, x)
            if PathIntegralMonteCarlo.has_parameter_derivative(V)
                PathIntegralMonteCarlo.potential_parameter_derivative(V, x)
                PathIntegralMonteCarlo.potential_and_gradient_parameter_derivative!(g, V, x)
            end
            V isa OpticalLattice && is_inversion_symmetric(V)
        end
    end
    PathIntegralMonteCarlo.scaled_besseli(1.3, 2.0), PathIntegralMonteCarlo.scaled_besseli_slope(1.3, 2.0)
    pair_potential(AzizPotential(), 3.0), core_radius(AzizPotential())
    pair_potential(HardCorePotential(0.3), 0.5), core_radius(HardCorePotential(0.3))
    let
        r_u = collect(range(0.0, 4.0; length = 17))
        r_nu = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0]
        for rv in (r_u, r_nu)
            Vtab = TabulatedPairPotential(rv, [pair_potential(AzizPotential(), r) for r in rv])
            pair_potential(Vtab, 2.5), pair_potential_derivative(Vtab, 2.5), pair_potential_second_derivative(Vtab, 2.5), core_radius(Vtab)
        end
        io = IOBuffer("AZIZ\nN 4 R 1.0 4.0\n\n1 1.0 10.0 -5.0\n2 2.0 2.0 -2.0\n3 3.0 0.5 -0.5\n4 4.0 0.0 0.0\n")
        Vlam = read_lammps_table(io; section = "AZIZ")
        pair_potential(Vlam, 2.5)
    end
end
for (k, (specified, dim, U)) in enumerate(specified_cases)
    in_shard(k) || continue
    interaction_range(specified), is_exact_propagator(specified), has_virial(specified)
    prepare_interaction(U, dim, COVER_STEP, COVER_λ, Box(Periodic(8.0); dim))
    if PathIntegralMonteCarlo.is_anisotropic(U)
        PathIntegralMonteCarlo.bead_term_vec(U, 0.5, -0.4, 0.6)
        PathIntegralMonteCarlo.has_vector_gradient(U) && PathIntegralMonteCarlo.pair_value_and_gradient_vec(U, 0.5, -0.4, 0.6)
        PathIntegralMonteCarlo.interaction_self_energy(U)
        if is_exact_propagator(U)
            PathIntegralMonteCarlo.pair_action_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ)
            PathIntegralMonteCarlo.pair_action_derivative_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ)
            PathIntegralMonteCarlo.pair_action_second_derivative_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ)
            PathIntegralMonteCarlo.pair_action_scaling_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ)
            PathIntegralMonteCarlo.pair_action_derivative_and_gradients_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ)
        end
    else
        pair_action(U, 0.5, 0.6, 0.02, 0.1, 0.5), pair_action_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5)
        PathIntegralMonteCarlo.has_pair_action_second_derivative(U) && PathIntegralMonteCarlo.pair_action_second_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5)
    end
    PathIntegralMonteCarlo.interaction_tail_energy(U), PathIntegralMonteCarlo.interaction_tail_virial(U), PathIntegralMonteCarlo.interaction_tail_energy_parameter_derivative(U)
    if U isa PathIntegralMonteCarlo.PairPotentialPropagator || U isa AnisotropicPairPropagator
        ts = PathIntegralMonteCarlo.propagator_taus(U)
        PathIntegralMonteCarlo.tau_level(U, first(ts))
        if U isa PathIntegralMonteCarlo.PairPotentialPropagator
            PathIntegralMonteCarlo.pair_action_at_tau(U, 0.5, 0.6, 0.02, first(ts), COVER_λ)
            PathIntegralMonteCarlo.pair_action_derivative_at_tau(U, 0.5, 0.6, 0.02, first(ts), COVER_λ)
        else
            PathIntegralMonteCarlo.pair_action_at_tau(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, first(ts), COVER_λ)
            PathIntegralMonteCarlo.pair_action_derivative_at_tau(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, first(ts), COVER_λ)
        end
    end
    PathIntegralMonteCarlo.repulsion_order(U), PathIntegralMonteCarlo.attraction_order(U)
    if has_virial(U)
        if has_pair_action_virial(U)
            PathIntegralMonteCarlo.is_anisotropic(U) ?
                PathIntegralMonteCarlo.pair_action_virial_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ) :
                pair_action_virial(U, 0.5, 0.6, 0.02, 0.1, 0.5)
        else
            PathIntegralMonteCarlo.is_anisotropic(U) || pair_virial(U, 0.5)
        end
    end
    if has_pair_action_gradients(U)
        PathIntegralMonteCarlo.is_anisotropic(U) ?
            PathIntegralMonteCarlo.pair_action_gradients_vec(U, 0.5, -0.4, 0.6, 0.4, -0.3, 0.5, COVER_STEP, COVER_λ) :
            pair_action_gradients(U, 0.5, 0.6, 0.02, 0.1, 0.5)
    end
    has_gradient(U) && pair_gradient(U, 0.5)
    PathIntegralMonteCarlo.has_force_gradient(U) && PathIntegralMonteCarlo.pair_gradient_vec(U, [0.5, -0.4, 0.6][1:min(end, dim)], 0.5)
    has_hessian(U) && pair_hessian(U, 0.5)
    if PathIntegralMonteCarlo.has_parameter_derivative(U)
        if !PathIntegralMonteCarlo.is_anisotropic(U)
            PathIntegralMonteCarlo.pair_action_parameter_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5)
            PathIntegralMonteCarlo.has_pair_action_mixed_derivative(U) && PathIntegralMonteCarlo.pair_action_mixed_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5)
            PathIntegralMonteCarlo.has_pair_virial_parameter_derivative(U) && has_pair_action_virial(U) &&
                PathIntegralMonteCarlo.pair_action_virial_parameter_derivative(U, 0.5, 0.6, 0.02, 0.1, 0.5)
        end
        # the scale derivative of a scaled interaction is the inner gradient, which must exist
        (U isa ScaledInteraction && !has_gradient(U)) || PathIntegralMonteCarlo.pair_gradient_parameter_derivative(U, 0.5)
        PathIntegralMonteCarlo.interaction_self_energy_parameter_derivative(U)
    end
    interaction_range(U), is_exact_propagator(U)
    if U isa PathIntegralMonteCarlo.PairPotentialPropagator || U isa PathIntegralMonteCarlo.ContactPropagator
        PathIntegralMonteCarlo.thinning_step(U, 0.25, 0.25, -0.5, -0.4, 0.02, 0.2, 1.0)
        PathIntegralMonteCarlo.thinning_rate(U, 0.25, 0.25, -0.5, -0.4, 0.02, 1.0)
    end
    link_geometry(U, [0.3, 0.1], [0.5, -0.2], [-0.2, 0.0], [0.1, 0.1], zeros(2), 4.0)
    link_geometry(U, [0.1, 0.0], [0.4, 0.0], [0.0, 0.0], [-0.3, 0.0], zeros(2), 1.0)   # moving apart past the antipode
end

# Direct user-supplied AnisotropicPairPropagator constructors (single- and multi-τ),
# multi-τ PairPotentialInteraction, switch_tau_level, tail-corrected/hard-core anisotropic
# preparation, NTuple{3, Real} overloads, and TemperingBatch with AnisotropicPairPropagator.
struct TrimAnisoHardCore <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential end
PathIntegralMonteCarlo.core_radius(::TrimAnisoHardCore) = 0.3
PathIntegralMonteCarlo.anisotropic_pair_potential(::TrimAnisoHardCore, x::Float64, y::Float64, z::Float64) =
    0.5 * exp(-(x * x + 1.5 * y * y + 0.8 * z * z))

if in_shard(16)
    let
        u_2d = zeros(6, 6)
        du_2d = zeros(6, 6)
        AnisotropicPairPropagator(u_2d, du_2d; dim = 2, rmax = 2.0, τ = 0.25, λ = 0.5)
        U_mt_a = AnisotropicPairPropagator(zeros(6, 6, 2), zeros(6, 6, 2); dim = 2, rmax = 2.0, taus = [0.25, 0.5], λ = 0.5)
        AnisotropicPairPropagator(zeros(6, 4), zeros(6, 4); dim = 3, rmax = 2.0, τ = 0.25, λ = 0.5)
        prepare_interaction(U_mt_a, 2, 0.5, 0.5, Box(Periodic(8.0); dim = 2))
        pair_action(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.25, 0.5)
        pair_action_derivative(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.25, 0.5)
        pair_action_virial(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.25, 0.5)
        pair_action_gradients(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.25, 0.5)
        PathIntegralMonteCarlo.pair_action_at_tau(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.5, 0.5)
        PathIntegralMonteCarlo.pair_action_derivative_at_tau(U_mt_a, (0.5, -0.4, 0.0), (0.4, -0.3, 0.0), 0.5, 0.5)

        # Multi-τ PairPotentialInteraction (dyadic squaring chain, TailCorrected, switch_tau_level)
        U_mt_iso = prepare_interaction(
            PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected, tau_factors = (1.0, 2.0)),
            3, 0.25, 0.5, Box(Periodic(8.0); dim = 3),
        )
        prepare_interaction(U_mt_iso, 3, 0.5, 0.5, Box(Periodic(8.0); dim = 3))
        PathIntegralMonteCarlo.pair_action_at_tau(U_mt_iso, 1.5^2, 1.6^2, 0.02, 0.5, 0.5)
        PathIntegralMonteCarlo.pair_action_derivative_at_tau(U_mt_iso, 1.5^2, 1.6^2, 0.02, 0.5, 0.5)

        # Hard-core & tail-corrected AnisotropicPairInteraction (2D harmonic infill + 3D continuum path)
        prepare_interaction(AnisotropicPairInteraction(TrimAnisoHardCore(); rmax = 1.8, ngrid = 8, cutoff = CutoffMode.TailCorrected), 2, 0.25, 0.5, Box(Periodic(8.0); dim = 2))
        prepare_interaction(AnisotropicPairInteraction(TrimAnisoHardCore(); rmax = 1.8, ngrid = 8, nangle = 4, cutoff = CutoffMode.TailCorrected), 3, 0.25, 0.5, Box(Periodic(8.0); dim = 3))

        # TemperingBatch with multi-τ AnisotropicPairPropagator (reconstruct_anisotropic_pair_propagator)
        s_tb = System(NoPotential(), U_mt_a; N = 2, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 9)
        tb_a = TemperingBatch(s_tb, canonical_moves(s_tb), [1.0, 2.0]; ladders = 1)
        thermalise!(tb_a; steps = 10, swap_every = 5, executor = KernelEx(HostLoop()))
    end
end

# The same functions on the arguments a user observable passes: a bead of `positions(s)`,
# and a column of a matrix or of a three-dimensional array of its own.
if in_shard(16)
    let
        # Worm DelayedAcceptance moves, state I/O, and KernelEx Replicas / TemperingBatch / Tempering.
        s_da_g = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 32, initial_extent = 2.0)
        sc_da1 = CoarseInteractionScreen(s_da_g, HarmonicInteraction(0.5); stride = 1)
        sc_da2 = CoarseInteractionScreen(s_da_g, HarmonicInteraction(0.5); stride = 2)
        m_da_g = (
            DelayedAcceptance(Displace(1.0), sc_da2),
            DelayedAcceptance(Reshape(4), CoarseSliceScreen(2)),
            OpenClose(4; sector_weight = 0.3),
            AdvanceRecede(3),
            DelayedAcceptance(Swap(4), ShortRangeScreen(3.0)),
            DelayedAcceptance(Swap(4), CoarseSliceScreen(2)),
            DelayedAcceptance(Swap(4), sc_da1),
            DelayedAcceptance(Swap(4), sc_da2),
        )
        exercise(s_da_g, m_da_g, (ThermodynamicEnergy(s_da_g),); steps = 200)

        ex_da = KernelEx(HostLoop())
        s_da_t = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 2.0)
        m_da_t = (
            DelayedAcceptance(Displace(1.0), ShortRangeScreen(3.0)),
            DelayedAcceptance(Reshape(4), CoarseSliceScreen(2)),
            DelayedAcceptance(Permute(4), sc_da2),
        )
        obs_da_t = (ThermodynamicEnergy(s_da_t),)
        exercise_state_io(s_da_t, m_da_t, obs_da_t, () -> (ThermodynamicEnergy(s_da_t),))

        r_da = Replicas(s_da_t, m_da_t; count = 2, executor = ex_da)
        thermalise!(r_da; steps = 20, executor = ex_da)
        measure!(r_da, (ThermodynamicEnergy(s_da_t),); steps = 20, every = 10, executor = ex_da)

        tb_da = TemperingBatch(s_da_t, m_da_t, [0.8, 1.2]; ladders = 2)
        thermalise!(tb_da; steps = 20, swap_every = 10, executor = ex_da)
        measure!(tb_da, [(ThermodynamicEnergy(s_da_t),) for _ in 1:2]; steps = 20, every = 10, swap_every = 10, executor = ex_da)

        rung_da(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
        t_da = Tempering(rung_da, m_da_t, [0.8, 1.2]; seed = 33)
        thermalise!(t_da; steps = 20, swap_every = 10, executor = ex_da)
        measure!(t_da, [(ThermodynamicEnergy(t_da[i]),) for i in eachindex(t_da)]; steps = 20, every = 10, swap_every = 10, executor = ex_da)
    end
    let held = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 5),
            beads = zeros(2, 8, 2), column = zeros(2, 9), g = zeros(2), H = zeros(2, 2)
        for obs in (ThermodynamicEnergy(held), VirialEnergy(held), CentroidVirialEnergy(held), ParticleNumber(held), PairDistance(held), PermutationCycles(held), WindingNumber(held), RotationalSuperfluidFraction(held), FreeEnergyDerivative(held; parameter = Parameter.Potential))
            PathIntegralMonteCarlo.has_observable_sample(obs) && PathIntegralMonteCarlo.observable_sample(obs, held)
        end
        let free_held = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 5)
            for obs in (WindingSuperfluidFraction(free_held), WindingSuperfluidFraction(free_held, Cells(4)))
                PathIntegralMonteCarlo.has_observable_sample(obs) && PathIntegralMonteCarlo.observable_sample(obs, free_held)
            end
        end
        for V in (NoPotential(), HarmonicTrap(1.0), OpticalLattice(4.0, lattice_angles(1)), StandingWaves(4.0, [0.0, π / 2]))
            potential(V, view(positions(held), :, 1, 1))
            for bead in (view(beads, :, 1, 1), view(column, :, 1))
                potential(V, bead), virial(V, bead)
                has_gradient(V) && potential_and_gradient!(g, V, bead)
                has_hessian(V) && hessian!(H, V, bead)
            end
        end
        bridge = zeros(2, 9)
        levy_bridge!(Xoshiro(1), bridge, Box(Periodic(8.0); dim = 2), 0.1, 0.5)
        torus_log_propagator(view(bridge, :, 1), view(bridge, :, 9), Box(Periodic(8.0); dim = 2), 0.5, 0.8)
        let ctx = Solo(held)
            once(() -> 1, ctx, 0)
            once(() -> nothing, ctx)
            share(ctx, ((1,), (0.5,)))
            lane_sum(i -> Float64(i), ctx, 4)
            lw = [-0.5, -1.0, -0.25, -2.0]
            lane_logsumexp(ctx, lw, 4)
            lane_logsumexp!(ctx, lw, 4)
        end
    end

    let
        acc = BinningAccumulator()
        foreach(k -> push!(acc, sin(k)), 1:100)
        estimate(acc), length(acc)
        ratio = RatioAccumulator()
        foreach(k -> push!(ratio, sin(k), 2.0 + cos(k)), 1:100)
        estimate(ratio), length(ratio)
        for denominators in (1, 4)
            histogram = HistogramAccumulator(4; denominators)
            for k in 1:100
                add_numerator!(histogram, mod1(k, 4), sin(k))
                add_denominator!(histogram, mod1(k, denominators), 2.0)
                end_sample!(histogram)
            end
            estimate(histogram), length(histogram)
        end

        # Pooling and the error between replicas of the bare accumulators.
        for build in (BinningAccumulator, RatioAccumulator)
            parts = map(1:3) do p
                acc = build(; stream = p)
                for k in 1:100
                    build === BinningAccumulator ? push!(acc, sin(k * p)) : push!(acc, sin(k * p), 2.0 + cos(k))
                end
                acc
            end
            pooled = foldl(pool!, parts; init = build())
            estimate(pooled), length(pooled), replica_error(pooled)
        end
        pooled = HistogramAccumulator(4)
        for p in 1:2
            histogram = HistogramAccumulator(4; stream = p)
            for k in 1:(100 * p)
                add_numerator!(histogram, mod1(k, 4), sin(k))
                add_denominator!(histogram, 1, 2.0)
                end_sample!(histogram)
            end
            pool!(pooled, histogram)
        end
        estimate(pooled), length(pooled)
    end
end

# Analytic continuation (MaxEnt) and plain-text ITCF export/import.
if in_shard(17)
    let
        MaxEnt()
        MaxEnt(;
            kernel = SpectralKernel.Asymmetric,
            covariance_mode = CovarianceMode.Floor,
            alpha_selection = AlphaSelection.Classic,
            n_alpha = 4,
            max_iter = 20,
        )
        m = MaxEnt(; n_alpha = 4, max_iter = 20)
        β = 2.0
        τ = collect(range(0.0, β / 2; length = 9))
        F = [exp(-t * 2.0) + exp(-(β - t) * 2.0) for t in τ]
        C = [1.0e-6 * (0.8^abs(i - j)) + (i == j ? 1.0e-7 : 0.0) for i in eachindex(τ), j in eachindex(τ)]
        ω_sym = collect(range(0.0, 10.0; length = 41))
        D_sym = fill(0.1, length(ω_sym))
        analytic_continue(m, τ, F, C; β)
        analytic_continue(m, τ, F, C; β, ω = ω_sym, default_model = D_sym)
        samples = [F[i] + 1.0e-4 * sin(3.0 * i + b) for i in eachindex(τ), b in 1:6]
        analytic_continue(m, τ, samples; β)
        analytic_continue(m, τ, samples; β, ω = ω_sym, default_model = D_sym)
        io = IOBuffer()
        write_itcf(io, τ, F, C; β)
        seekstart(io)
        read_itcf(io)
        truncate(io, 0)
        write_itcf(io, τ, F, C; β, q = 1.0)
        s_ac = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 31)
        F_ac = DensityITCF(s_ac; nmax = 1)
        F_grid = DensityITCF(s_ac, MomentumGrid(); nmax = 1)
        measure!(s_ac, (Displace(0.5), Reshape(3)), (F_ac, F_grid); steps = 200, every = 5)
        analytic_continue(m, F_ac; momentum = 2)
        analytic_continue(m, F_ac; momentum = 2, ω = ω_sym, default_model = D_sym)
        analytic_continue(m, F_grid; momentum = 1)
        truncate(io, 0)
        write_itcf(io, F_ac; momentum = 2)
        truncate(io, 0)
        write_itcf(io, F_grid; momentum = 1)
    end
end

# TimeSeries streaming to caller IO, single-state reweighting, and multi-state MBAR.
if in_shard(18)
    let
        t, mid = reweighting_tempering(; seed = 31)
        thermalise!(t; steps = 100, swap_every = 10, executor = SerialEx())
        all_targets = [t[1], t[2], mid]
        bufs = [IOBuffer() for _ in eachindex(t)]
        obs = [
            (
                TimeSeries(
                    bufs[i],
                    (
                        ThermodynamicEnergy(t[i]),
                        VirialEnergy(t[i]),
                        CentroidVirialEnergy(t[i]),
                        ParticleNumber(t[i]),
                        PairDistance(t[i]; rmax = 4.0),
                        PermutationCycles(t[i]),
                        FreeEnergyDerivative(t[i]; parameter = Parameter.Interaction),
                        ThermodynamicEnergy(mid) => mid,
                        s -> sum(abs2, positions(s)) / nslices(s),
                    );
                    targets = all_targets,
                ),
            ) for i in eachindex(t)
        ]
        measure!(t, obs; steps = 200, swap_every = 10, every = 5, executor = SerialEx())
        sample_count(obs[1][1])
        PathIntegralMonteCarlo.series_value(ThermodynamicEnergy(t[1]), t[1])
        series = [read_series(seekstart(b)) for b in bufs]
        reweight(view(series[1].observables, 2, :), view(series[1].log_weights, 3, :))
        reweight(view(series[1].observables, 2, :), view(series[1].observables, 4, :), view(series[1].log_weights, 3, :))
        reweight([view(s.observables, 2, :) for s in series], [view(s.log_weights, 3, :) for s in series])
        res = mbar([view(s.log_weights, 1:2, :) for s in series]; nblocks = 8)
        mbar_weights(res, 1)
        u_mid = vcat((-vec(view(s.log_weights, 3, :)) for s in series)...)
        o_vir = vcat((vec(view(s.observables, 2, :)) for s in series)...)
        o_n = vcat((vec(view(s.observables, 4, :)) for s in series)...)
        mbar_weights(res, u_mid)
        mbar_expectation(res, o_vir, 1)
        mbar_expectation(res, o_vir, u_mid)
        mbar_expectation(res, o_vir, o_n, 1)
        mbar_expectation(res, o_vir, o_n, u_mid)
        # Also exercise targets = t::Tempering, WindingSuperfluidFraction, heterogeneous 4-element
        # target tuple, plain TimeSeries without targets, and GrandCanonical.
        buf_t = IOBuffer()
        ts_t = TimeSeries(buf_t, (ThermodynamicEnergy(t[1]),); targets = t)
        observe!(ts_t, t[1])
        read_series(seekstart(buf_t))

        s_plain = System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 32)
        s_alt = System(NoPotential(), HarmonicInteraction(0.2); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 33)
        s_trap = System(HarmonicTrap(1.0), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 34)
        s_ti = System(HarmonicTrap(1.0), HarmonicInteraction(0.2); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), action = TakahashiImada(), seed = 35)
        buf_plain, buf_tup = IOBuffer(), IOBuffer()
        ts_plain = TimeSeries(
            buf_plain,
            (; E = ThermodynamicEnergy(s_plain), P = Pressure(s_plain), W = WindingNumber(s_plain), ρs = WindingSuperfluidFraction(s_plain)),
        )
        ts_tup = TimeSeries(buf_tup, (ThermodynamicEnergy(s_plain),); targets = (s_plain, s_alt, s_trap, s_ti))
        measure!(s_plain, canonical_moves(s_plain), (ts_plain, ts_tup); steps = 40, every = 5)
        read_series(seekstart(buf_plain))
        read_series(seekstart(buf_tup))

        s_gc = System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(0.2; capacity = 6), seed = 36)
        s_gc_alt = System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), ensemble = GrandCanonical(0.3; capacity = 6), seed = 37)
        buf_gc = IOBuffer()
        ts_gc = TimeSeries(buf_gc, (ThermodynamicEnergy(s_gc), ParticleNumber(s_gc)); targets = [s_gc_alt])
        measure!(s_gc, worm_moves(s_gc), (ts_gc,); steps = 40, every = 5)
        read_series(seekstart(buf_gc))
    end
end
# Rectangular periodic cell and per-axis winding observables
in_shard(19) && let
    s_rect = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(3.0), Periodic(4.0)), seed = 9)
    m_rect = (canonical_moves(s_rect)..., Wind())
    obs_rect = (
        ThermodynamicEnergy(s_rect),
        Pressure(s_rect),
        Density(s_rect; nbins = 4),
        WindingNumber(s_rect),
        WindingNumber(s_rect; axis = 1),
        WindingSuperfluidFraction(s_rect),
        WindingSuperfluidFraction(s_rect; axis = 1),
        WindingSuperfluidFraction(s_rect, Cells(4); axis = 2),
        SuperfluidTensor(s_rect),
        LocalEnergyProfile(s_rect, Cells(4)),
        LocalPressureProfile(s_rect, Cells(4)),
        StructureFactor(s_rect; nmax = 1),
        DensityITCF(s_rect; nmax = 1),
    )
    exercise(s_rect, m_rect, obs_rect; steps = 500)
end

# Open and mixed periodic/open cells, clamped open-axis CellList, and open-cell observables
in_shard(20) && let
    V_trap = HarmonicTrap(1.0)
    is_confining(V_trap, 1), is_confining(V_trap, 2)
    U_cut = ContactInteraction(0.5; rmax = 3.0, ngrid = 24)
    s_open = System(V_trap, U_cut; N = 4, M = 6, β = 1.0, cell = Box(Open(); dim = 2), cell_path = CellPath.Cells, seed = 11)
    m_open = (canonical_moves(s_open)..., EventChainDisplace(1.0))
    obs_open = (
        ThermodynamicEnergy(s_open),
        VirialEnergy(s_open),
        CentroidVirialEnergy(s_open),
        PairDistance(s_open; nbins = 8),
        RotationalSuperfluidFraction(s_open; nbins = 8),
        SuperfluidTensor(s_open),
        LocalEnergyProfile(s_open, Cells(4)),
        LocalPressureProfile(s_open, Cells(4)),
    )
    exercise(s_open, m_open, obs_open; steps = 300)
    cells_ready(s_open), cell_window(s_open, [0.0, 0.0], 1.0), near_worldlines(s_open, [0.0, 0.0]; radius = 1.0)
    slab_candidates(s_open, 1; axis = 1, direction = 1.0, horizon = 1.5)

    s_open_gc = System(
        V_trap; N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 3),
        ensemble = GrandCanonical(1.0; capacity = 8), seed = 12,
    )
    m_open_gc = worm_moves(s_open_gc)
    obs_open_gc = (
        ThermodynamicEnergy(s_open_gc),
        OneBodyDensityMatrix(s_open_gc, m_open_gc; nbins = 8),
        RegionDensityMatrix(
            s_open_gc, m_open_gc,
            [Shell([0.0, 0.0, 0.0]; rmax = 1.0), Shell([0.0, 0.0, 0.0]; rmin = 1.0, rmax = 2.0)],
        ),
        RegionDensityMatrix(s_open_gc, m_open_gc, OscillatorBasis(; length = 1.0, nmax = 1)),
    )
    exercise(s_open_gc, m_open_gc, obs_open_gc; steps = 300)

    s_mixed = System(V_trap, U_cut; N = 4, M = 6, β = 1.0, cell = Box(Periodic(14.0), Open()), cell_path = CellPath.Cells, seed = 13)
    m_mixed = (canonical_moves(s_mixed)..., Wind())
    obs_mixed = (
        ThermodynamicEnergy(s_mixed),
        WindingNumber(s_mixed),
        WindingNumber(s_mixed; axis = 1),
    )
    exercise(s_mixed, m_mixed, obs_mixed; steps = 300)
end

# Rectangular and open/mixed CheckerboardEx and orthorhombic 3D Ewald sums
let
    rs_cb = collect(range(0.0, 1.4; length = 16))
    U_cut = PrimitivePairInteraction(TabulatedPairPotential(rs_cb, [1.5 * exp(-r^2 / 0.5) for r in rs_cb]); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    ex_cb = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    for (k, cell_cb) in enumerate((Box(Periodic(8.0), Periodic(12.0)), Box(Open(); dim = 2), Box(Periodic(10.0), Open())))
        in_shard(k) || continue
        V_cb = is_all_periodic(cell_cb) ? NoPotential() : HarmonicTrap(1.0)
        s_cb = System(V_cb, U_cut; N = 4, M = 6, β = 1.0, cell = cell_cb, seed = 14)
        r_cb = Replicas(s_cb, (Displace(0.5), Reshape(3), Permute(3)); count = 2, executor = ex_cb)
        thermalise!(r_cb; steps = 20, executor = ex_cb)
        o_cb = (ThermodynamicEnergy(s_cb), CentroidVirialEnergy(s_cb))
        measure!(r_cb, o_cb; steps = 20, every = 5, executor = ex_cb)
        estimate(o_cb[1]), estimate(o_cb[2])
    end

    rect3 = Box(Periodic(4.0), Periodic(6.0), Periodic(9.0))
    for (k, (spec, action)) in enumerate(
            (
                (EwaldCoulombInteraction(1.0; tol = 1.0e-6), Primitive()),
                (EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 3.0), tol = 1.0e-6), TakahashiImada()),
            ),
        )
        in_shard(k) || continue
        U_ew = prepare_interaction(spec, 3, 0.25, 0.5, rect3)
        PathIntegralMonteCarlo.interaction_self_energy(U_ew)
        PathIntegralMonteCarlo.bead_term_vec(U_ew, 0.5, -0.7, 1.1)
        PathIntegralMonteCarlo.pair_value_and_gradient_vec(U_ew, 0.5, -0.7, 1.1)
        s_ew = System(NoPotential(), U_ew; N = 3, M = 4, β = 1.0, cell = rect3, action, seed = 15)
        m_ew = (canonical_moves(s_ew)..., EventChainDisplace(0.5))
        obs_ew = (ThermodynamicEnergy(s_ew), Pressure(s_ew), LocalEnergyProfile(s_ew, Cells(3)), LocalPressureProfile(s_ew, Cells(3)))
        exercise(s_ew, m_ew, obs_ew; steps = 200)
    end
end

# 2D+1D slab Ewald and Natoli-Ceperley optimised breakup (ADR 0181)
if in_shard(1)
    slab3 = Box(Periodic(10.0), Periodic(11.0), Open())
    for (spec, action) in (
            (EwaldCoulombInteraction(1.0; tol = 1.0e-6, breakup = GaussianBreakup()), Primitive()),
            (EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 3.0), tol = 1.0e-6), TakahashiImada()),
        )
        U_sl = prepare_interaction(spec, 3, 0.25, 0.5, slab3)
        PathIntegralMonteCarlo.interaction_self_energy(U_sl)
        PathIntegralMonteCarlo.bead_term_vec(U_sl, 0.5, -0.7, 1.1)
        PathIntegralMonteCarlo.pair_value_and_gradient_vec(U_sl, 0.5, -0.7, 1.1)
        PathIntegralMonteCarlo.pair_hessian_vec(U_sl, 0.5, -0.7, 1.1)
        s_sl = System(HarmonicTrap(3.0), U_sl; N = 2, M = 4, β = 1.0, cell = slab3, action, seed = 16, initial_extent = 1.0)
        exercise(s_sl, canonical_moves(s_sl), (ThermodynamicEnergy(s_sl), VirialEnergy(s_sl), CentroidVirialEnergy(s_sl)); steps = 100)
    end
end

if in_shard(2)
    cub3 = Box(Periodic(6.0); dim = 3)
    bk = optimised_breakup(EwaldCoulombInteraction(1.0; tol = 1.0e-6), cub3; rcut = 2.4, kcut = 8.0, order = 6)
    pair_potential(bk.short, 1.0), pair_potential_derivative(bk.short, 1.0), pair_potential_second_derivative(bk.short, 1.0), core_radius(bk.short)
    U_pair = InteractionSum(
        PairPotentialInteraction(bk.short; rmax = bk.rcut, ngrid = 16, nangle = 8, nsquare = 4, cutoff = CutoffMode.ShiftedForce),
        bk.long,
    )
    s_bk = System(NoPotential(), U_pair; N = 2, M = 4, β = 1.0, cell = cub3, seed = 17)
    exercise(s_bk, canonical_moves(s_bk), (ThermodynamicEnergy(s_bk), CentroidVirialEnergy(s_bk)); steps = 100)

    U_prim = InteractionSum(PrimitivePairInteraction(bk.short; rmax = bk.rcut, cutoff = CutoffMode.ShiftedForce), bk.long)
    s_bk_p = System(NoPotential(), U_prim; N = 2, M = 4, β = 1.0, cell = cub3, seed = 18)
    exercise(s_bk_p, canonical_moves(s_bk_p), (ThermodynamicEnergy(s_bk_p), CentroidVirialEnergy(s_bk_p)); steps = 100)
end

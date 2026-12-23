# Large-N cost of one chain at fixed density, single thread, public API only.
#
#   julia --project=. benchmark/large_n.jl <workload> <N> [therm=40] [sweeps=3] [repeats=5] [rmax=5.0] [cutoff=sf|hard]
#   [chunks=8] [drift=1] [obs_repeats=5] [move_budget=20] [pd_rmax=5.0] [step=<fixed Displace step>]
#
# Workloads:
# - contact: the 2D contact gas of benchmark/scaling.jl, M = 20, β = 2, density 1/4, canonical moves.
# - helium: bulk ⁴He on the squared Aziz table, n = 0.02198 Å⁻³, T = 2.17 K, M = 64, canonical moves,
#   cut at `rmax` (default 5 Å) with the shifted-force or the hard cutoff (default sf).
#
# A sweep is N (1 + 2 max(1, M/2)) move attempts of `canonical_moves`: on average every particle
# is displaced once and each window move is attempted max(1, M/2) times per displacement, as
# in benchmark/scaling.jl. The timed sweeps run after thermalisation with the step sizes frozen.
# Every result is one line `result<TAB>workload<TAB>N<TAB>key<TAB>value`.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: observe!
using Random: Random

include(joinpath(@__DIR__, "large_n_common.jl"))

# The queries a sweep makes, sampled on the current configuration: the near query of `Displace`
# (reach: the step plus the worldline bound), of `Reshape` (the radius of the window) and the partner
# query of `Permute` (the cutoff radius), and the share of each that the cells answer.
function cell_path_fractions(s, moves, workload, N)
    PIMC = PathIntegralMonteCarlo
    rng = Random.Xoshiro(7)
    nq = 2000
    m = PIMC.default_window(s)
    jc = PIMC.centre_slice(s)
    ps = rand(rng, 1:N, nq)
    range = PIMC.interaction_range(s.interaction) * (1 + 1.0e-9)
    disp = move_size(first(moves))
    t_part = m * s.τ
    Rp = 6 * sqrt(2 * s.λ * t_part)
    fd = fr = fp = 0
    for p in ps
        j0 = rand(rng, 1:(s.M - m))
        c = view(s.r, :, jc, p)
        fr += PIMC.cell_window(s, c, PIMC.window_radius(s, view(s.r, :, jc, p), m, view(s.r, :, j0:(j0 + m), p)) + range) > 0
        fd += PIMC.cell_window(s, c, nextfloat(s.radius[p] + disp) + range) > 0
        fp += PIMC.cell_window(s, view(s.r, :, j0, p), Rp * (1 + 1.0e-9); slot_cost = PIMC.PARTNER_SLOT_COST) > 0
    end
    emit(workload, N, "cells_per_axis", s.cells.ncells)
    emit(workload, N, "cell_path_fraction_Displace", fd / nq)
    emit(workload, N, "cell_path_fraction_Reshape", fr / nq)
    emit(workload, N, "cell_path_fraction_Permute", fp / nq)
    return nothing
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    therm, sweeps, repeats = parse(Int, get(kv, "therm", "40")), parse(Int, get(kv, "sweeps", "3")), parse(Int, get(kv, "repeats", "5"))
    rmax = parse(Float64, get(kv, "rmax", "5.0"))
    cutoff = get(kv, "cutoff", "sf") == "sf" ? CutoffMode.ShiftedForce : CutoffMode.Hard
    emit(workload, N, "rmax", rmax)
    emit(workload, N, "cutoff", cutoff)
    emit(workload, N, "cpu", Sys.CPU_NAME * " " * first(Sys.cpu_info()).model)
    emit(workload, N, "threads", Threads.nthreads())

    local s
    emit(workload, N, "build_s", timed(() -> s = build(workload, N; rmax, cutoff)))
    moves = canonical_moves(s)
    k = sweep_steps(s)
    emit(workload, N, "M", nslices(s))
    emit(workload, N, "sweep_steps", k)
    emit(workload, N, "system_MiB", Base.summarysize(s) / 2^20)

    # compile, then thermalise in chunks, each followed by a short energy measurement as a drift check
    thermalise!(s, moves; steps = 2)
    nchunks, drift = parse(Int, get(kv, "chunks", "8")), get(kv, "drift", "1") == "1"
    chunk = max(1, therm ÷ nchunks)
    for c in 1:nchunks
        t = timed(() -> thermalise!(s, moves; steps = chunk * k))
        emit(workload, N, "therm_chunk_$(c)_s_per_sweep", t / chunk)
        drift || continue
        Ec = ThermodynamicEnergy(s)
        try
            measure!(s, moves, (Ec,); steps = k, every = max(1, k ÷ 4))
            emit(workload, N, "therm_chunk_$(c)_energy_per_particle", estimate(Ec).mean / N)
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    # step sizes freeze when every move has settled; the sweeps timed below measure the steady state
    while true
        try
            measure!(s, moves, (); steps = 100)
            break
        catch err
            err isa ArgumentError || rethrow()
            thermalise!(s, moves; steps = chunk * k)
            emit(workload, N, "extra_therm_sweeps", chunk)
        end
    end
    # `step` replaces the tuned `Displace` by one of that fixed step: the tuned step wanders with the
    # configuration and the sweeps timed with it do not compare
    if haskey(kv, "step")
        moves = (Displace(parse(Float64, kv["step"])), Base.tail(moves)...)
    end
    # `sizes` replaces the tuned sizes (`Displace` step, `Reshape` and `Permute` window) by fixed ones:
    # the tuned sizes differ between versions whose chains differ, and the times per attempt do not compare
    if haskey(kv, "sizes")
        a, b, c = split(kv["sizes"], ',')
        weight = PathIntegralMonteCarlo.local_weight(s)
        moves = (Displace(parse(Float64, a)), Reshape(parse(Int, b); weight), Permute(parse(Int, c); weight))
    end
    emit(workload, N, "sampling_interval", sampling_interval(s))
    for (i, m) in enumerate(moves)
        emit(workload, N, "move_$(i)_$(nameof(typeof(m)))_acceptance", acceptance_rate(m))
        emit(workload, N, "move_$(i)_$(nameof(typeof(m)))_size", move_size(m))
    end

    # wall time per sweep, moves only
    ts = [timed(() -> measure!(s, moves, (); steps = sweeps * k)) / sweeps for _ in 1:repeats]
    emit(workload, N, "sweep_s_median", median(ts))
    emit(workload, N, "sweep_s_min", minimum(ts))
    emit(workload, N, "sweep_s_max", maximum(ts))
    emit(workload, N, "sweep_s_all", join(round.(ts; sigdigits = 5), ","))
    emit(workload, N, "step_us", 1.0e6 * median(ts) / k)

    # the fraction of the queries of each move that read the cells (`cell_window` > 0) on this
    # configuration; the base version has no `cell_window`, and the cells there answer by the old gate
    if isdefined(PathIntegralMonteCarlo, :cell_window)
        cell_path_fractions(s, moves, workload, N)
    end

    # one move alone: the cost per attempt of each move on the same configuration, over about
    # `budget` seconds per sample
    budget = parse(Float64, get(kv, "move_budget", "20"))
    for (i, m) in enumerate(moves)
        one = (m,)
        measure!(s, one, (); steps = 20)
        probe = timed(() -> measure!(s, one, (); steps = 50)) / 50
        n = clamp(round(Int, budget / probe), 50, max(1000, k ÷ 20))
        t = [timed(() -> measure!(s, one, (); steps = n)) for _ in 1:3]
        emit(workload, N, "move_$(i)_$(nameof(typeof(m)))_us_per_attempt", 1.0e6 * median(t) / n)
        emit(workload, N, "move_$(i)_$(nameof(typeof(m)))_attempts_per_sample", n)
    end

    # the standard observables: seconds per call on the thermalised configuration
    pd_rmax = parse(Float64, get(kv, "pd_rmax", "5.0"))
    observables = Any[("ThermodynamicEnergy", ThermodynamicEnergy(s)), ("PairDistance", PairDistance(s)), ("PairDistance_rmax$(pd_rmax)", PairDistance(s; rmax = pd_rmax)), ("PermutationCycles", PermutationCycles(s)), ("WindingSuperfluidFraction", WindingSuperfluidFraction(s))]
    if workload == "helium"
        push!(observables, ("CentroidVirialEnergy", CentroidVirialEnergy(s)))
    end
    obs_repeats = parse(Int, get(kv, "obs_repeats", "5"))
    for (name, o) in observables
        observe!(o, s)
        t = [timed(() -> observe!(o, s)) for _ in 1:obs_repeats]
        emit(workload, N, "observable_$(name)_s_per_call", median(t))
    end

    # a short measurement as a sanity check of the thermalisation
    Em, cyc = ThermodynamicEnergy(s), PermutationCycles(s)
    W = WindingSuperfluidFraction(s)
    t = timed(() -> measure!(s, moves, (Em, cyc, W); steps = 2k, every = max(1, k ÷ 16)))
    emit(workload, N, "measure_with_observables_s", t)
    e = estimate(Em)
    emit(workload, N, "energy_per_particle", e.mean / N)
    emit(workload, N, "energy_per_particle_error", e.error / N)
    f = estimate(W)
    emit(workload, N, "winding_fraction", f.mean)
    emit(workload, N, "peak_rss_MiB", Sys.maxrss() / 2^20)
    GC.gc()
    return nothing
end

main(ARGS)

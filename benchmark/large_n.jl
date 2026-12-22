# Large-N cost of one chain at fixed density, single thread, public API only.
#
#   julia --project=. benchmark/large_n.jl <workload> <N> [therm=40] [sweeps=3] [repeats=5] [rmax=5.0] [cutoff=sf|hard]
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

const BETA_HE = 1 / 2.17

function build(workload::AbstractString, N::Integer; rmax::Float64 = 5.0, cutoff = CutoffMode.ShiftedForce)
    if workload == "contact"
        U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
        return System(NoPotential(), U; N, M = 20, β = 2.0, L = 2.0 * sqrt(N), seed = 1234)
    elseif workload == "helium"
        U = PairPotentialInteraction(AzizPotential(); rmax, ngrid = 60, nangle = 16, nsquare = 8, cutoff)
        L = cbrt(N / 0.02198)
        return System(NoPotential(), U; N, M = 64, β = BETA_HE, L, dim = 3, λ = 6.0596, seed = 1234)
    end
    throw(ArgumentError("workload must be contact or helium, got $workload"))
end

sweep_steps(s) = round(Int, nparticles(s) * (1 + 2 * max(1.0, nslices(s) / 2)))

emit(workload, N, key, value) = (println("result\t", workload, "\t", N, "\t", key, "\t", value); flush(stdout))

median(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n + 1) ÷ 2] : (y[n ÷ 2] + y[n ÷ 2 + 1]) / 2)

timed(f) = (t = time_ns(); f(); (time_ns() - t) / 1.0e9)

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
    chunk = max(1, therm ÷ 8)
    for c in 1:8
        t = timed(() -> thermalise!(s, moves; steps = chunk * k))
        emit(workload, N, "therm_chunk_$(c)_s_per_sweep", t / chunk)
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
    observables = Any[("ThermodynamicEnergy", ThermodynamicEnergy(s)), ("PairDistance", PairDistance(s)), ("PermutationCycles", PermutationCycles(s)), ("WindingSuperfluidFraction", WindingSuperfluidFraction(s))]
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

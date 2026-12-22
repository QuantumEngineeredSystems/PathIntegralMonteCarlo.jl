# Sampling profile of one chain at large N, public API only.
#
#   julia --project=. benchmark/large_n_profile.jl <workload> <N> [therm=8] [seconds=120] [rmax=5.0] [cutoff=sf|hard]
#
# Builds the system of benchmark/large_n.jl, thermalises it, then profiles `measure!` of the
# canonical moves over about `seconds` seconds. It prints, per function, the share of the samples
# in which the function is on the stack (inclusive) and the share in which it is the innermost
# frame (self), both as a percentage of all samples inside `measure!`. Lines are
# `profile<TAB>workload<TAB>N<TAB>kind<TAB>percent<TAB>function<TAB>file:line`.
using PathIntegralMonteCarlo
using Profile

include(joinpath(@__DIR__, "large_n_common.jl"))

const SRC = dirname(pathof(PathIntegralMonteCarlo))

# Third table, `by_move`: the inclusive share of every function within the samples of one move
# (`attempt!(Displace)` and so on), as a percentage of all samples.
# `attempt!` is one method per move: name the move so that its share reads off the table.
function frame_name(f)
    f.func === :attempt! || return string(f.func)
    li = f.linfo
    li isa Core.CodeInstance && (li = li.def)
    if li isa Core.MethodInstance && li.specTypes isa DataType && length(li.specTypes.parameters) >= 2
        return string("attempt!(", nameof(li.specTypes.parameters[2]), ")")
    end
    return "attempt!"
end

function aggregate(data, lidict)
    inclusive, self, by_move = Dict{String, Int}(), Dict{String, Int}(), Dict{String, Int}()
    total = 0
    sample = UInt[]
    flush_sample() = begin
        isempty(sample) && return
        frames = Base.StackTraces.StackFrame[]
        for ip in sample
            append!(frames, lidict[ip])
        end
        inside = any(f -> f.func === :measure! || f.func === :sweep!, frames)
        if inside
            total += 1
            # the innermost frame of the package attributes the sample (arithmetic and
            # indexing inlined from Base belong to the line of the package that uses them)
            package_frames = filter(f -> startswith(string(f.file), SRC), frames)
            isempty(package_frames) && (package_frames = frames)
            leaf = first(package_frames)
            self_key = string(frame_name(leaf), '\t', basename(string(leaf.file)), ':', leaf.line)
            self[self_key] = get(self, self_key, 0) + 1
            move = "none"
            for f in package_frames
                name = frame_name(f)
                startswith(name, "attempt!(") && (move = name; break)
            end
            for k in unique(string(frame_name(f), '\t', basename(string(f.file))) for f in package_frames)
                inclusive[k] = get(inclusive, k, 0) + 1
                by_move[string(move, '\t', k)] = get(by_move, string(move, '\t', k), 0) + 1
            end
        end
        empty!(sample)
    end
    for ip in data
        if ip == 0
            flush_sample()
        else
            push!(sample, ip)
        end
    end
    flush_sample()
    return inclusive, self, by_move, total
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    therm = parse(Int, get(kv, "therm", "8"))
    seconds = parse(Float64, get(kv, "seconds", "120"))
    rmax = parse(Float64, get(kv, "rmax", "5.0"))
    cutoff = get(kv, "cutoff", "sf") == "sf" ? CutoffMode.ShiftedForce : CutoffMode.Hard
    s = build(workload, N; rmax, cutoff)
    moves = canonical_moves(s)
    k = sweep_steps(s)
    thermalise!(s, moves; steps = 2)
    chunk = max(1, therm ÷ 2)
    for _ in 1:2
        thermalise!(s, moves; steps = chunk * k)
    end
    while true
        try
            measure!(s, moves, (); steps = 100)
            break
        catch err
            err isa ArgumentError || rethrow()
            thermalise!(s, moves; steps = chunk * k)
        end
    end
    per_step = timed(() -> measure!(s, moves, (); steps = 200)) / 200
    n = max(200, round(Int, seconds / per_step))
    emit(workload, N, "profile_steps", n)
    emit(workload, N, "step_us_before_profile", 1.0e6 * per_step)
    Profile.clear()
    Profile.init(; n = 20_000_000, delay = 0.002)
    Profile.@profile measure!(s, moves, (); steps = n)
    data = Profile.fetch(; include_meta = false)
    lidict = Profile.getdict(data)
    inclusive, self, by_move, total = aggregate(data, lidict)
    emit(workload, N, "profile_samples", total)
    for (kind, d) in (("inclusive", inclusive), ("self", self), ("by_move", by_move))
        for (key, c) in sort!(collect(d); by = last, rev = true)[1:min(kind == "by_move" ? 200 : 60, length(d))]
            println("profile\t", workload, "\t", N, "\t", kind, "\t", round(100c / total; digits = 2), "\t", key)
        end
    end
    return nothing
end

main(ARGS)

# Run the benchmark suite: the Efficiency systems (efficiency.jl) and the diagnostic
# benchmarks of `SUITE`, each at the evaluations it fixes, so that every run takes the same
# measurements. Writes one entry per benchmark in the custom format of github-action-benchmark
# (name category/scenario/parameter, value, unit, extra), with the CPU model of the machine in
# the extra field of each, so that a step in the history can be told from a change of runner.
#
# Pull requests, the tracker and `make benchmark` run this file with the same flags:
#     julia --project=benchmark --threads=auto --gcthreads=1 benchmark/run.jl [output.json [part]]
# The Efficiency step counts use the threads; everything timed runs on one.
# The suite is that of the directory of the active project, so that a pull request runs the
# suite of its base through the runner of its head. Without an argument the entries go to
# benchmark/results/ under the time and commit of the run, and the table compares them with the
# previous saved run; with an output path only that file is written. A part, `efficiency` or
# `diagnostics`, limits the run to that half of the suite: pull requests run the two in
# separate jobs, each of which compares base and head on its own machine.
using BenchmarkTools: BenchmarkTools, allocs, gctime, leaves, memory
using Dates: format, now
using JSON: JSON

# The time each diagnostic benchmark samples for. Every sample repeats one trajectory or one
# configuration and the minimum is recorded, so more samples do not change what is measured.
const DIAGNOSTIC_SECONDS = 0.3

const SUITE_DIRECTORY = dirname(Base.active_project())
const PARTS = length(ARGS) == 2 ? (ARGS[2],) : ("efficiency", "diagnostics")
issubset(PARTS, ("efficiency", "diagnostics")) || throw(ArgumentError("the part is $(ARGS[2]), not efficiency or diagnostics"))
if "diagnostics" in PARTS
    include(joinpath(SUITE_DIRECTORY, "benchmarks.jl"))
else
    # benchmarks.jl also prepares the starts of the diagnostics, the longest part of its load
    include(joinpath(SUITE_DIRECTORY, "..", "workloads", "workloads.jl"))
    include(joinpath(SUITE_DIRECTORY, "efficiency.jl"))
end
include(joinpath(@__DIR__, "compare.jl"))

function diagnostic_entries(estimates)
    return map(sort(collect(leaves(estimates)); by = first)) do (path, est)
        extra = "gctime=$(gctime(est))\nmemory=$(memory(est))\nallocs=$(allocs(est))"
        Dict{String, Any}("name" => join(path, "/"), "value" => BenchmarkTools.time(est), "unit" => "ns", "extra" => extra)
    end
end

function with_cpu(entries)
    cpu = Sys.cpu_info()[1].model
    for entry in entries
        entry["extra"] = isempty(entry["extra"]) ? "cpu=$cpu" : "$(entry["extra"])\ncpu=$cpu"
    end
    return entries
end

efficiency = "efficiency" in PARTS ? efficiency_entries() : Dict{String, Any}[]
diagnostics = "diagnostics" in PARTS ?
    diagnostic_entries(minimum(BenchmarkTools.run(SUITE; seconds = DIAGNOSTIC_SECONDS, verbose = false))) : Dict{String, Any}[]
entries = with_cpu(vcat(efficiency, diagnostics))

const RESULTS = joinpath(@__DIR__, "results")

function previous_entries()
    isdir(RESULTS) || return Dict{String, Any}()
    files = sort(filter(f -> occursin(r"^\d{4}-\d{2}-\d{2}_\d{6}_.*\.json$", basename(f)), readdir(RESULTS; join = true)))
    return isempty(files) ? Dict{String, Any}() : read_entries(last(files))
end

if isempty(ARGS)
    previous = previous_entries()
    commit = readchomp(Cmd(`git rev-parse --short HEAD`; dir = SUITE_DIRECTORY))
    mkpath(RESULTS)
    write(joinpath(RESULTS, format(now(), "yyyy-mm-dd_HHMMSS") * "_" * commit * ".json"), JSON.json(entries))
    print(comparison(previous, Dict{String, Any}(entry["name"] => entry for entry in entries)))
else
    write(ARGS[1], JSON.json(entries))
    print(comparison(Dict{String, Any}(), Dict{String, Any}(entry["name"] => entry for entry in entries)))
end

# `make trim`: record the public calls of public_calls.jl and compile them with --trim=safe.
# TrimTrace keeps the calls recorded before an error of the script and only warns, so any
# warning of its recording step fails the gate before the compile: a script that dies part-way
# would otherwise check a smaller surface and pass.
using TrimTrace, PathIntegralMonteCarlo
using Logging: Logging, Warn, with_logger
using Test: TestLogger

# The recording runs every call once only to see its types, so its speed does not matter, and
# LLVM optimisation is most of its compile time: under -O0 it records the same signatures (4203
# of 4203) in 40 % of the time. The trim verifier runs on the inferred code before LLVM, so the
# compile with --trim=safe takes -O0 as well and reports the same errors. One image thread, since a
# second one takes 4 GB of the 16 GB of a runner.
recording = TestLogger(min_level = Warn)
recorded = @timed with_logger(recording) do
    record(PathIntegralMonteCarlo; test_file = "test/trim/public_calls.jl", julia_args = ["-O0"])
end
signatures = recorded.value
println("Recorded $(length(signatures)) signatures in $(round(Int, recorded.time)) s")
if !isempty(recording.logs)
    for entry in recording.logs
        println(stderr, "TrimTrace warning: ", entry.message)
    end
    println(stderr, "make trim failed: the recording of test/trim/public_calls.jl did not complete, nothing was compiled")
    exit(1)
end
checked = @timed withenv("JULIA_IMAGE_THREADS" => "1") do
    check(
        PathIntegralMonteCarlo, signatures;
        allow = isfile("test/trim-allow.txt") ? "test/trim-allow.txt" : String[],
        workdir = mkpath("build/trimtrace"),
        julia_args = ["-O0"],
    )
end
result = checked.value
println("Compiled them with --trim=safe in $(round(Int, checked.time)) s")
display(result)
passed(result) || exit(1)

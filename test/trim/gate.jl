# `make trim`: record the public calls of public_calls.jl and compile them with --trim=safe.
# TrimTrace keeps the calls recorded before an error of the script and only warns, so any
# warning of its recording step fails the gate before the compile: a script that dies part-way
# would otherwise check a smaller surface and pass.
using TrimTrace, PathIntegralMonteCarlo
using Logging: Logging, Warn, with_logger
using Test: TestLogger

recording = TestLogger(min_level = Warn)
signatures = with_logger(recording) do
    record(PathIntegralMonteCarlo; test_file = "test/trim/public_calls.jl")
end
if !isempty(recording.logs)
    for entry in recording.logs
        println(stderr, "TrimTrace warning: ", entry.message)
    end
    println(stderr, "make trim failed: the recording of test/trim/public_calls.jl did not complete, nothing was compiled")
    exit(1)
end
result = check(
    PathIntegralMonteCarlo, signatures;
    allow = isfile("test/trim-allow.txt") ? "test/trim-allow.txt" : String[],
    workdir = mkpath("build/trimtrace"),
)
display(result)
passed(result) || exit(1)

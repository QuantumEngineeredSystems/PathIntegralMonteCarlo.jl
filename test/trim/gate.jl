# `make trim`: record the public calls of public_calls.jl and compile them with --trim=safe.
# TrimTrace keeps the calls recorded before an error of the script and only warns, so any
# warning of its recording step fails the gate: a script that dies part-way would otherwise
# check a smaller surface and pass.
using TrimTrace, PathIntegralMonteCarlo
using Logging: Logging, Warn, with_logger
using Test: TestLogger

recording = TestLogger(min_level = Warn)
result = with_logger(recording) do
    record_and_check(
        PathIntegralMonteCarlo;
        allow = isfile("test/trim-allow.txt") ? "test/trim-allow.txt" : String[],
        test_file = "test/trim/public_calls.jl",
        workdir = mkpath("build/trimtrace"),
    )
end
display(result)
for entry in recording.logs
    println(stderr, "TrimTrace warning: ", entry.message)
end
passed(result) && isempty(recording.logs) || exit(1)

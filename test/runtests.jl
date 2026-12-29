# Ordinary suite. The gates in quality/ run separately (`make quality`), trim/ holds the calls
# the trim check records (`make trim`), gpu/ holds the exhaustive GPU-kernel tests (`make test-gpu`,
# opt-in via `PIMC_GPU_TESTS=1` or explicit `gpu/...` test args), and helpers/ shared code that the
# test files include themselves.
#
# The workers record the pull of every comparison with an exact value in one directory, and
# the pulls of all files are tested together once the files have passed
# (docs/architecture/decisions/0036-combined-pull-test.md).
using ParallelTestRunner
using PathIntegralMonteCarlo
include(joinpath(@__DIR__, "helpers", "calibration.jl"))

testsuite = find_tests(@__DIR__)
include_gpu = get(ENV, "PIMC_GPU_TESTS", "0") == "1" || any(a -> startswith(a, "gpu"), ARGS)
excluded = include_gpu ? ("helpers/", "quality/", "trim/") : ("helpers/", "quality/", "trim/", "gpu/")
filter!(((name, _),) -> !any(dir -> startswith(name, dir), excluded), testsuite)

pull_records = mktempdir()

# The files that compile PoCL kernels run on workers without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md). `Pkg.test`
# passes `--check-bounds=yes`, which turns every array access of the one inlined workgroup kernel
# into an exception site (24.8k instructions grow to 164.8k) and PoCL compiles that superlinearly:
# about ten minutes of CI per run. A file is selected by what it uses, the KernelAbstractions CPU
# backend, or by a line `# pocl-kernels` when a helper brings the backend in; a line
# `# bounds-checked` keeps a file that uses the backend on the checked workers: the files
# `gpu/bounds_checked_*`, which the Kernels workflow runs for the `@inbounds` regions of the kernels.
const KERNEL_FILE = r"KernelAbstractions\.CPU\(\)|\bCPU\(\)|POCLBackend|^#\s*pocl-kernels"m
const CHECKED_FILE = r"^#\s*bounds-checked"m
function compiles_pocl_kernels(name)
    text = read(joinpath(@__DIR__, name * ".jl"), String)
    return occursin(KERNEL_FILE, text) && !occursin(CHECKED_FILE, text)
end

args = parse_args(ARGS)
filter_tests!(testsuite, args)
worker_flags = ["-O1", "--check-bounds=auto"]
worker_env = ["PIMC_TEST_PULLS" => pull_records]
if any(compiles_pocl_kernels, keys(testsuite))
    # one precompilation of the unchecked flavour, before the workers load the packages
    project = Base.active_project()
    run(`$(Base.julia_cmd()) --check-bounds=auto --startup-file=no --project=$project -e "Base.Precompilation.precompilepkgs()"`)
end
test_worker(name) = compiles_pocl_kernels(name) ? addworker(; exeflags = worker_flags, env = worker_env) : nothing

runtests(PathIntegralMonteCarlo, args; testsuite, test_worker, exeflags = ["-O1"], env = worker_env)
test_recorded_pulls(pull_records)

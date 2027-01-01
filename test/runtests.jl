# Ordinary suite. The gates in quality/ run separately (`make quality`), trim/ holds the calls
# the trim check records (`make trim`), gpu/ holds the exhaustive GPU-kernel tests (`make test-gpu`,
# opt-in via `PIMC_GPU_TESTS=1` or explicit `gpu/...` test args), and helpers/ shared code that the
# test files include themselves.
#
# The workers record the pull of every comparison with an exact value in one directory, and
# the pulls of all files are tested together once the files have passed
# (docs/architecture/decisions/0036-combined-pull-test.md).
#
# CI splits the suite over jobs by directory (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md): with
# `PIMC_TEST_GROUP` set to `moves` or `system` the run keeps the files of that directory, with
# `other` the files of every other directory, and `PIMC_SHARD = "k/n"` keeps every n-th of the
# selected files (the Kernels workflow splits test/gpu so). A run with `PIMC_TEST_PULLS` set records its pulls
# there and leaves the combined test to whoever set it, the job that combines the pulls of all
# groups.
using ParallelTestRunner
using PathIntegralMonteCarlo
include(joinpath(@__DIR__, "helpers", "calibration.jl"))

testsuite = find_tests(@__DIR__)
include_gpu = get(ENV, "PIMC_GPU_TESTS", "0") == "1" || any(a -> startswith(a, "gpu"), ARGS)
excluded = include_gpu ? ("helpers/", "quality/", "trim/") : ("helpers/", "quality/", "trim/", "gpu/")
filter!(((name, _),) -> !any(dir -> startswith(name, dir), excluded), testsuite)
const GROUPS = ("moves", "system")
group = get(ENV, "PIMC_TEST_GROUP", "")
if !isempty(group)
    group in (GROUPS..., "other") || throw(ArgumentError("PIMC_TEST_GROUP is $group, not one of $((GROUPS..., "other"))"))
    in_group(name) = group == "other" ? !any(g -> startswith(name, g * "/"), GROUPS) : startswith(name, group * "/")
    filter!(((name, _),) -> in_group(name), testsuite)
end

pull_records = get(ENV, "PIMC_TEST_PULLS", "")
combine_pulls = isempty(pull_records)
combine_pulls && (pull_records = mktempdir())

# The files that compile PoCL kernels run on workers without forced bounds checks
# (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md). `Pkg.test`
# passes `--check-bounds=yes`, which turns every array access of the one inlined workgroup kernel
# into an exception site (24.8k instructions grow to 164.8k) and PoCL compiles that superlinearly:
# about ten minutes of CI per run. These are the files of `gpu/` and those elsewhere with the line
# `# pocl-kernels`; every other file keeps the checks, whatever its text mentions. The line
# `# bounds-checked` keeps a file of `gpu/` on the checked workers: the files `gpu/bounds_checked_*`,
# which the Kernels workflow runs for the `@inbounds` regions of the kernels.
function compiles_pocl_kernels(name)
    declares(marker) = marker in eachline(joinpath(@__DIR__, name * ".jl"))
    return startswith(name, "gpu/") ? !declares("# bounds-checked") : declares("# pocl-kernels")
end

args = parse_args(ARGS)
filter_tests!(testsuite, args)
# the shard `PIMC_SHARD` of the selected files, in the order of their names
include(joinpath(@__DIR__, "helpers", "shard.jl"))
sharded = Set(name for (i, name) in enumerate(sort!(collect(keys(testsuite)))) if in_shard(i))
filter!(((name, _),) -> name in sharded, testsuite)
# -O0: Julia only compiles here, the kernels run as PoCL's native code
worker_flags = ["-O0", "--check-bounds=auto"]
worker_env = ["PIMC_TEST_PULLS" => pull_records]
if any(compiles_pocl_kernels, keys(testsuite))
    # one precompilation of the unchecked flavour, before the workers load the packages
    project = Base.active_project()
    run(`$(Base.julia_cmd()) --check-bounds=auto --startup-file=no --project=$project -e "Base.Precompilation.precompilepkgs()"`)
end
# A file with the line `# compile-bound` spends its time in the compiler, on many types that it runs briefly, and takes
# a worker with -O0; a file that samples for its time takes longer under -O0, up to three times.
compile_bound(name) = "# compile-bound" in eachline(joinpath(@__DIR__, name * ".jl"))
function test_worker(name)
    compiles_pocl_kernels(name) && return addworker(; exeflags = worker_flags, env = worker_env)
    return compile_bound(name) ? addworker(; exeflags = ["-O0"], env = worker_env) : nothing
end

runtests(PathIntegralMonteCarlo, args; testsuite, test_worker, exeflags = ["-O1"], env = worker_env)
combine_pulls && test_recorded_pulls(pull_records)

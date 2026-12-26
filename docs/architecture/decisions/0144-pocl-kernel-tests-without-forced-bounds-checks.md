# 0144: The tests that compile PoCL kernels run without forced bounds checks, and the pull-request jobs fit a wall budget

Status: accepted

## Context

`Pkg.test` runs the suite with `--check-bounds=yes`, so that the `# bounds:` argument behind every `@inbounds` is tested. The files that launch `KernelAbstractions.CPU()` kernels (PoCL) compile their kernels in that process. With forced bounds checks `@inbounds` is ignored, every array access of the one inlined workgroup move kernel becomes an exception site, and the module handed to PoCL grows from 24.8k instructions and 2.3k blocks to 164.8k and 21.1k (the Displace and Reshape kernel of `moves/chains`). PoCL's work-group passes and code generation are superlinear in the size of that function: 106 s against 6 s for that kernel, 170 s against about 15 s for the Displace, Reshape and Permute kernel on contact cells, on a quiet node. The Julia compiler is not involved (`@time` reports 2 to 8 % compilation). `moves/chains` took 560 to 660 s of the CI job, about ten minutes of every run. The inlining is fixed by the pipeline: `@noinline` on the large callees leaves the module bit-identical, so the package has no lever on the size.

## Decision

`test/runtests.jl` runs the files that compile PoCL kernels on workers started with `--check-bounds=auto`; every other file keeps the forced checks of `Pkg.test`. A file is selected by what it uses, the pattern `KernelAbstractions.CPU()`, `CPU()` or `POCLBackend` in its text, so a new file that uses the backend is selected without a line of its own. A file that gets the backend from a helper declares it with a line `# pocl-kernels`; a file that uses the backend and must stay checked declares `# bounds-checked`. This applies to `test/gpu` as well.

The unchecked flavour needs its own precompiled packages (the compiled caches are keyed on the bounds-check mode). The runner precompiles it once with `Base.Precompilation.precompilepkgs()` before the workers start, only when a selected file is to run. It costs about 4 min on a cold cache (105 dependencies, 4 cores); `julia-actions/cache` saves both flavours, so a run that restores the cache of its own branch pays nothing.

Bounds checking is still applied where the code is shared: the physics of the kernels is the `src` code of the host path, which the rest of the suite runs with forced checks on `SerialEx` and `KernelEx(HostLoop())`. Device backends never run with bounds checks. What the unchecked workers do not check is the `@inbounds` regions of the extension. They exist in two places only: the workgroup kernel (`ext/PIMCKernelAbstractionsExt/workgroup.jl`, reached when `lanes_per_chain` is above 1; the one-lane kernel runs the `src` code) and the checkerboard kernels (`checkerboard.jl`). The `Kernels` workflow owns that check through the files `test/gpu/bounds_checked_*`, which carry `# bounds-checked` and so run under the forced checks of `Pkg.test`:

- `bounds_checked_moves`: Displace, Reshape, Permute, EventChainDisplace, OpenClose, AdvanceRecede and Swap, each its own kernel on a 2 to 3 particle system with `lanes_per_chain = 4` and a few steps against `HostLoop` (EventChainDisplace, whose lanes have their own random streams, is checked for invariants and a finite energy);
- `bounds_checked_multitry`: the warp-parallel MultiTryDisplace kernel;
- `bounds_checked_checkerboard`: the checkerboard executor on contact cells.

Measured on the cluster with the flags of CI and a cold PoCL cache: 468 s, 123 s and 41 s. The rest of `test/gpu` took 2 to 3 hours of the Kernels job under forced checks; the whole directory now takes 1093 s on 4 workers (1285 s without the checked files being separate, all unchecked).


## The wall budget of the pull-request jobs

### Context

CI wall time is a budget: every pull-request job should take about 10 minutes or less. The first measurement of this change (pull request #385 at a3fd720d, job durations, queue waits excluded):

| job | wall | where the minutes go |
|---|---:|---|
| `Julia 1.13` | 34 m 19 s | no cache: 225 s precompilation of the checked flavour and 215 s of the unchecked one; 1575 s of tests on 4 workers, 4151 worker seconds; the last 7.3 min ran `moves/cell_path_pinned` alone (653 s, failing at line 124) |
| `Kernels on the CPU backend` | 26 m 41 s | no cache: 204 + 190 s precompilation; 1155 s of tests, 4399 worker seconds, `gpu/worm_warp_multitry` alone 808 s |
| `Public API under --trim=safe` | 24 m 0 s | no cache: 186 s for the test environment, 42 s for the TrimTrace environment; 1159 s in `test/trim/gate.jl` (record and `--trim=safe` compile of 3926 signatures) |
| `allocations` | 21 m 37 s | 360 s from start to the first test set (precompiling the gate's packages; the shared cache held only what the check that finished first had loaded); 892 s over the workloads, 10 to 35 s each |
| `benchmark` | 17 m 20 s | base and head each about 8.4 min: instantiate and precompile, then the suite |
| `inference` | 10 m 33 s | 138 s to the first test set, then the workloads |
| `golden (arm64)` | 6 m 54 s | no cache |

Two causes are not in the jobs themselves.

- **The caches did not hit.** Each job saved its depot under a key with the run id, 400 to 520 MB, on every pull-request run. With about 40 open pull requests the repository held 36 caches of 11.1 GB against the 10 GB quota, so GitHub evicted the least recently used within the hour: the cache of #385 was gone before its next push, and main, the only branch whose caches every pull request may restore, had none at all. A miss costs 190 to 440 s of precompilation per job, and in the test job also the recorded durations by which ParallelTestRunner orders the files, which is why `cell_path_pinned` started 23 minutes in.
- **`moves/cell_path_pinned` takes 653 to 857 s and fails at line 124** on the stack top (#363). It is the base's, not this change's; #369 and #379 cut it to 55 s on a cluster node (98 s in a CI run of #379's branch). Against the 25 minutes of the base, the 34 minutes are this file running alone at the end (+7.3 min) plus the unchecked flavour precompiled on a cache miss (+3.6 min), less the 600 s that `moves/chains` no longer spends (156 s now).

### Decision

- **The depot cache of main, restored by every pull request.** Each job restores `~/.julia/{artifacts,packages,compiled,scratchspaces}` (no registry: the General registry installs in about a second) with `actions/cache/restore`, keyed on the workflow, the runner, the hash of the Project files the job instantiates, and the run id; the restore keys fall back to the same Project hash and then to any. `actions/cache/save` runs on main after every run, and on a pull request only when nothing was restored, which bootstraps a branch while main has no cache. Pull requests therefore stop adding caches once main has them: main's caches are about 3.7 GB in all (three test groups, Kernels, Quality on two architectures, TrimTrace, Benchmark, Juliac), and they stay because every pull request reads them, which renews them for the least-recently-used eviction. A superseded cache of main is read by nobody and is the first evicted. The compiled package of main is stale on a pull request, but the package itself precompiles in 7 s of the 225; the dependencies are the cost and they rarely change.
- **The suite in three jobs by directory.** `PIMC_TEST_GROUP` selects `moves`, `system` or `other` (every other directory) in `test/runtests.jl`, so a new file or directory lands in a group without a line of its own. In the measured run the groups held 1665 worker seconds (`moves`, of which 653 are `cell_path_pinned`; about 1110 once #379 lands), 1697 (`system`) and 1441 (`other`): about 7 minutes of tests each on 4 workers, against 17 in one job. Only `moves` holds PoCL files, so only it precompiles the unchecked flavour. One cache per group, since each holds the durations of its own files.
- **The combined pull test stays one test over all files** (ADR 0036). A run with `PIMC_TEST_PULLS` set records there and leaves the combined test to whoever set it. Each group uploads its directory as an artifact; the job `Pulls of all groups` needs all three, downloads them into one directory and runs `test_recorded_pulls` on it, which reads the subdirectories. It runs only when every group passed, as before, and tests the same pulls: none is lost or counted twice, since each worker writes its own file and the group's subdirectory keeps the names apart.
- **The allocation gate in three jobs.** `PIMC_GATE_SHARD = "k/n"` keeps every n-th workload from the k-th, shard 1 also the bridge sampler and the action terms; the Quality matrix runs `allocations` as `1/3`, `2/3` and `3/3`. Every workload is still proven in exactly one job.
- **Every Quality check precompiles the whole `test/quality` environment** before it runs, so that the one cache the matrix saves holds what every check loads, whichever check saves it.
- **Timeouts** on every job: a non-terminating mutant (#369 reports two for the cell slabs) costs at most the timeout.

### Considered and not adopted

- **`julia-actions/cache`.** It cannot restore without saving (`save-always` only chooses whether a failed job saves), and its `delete-old-caches` deletes within one branch, so it cannot keep pull requests from filling the quota.
- **Two test groups.** About 10.5 minutes each on the measured seconds, at the budget with no margin.
- **Groups balanced by recorded durations or a list of files.** Better balance, but a list goes stale silently and recorded durations depend on the cache; the directories are within 15 % of each other.
- **Deleting duplicated tests now** (the audit findings R5 to R10, about 500 worker seconds). Each deletion needs the mutant that shows another named test still kills the defect, and most overlap open pull requests (#367, #369, #377, #379, #384). With the groups the test jobs fit the budget without them; they are left to the pull requests that own those files.
- **Path filters for the trim gate and the benchmark.** Both already run only when `src/`, `ext/`, their own files, the workloads or the Project files change, which is almost every pull request that touches the package. A narrower filter would skip the check where it matters.
- **Splitting `Kernels`.** Its longest file (`gpu/worm_warp_multitry`, 808 s) is the floor of any split, about 14 minutes with setup; the smallest change that reaches the budget is to split that file and `gpu/centroid_virial_and_gr` (691 s) by kernel family and run two groups. The workflow runs only for changes of `ext/` and `test/gpu`.

## Considered and not adopted (bounds checks)

- **Keeping the forced checks and splitting the files.** The two kernel compiles of `moves/chains` are independent, so two files halve the longest file (708 s to 398 s on the cluster), but the Permute kernel alone is 170 s and the CPU time is unchanged.
- **One small bounds-checked PoCL test in the default suite.** The checked files of `test/gpu` take 632 s of worker time; the default suite does not need them for the physics, and the `Kernels` workflow runs on every change of `ext/`.
- **A list of files in the runner.** It goes stale silently when a file adds the backend; the selection by use does not.
- **Caching `~/.cache/pocl` in CI.** The cache key is the kernel module, which changes with every edit of `src/` and `ext/`.

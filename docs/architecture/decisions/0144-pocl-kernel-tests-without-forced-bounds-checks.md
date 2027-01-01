# 0144: The tests that compile PoCL kernels run without forced bounds checks, and the pull-request jobs fit a wall budget

Status: accepted

## Context

`Pkg.test` runs the suite with `--check-bounds=yes`, so that the `# bounds:` argument behind every `@inbounds` is tested. The files that launch `KernelAbstractions.CPU()` kernels (PoCL) compile their kernels in that process. With forced bounds checks `@inbounds` is ignored, every array access of the one inlined workgroup move kernel becomes an exception site, and the module handed to PoCL grows from 24.8k instructions and 2.3k blocks to 164.8k and 21.1k (the Displace and Reshape kernel of `moves/chains`). PoCL's work-group passes and code generation are superlinear in the size of that function: 106 s against 6 s for that kernel, 170 s against about 15 s for the Displace, Reshape and Permute kernel on contact cells, on a quiet node. The Julia compiler is not involved (`@time` reports 2 to 8 % compilation). `moves/chains` took 560 to 660 s of the CI job, about ten minutes of every run. The inlining is fixed by the pipeline: `@noinline` on the large callees leaves the module bit-identical, so the package has no lever on the size.

## Decision

`test/runtests.jl` runs the files that compile PoCL kernels on workers started with `--check-bounds=auto`; every other file keeps the forced checks of `Pkg.test`. The files of `test/gpu` are selected by their directory, and a file elsewhere that compiles kernels declares it with a line `# pocl-kernels`; a file of `test/gpu` that must stay checked declares `# bounds-checked`. Only a whole line that is the marker counts, so no text that mentions the backend, a comment least of all, takes the forced checks from a file that runs on the host. A new file elsewhere that forgets the marker keeps the checks and is slow, which its time shows; the reverse would lose the checks without a sign.

The unchecked flavour needs its own precompiled packages (the compiled caches are keyed on the bounds-check mode). The runner precompiles it once with `Base.Precompilation.precompilepkgs()` before the workers start, only when a selected file is to run. It costs about 4 min on a cold cache (105 dependencies, 4 cores); `julia-actions/cache` saves both flavours, so a run that restores the cache of its own branch pays nothing.

Bounds checking is still applied where the code is shared: the physics of the kernels is the `src` code of the host path, which the rest of the suite runs with forced checks on `SerialEx` and `KernelEx(HostLoop())`. Device backends never run with bounds checks. What the unchecked workers do not check is the `@inbounds` regions of the extension. They exist in two places only: the workgroup kernel (`ext/PIMCKernelAbstractionsExt/workgroup.jl`, reached when `lanes_per_chain` is above 1; the one-lane kernel runs the `src` code) and the checkerboard kernels (`checkerboard.jl`). The `Kernels` workflow owns that check through the files `test/gpu/bounds_checked_*`, which carry `# bounds-checked` and so run under the forced checks of `Pkg.test`:

- `bounds_checked_moves` and `bounds_checked_worm_moves`: Displace, Reshape, Permute and EventChainDisplace in the first, OpenClose, AdvanceRecede and Swap in the second, each its own kernel on a 2 to 3 particle system with `lanes_per_chain = 4` and a few steps against `HostLoop` (EventChainDisplace, whose lanes have their own random streams, is checked for invariants and a finite energy);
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
- **The allocation gate in three jobs.** `PIMC_SHARD = "k/n"` (`test/helpers/shard.jl`) keeps every n-th workload from the k-th, shard 1 also the bridge sampler and the action terms; the Quality matrix runs `allocations` as `1/3`, `2/3` and `3/3`. Every workload is still proven in exactly one job.
- **Every Quality check precompiles the whole `test/quality` environment** before it runs, so that the one cache the matrix saves holds what every check loads, whichever check saves it.
- **Timeouts** on every job: a non-terminating mutant (#369 reports two for the cell slabs) costs at most the timeout.

### Considered and not adopted

- **`julia-actions/cache`.** It cannot restore without saving (`save-always` only chooses whether a failed job saves), and its `delete-old-caches` deletes within one branch, so it cannot keep pull requests from filling the quota.
- **Two test groups.** About 10.5 minutes each on the measured seconds, at the budget with no margin.
- **Groups balanced by recorded durations or a list of files.** Better balance, but a list goes stale silently and recorded durations depend on the cache; the directories are within 15 % of each other.
- **Deleting duplicated tests now** (the audit findings R5 to R10, about 500 worker seconds). Each deletion needs the mutant that shows another named test still kills the defect, and most overlap open pull requests (#367, #369, #377, #379, #384). With the groups the test jobs fit the budget without them; they are left to the pull requests that own those files.
- **Path filters for the trim gate and the benchmark.** Both already run only when `src/`, `ext/`, their own files, the workloads or the Project files change, which is almost every pull request that touches the package. A narrower filter would skip the check where it matters.

### The second pass: the Kernels job, the trim gate and the inference gate

The run of #385 at 3a0c15e0, after the first decision, held three jobs above the budget (job durations; the Kernels job had no cache):

| job | wall | where the minutes go |
|---|---:|---|
| `Kernels on the CPU backend` | 39 m 8 s | no cache: 292 and 275 s for the two of the two precompiled flavours, then 4 workers over 4800 to 5500 worker seconds of PoCL compiles; `gpu/centroid_virial_and_gr` alone 1030 to 1115 s, `gpu/worm_warp_multitry` 583 to 808 s |
| `Public API under --trim=safe` | 17 m 32 s | no cache: 146 s precompiling the 105 dependencies of the test environment, 33 s for the TrimTrace environment, 834 s in `test/trim/gate.jl` |
| `benchmark` | 20 m 18 s | no cache: base 10 min and head 9 min, each its instantiation and the suite |
| `inference` | 9 m 38 s | 28 s of setup with the cache; 106 test sets over the workloads on two executors |

In `test/trim/gate.jl`, measured on the desktop: the recording of the public calls takes 465 s and the compile with `--trim=safe` 214 s. The recording runs `test/trim/public_calls.jl` once under `--trace-dispatch`; nearly all of it is the JIT compiling the package's code for every workload, and most of that is LLVM optimisation.

#### Decision

- **One shard variable.** `PIMC_SHARD = "k/n"` (`test/helpers/shard.jl`) keeps every n-th entry of a list in a fixed order from the k-th: the workloads of the allocation and inference gates, the test files of `test/runtests.jl` in the order of their names. It replaces `PIMC_GATE_SHARD`, so that one rule splits every check that is a list of independent entries.
- **The Kernels job in six shards, and no file above about five minutes.** The matrix runs `gpu` as `1/6` to `6/6`. The files that took longer were split along their sections, which were already independent (each builds its own systems and executors): `centroid_virial_and_gr` into `centroid_virial_{lattice,trap,helium}` and `pair_correlation_{contact,worm,helium,fourth_order}`, `worm_warp_multitry` into `worm_warp_{trap,gas,helium,exact}` and `multitry_{dense,agreement,exact}`, `event_chain` into `event_chain_agreement`, `event_chain_workgroup` and `event_chain_workgroup_bulk`, `chains` into `chains`, `chains_lattice` and `chains_hard_core`, and `warp_per_chain`, `matrix_observables_ka` and `bounds_checked_moves` in two each. No assertion was removed: every split file holds the `@test` lines of its sections, and the counts agree with the files they came from. Consecutive parts of one split file get consecutive names and so land in different shards. The shards share one depot cache, since they precompile the same environment; each uploads its pulls, and the job `Kernel pulls of all shards` tests them together (ADR 0036), as `Pulls of all groups` does for the test groups.
- **The trim gate in two shards.** `test/trim/public_calls.jl` walks every n-th workload and every n-th system of the pairwise cover in shard n, and each of the other blocks of calls belongs to one shard as well. The two shards record 2801 and 2866 signatures, and their union is the 4203 of the whole file, compared one by one; each shard compiles its own with `--trim=safe`. The surface has grown since, to 3800 signatures in one shard: of three pull requests in a row, one shard each did not finish its compile, two killed with their runner and one past the 30 min limit. Hence three shards.
- **The recording of the trim gate under `-O0`.** It runs the calls once only to see their types, so its speed does not matter. With `julia_args = ["-O0"]` it records the same 4203 signatures (compared one by one) in 183 s instead of 465 s; the whole gate took 6 min 5 s instead of 11 min 34 s on the desktop, and passed. The compile with `--trim=safe` takes `-O0` too (the budget below).
- **No precompilation of the test environment for the trim gate.** The recording loads the package, `Test` and `Random` from it, nothing else; `make trim` instantiates it with `JULIA_PKG_PRECOMPILE_AUTO=0`, which saves the 146 s on a cache miss.
- **The system test group in two shards.** The matrix of `CI.yml` runs `system` as `1/2` and `2/2` with `PIMC_SHARD` on top of `PIMC_TEST_GROUP`; each shard uploads its pulls under its own name, and `Pulls of all groups` downloads all of them. The other groups stay one job each.
- **The inference gate in two shards.** Each takes every other workload on both executors; shard 1 also the checks of single features.

#### Measured

The first push of this pass (dd103cee, with the depot cache of the run before; four Kernels shards, the trim gate in one job):

| job | before | after | where the minutes go now |
|---|---:|---:|---|
| `Kernels on the CPU backend` | 39 m 8 s | 7 m 12 s to 11 m 43 s (4 shards) | 115 s to the first test (stale package images of the cached depot, both flavours); 1106 to 1689 worker seconds per shard; the slowest shard ran `gpu/sparse_pairs` (324 s, the longest file) last |
| `Public API under --trim=safe` | 17 m 32 s | 13 m 28 s | 60 s of setup; recording 268 s; compile with `--trim=safe` 448 s |
| `inference` | 9 m 38 s | 5 m 30 s and 4 m 46 s (2 shards) | the workloads |

The second push (fc1ea290): Kernels 5 m 10 s to 8 m 41 s over six shards and 39 s for the combined pulls, 858 assertions as before; trim 6 m 47 s and 9 m 43 s (shard 2: 191 s recording, 304 s compile); inference 6 m 3 s and 5 m 56 s. The last test job above the budget was `Julia 1.13 (system)` at 13 m 10 s: 49 files, 2664 worker seconds, 116212 assertions, tests 11 m 27 s on 4 workers. Two shards by name hold 1071 and 1592 worker seconds; the floor is `system/matrix_executors_ka`, 431 s.

The shard of 1689 worker seconds set the Kernels wall. Over the measured seconds of the 35 files, the shards by name hold at most 1689 (four), 1474 (five) and 1159 (six) worker seconds, hence six shards. The trim gate kept the compile of 4203 signatures in one job, hence the two shards above: on the desktop shard 1 recorded its 2801 signatures in 109 s and compiled them in 116 s (183 s and 177 s for the whole file), 3 min 51 s in all against 6 min 5 s, and passed.

#### Considered and not adopted

- **Removing kernel compilations that prove nothing new.** Candidates are the same kernel compiled at 4 and at 8 lanes (`worm_warp_trap`, `multitry_dense`, `warp_per_chain`), where the 8-lane case covers more lanes than particles. Each removal needs a named remaining owner and a mutant that still dies; the lossless split and the shards reach the budget without them, so they are left to a change that owns those files.
- **Sharding the trim gate by signature.** Each shard would still record every call (the recording is one run of `public_calls.jl`, 268 s of the job) and compile part of them; sharding the walk splits both.
- **Base and head of the benchmark in two jobs.** The comparison needs both on one machine; two runners differ by more than the changes it reports. Fewer samples would change the settings that pull requests share with the tracker.
- **One cache per Kernels shard.** It would keep each shard's recorded durations, but adds three caches of about 500 MB to a repository over its quota; with no file above five minutes the order within a shard matters little.

### PoCL's kernel cache

#### Context

`system/matrix_executors_ka` took 431 s on the runner and 70 s on a cluster node, which set the floor of its `system` shard. It ran on an unchecked worker (`-O1 --check-bounds=auto`, the worker that `test_worker` adds for a file of the backend, after one precompilation of the unchecked flavour), so the bounds checks were not the cause. The ratio is PoCL's own cache of the native kernels it builds from SPIR-V, by default in `~/.cache/pocl`: the cluster nodes keep it from run to run, a hosted runner starts without it. On the desktop the file took 210 s with a cold cache and 45 s with the cache its previous run left; the Julia side of each kernel (GPUCompiler to SPIR-V) is compiled in both.

#### Decision

- Each job of the test and Kernels matrices has a small cache of its own with its PoCL kernels (`POCL_CACHE_DIR`) and the recorded durations of its files. The jobs of a matrix share the key of the depot cache, and of several jobs with one key only the first to finish saves, so the kernels and the durations of the other shards were lost in every run, and the longest file of `system` started last. PoCL keys an entry by the SPIR-V and the device, so a kernel that a change of the package alters misses and is compiled, and an unchanged one is loaded. Main saves after every run, so the cache follows main; a step bounds it at 500 MB by starting again empty. The kernels of one file take 1 to 14 MB. Comment lines added to `src/` leave every key as it is: a second run compiled no kernel.
- The executor cells of KernelEx on the CPU backend leave the default suite for `gpu/matrix_executors_ka`, with the other files of the backend's chains. A change of `src/` that leaves the kernels' SPIR-V alone hits the cache; one that changes it compiles every kernel again, which the default suite should not pay for one file. The host side of the same cells, KernelEx on the host loop, stays in `system/matrix_executors_kernel_checkerboard`.

#### Considered and not adopted

- **One kernel cache joined from the artifacts of all shards.** It would survive a new file that shifts the others to another shard, which now costs one run with a cold cache, for a second pass of uploads and downloads in every run.
- **Keying the kernel cache by the sources.** A key per hash of `src/` and `ext/` would miss for every change of the package, also for the kernels it leaves unchanged; PoCL's content keys are finer.

## The budget of a pull request

- **15 minutes of wall time and 200 job minutes for a pull request that runs every workflow, 300 worker seconds for a test file.** A file above 300 s ends its shard alone on one of four workers, and no assignment of files to shards can balance it. The budget is a review rule: a pull request that adds a job, a test file or a kernel type states what it adds, and one that passes a limit splits the file or removes a cost elsewhere. Only `timeout-minutes` is enforced, against runs that do not end.
- **A kernel file is split by system type.** The compile of a kernel is keyed on the types of the potential, interaction, action, moves, ensemble and executor, and the box, the numbers of particles and slices, the temperature and the couplings are data. Hence the cases that share a type stay in one file, and a new box or coupling is a row on a type that the file compiles already: `checkerboard_cells` runs a rectangular box, an open cell and a strip on one type. `tempering_general_*` holds one ladder coordinate per file, `matrix_observables_ka_*` one part of the systems of the axis, `checkerboard`, `checkerboard_moves`, `checkerboard_cells` and `checkerboard_exact` one group of types each. Of the `system` group, the anisotropic propagators are four files (`anisotropic_pair_propagator`, `anisotropic_pair_sums`, `propagator_tau_tables`, `tail_correction`).
- **One proof per property.** The allocation gate proves the sweep of each workload, whose static proof covers every move and every observable of its tuple; a lone move or a lone `observe!` is not proven again. Host statistics live in `moves/`, and `gpu/` compares the backend with the host loop.
- **`system` in three shards and `other` in two.** On four workers a job of the budget holds about 2500 worker seconds; `system` has about 6800 and `other` about 3400.
- **The Kernels job stays in six shards.** A change of `src/` that reaches the kernels misses the PoCL cache and compiles every kernel again.
- **Kernel types by their compile time.** PoCL's time grows faster than the size of the kernel, so one type can cost more than a file of others. The swap of two chains with a contact table took 10 min of `tempering_general_interaction` (1172 s on a cluster node, 85 s with a warm cache); with a tabulated pair potential as the shared table the file takes 90 s, and the contact table stays in the swap of `tempering_general_time_step`. `Permute` was most of `anisotropic_sum`, a sum with an Ewald term, and stays in `anisotropic_fourth_order` on the Ewald term alone.
- **Workers without optimisation where the time is compilation.** The workers of the PoCL files run under `-O0`, since Julia only compiles there, and so does a host file with the line `# compile-bound`. On a cluster node `matrix_observables_executors` took 178 s instead of 961 s. The flag is not for every file: the ones that sample for their time take up to three times longer, `anisotropic_pair_propagator` 1442 s instead of 435 s.
- **What `-O0` can hide, and which runs cover it.** A fault that exists only in optimised code passes under `-O0`: a wrong `@inbounds` or `@simd` that LLVM turns into a different result, or a result that depends on the order of vectorised sums. Hence the golden gate, which compares whole runs bit for bit, and the allocation gate, which runs every workload, stay at the default level, as does the inference gate, and the other host test files stay at `-O1`. The forced bounds checks are the same at every level. An allocation test under `-O0` is the stricter one, since LLVM only removes allocations. What stays uncovered is a fault of optimised code in a combination of types that only a `# compile-bound` file builds and no workload runs.
- **The trim gate under `-O0` and on one image thread.** The verifier reads the inferred code before LLVM. With a dynamic dispatch, a boxed capture and an untyped field planted in three public functions, the compile of a shard of 2776 signatures reported the same 102 errors, entry by entry, with and without `-O0`. On the clean code it took 418 s instead of 854 s with two image threads, at a peak of 16.0 GB against 15.2 GB. One image thread takes 518 s and 12.0 GB, which leaves the margin that a runner of 16 GB needs.
- **The trim gate in three shards.** Memory sets the number: in two shards (3680 and 3801 signatures) the peak is 19.6 and 20.0 GB on two image threads.
- **The trim surface names a pair once.** `CheckerboardEx` walked every worldline move on a free gas for its fallback of wide worldlines, but the width is data, and the fallback compiles with every system. Without that block, and without `EventChainDisplace` under the fourth-order actions on `CheckerboardEx`, the union is 6385 signatures instead of 6400. The 15 are the construction, `thermalise!` and `measure!` of five types of replicas. Errors planted in the fallback, in the cell updates and in `force_thinning_rate` are still reported for `Displace` and `MultiTryDisplace` under all three actions and for `EventChainDisplace` under `Primitive`; `force_thinning_rate` also under the fourth-order actions. The fallback of `EventChainDisplace` under these actions is compiled for `Primitive` alone.
- **The four short gates in one job.** `aqua`, `concrete_types`, `explicit_imports` and `jet` take less than a minute each, half of it setup.

- **Main repeats a check only on a tree that was not tested.** A merge ran the tests, Kernels, Quality and trim again, 318 to 372 job minutes with the coverage, although its tree was the one that the pull request had tested. `Tested.yml`, which the four workflows call, compares the tree of the commit on main with that of the head of its pull request, and asks for the last run of the same workflow on that head. Equal trees and a green run skip the workflow; a merge of two pull requests that were tested apart has another tree and runs in full, as does a workflow that did not run on the pull request (Kernels, when only `src/` changed) and every merge for which the query fails.
- **What a skipped run costs the caches.** Pull requests restore only what main saved. A change of a Project file or of a workflow gives a cache a new key, so it runs in full. Otherwise the depot stays valid, the package itself compiles in seconds, and the kernels of PoCL are those of the last full run: a pull request compiles again the kernels that changed since. Each of the four workflows also runs in full once a week, and on demand.
- **Coverage runs in the weekly run only**, with a limit of 180 min: under the limit of 90 min it was cancelled after each of four merges and reported nothing. Benchmark tracking and the Juliac build stay with every merge.

### Considered and not adopted (budget)

- **The checks on main once a day.** It frees the same minutes and needs no condition, but finds a conflict between two merged pull requests up to a day late.
- **PoCL without optimisation (`-cl-opt-disable`).** It halves some files, but 22 of the files of `test/gpu` fail or crash under it.
- **One native kernel for every work-group size (`POCL_WORK_GROUP_SPECIALIZATION=0`).** It helps a kernel that runs on several numbers of chains and costs the others 10 to 40 %.

## Considered and not adopted (bounds checks)

- **Keeping the forced checks and splitting the files.** The two kernel compiles of `moves/chains` are independent, so two files halve the longest file (708 s to 398 s on the cluster), but the Permute kernel alone is 170 s and the CPU time is unchanged.
- **One small bounds-checked PoCL test in the default suite.** The checked files of `test/gpu` take 632 s of worker time; the default suite does not need them for the physics, and the `Kernels` workflow runs on every change of `ext/`.
- **A list of files in the runner.** It is a second place to edit, away from the file it describes.
- **Selecting the files by the text `KernelAbstractions.CPU()`.** A comment that names the backend also matches: it took five host files of `moves/` (`chains_worm`, `checkerboard`, `population_annealing`, `sparse_pairs`, `tempering_batch`) off the checked workers. They pass under the forced checks.
- **Caching `~/.cache/pocl` in CI.** The cache key is the kernel module, which changes with every edit of `src/` and `ext/`.

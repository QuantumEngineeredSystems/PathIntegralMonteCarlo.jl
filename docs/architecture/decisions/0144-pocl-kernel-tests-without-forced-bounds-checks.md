# 0144: The tests that compile PoCL kernels run without forced bounds checks

Status: accepted

## Context

`Pkg.test` runs the suite with `--check-bounds=yes`, so that the `# bounds:` argument behind every `@inbounds` is tested. The files that launch `KernelAbstractions.CPU()` kernels (PoCL) compile their kernels in that process. With forced bounds checks `@inbounds` is ignored, every array access of the one inlined workgroup move kernel becomes an exception site, and the module handed to PoCL grows from 24.8k instructions and 2.3k blocks to 164.8k and 21.1k (the Displace and Reshape kernel of `moves/chains`). PoCL's work-group passes and code generation are superlinear in the size of that function: 106 s against 6 s for that kernel, 170 s against about 15 s for the Displace, Reshape and Permute kernel on contact cells, on a quiet node. The Julia compiler is not involved (`@time` reports 2 to 8 % compilation). `moves/chains` took 560 to 660 s of the CI job, about ten minutes of every run. The inlining is fixed by the pipeline: `@noinline` on the large callees leaves the module bit-identical, so the package has no lever on the size.

## Decision

`test/runtests.jl` runs the files that compile PoCL kernels on workers started with `--check-bounds=auto`; every other file keeps the forced checks of `Pkg.test`. A file is selected by what it uses, the pattern `KernelAbstractions.CPU()`, `CPU()` or `POCLBackend` in its text, so a new file that uses the backend is selected without a line of its own. A file that gets the backend from a helper declares it with a line `# pocl-kernels`; a file that uses the backend and must stay checked declares `# bounds-checked`. Files under `gpu/` are never selected: they are the checked runs of the kernels.

The unchecked flavour needs its own precompiled packages (the compiled caches are keyed on the bounds-check mode). The runner precompiles it once with `Pkg.precompile()` before the workers start, only when a selected file is to run.

Bounds checking is still applied where the code is shared: the physics of the kernels is the `src` code of the host path, which the rest of the suite runs with forced checks on `SerialEx` and `KernelEx(HostLoop())`. Device backends never run with bounds checks. What is no longer checked in the default suite is the `@inbounds` regions that exist only in the workgroup kernels (`ext/PIMCKernelAbstractionsExt/workgroup.jl`). The owner of that check is the `Kernels` workflow: it runs `test/gpu` (the workgroup kernels with `lanes_per_chain` above 1: `warp_per_chain`, `worm_warp_multitry`, `centroid_virial_and_gr`, `event_chain`) with `julia-runtest` and its default `--check-bounds=yes`, on main for every change of `src/`, `ext/`, the tests and the workloads, and on a pull request that changes `ext/` or `test/gpu`.

## Considered and not adopted

- **Keeping the forced checks and splitting the files.** The two kernel compiles of `moves/chains` are independent, so two files halve the longest file (708 s to 398 s on the cluster), but the Permute kernel alone is 170 s and the CPU time is unchanged.
- **One small bounds-checked PoCL test in the default suite.** The `Kernels` workflow already runs the workgroup kernels checked, and any kernel with a move body costs minutes under forced checks; a test that is cheap enough exercises too little of the `@inbounds` regions to stand for them.
- **A list of files in the runner.** It goes stale silently when a file adds the backend; the selection by use does not.
- **Caching `~/.cache/pocl` in CI.** The cache key is the kernel module, which changes with every edit of `src/` and `ext/`.

# 0144: The tests that compile PoCL kernels run without forced bounds checks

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

## Considered and not adopted

- **Keeping the forced checks and splitting the files.** The two kernel compiles of `moves/chains` are independent, so two files halve the longest file (708 s to 398 s on the cluster), but the Permute kernel alone is 170 s and the CPU time is unchanged.
- **One small bounds-checked PoCL test in the default suite.** The checked files of `test/gpu` take 632 s of worker time; the default suite does not need them for the physics, and the `Kernels` workflow runs on every change of `ext/`.
- **A list of files in the runner.** It goes stale silently when a file adds the backend; the selection by use does not.
- **Caching `~/.cache/pocl` in CI.** The cache key is the kernel module, which changes with every edit of `src/` and `ext/`.

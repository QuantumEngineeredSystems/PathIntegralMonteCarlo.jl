# 0145: A small precompile workload, off in the workspace, and compilation boundaries in the driver

Status: accepted; supersedes ADR 0076

## Context

The four timings of the package, in the order of their priority, are the warm runtime, the cold runtime of the first call (TTFX), the load time of `using` and the precompile time. Potential, interaction, action and ensemble are type parameters of `System`, as the design rules require, so a fresh session compiles everything that a run touches once for every distinct system type. The test suite pays this once per type and file in a fresh worker, so compilation is most of the time of a file.

All numbers below are from one cluster node per job, Julia 1.13.5, `JULIA_CPU_TARGET` with three targets (like the two of the CI job, the precompile time scales with their number). "Cold" is the CPU time from the construction of a system to its first estimates in a fresh process (`thermalise!` and `measure!` of a few steps, `estimate` of three to four observables). Every timing comparison runs base and branch alternating in one job; base is `fix-351-event-chain` (430c16e9).

## Decision

1. **A small precompile workload** (`src/precompile.jl`, PrecompileTools): the interaction tables (pair-potential matrix squaring, Lieb-Liniger, hard rods, inverse square), the Coulomb and dipolar Ewald setups, and two canonical systems from construction to the estimates (a harmonic trap, a trap with a contact interaction) with `canonical_moves` and four or five observables.
2. **The workspace precompiles without it.** The root `Project.toml` sets the PrecompileTools preference `precompile_workload = false` for the package. The preferences of a workspace root apply to the projects listed in its `[workspace]`: the root itself, `test`, `test/quality`, `examples` and `benchmark`. These skip the workload, and with them the CI suite (`Pkg.test` activates `test`), every gate job (`make deps` instantiates the root, `make quality/<gate>` runs in `test/quality`) and the benchmark jobs. `make trim` writes the same preference into its TrimTrace environment, which is outside the workspace, so the TrimTrace job skips it too. Every other environment runs the workload: one that adds or develops the package, which does not read these preferences, and the two example environments outside the workspace, `examples/trim` and `examples/carlo`. In CI that is the Juliac job (`make trim-exe`, `--project examples/trim`), where the package took 11.6 s to precompile at `58d22bba` and 20.1 s at `6332e100`, against 2.8 to 4.9 s on branches without the workload (GitHub Actions run 52025486076). **The Juliac job is the check that the workload still runs**: it precompiles it at the default flags, and its path filter (`src/**`, `ext/**`, `Project.toml`, `Makefile`, `examples/trim/**`, the workflow) triggers it on every change to `src/precompile.jl` and to the preferences, which is when the workload can break. A session started with `--project=examples`, a workspace member, gets no workload; whether it should is decided with the docs build (#59) in #400.
3. **`step!` is a compilation boundary per move** (`@noinline`, `src/run.jl`) and **`sweep!` takes one step through `advance!`**, also `@noinline`: the compiled step of a move is shared by every tuple that holds it and by `thermalise!`, its probe and `measure!`. A step crosses these two calls and no other: the `@noinline` methods on `SystemFacts` (the observable constructors and the checks of `check_thermalise` and `check_measure`) run once per call at the API boundary, never in `sweep!`. The chains of a batch (`KernelEx(HostLoop())`, the KernelAbstractions kernel, the GPU tempering) reach the same two bodies through `@inline` call sites (`Inlined` in `src/run.jl`), since crossing them costs their loop about 2 % on the contact system (below); there is one implementation of the step.
4. **`shared_axis`** (`src/geometry.jl`) is the index range of the loops over four vectors (the link geometry of `interactions.jl`, the reciprocal sums of `ewald.jl`): it compares their axes pairwise. `eachindex` of four arrays builds its mismatch message from a splatted tuple, and whether inference widens that call to a vararg signature, which `juliac --trim=safe` cannot resolve, depends on which methods are inference roots: `make trim` failed with the boundaries of item 3, with and without the workload, although neither touches these loops.

## Measurements

Cold time and precompile at the flags of the CI test workers (`--check-bounds=yes -O1`), job `h1b_frci_1226190948_4073473`. These rows were measured on a tree that also held the projection of the section below; the projection alone moved none of these columns by more than 0.6 s (the first two rows):

| | precompile | image | `using` | cold, 6 held-out types (sum) | cold, trap / contact |
|---|---|---|---|---|---|
| base | 4.4 s | 6.5 MB | 0.13 s | 37.7 s | 2.7 s / 9.7 s |
| projection, no workload | 4.4 s | 6.5 MB | 0.13 s | 38.3 s | 2.8 s / 9.3 s |
| + setup-only workload | 7.2 s | 8.9 MB | 0.14 s | 32.6 s | 2.1 s / 8.5 s |
| + setup and two systems (adopted) | 26.3 s | 23.4 MB | 0.17 s | 20.6 s | 0.28 s / 0.64 s |
| + setup and 17 systems | 85.8 s | 65.8 MB | 0.21 s | 18.8 s | 0.33 s / 0.66 s |

The held-out types are a trap with a harmonic pair under Chin, a scaled pair under Takahashi-Imada, contact in a box under Chin with multi-try displacements, a tabulated hard core with worm moves, hard rods grand canonical, and Ewald dipoles under Takahashi-Imada. At the default flags of a user session (job `h1b_frdef_1226190947_4073374`) the adopted workload takes 54.5 s of precompile (6.3 s without, 208 s with seventeen systems), the image is 20.5 MB (6.5 MB, 55 MB), `using` takes 0.26 s (0.18 s, 0.37 s), and the held-out sum falls from 80.3 s to 50.6 s (49.6 s with seventeen).

CI with the preference (job `h1c_files_1226221636_188523`, base and branch in one job): the first load of the package with its extensions under `--check-bounds=yes`, which compiles their images, takes 14.6 s beyond a warm load on both, and a load under `-O1 --check-bounds=yes`, the flags of the test workers, reuses that image on both. The five heavy test files (`system/derivative_matrix`, the three `system/coverage_stationarity_*`, `observables/centroid_virial`) at the flags of the workers take 579 CPU seconds of a fresh process each against 628 on the base (the boundaries of item 3: the coverage files are 13 to 18 % cheaper, `derivative_matrix` is unchanged at 267 to 269 s). A test file that ran the workload body in the suite added 13 s in that job; it is not adopted (below), the Juliac job is the check.

Warm runtime at the final source (job `h1c_warm_1226224211_209041`, five rounds alternating, steps per second, median and range of the change per workload; the workspace runs without the workload, so the difference is the boundaries of item 3 and `shared_axis`):

| workload | host | `KernelEx(HostLoop())` |
|---|---|---|
| trap, N = 1 | -0.1 % [-4.0, +0.8] | +1.9 % [-2.4, +3.8] |
| pair, N = 2 | +0.8 % [-0.3, +1.5] | +1.0 % [-1.3, +1.2] |
| contact, N = 8 | +0.2 % [+0.0, +0.4] | -1.0 % [-1.7, +0.1] |
| hard core, N = 16 | -0.1 % [-1.3, +0.9] | +0.2 % [-1.8, +2.5] |
| worm, N = 4 | +5.9 % [+4.4, +6.9] | +3.3 % [+1.0, +3.4] |
| grand canonical contact, N = 4 | -0.1 % [-3.7, +0.9] | -2.2 % [-9.4, +10.7] |
| Takahashi-Imada pair, N = 3 | +0.4 % [-1.8, +2.3] | -0.3 % [-2.6, +11.3] |
| scaled pair, N = 2 | -0.0 % [-0.5, +2.0] | +0.3 % [-0.7, +1.0] |
| event chain, N = 3 | -0.7 % [-1.7, +0.4] | -0.9 % [-9.6, +0.6] |
| hard spheres, N = 8 | +2.0 % [+0.2, +2.2] | -0.3 % [-1.4, +2.4] |
| helium, N = 4 | +1.0 % [+0.6, +3.2] | +1.1 % [-2.0, +1.9] |
| lattice, N = 16, M = 100 | +22.4 % [+19.3, +25.5] | -5.5 % [-8.1, +8.0] |
| contact, N = 2048 | +1.3 % [-4.0, +6.7] | +1.5 % [+0.3, +2.3] |
| helium, N = 1024 | +1.9 % [-0.1, +7.3] | +1.1 % [+1.1, +4.3] |

The chains of the lattice and of the grand canonical contact were the two medians below -2 %, with a spread of up to 18 % between rounds. A second job settles them (job `h1d_alt_1227001621_327455`): three trees (base, branch, and the branch without the boundaries of item 3) as servers pinned to one core and one thread, taking 15 rounds in turn; each run is about 2 s and starts from the same saved state, so every run of every tree draws the same chain segment. Change per round against the base, median and quartiles, and the rounds in which the tree was faster:

| | branch | branch without the boundaries |
|---|---|---|
| lattice, chains | +1.3 % [-2.2, +1.5], 11/15 | +0.3 % [-0.1, +2.9], 11/15 |
| grand canonical contact, chains | +0.5 % [-0.2, +1.1], 10/15 | +0.7 % [-1.2, +3.8], 9/15 |
| lattice, host | +10.6 % [+8.9, +13.7], 15/15 | -7.4 % [-9.3, -6.8], 0/15 |
| grand canonical contact, host | -2.1 % [-3.0, -0.6], 0/15 | -3.1 % [-4.0, -1.4], 1/15 |

The chains are within 2 % on both trees; the earlier medians were the spread of chain segments that differ from run to run. The lattice host loop is faster because the boundaries compile each of its three moves as a function of its own instead of one sweep loop that holds all three: the tree that differs from the branch only by the boundaries is 16.7 % slower in every round, and the chain is bit-identical (golden gate). The grand canonical contact host loop is 2.1 % slower on the branch and 3.1 % without the boundaries, in every round. The other difference of these trees from the base on that path is `shared_axis` in `link_geometry`, whose optimised code for the contact interaction on bead views is shorter than with `eachindex` of four arrays (547 against 575 instructions, the boxed mismatch message gone) with the same 155 vector operations. The same placement effect moves the lattice host loop of the tree without the boundaries, which runs the code of the base there, 7.4 % below the base, so this loss is not attributed to a change of the executed code.

The review measured the grand canonical Coulomb worm under Chin (`chin_ewald_coulomb_worm_N2_M8`) at -4.8 % on the chains (median of 11 rounds, 3 faster, p = 0.23, spread within a round up to 33 %, two rounds overlapping another job; job `rv392warm_1227003817_345385`). The same method as above, base against branch, 15 rounds, one core of twelve slots on a node shared with other jobs, since a node exclusive to the job did not start within 30 minutes (job `h1e_altc_1227013919_436520`):

| | base, steps/s, median [quartiles] | branch | change per round, median [quartiles] | rounds faster, sign test |
|---|---|---|---|---|
| host | 62055 [62028, 62078] | 62319 [62300, 62353] | +0.41 % [+0.38, +0.49] | 15/15, p = 0.0001 |
| chains | 58315 [58274, 58368] | 62164 [62132, 62185] | +6.53 % [+6.47, +6.67] | 15/15, p = 0.0001 |

The spread within a run of three is at most 2.1 %. The branch is not slower on either path; the review's loss was the spread of its runs.

On the feature chain (merged with `general-h2-boundary-compile-cost` at `5302a1bf`, which brings `InteractionSum` and `SystemFacts`), the chain tip against the merged tree, the same method, 9 rounds, twelve slots of a shared node (job `h1f_warm_1227034738_583585`), change per round, median [quartiles], rounds faster, sign test:

| workload | host | `KernelEx(HostLoop())` |
|---|---|---|
| contact, N = 8 | -0.3 % [-3.0, +1.0], 3/9, p = 0.51 | -2.4 % [-5.1, -1.1], 1/9, p = 0.039 |
| helium, N = 4 | +0.6 % [-0.1, +3.8], 6/9, p = 0.51 | +0.8 % [-1.2, +3.3], 6/9, p = 0.51 |
| worm, N = 4 | +6.7 % [+5.9, +9.7], 9/9, p = 0.004 | +4.1 % [+2.8, +7.2], 8/9, p = 0.039 |
| lattice, N = 16, M = 100 | +27.1 % [+25.3, +28.8], 9/9, p = 0.004 | -0.6 % [-1.2, +2.1], 4/9, p = 1.0 |
| sum of contact and tabulated pair, N = 4 | -0.6 % [-1.1, -0.0], 1/9, p = 0.039 | -0.8 % [-2.5, -0.0], 2/9, p = 0.18 |

The chains of the contact system settle in 15 rounds with a third tree, the merged tree without the boundaries of item 3 (job `h1f_con_1227043104_617538`): against the chain tip the merged tree runs them 2.27 % slower [-2.69, -2.13], in none of 15 rounds faster (p = 0.0001), and the tree without the boundaries -0.08 % [-0.24, +0.04] (p = 0.30); its host loop is 0.78 % slower and -0.27 % without them. The boundaries cost the chains of this system 2.2 %, above the 2 % that the package accepts, so the loop of the chains does not cross them (item 3).

Two call sites for the chains were measured against it, on one implementation of the step with the boundary kept for the host entry (job `h1g_con_1227050436_641806`, 15 rounds, three trees and the two variants; the other workloads in job `h1g_oth_1227045317_632103`, 9 rounds). The chain tip and the merged tree repeat the loss: the chains of the contact system run 2.71 % slower [-7.36, -0.67] (3/15, p = 0.035). With `advance!` inlined at the call site of the chains and `step!` kept behind its boundary, they run 3.37 % slower [-4.59, -1.92] (2/15, p = 0.007). With both inlined, the typed loop of the chains holds the same non-inlined calls as on the chain tip (5929 statements against 5949), and they run 2.18 % slower [-3.03, +1.51] (6/15, p = 0.61), 2.69 % faster than the merged tree (12/15, p = 0.035); the host loops are within 0.4 % of the chain tip in all three. The other workloads stay within 2 % of the chain tip or faster under both call sites (the worst, the host loop of the sum, -1.09 % [-4.54, +0.66], p = 0.51). The second call site is adopted; its 15 rounds could not tell its -2.18 % from zero, so it was settled in 31 rounds against the chain tip, with a third tree that is the second call site without `shared_axis` (the four-array `eachindex` restored), the only other change of this decision on that path (job `h1h_con_1227055340_719283`; each run the median of five of about 2 s, to lower the spread between runs, which stayed at 6 to 23 % on that node). The chains of the contact system run 1.65 % faster than on the chain tip [+0.23, +4.32] (24/31, p = 0.003), its host loop -0.89 % [-3.76, +1.57] (13/31, p = 0.47). Without `shared_axis` the chains are 0.91 % slower than with it [-2.34, -0.06] (7/31, p = 0.003) and +0.31 % against the chain tip (p = 0.72), so `shared_axis` costs nothing on this path. The precompile time, the image and the first trap and contact runs are unchanged by either call site (job `h1g_cold_1227045454_633652`: 28.7 to 30.3 s, 23.0 MB, 0.032 to 0.037 s and 0.141 to 0.162 s with the workload, 4.7 to 5.3 s and 10.1 to 11.3 s without, for all three trees).

## Why two systems and not more or none

The cold time of a held-out type is set by what the workload shares with it, not by how many types it holds: two systems give 90 % of the saving of seventeen at 31 % of the precompile time and 36 % of the image. In CI the package is precompiled under `--check-bounds=yes` for a run of the suite (the `-O1` workers reuse that image) and under the default flags in every gate job and for the workers that compile PoCL kernels, and any change of `src` invalidates them all; with the workload on, it cost 58 s per suite run on the cluster node (job `h1b_frcb_1226192750_4104642`) and 48 s per default-flag image (job `h1b_frdef_1226190947_4073374`). The preference of item 2 removes that cost from the suite and the gates; the Juliac job pays it once per run as its check of the workload. In an environment that adds the package, the reviewer measured 45.6 s of precompile, a 21.7 MB image, and the first call of a trap in 0.031 s against 5.92 s without the workload (job `rv392prefs_1227003818_345586`). A user pays the precompile once per install and the cold time in every session.

PrecompileTools is the one new dependency. It is a macro package with no dependencies of its own beyond Preferences; its cost is the workload it runs, measured above. The workload is a precompile-time body that no entry point reaches, so it adds nothing to a trimmed binary.

## Considered and not adopted

- **A `Neighbourhood` projection of the System** for the pair-pruning queries, the bounds and the cell upkeep, built on the stack from the arrays of a system, so that this code compiles once per storage rather than once per system type. It lowered the marginal cold cost of a second type that differs from a first in one axis (contact under Takahashi-Imada after the primitive action 4.70 s to 3.72 s, a pair without the trap after the pair in the trap 2.61 s to 1.85 s, CPU, CI flags, job `h1b_frci_1226190948_4073473`), and the five heavy test files took 515.8 and 527.7 CPU seconds in its two rounds against 591.7 and 593.0 for the base (job `h1b_filesA_1226190949_4073562`). It cost warm runtime on the chains of a batch, whose arrays are views: as written, the moves of the small pair systems ran 5 to 12 % slower on `KernelEx(HostLoop())`, and 4 to 5 % with every per-step entry point inlined (Takahashi-Imada pair, scaled pair, hard spheres; the one completed round of job `h1c_bis_1226213915_131466`, cancelled before its second); with the partner queries inlined as well, the host path was within about 2 % and the chains still lost 2.3 to 5.2 %, and 3.2 to 7.0 % with `mark_within!` inlined too (medians of three rounds, job `h1c_iso_1226211411_81955`). No remaining non-inlined call receives the projection on the scan path and the steps allocate nothing, so the loss is not the materialisation of the struct per call. The host path and the chains run the same `sweep!`, so the projection cannot be confined to the host path without a second implementation. It is reverted; #397 holds the measurements and the conditions for adopting it, and #393 (the pair kernels), #394 (the derivative estimators) and #395 (the Lévy bridge and the chain gathering) build on it.
- **A sum of interactions in the workload** (`InteractionSum` of a contact propagator and a tabulated pair potential, on the tree merged with `InteractionSum` and `SystemFacts`; desktop, one process per number, an environment that develops the package). The workload as adopted precompiles in 12.3 s into an 18.3 MB image there, and the first trap and contact runs take 0.027 s and 0.111 s against 2.62 s and 5.47 s without it. With the sum added: 14.0 s and 22.4 MB. A sum of another type, two harmonic pair potentials under Takahashi-Imada, takes 3.22 s against 3.26 s; only a sum of the same type gains (5.6 s to 1.06 s). The sum shares little with sums of other terms, so it is not adopted.
- **The workload of 17 systems** (three actions, eight interactions, worm moves canonical and grand canonical, replicas). It saves 1.8 s more over six held-out types for 60 s more precompile per flag set and 42 MB more image.
- **No workload.** The cold time of the first system type of a session is the cost a user meets; only a workload lowers it.
- **The workload on in CI.** It costs more precompile per run than the suite saves in cold time, and the Juliac job already checks it.
- **A test file that runs the workload body in the suite.** It cost 13 to 24 s per test run and duplicated the check of the Juliac job.
- **A workload that mirrors the test matrix.** It would tie the package to its tests and multiply the precompile by the number of types.
- **`@nospecialize` of the system in cold code.** An abstract `System` makes every field access dynamic in code that is hot at large N.
- **A sysimage or an `__init__` warm-up.** A sysimage is a deployment choice of the user, and an `__init__` warm-up moves the cost from the precompile to every `using`.

## Consequences

Chains are bit-identical (the golden gate passes unchanged): the boundaries, `shared_axis` and the workload move no arithmetic and no random draw. A user session meets the cold time of the table above. The workspace and the CI jobs that run in it (the suite, the gates, the benchmarks) and the TrimTrace job meet the cold time and the precompile time of the base; the Juliac job and the environments outside the workspace pay the precompile of the workload. A change that breaks the workload fails the Juliac job, not the precompile of the workspace. The cold cost per additional system type is unchanged by this decision; lowering it is the work of #397.

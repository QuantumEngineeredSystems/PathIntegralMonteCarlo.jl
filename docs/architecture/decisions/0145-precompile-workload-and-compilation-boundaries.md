# 0145: The Neighbourhood projection, a small precompile workload and compilation boundaries in the driver

Status: accepted

## Context

The four timings of the package, in the order of their priority, are the warm runtime, the cold runtime of the first call (TTFX), the load time of `using` and the precompile time. Potential, interaction, action and ensemble are type parameters of `System`, as the design rules require, so a fresh session compiles everything that a run touches once for every distinct system type. The test suite pays this once per type and file in a fresh worker, so compilation is most of the time of a file.

Every method that takes `s::System` is compiled per system type, whether its body depends on the potential, the interaction, the action and the ensemble or not. The pair-pruning queries of `pruning.jl` and the upkeep of the worldline bounds and the cell list in `system.jl` read only the geometry, the worldline storage, the cell list, the query buffers and the range of the interaction; for a second system type that differs from the first in the action only, they were about 1 s of the 4 to 6 s of inference (`SnoopCompile.@snoop_inference`, desktop).

All numbers below are from one cluster node per job, Julia 1.13.5, `JULIA_CPU_TARGET` with three targets (like the two of the CI job, the precompile time scales with their number). "Cold" is the CPU time from the construction of a system to its first estimates in a fresh process (`thermalise!` and `measure!` of a few steps, `estimate` of three to four observables).

## Decision

1. **`Neighbourhood`** (`src/system.jl`) is the part of a system that the neighbour queries and the cell upkeep read and write: `dim`, `M`, `L`, `λ`, the range of the interaction and whether it is pruned, and the arrays `r`, `radius`, `next`, `prev`, the particle count, the workspace and the cell list. It owns nothing; `neighbourhood(s)` builds it on the stack from the arrays of `s`. Its type depends on the storage alone, so `mark_near!`, `mark_within!`, the partner queries of `Permute` and `Swap`, `fold_neighbor_cells`, `refresh_bounds!`, `rebuild_cells!`, `refit_cells!` and the rest of the cell upkeep compile once per storage type and are shared by every system of that storage. The system-level predicates (`pruned`, `cells_active`, `centre_slice`, `chain_bead`, `free_log_propagator`) are defined on the projection and read through it. Kernels that depend on the action, the potential or the interaction keep taking the whole system and stay fully specialised. A call that is not inlined builds the projection on the stack, one store per field, which a step of a one-particle system or of a chain of views measurably pays; the per-step and per-write entry points (`refit_cells!`, `refresh_bounds!`, `mark_near!`, the predicates) are therefore inlined, and the projection is built only where a query does work proportional to N.
2. **`shared_axis`** (`src/geometry.jl`) is the index range of the loops over four vectors (the link geometry of `interactions.jl`, the reciprocal sums of `ewald.jl`): it compares their axes pairwise. `eachindex` of four arrays builds its mismatch message from a splatted tuple, and whether inference widens that call to a vararg signature, which `juliac --trim=safe` cannot resolve, depends on which methods are inference roots: `make trim` failed on a tree with the boundaries of item 3 and without the projection, and on one with the projection and without the boundaries, although neither touches these loops; it passes on `fix-351-event-chain`, which has neither.
3. **`step!` is a compilation boundary per move** (`@noinline`, `src/run.jl`) and **`sweep!` takes one step through `advance!`**, also `@noinline`: the compiled step of a move is shared by every tuple that holds it and by `thermalise!`, its probe and `measure!`.
4. **A small precompile workload** (`src/precompile.jl`, PrecompileTools): the interaction tables (pair-potential matrix squaring, Lieb-Liniger, hard rods, inverse square), the Coulomb and dipolar Ewald setups, and two canonical systems from construction to the estimates (a harmonic trap, a trap with a contact interaction) with `canonical_moves` and four or five observables. The two systems put the code that every system of the same storage shares (the `Neighbourhood` code above, the driver, the accumulators and estimates, the quadrature) into the package image, so a system type outside the workload gains as well.

## Measurements

At the flags of the CI test workers (`--check-bounds=yes -O1`), job `h1b_frci_1226190948_4073473`; base is `fix-351-event-chain` (430c16e9):

| | precompile | image | `using` | cold, 6 held-out types (sum) | cold, trap / contact |
|---|---|---|---|---|---|
| base | 4.4 s | 6.5 MB | 0.13 s | 37.7 s | 2.7 s / 9.7 s |
| projection, no workload | 4.4 s | 6.5 MB | 0.13 s | 38.3 s | 2.8 s / 9.3 s |
| + setup-only workload | 7.2 s | 8.9 MB | 0.14 s | 32.6 s | 2.1 s / 8.5 s |
| + setup and two systems (adopted) | 26.3 s | 23.4 MB | 0.17 s | 20.6 s | 0.28 s / 0.64 s |
| + setup and 17 systems | 85.8 s | 65.8 MB | 0.21 s | 18.8 s | 0.33 s / 0.66 s |

The held-out types are a trap with a harmonic pair under Chin, a scaled pair under Takahashi-Imada, contact in a box under Chin with multi-try displacements, a tabulated hard core with worm moves, hard rods grand canonical, and Ewald dipoles under Takahashi-Imada. The marginal cost of a second type that differs from a first in one axis, in the same process, falls with the projection alone: contact under Takahashi-Imada after contact under the primitive action 4.7 s to 3.7 s, a pair without the trap after the pair in the trap 2.6 s to 1.9 s.

At the default flags (job `h1b_frdef_1226190947_4073374`) the adopted workload takes FILL s of precompile (6.3 s without), the image FILL MB, `using` 0.26 s (0.18 s without), and the held-out sum falls from FILL s to FILL s.

Warm runtime (job FILL, base and branch alternating, three rounds): FILL.

The five heavy test files at the CI flags (job FILL): FILL.

## Why two systems and not more or none

The cold time of a held-out type is set by what the workload shares with it, not by how many types it holds: two systems give 92 % of the saving of seventeen at 31 % of the precompile time and 36 % of the image. In CI the package is precompiled under three flag sets per run (the default flags of the build step, `--check-bounds=yes` of `Pkg.test`, and `-O1` of the workers), and any change of `src` invalidates all three, so the workload is paid FILL s per run; the test files save FILL. A user pays the precompile once per install and the cold time in every session.

PrecompileTools is the one new dependency. It is a macro package with no dependencies of its own beyond Preferences; its cost is the workload it runs, measured above (load time 0.13 s to 0.17 s at the worker flags, image 6.5 MB to 23.4 MB). The workload is a precompile-time body that no entry point reaches, so it adds nothing to a trimmed binary: FILL.

## Considered and not adopted

- **The workload of 17 systems** (three actions, eight interactions, worm moves canonical and grand canonical, replicas). It saves 1.8 s more over six held-out types for 60 s more precompile per flag set and 42 MB more image.
- **No workload.** The projection alone does not lower the cold time of the first system type of a session, because that type pays the shared code once; only the marginal type gains.
- **A workload that mirrors the test matrix.** It would tie the package to its tests and multiply the precompile by the number of types.
- **`@nospecialize` of the system in cold code.** An abstract `System` makes every field access dynamic in code that is hot at large N; the type-free part is factored by projection, not by erasure.
- **A second projection for the pair kernels** (`displace_pair_*`, `pair_sum_trial!`, `cached_pair_sum`, `exchange_tails!`, `commit_*pairs!`, `link_action`): they depend on the interaction but not on the action, potential or ensemble, and are about a quarter of the inference of a second type that differs in the action. They read `pair_link`, `link_present` and `successor` through the system, so the projection would reach into most of `moves.jl`; it is left for a change of its own.
- **A sysimage or an `__init__` warm-up.** A sysimage is a deployment choice of the user, and an `__init__` warm-up moves the cost from the precompile to every `using`.

## Consequences

Chains are bit-identical (the golden gate passes unchanged): the projection and the boundaries move no arithmetic and no random draw. A function that reads only storage takes a `Neighbourhood`; a new query or upkeep routine is written on it, not on `System`.

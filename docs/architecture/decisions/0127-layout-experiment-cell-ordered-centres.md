# 0127: The memory-layout experiment of ADR 0121 (decision 5): cell-ordered centre beads, not a reordered worldline store

Status: proposed (draft, from an experiment outside `src/`)

## Context

ADR 0121 decision 5 asked how much of the remaining cost per attempt is memory layout and which layout removes it, before any refactor. After #309 the per-attempt cost still grows with N although the work per attempt is constant, and ADR 0121 attributed this to cache misses: worldlines are stored in label order (`r[d, j, label]`), so the neighbours of a particle are scattered over the whole state. Two experiments are not repeated here (dropping the 25 % rule, scaling the cell width).

## Method

Everything is benchmark-side (`benchmark/layout_experiment*.jl`, `layout_experiment_run.sh`); `src/` is untouched. One thermalised system per workload and N of `benchmark/large_n.jl` is saved with `write_state`; the near-list queries (`mark_within!`, per move) and the partner queries of `Permute` (`collect_partner_candidates!`) that the production moves issue are recorded on it, and replayed against each prototype on the same configuration. Each prototype is checked against production before it is timed: the near lists are identical and ascending, the partner sets are identical (the partner order differs, see Consequences). Timings are microseconds per call, median of 7 repeats of 3000 queries; the spread (min to max) is a median of 1.5 % and is below 3 % except for the oracle rows of a few tenths of a microsecond. One core of an AMD Ryzen (Zen3, 512 KiB L2, 32 MiB L3), Julia 1.13.5, one thread. `perf` is not installed, so there are no hardware counters; cache pressure is emulated instead by reading 768 KiB or 4 MiB between calls (the time of that read is measured and subtracted).

Layouts of the positions: **P** production; **C** slice-major `r[d, label, j]`; **B** worldline-major in cell order `r[d, j, slot]`; **E** slice-major in cell order `r[d, slot, j]`. Candidate **A**: a compact copy of the centre bead, radius and label of every worldline sorted by cell (the cell index and width of `CellList`), so that the cells of one x-row are one contiguous range of slots. **A1** is the counting-sorted array (a rebuild is O(N)); **A2** is the maintainable variant, a fixed number of slots per cell with a count, a swap-remove and append when a centre changes cell, and a live patch of the coordinates. Candidate D: the Verlet list over worldline centres is not built, because a list of radius R + range + max radius around a centre has the same members as the cell box (measured below: 7 to 14 times the kept list for He-4), so it cannot beat A on candidates; the per-cell radius bound and an oracle are measured as candidate counts and a lower bound instead. The state of the contact gas has `Displace` fixed at step 6.5 after 40 sweeps (see Findings), the He-4 states are thermalised for 6 to 10 sweeps with the tuned steps.

## Measured

### Near-list query, µs per call (speedup against production)

Production, then A1 with an insertion sort, A1 with a bitmap order, A2 with an insertion sort and A2 with a bitmap order. B and E read the same centre arrays as A1 (E: a slab of its own array), so their query equals A1. "Reach" is the cell box of `mark_within!`.

| workload | N | move | production | A1 insertion | A1 bitmap | A2 insertion | A2 bitmap |
|---|---:|---|---:|---|---|---|---|
| contact | 1024 | Reshape | 2.84 | 0.481 (5.90×) | 0.451 (6.29×) | 0.936 (3.03×) | 0.905 (3.13×) |
| | | Displace | 7.28 | 1.97 (3.69×) | 0.967 (7.53×) | 2.88 (2.53×) | 2.05 (3.56×) |
| contact | 8192 | Reshape | 3.74 | 0.559 (6.69×) | 0.589 (6.36×) | 1.32 (2.83×) | 1.35 (2.76×) |
| | | Displace | 8.62 | 1.83 (4.70×) | 1.29 (6.67×) | 3.43 (2.51×) | 2.7 (3.20×) |
| He-4 | 1024 | Reshape | 4.99 | 3.86 (1.29×) | 3.86 (1.29×) | 3.88 (1.29×) | 3.88 (1.29×) |
| | | Displace | 6.13 | 3.91 (1.57×) | 3.92 (1.56×) | 3.97 (1.54×) | 3.97 (1.54×) |
| He-4 | 8192 | Reshape | 19.8 | 4.73 (4.20×) | 4.44 (4.47×) | 7.86 (2.53×) | 7.55 (2.63×) |
| | | Displace | 27.9 | 8.34 (3.35×) | 6.54 (4.27×) | 13.3 (2.09×) | 11.5 (2.44×) |
| | | Permute | 31.7 | 9.98 (3.18×) | 7.87 (4.02×) | 15.8 (2.00×) | 13.7 (2.31×) |

The cell box is invalid at He-4 N = 1024 (ncells = 7, reach 3 to 4), so production and the prototypes fall back to a scan there; the 1.3 to 1.6× is a contiguous compact scan against a strided one. Slice-major scan (C) is 0.2 to 0.4× at contact N = 8192 and 0.9 to 1.5× for He-4. Forcing the cell path in production (no 25 % rule) is 0.8 to 1.0× at He-4 N = 8192, as ADR 0122 found.

### Partner query of `Permute`, µs per call

| workload | N | production | C slice scan | A gather (P storage) | A2 (P storage) | B | E |
|---|---:|---|---|---|---|---|---|
| contact | 1024 | 4.34 | 1.78 (2.43×) | 1.23 (3.52×) | 1.6 (2.71×) | 1.18 (3.67×) | 1.06 (4.08×) |
| contact | 8192 | 5.16 | 8.31 (0.62×) | 1.47 (3.52×) | 2.19 (2.36×) | 1.39 (3.71×) | 1.26 (4.10×) |
| He-4 | 1024 | 3.39 | 2.49 (1.36×) | 3.04 (1.12×) | 3.04 (1.11×) | 3.04 (1.11×) | 3.04 (1.11×) |
| He-4 | 8192 | 19.5 | 10.7 (1.82×) | 6.74 (2.90×) | 9.15 (2.13×) | 5.13 (3.80×) | 3.98 (4.91×) |

### Slice pass (link geometry of a window against the near list), µs, speedup against P

Columns: P, C, B, E. The pass includes the label to slot map for B and E.

| workload | N | window | P | C | B | E |
|---|---:|---|---:|---|---|---|
| contact | 8192 | Reshape, 19 links | 1.18 | 1.7 (0.69×) | 1.21 (0.98×) | 1.5 (0.79×) |
| contact | 8192 | Displace, 19 links | 4.49 | 5.42 (0.83×) | 4.24 (1.06×) | 4.57 (0.98×) |
| He-4 | 8192 | Reshape, 7 links | 3.83 | 4.82 (0.79×) | 3.64 (1.05×) | 3.8 (1.01×) |
| He-4 | 8192 | Displace, 63 links | 58.1 | 82.2 (0.71×) | 55.7 (1.04×) | 59.8 (0.97×) |
| He-4 | 8192 | Permute, 16 links | 16.8 | 21.2 (0.79×) | 16.4 (1.02×) | 16.8 (1.00×) |

No storage order helps the pass by more than 6 %; slice-major is slower.

### One attempt (near query and window pass), µs per attempt, speedup against production

Columns: production, A1, A2, B, E, C.

| workload | N | move | production | A1 | A2 | B | E | C |
|---|---:|---|---:|---|---|---|---|---|
| contact | 1024 | Reshape | 4.07 | 1.71 (2.38×) | 2.28 (1.79×) | 1.72 (2.36×) | 1.83 (2.22×) | 4 (1.02×) |
| | | Displace | 11.7 | 6.4 (1.83×) | 7.46 (1.57×) | 6.28 (1.87×) | 6.4 (1.83×) | 7.22 (1.62×) |
| contact | 8192 | Reshape | 5.1 | 1.89 (2.69×) | 2.69 (1.90×) | 1.93 (2.64×) | 2.23 (2.29×) | 21.9 (0.23×) |
| | | Displace | 13.5 | 6.59 (2.04×) | 8.12 (1.66×) | 6.25 (2.16×) | 6.53 (2.06×) | 26.5 (0.51×) |
| He-4 | 1024 | Reshape | 9.56 | 8.41 (1.14×) | 8.42 (1.14×) | 8.25 (1.16×) | 8.23 (1.16×) | 7.29 (1.31×) |
| | | Displace | 60.4 | 58.5 (1.03×) | 58.2 (1.04×) | 56.6 (1.07×) | 58.5 (1.03×) | 57.4 (1.05×) |
| He-4 | 8192 | Reshape | 25.5 | 9.74 (2.62×) | 12.1 (2.11×) | 8.63 (2.96×) | 8.76 (2.92×) | 27 (0.95×) |
| | | Displace | 92.1 | 66.7 (1.38×) | 71.7 (1.28×) | 64.9 (1.42×) | 69.3 (1.33×) | 104 (0.88×) |
| | | Permute | 53.3 | 28.2 (1.89×) | 34.4 (1.55×) | 27.1 (1.97×) | 27.2 (1.96×) | 43.7 (1.22×) |

### Estimated effect on the sweep

The sweep of this CPU is measured once per N (one sweep of `canonical_moves`: 21 N attempts for contact, 65 N for He-4). The replayed kernels (the near query and window pass of every recorded query of a Displace, Reshape and Permute attempt, plus the partner query of every Permute attempt, at the recorded number of queries per attempt) are 34 to 60 % of that time; the rest (bridge sampling, pair-table interpolation, RNG, bookkeeping) is not layout-sensitive and is not modelled. New sweep = measured sweep minus (production kernels minus candidate kernels). This is an estimate from kernels, not a measurement of a sampler. "Ideal query" replaces the A1 near query by the cost of evaluating only the kept list (an oracle), the bound on any better neighbourhood.

| workload | N | sweep (s) | kernels' share | A1 | A2 | B | E | A1 with ideal query |
|---|---:|---:|---:|---|---|---|---|---|
| contact | 256 | 0.0587 | 34 % | 0.0565 (1.04×) | 0.0595 (0.99×) | 0.0565 (1.04×) | 0.0563 (1.04×) | 0.0531 (1.11×) |
| contact | 1024 | 0.299 | 51 % | 0.21 (1.42×) | 0.226 (1.32×) | 0.209 (1.43×) | 0.21 (1.43×) | 0.196 (1.53×) |
| contact | 2048 | 0.601 | 53 % | 0.408 (1.47×) | 0.452 (1.33×) | 0.406 (1.48×) | 0.41 (1.46×) | 0.382 (1.58×) |
| contact | 4096 | 1.27 | 53 % | 0.86 (1.48×) | 0.949 (1.34×) | 0.855 (1.49×) | 0.867 (1.47×) | 0.799 (1.59×) |
| contact | 8192 | 2.45 | 57 % | 1.58 (1.55×) | 1.77 (1.38×) | 1.56 (1.57×) | 1.59 (1.54×) | 1.47 (1.67×) |
| He-4 | 1024 | 1.81 | 35 % | 1.76 (1.03×) | 1.76 (1.03×) | 1.76 (1.03×) | 1.73 (1.05×) | 1.63 (1.11×) |
| He-4 | 2048 | 4.38 | 43 % | 4.01 (1.09×) | 4.32 (1.01×) | 3.9 (1.12×) | 3.86 (1.13×) | 3.66 (1.20×) |
| He-4 | 4096 | 11 | 52 % | 8.54 (1.29×) | 9.3 (1.19×) | 8.37 (1.32×) | 8.24 (1.34×) | 7.69 (1.43×) |
| He-4 | 8192 | 25.9 | 60 % | 17.1 (1.52×) | 18.6 (1.39×) | 16.3 (1.59×) | 16.1 (1.61×) | 15.4 (1.68×) |

Slope of the sweep time (exponent of N) between two sizes, measured and estimated for each candidate:

| workload | range | measured | A1 | A2 | B | E | ideal |
|---|---|---:|---:|---:|---:|---:|---:|
| contact | 256 to 8192 | 1.08 | 0.96 | 0.98 | 0.96 | 0.96 | 0.96 |
| contact | 1024 to 8192 | 1.01 | 0.97 | 0.99 | 0.97 | 0.97 | 0.97 |
| contact | 2048 to 8192 | 1.01 | 0.97 | 0.99 | 0.97 | 0.98 | 0.97 |
| contact | 4096 to 8192 | 0.94 | 0.87 | 0.90 | 0.87 | 0.87 | 0.88 |
| He-4 | 1024 to 8192 | 1.28 | 1.09 | 1.13 | 1.07 | 1.07 | 1.08 |
| He-4 | 2048 to 8192 | 1.28 | 1.05 | 1.05 | 1.03 | 1.03 | 1.04 |
| He-4 | 4096 to 8192 | 1.23 | 1.00 | 1.00 | 0.96 | 0.97 | 1.01 |

### Maintenance of each candidate, µs per call (hot cache)

| operation | contact N = 8192 | He-4 N = 8192 |
|---|---:|---:|
| A1: rebuild the compact arrays (counting sort of all centres) | 40 | 33 |
| B: reorder all worldlines by cell (periodic) | 247 | 552 |
| E: reorder and transpose all worldlines (periodic) | 243 | 1583 |
| A2: patch the live centre bead and radius of one worldline | 0.008 | 0.008 |
| A2: move a worldline to a neighbouring cell (swap-remove, append) | 0.039 | 0.025 |
| shift one whole worldline, P | 0.025 | 0.078 |
| shift one whole worldline, C or E (M cache lines) | 0.108 | 0.614 |
| commit a window of 8 to 20 beads, P against C or E | 0.019 against 0.042 | 0.020 against 0.018 |

How far centres leave their cell (`layout_experiment_drift.jl`, fraction of worldlines outside the cell they had, largest excursion beyond the cell boundary): He-4 N = 8192, after N attempts 0.43 % and 0.22 cell widths, after a sweep 15 % and 0.8; contact N = 8192, after N attempts 20 % and 5.9 cell widths. A re-sort every so many attempts with a skin (A1 with stale membership and live coordinates) is therefore possible for He-4 and impossible for the contact gas, whose `Displace` step is several cells.

## Findings

1. **The cost is the traversal, not the storage order.** A candidate of production costs 41 ns (contact `Reshape`, 68 visited, N = 1024) to 48 ns (78 visited, N = 8192): a head lookup, a pointer chase and two strided reads (`r[1, jc, q]`, `radius[q]`) that each land on a different cache line. The same candidate costs 7 ns in A1 and does not grow with N (0.48 µs for 68, 0.56 µs for 78). The growth of production with N at fixed work is 17 % per candidate over 1024 to 8192 on this core, so at most about 8 % of the sweep (the queries are about half of it) is cache growth here.
2. **Storage order beyond A does not pay.** B and E against A1: 0 to 1 % of the sweep for the contact gas and 5 to 6 % for He-4 at N = 8192 (1.59 and 1.61× against 1.52×); the slice pass is unchanged (0.97 to 1.06×) and the slice-major array C is slower for every gather (0.7 to 0.9×) and for the contact scan (0.2 to 0.5× at N = 8192). Under 768 KiB and 4 MiB of cache pollution between calls the speedups of A and of B and E stay within 20 % of the hot ones, so the ranking does not depend on cache state on this core. The one place where E wins clearly is the partner query of He-4 (4.9× against 2.9× for A1), because the bead on one slice of a cell run is contiguous.
3. **The maintainable form costs 9 to 12 % of the sweep against A1.** A2 reads each cell through its count (a loop per cell) instead of a contiguous x-run; its near query is 1.6 to 2.4 times A1's and its sweep 1.39× (He-4 N = 8192) and 1.38× (contact) against 1.52× and 1.55× for A1. The sentinel scan of whole x-runs (an empty slot has radius minus infinity) is slower than production at 8 slots per cell and 0.5 particles per cell (2.8 µs against 2.84 µs, contact N = 1024).
4. **Padding.** At He-4 N = 8192 a cell box visits 1612 (`Displace`), 1025 (`Reshape`) and 1933 (`Permute`) worldlines for 147, 72 and 159 kept, because every query is padded by the largest radius (7.1 Å against a mean of 3.0 Å). A per-cell bound on the radius cuts the visited ones to 384, 231 and 408. The oracle that evaluates only the kept list is the bound on any neighbourhood: replacing the A1 query by it takes the estimated sweep from 17.1 to 15.4 s (10 %), because the slice pass, not the query, is then most of the attempt (He-4 `Displace`: 58 of 66 µs).
5. **The `Displace` step of the contact gas is a source of apparent growth.** The acceptance rule keeps changing the step between thermalisation calls: 5 to 9 over 120 sweeps at N = 1024, 18.5 in a state thermalised for 10 sweeps at N = 8192 and 6.0 after 30. A `Displace` query reach grows with it (mean R 16 against 8), and the sweep of the same system was 5.1 s with the first state and 2.3 s with the second. With the step fixed at 6.5 for every N the contact sweep scales as N^1.08 from 256 to 8192 on this core, already inside ADR 0121's criterion, and the ADR 0121 contact table (in particular `Displace` at N = 8192, 477 µs against 156 at N = 2048 and 349 at 4096) is to be read with this scatter in mind.

## Decision proposed

1. **Replace the linked list of `CellList` by cell-ordered slot arrays (A2) and delete the linked list.** Per cell a fixed number of slots (the largest occupancy plus a margin, a multiple of 4; 8 for the contact gas, 12 for He-4) holds the centre bead (as `Float64` coordinates in separate arrays), the radius and the label; a count per cell and a slot position per label complete it. The near query and the partner query read each x-run of cells through the counts. Updates: the coordinates and the radius are patched in place on every accepted write of a centre bead, a worldline that changes cell is swap-removed and appended (O(1), as `cell_update!` is now), and an overflow of a cell rebuilds with more slots. The near list stays in ascending label order (insertion sort for short lists, the bitmap order for kept lists of about 100 entries or more; both are bit-identical to production), so the Reshape and Displace chains stay bit-identical. Expected on this core, from the kernels: sweep 1.38 to 1.39× at N = 8192 (He-4 25.9 to 18.6 s, contact 2.45 to 1.77 s).
2. **Keep the worldline store (`r[d, j, label]`).** B, C and E are not adopted.
3. **State the criterion of ADR 0121 by what is reachable.** The contact gas is at slope 1.08 (256 to 8192) before and about 0.98 after, with the step fixed. For He-4 the sweep slope 1024 to 8192 goes from 1.28 to 1.13 (A2) and 2048 to 8192 from 1.28 to 1.05; N = 256 is not measurable for He-4 (the cell list is inactive below ncells = 4), so the criterion "at most 1.1 from 256 to 8192" is to be restated as at most 1.1 from 2048 to 8192 and at most 1.15 from 1024 to 8192, to be measured on the production implementation on the cluster.

## Not adopted

- **B, worldlines stored in cell order with a label indirection**: 0 to 6 % of the sweep beyond A1, needs a label to slot map at about 360 sites that read `s.r` (311 in `src/`, 55 in `ext/`), a periodic reorder (0.25 to 0.55 ms) and a second index for `pot`.
- **C, slice-major storage**: slower for every gather, 8 times the cache lines for a whole-worldline write (He-4 `Displace`).
- **E, slice-major in cell order**: the best partner query and a sweep within 1 % of B, for the cost of B and of C together (a reorder and transpose of 1.6 ms at He-4 N = 8192).
- **A1 with a stale membership and a skin**: 9 to 12 % faster than A2 and viable for He-4 only (see the drift above); two structures for two workloads break the one-canonical-implementation rule. To be reconsidered if the production sweep at He-4 shows the A2 query as the largest remaining term.
- **A Verlet list over worldline centres**: its candidate set equals the cell box (7 to 14 times the kept list for He-4).
- **The sentinel scan of whole x-runs**: slower than production for sparse cells.

## Consequences

- `src/`: `CellList` loses `head`, `prev`, `next` and gains the slot arrays; `cell_insert!`, `cell_remove!`, `cell_update!`, `cell_relabel_last!`, `visit_cell!`, `visit_pair_cell!`, `visit_partner_cell!` and `check_cells_invariants` are rewritten, every other caller is unchanged.
- **Partner order and golden records.** The partners of `Permute` and `Swap` that production collects through the cells come in linked-list order (last inserted first), those found by the slice scan in ascending order. A2 yields slot order, so the order of the cell path changes (it equals production's in 54 of 600 queries for contact and in 0 of 600 for He-4 N = 8192, and in 600 of 600 where production scans). `draw_categorical` reads the list in order, so the chains that use the cell path for partners change and their recorded references are re-recorded, stated in the commit; sorting the partners ascending would keep them but costs a sort per query. Near lists need no change.
- **Grand canonical** (`insert_worldline!`, `remove_worldline!`, `relabel_last!`): an insert appends to its cell, a remove and a relabel swap-remove and fix the slot position of the moved label; the same O(1) work as the present list.
- **State I/O and tempering swaps**: `read_state!` already recomputes derived caches and gains the rebuild of the slot arrays (40 µs at N = 8192). A tempering swap of configurations rebuilds both.
- **Batches (`Chains`, `ChainLast`, `ChainFirst`)**: the new arrays are per chain, so `batched(cl::CellList, ...)` and `chain_view(cl::CellList, ...)` of `src/chains.jl` gain them, with the chain index in the layout of the batch (a view of one contiguous block for `ChainLast`, a strided view for `ChainFirst`, which the near query would read through strided access and which is not measured here). A fixed number of slots per cell is what a device batch needs (no allocation), and a chain overflow must raise a flag the executor can read, since a kernel cannot rebuild.
- **Checkerboard executor**: it calls `refresh_bounds_and_cells!` once per sweep and does not maintain the list per move, so only that rebuild changes; its own cell binning of beads is independent. Layouts B and E would instead touch its 30 or so `r[d, j, p]` bead reads and writes.
- **KernelAbstractions workgroup kernels** call `mark_within!` and `collect_partner_candidates!` on lane 1; they inherit the new queries unchanged.
- Nothing in `src/` changes with this ADR.

## Limits of the experiment

- Zen3 (512 KiB L2, 32 MiB L3) is not the cluster's Haswell (256 KiB L2, 30 MiB L3 shared by 12 cores with other jobs); layout effects that depend on cache size are the open question, hence the cluster run below. The cache pollution of 768 KiB and 4 MiB is an emulation, not a hardware count; `perf` is not installed.
- Queries are replayed on a frozen configuration, not inside the moves, so the sweep numbers are modelled (the kernels explain 34 to 60 % of the sweep).
- He-4 states are thermalised for 6 to 10 sweeps; the contact states for 40 with the `Displace` step fixed at 6.5.
- The sweep is timed once per N; the spread between repeats is for the kernels only.
- Not built: A1 with a skin, the per-cell radius bound as a timed kernel, `ChainFirst` access.

## Reproducing

```
# one workload and N (state, queries, three cache-pollution runs), under benchmark/
STEP=6.5 benchmark/layout_experiment_run.sh contact 8192 $OUT 40 0 768 4096     # STEP only for the contact gas
benchmark/layout_experiment_run.sh helium 8192 $OUT 8 0 768 4096
julia --project=benchmark benchmark/layout_experiment_drift.jl helium 8192 $OUT/helium_8192.state
```

On the cluster: one job per workload and N, `qsub -q scc -pe smp 2 -l cputype=haswell`, `JULIA_NUM_THREADS=1`, `JULIA_CPU_TARGET="generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1)"`, a clone of branch `q1-layout-experiment` with `Manifest.toml` copied from the development machine, the command above as the job body (N = 1024 and 8192 for both workloads; add 2048 and 4096 for the slopes).

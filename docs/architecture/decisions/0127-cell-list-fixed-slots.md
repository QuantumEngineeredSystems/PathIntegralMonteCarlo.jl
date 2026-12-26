# 0127: The cell list holds fixed slots per cell, not a linked list

Date: 2026-12-23
Status: Accepted
Related: #325, #326, ADR 0096, ADR 0100, ADR 0121, ADR 0122, ADR 0123

## Context

After ADR 0122 and ADR 0123 the cost per attempt at large N is the traversal of the linked cell
list of ADR 0096 (`head`, `next`, `prev`): a head lookup, a pointer chase and two strided reads
(`r[1, jc, q]`, `radius[q]`) per candidate, each on another cache line. A layout experiment
(branch `q1-layout-experiment`, one Zen 3 core, the real queries of `Reshape`, `Displace` and
`Permute` replayed on thermalised states at N = 8192) measured 41 to 48 ns per candidate for the
linked list against 7 ns for the centre bead, bound and label of the same worldlines stored
contiguously by cell, independent of N: the cost is the traversal, not cache misses. Storing the
worldline beads themselves in cell order (`r[d, j, slot]`) added 0 to 6 % of the sweep, needs a
label indirection at about 360 sites that read `s.r`, and is not adopted. A compact array sorted
by cell is the fastest query but is rebuilt in O(N) after every accepted move that changes a
cell; a fixed number of slots per cell, patched in O(1), keeps most of its speed. Near queries
of the experiment, N = 8192: He-4 19.8 → 7.9 µs and contact gas 3.74 → 1.3 µs (fixed slots),
against 4.7 and 0.56 µs (compact array); partner query He-4 19.5 → 9.2 µs.

## Decision

1. **One cell list, fixed slots per cell.** `CellList` stores, for each of the `ncells^dim`
   cells, the same number of slots `slots = length(label) ÷ length(occupancy)`, and in slot k of
   cell `idx` (position `(idx - 1) * slots + k`) the label, the worldline bound and the centre
   bead (`dim` consecutive entries) of a worldline whose centre bead is in that cell. `occupancy[idx]`
   counts the slots in use, `cell[p]` and `slot[p]` locate worldline p. The linked list
   (`head`, `prev`, `next`) is deleted. The host `System`, the chains of a `Chains` batch (arrays
   with a chain index in either layout, adaptable to a device), the pair observables and the
   event-chain slab traversal all read this one structure. The checkerboard keeps its own
   per-slice grid (issue #322).
2. **Writes.** `refresh_bounds!` calls `cell_update!` after every write of a centre bead or a bound: the
   slot is patched in place when the cell is the same, and the worldline is swap-removed from its
   cell and appended to the new one when it is not, both in O(1). `remove_worldline!` and
   `relabel_last!` free a slot and hand the label of the last worldline to the freed one
   (`cell_relabel_last!`) without touching its slot; insertion appends. Every cell also holds the
   largest bound among its worldlines (`cell_radius`), taken again over the occupied slots after
   a removal or a patch. A rebuild (`rebuild_cells!`, from `refresh_bounds_and_cells!`,
   `copy_system!`, a tempering swap of unequal slot counts and state input) places the
   worldlines of every cell in ascending label order.
3. **Capacity, overflow and growth.** The arrays hold exactly the planned slots: the least `s`
   with `cells * P(X > s) ≤ 10⁻³` for a Poisson count `X` of the mean occupancy (`default_slots`), a union bound
   over the cells, so that a uniform gas has at most 10⁻³ overfull cells in expectation whatever the
   number of cells (the earlier rule, mean plus four standard deviations plus two, is per cell and
   left 0.016 overfull cells per configuration at the contact gas with N = 4096 and 0.67 at N = 65536). Memory of the three arrays
   (label, bound, `dim` centre entries: 16 + 8 dim bytes per slot), old rule against new: contact gas 2D,
   N = 4096 (85² cells, mean 0.57): 6 → 8 slots, 1.32 → 1.76 MiB; N = 65536 (256² cells, the cap
   `MAX_CELLS`, mean 1.0): 7 → 10, 14.0 → 20.0 MiB; He-4 3D, N = 4096 (11³ cells, mean 3.08): 13 → 15,
   0.66 → 0.76 MiB; N = 65536 (28³ cells, mean 2.99): 12 → 16, 10.1 → 13.4 MiB. (`System(...; cell_slots)` sets the
   count instead, and a positive count pins it, which bounds the memory of the list). A worldline
   that finds its cell full is not stored: it is counted in `spilled`, `slot[p]` is 0, and
   `cells_ready(s)` is false. **Every query decides cells or scan at the moment it runs**
   (`mark_within!`, `collect_partner_candidates!`, the pair sweep, and
   `ec_find_partner` once per partner search, all through `cell_window`, so that the spill of a worldline moved by a chain
   is seen by the next search; an earlier version read the flag once per attempt and missed the
   spilled worldlines, a bias that the test of `test/moves/cell_list_spill.jl` catches). The two
   paths return the same sets, so nothing is truncated and nothing throws in a query or a write.
   Growth is not part of a step. `fit_cells!(s)` counts the fullest cell, takes room for half
   again and places every worldline; it does nothing when nothing is spilled. It is called where
   a run begins, through the one function on every path: `thermalise!`,
   `measure!`, `to_sector!`, the chunks of local tempering,
   the sweeps of the Carlo and MPI extensions, and the construction of a `Chains` batch (which
   takes the slots of its fullest replica, since the arrays of a chain are views that cannot
   grow). every loop that steps a system (`sweep!`, which the host systems, the chains of a batch on the host loop and the
   kernels run, `to_sector!`, and the measurement loop of local tempering; in the workgroup kernel lane 1, after
   the barrier that ends the step) calls `refit_cells!` after the step. It visits the worldlines in ascending label
   order up to the last spilled one and stores each spilled worldline in its cell when the cell has room.
   A spilled worldline can fit only after a stored one left its cell, which sets `freed`, so it does nothing
   while none is spilled or none has left since its last visit, never clears or refills the list, allocates nothing, and leaves a worldline
   whose cell is still full spilled for the next step. A pinned list is treated the same way. Waiting for the next
   call left the queries on the scan for the rest of the call: in the contact gas at N = 4096 (cells 85², 6 slots,
   mean occupancy 0.57), two worldlines spilled in a call of 10 000 event-chain steps, at queries 30 737 and
   44 255 of 82 843, and the list was whole again only at query 53 915, so 23 177 slab searches (28 %) took the
   scan (issue #358). A first version that cleared and refilled the whole list after every step while a cell
   stayed over its slots cost 3.8 times the time per step of the base in a 3D Gaussian trap with 4 pinned slots.
   The refit draws no random number and does nothing while no worldline is spilled, so a chain without a spill
   is unchanged; after a spill the stored worldline is appended to its cell, which changes the slot order and, through
   the order of the slab visits, the draws. The chains of a batch on the host loop and on the kernels refit after the same
   steps, so they make the same chain. The entries check their arguments and fit the cells, then call the loop: the allocation
   gate proves the loops, `measure_sweeps!` (every move alone, the full set, and the `Until` stopping
   rule) and `thermalise_sweeps!`, as it proved `measure!` and the `Until` entry on base; the checks and the
   fit that may grow the arrays are boundary work outside the proof, and the placement in the loop allocates
   nothing. `spilled_worldlines(s)` reports what the list
   does not hold, so that the performance cliff of a crowded configuration is visible.
4. **Order.** The near list and the partner candidates are sorted ascending by the particle whose bead is
   read (a shell sort in place; for the predecessor slices `slice > M` of `partner_candidates` the labels
   returned are `prev[q]` of the ascending `q`, not themselves ascending), so a chain does not depend on whether a query took the cells or the scan, and every
   chain that does not read the order of candidates is bit-identical to the linked list. The
   partners of `Permute` and `Swap` in the old cell path came in last-inserted-first order; the
   golden record of `contact_box_N256_M20` is recorded again (ascending order), and the
   grand-canonical golden is unchanged. The
   event-chain slabs and the pair histogram visit candidates in slot order. The distribution of the
   partner is that of the weights and is unchanged, shown by `test/moves/cell_path_stationarity.jl`:
   `Permute`, `Swap` and `EventChainDisplace` dominating a system of 49 ideal bosons on a torus whose grid
   is wide enough for the queries to read cells, with `CellPath.Cells` pinned, against the exact energy
   of the ideal Bose gas, and `query_paths` asserting that the queries ran on the cells (with two pinned
   slots per cell also with spilled worldlines). An earlier version of that test, and of
   `cell_list_spill.jl`, ran with `Auto` and read the scan in nearly all queries (0 of 26900 near
   queries on cells): a test of the cell path builds its system with `CellPath.Cells` and asserts the
   counters.
5. **Queries.** The arrays a cell visit reads are taken from the system once per query and passed
   as arguments: read through `s` in every visit the compiler reloads them after each store to
   the near list (a factor 3 in the near query). The near and the pair queries append branch-free
   (`near[n + 1] = label; n += keep`), which needs one spare entry, `near` has `N + 1` entries.
   **Window.** `query_window` (the unchecked inner function; `cell_window(s, point, reach; kind)` is its
   public, checked entry, which wraps the point once into the box) is the one place that decides, per query,
   between the cells and the scan: a window of `k = ⌊(reach + max_radius) / w⌋ + 1` cells, clipped to
   the grid (a window wider than an axis is the whole axis, each cell once, the minimum-image distance
   test doing the rest), is read when its cost is below that of the scan. In units of one worldline
   of the scan (3 ns): a cell test costs 2 (8 ns measured), a slot read costs 2 for the near
   queries and 6 for the partner query (which reads the bead of the slice, one cache line per
   candidate, and sorts the survivors; He-4 at N = 1024 and 2048 lost below 6), and the slots are
   counted in the window of the reach alone, from the occupancy, so that the dense core of a trap
   counts as it is (the Gaussian trap with the mean occupancy chose cells where the scan was 3 times
   faster). The count is skipped when four times the mean occupancy is still cheaper than the scan.
   **One entry point.** The four kinds of query take their decision from `window_choice` and from no other
   place: the near list of a move, the partner candidates, the event-chain slab walk and the pair
   histogram. The slab is a directed window (`QueryKind.Slab`: the transverse window by `nc` cells
   along the move, each cell once even when the window is wider than the grid, `ec_collect_slab!`
   spanning the clipped axes; the slab takes the cells whenever they are ready and the
   system has more than `CELL_COST * 3^dim` worldlines, with no cost count: the walk stops at the first
   slab beyond the shrinking horizon `s_best`, which no count at the start can know. A count over the whole
   axis sent contact N = 1024 and 2048 to the scan, 1.6 and 2.2 times slower per attempt than the slabs, and
   a count up to the initial horizon took the cells for 55 % of the He-4 N = 4096 searches, a mix that was
   slower than either pure path, see the timings) The histogram is a
   sweep over all worldlines in one of two loop orders (by worldline, which lists the candidates of
   each, or by slice over all pairs), which is the one thing that does not fit a per-query
   decision: the sweep takes the worldline order when most of the decisions at the centre beads take
   the cells, and inside it a worldline whose decision is the scan lists all later ones. The smallest
   shared piece is therefore the decision function; the loop order of the histogram is decided once
   per call from its per-worldline decisions. `query_paths(s)` reports, per kind, how many queries the
   cells and the scan answered since `reset_query_paths!(s)` (one increment per query; the allocation
   gate and the timings include it), so that a silent fallback to the scan is visible.
   **One decision function, two granularities.** The near list, the partner candidates and the event
   chain slab decide per query. The pair histogram decides per sweep, from the same function: it is
   one loop over all worldlines in one of two orders, by worldline (each lists its candidates, from
   the cells or, when its own decision is the scan, all later ones) or by slice (one contiguous
   pass over all beads of a slice, the fast scan), and the two orders cannot be mixed inside a call
   because the slice order visits every worldline once per slice. The sweep therefore takes the
   worldline order when most of the decisions at the centre beads take the cells; the per-worldline
   decisions are counted in `query_paths` and the unmixed part is the loop order, not a second
   cost model.
   **Constants.** The cost of a cell test and of a slot read (2 and 2 in units of one scan element of
   about 3 ns; 8 ns and 7 ns measured) and of a partner slot (6: the candidate reads the bead of the
   slice) are calibrated on He-4 at N = 1024 to 8192 on the nodes of the cluster, and on the
   Gaussian trap. They decide only which path answers: `System(...; cell_path = CellPath.Cells)` pins
   the cells whenever they are ready, `CellPath.Scan` never reads them, and
   `test/moves/cell_path_pinned.jl` makes the same chain bit for bit with `Auto`, `Cells` and `Scan` for
   the moves (near lists and partners are sorted ascending; not the event chain, below), the same
   pair correlation as a brute-force count on each path with room and with spills, on a grid where
   one worldline is much more extended than the rest. `test/system/cell_queries.jl` compares the
   public queries (`near_worldlines`, `partner_candidates`, `slab_candidates`, `cell_window`) on the
   cells with the scan, deterministically, in one to three dimensions on grids of 4 to 7 cells with
   0, 1 and 3 slots (spills present), for points in the box, on its border and outside it, with
   one extended worldline; the slab candidates of both paths contain every worldline of an independent
   enumeration over the periodic images (`brute_slab`, which the cells mutants that drop wrapped
   worldlines fail), and those of the cells contain those of the scan (the walk lists every worldline in the
   slabs up to the horizon, not only those within it). `Auto` is asserted to take the slab on the cells when
   they are ready and the system has more than `CELL_COST * 3^dim` worldlines, and on the scan with fewer.
   A non-finite point throws an `ArgumentError` at the three public queries on every path.
   **Event chain.** The first event along the ray is the minimum over the candidates `q` of
   `s_q = inf{s : E_pq(s) ≥ ΔE_q}` with independent budgets `ΔE_q ~ Exp(1)`; the lifted kernel keeps its
   global balance whatever the order of the candidates, as long as the order does not depend on the
   budgets. The slab walk goes nearest slab first with the shrinking horizon `s_best` and stops at the
   first slab beyond it, as on base; the scan visits `1:N`. Each path is a valid chain, but the budgets
   come from one sequential stream, so the chain **depends on the path** that the cost decision took,
   as it does on base (where the scan and the slabs also differ): `CellPath.Cells`, `Scan` and `Auto`
   make different event chains and the same statistics. `moves/cell_path_pinned` compares the energy and
   the pair distance of the event chain on each pinned path, with room and with spills, with a
   Displace chain of the same fixed-τ distribution, both equilibrated. `moves/cell_path_stationarity` runs the
   event chain with the cells pinned against the exact energy of ideal bosons: the interaction there has
   zero strength, so there are no pair events and it checks the chain, the cells and the spills, not the
   slab candidates. The exact interacting case, where the slab queries decide the result, is issue #356. Budgets keyed by candidate make the chain path independent (the walk may then keep its
   early stop in any order); that, and the bit-for-bit comparison over the three paths as its acceptance
   test, belongs to issue #348. A sort of the collected candidates (tried on the way) makes the chain
   path independent at 6 to 19 % at contact N ≥ 1024 and was not adopted. The slab decision is the cells whenever
   they are ready (decision 5, above). A window wider than the grid reaches round the axis of the move more
   than once, so the slab coordinate along it is reduced with `mod`.
   **The counter.** `query_paths` increments one `Int` in the cell list per query, inside `query_window`;
   the workgroup kernels call the queries on their first lane only, because they write the shared near
   list, so each count has one writer. The counts of a `Chains` batch live in its own arrays, are copied
   from the replica into the batch and written back to it with the chain; `replica[i]` gives the system
   whose counts are read.
   **Per-cell bound.** A cell is read when its nearest point is within `reach + cell_radius[idx]`
   of the point, `cell_radius` the largest bound among the worldlines stored in it (issue #325
   item 2): a cell of compact worldlines is rejected without reading its slots, so one extended
   worldline no longer decides for every query. The partner query tests the centre and the bound of a
   slot, which are contiguous, before it reads the bead of the slice (`r[:, α, q]`), decides the
   survivors by `squared_distance` in a second pass over `near`, which a move marks only after its
   partners, and lists the candidates in ascending label order as the scan does, so the chain does
   not depend on the path taken.
   **Superset.** The result is the set of the scan, whatever the bounds: a worldline `w` in cell `c`
   has a bead within `ρ_w ≤ cell_radius[c] ≤ max_radius` of its centre, so a bead of `w` within
   `reach` of the point has its centre within `reach + cell_radius[c]` of it; a cell at offset
   `off` from the cell of the point is at least `(off - 1)` widths away, and `(off - 1) w ≥ k w >
   reach + max_radius` for `off > k` (and the cell test uses its own bound with a pad of 10⁻⁹ cell
   widths for the rounding of the cell borders). `test/system/cell_list_slots.jl` checks the sets
   against brute force on grids of 5 to 6 cells per axis with windows wider than the grid, one
   extended worldline among compact ones, and spilled worldlines (pinned slots); it fails when the
   per-cell bound is left out of the reach.
6. **Public surface.** `cell_window`, `near_worldlines(s, centre; radius)`, `partner_candidates(s, origin;
   slice, time, radius, skip)` and `slab_candidates(s, p; axis, direction, horizon)`: the last three return
   new vectors, check their arguments at entry and do not alias the buffers of a system; a point outside
   the box is wrapped once at the entry (the inner loops take points in the box and do not pay);
   `cells_ready` and `spilled_worldlines` report the state. `slab_candidates` is the slab analogue
   of `partner_candidates`: every worldline that can be met along the move within the horizon, through
   the periodic images, on either path (the slabs of the cells may list more).
   `measure_sweeps!` and `thermalise_sweeps!` are `public` so that the allocation gate proves the loops
   after the entries through public names.
   The internal `mark_within!` and `collect_partner_candidates!` write the scratch of the system
   (`near`, `cycle`, `logweights`: a move lists its near particles after its partners), and
   `collect_partner_candidates!` checks its skips and the room in the buffers at entry, so that its
   `@inbounds` rests on that check.

## Measured

One core, same node, base and branch alternating in one job, the contact gas of `benchmark/large_n.jl`
with a fixed `Displace` step of 6.5 and bulk He-4 (M = 64, Aziz table), `therm=12 chunks=4 drift=0
sweeps=2 repeats=5`, two alternations of five repeats each (10 sweeps per cell).

| workload | N | base, seconds per sweep, min / median / max | fixed slots | median ratio |
|---|---|---|---|---|
| contact | 256 | 0.102 / 0.107 / 0.115 | 0.098 / 0.103 / 0.115 | 0.96 |
| contact | 1024 | 0.627 / 0.647 / 0.664 | 0.475 / 0.487 / 0.515 | 0.75 |
| contact | 2048 | 1.357 / 1.393 / 1.440 | 1.055 / 1.082 / 1.115 | 0.78 |
| He-4 | 256 | 0.877 / 0.927 / 0.948 | 0.877 / 0.925 / 0.935 | 1.00 |
| He-4 | 1024 | 4.281 / 4.383 / 4.498 | 4.295 / 4.367 / 4.492 | 1.00 |
| He-4 | 2048 | 9.905 / 10.103 / 10.289 | 9.905 / 10.050 / 10.267 | 0.99 |

Final tip (commit `4cbd413e`), larger N, one job per row, base (`origin/general-01-permute-generator`),
the previous tip (`66be525f`, the all-or-nothing gate) and the final tip alternating three times,
one core, `therm=4 chunks=2 sweeps=1 repeats=2`, the move sizes of the base run fixed for all three
(`sizes=`: the tuned sizes differ between versions whose chains differ). Seconds per sweep, the
median over the three passes of the minimum of the two repeats (every repeat is in the cluster log);
cluster tags `wz_<workload>_<N>_1223223115` to `1223223125`:

| workload | N | base | previous tip | final tip | final / base |
|---|---|---|---|---|---|
| contact | 1024 | 0.578 | 0.455 | 0.485 | 0.84 |
| contact | 2048 | 1.254 | 1.002 | 0.945 | 0.75 |
| contact | 4096 | 2.099 | 1.597 | 1.620 | 0.77 |
| contact | 8192 | 3.838 | 2.839 | 2.961 | 0.77 |
| He-4 | 1024 | 3.956 | 3.927 | 3.968 | 1.00 |
| He-4 | 2048 | 6.377 | 6.441 | 6.261 | 0.98 |
| He-4 | 4096 | 15.97 | 16.01 | 13.00 | 0.81 |
| He-4 | 8192 | 36.27 | 27.87 | 26.68 | 0.74 |
| Gaussian trap | 4096 | 3.553 | 3.236 | 3.072 | 0.86 |

Per attempt (µs, median of the passes, `Displace` / `Reshape` / `Permute`): He-4 4096 base
1126 / 43.9 / 43.3, final 1103 / 28.0 / 37.7; He-4 8192 base 1162 / 45.3 / 56.3, final 1028 / 28.4 /
38.7; Gaussian trap 4096 base 700 / 24.4 / 6.7, final 607 / 22.0 / 3.0.

Share of the queries that read the cells (sampled on the thermalised configuration; `cell_window`
> 0), `Displace` / `Reshape` / `Permute`. Before (all-or-nothing gate `4 span^dim ≤ ncells^dim`, with
the global bound in the reach; measured by the profile of the pair work, job `cellpath_1223182030_2505961`):
He-4 at N = 4096 0 / 0 / 0 %, at N = 8192 70 / 100 / 55 %. After: He-4 at N = 8192 and 4096
100 / 100 / 100 %, N = 2048 39 / 81 / 0 % (the partner scan is cheaper there), N = 1024 0 / 0 / 0 %
(a grid of 7 cells per axis, the window is the grid); contact gas 100 % (79 % `Displace` at N = 1024);
Gaussian trap 0 / 100 / 100 % (a `Displace` step of 13 covers the dense core and the scan is
cheaper).

The gain of He-4 appears where the cell path is taken: at N = 4096 the previous tip scanned all
queries (0 %) and gained nothing; the final tip reads the cells and `Reshape` is 36 % and
`Permute` 13 % faster per attempt, the sweep 19 %. `Displace` is dominated by the pair action of the
kept neighbours (1.1 ms per attempt) and does not change. At N ≤ 2048 the grid has 7 to 9 cells per
axis and the cost model sends most queries to the scan, which is as fast as before (He-4 1024: 1.00).
Contact is up to 6 % slower than the previous tip (the per-query decision and the sorted partner
list cost 1 to 2 µs per `Permute` attempt) and 16 to 25 % faster than base. The earlier statement
that He-4 does not gain for lack of query time was wrong: the queries never used the cells.

Event chain and pair histogram (tip `456380c7`, base against tip alternating in each job, three
passes, median, fixed move sizes; `EventChainDisplace` with chain length 2, `PairCorrelation` with
`rmax` 5; the share of the cells is `query_paths` of the thermalised system; jobs `ee_*`):

| workload | N | event chain µs per attempt, base → tip (median of the three pass ratios) | slab cells | `PairCorrelation` s per call, base → tip | pair cells |
|---|---|---|---|---|---|
| contact | 1024 | 811 → 818 (1.01) | 100 % | 0.0153 → 0.0097 | 100 % |
| contact | 2048 | 929 → 904 (0.97) | 100 % | 0.0353 → 0.0220 | 100 % |
| contact | 4096 | 844 → 908 (1.09) | 100 % | 0.0695 → 0.0451 | 100 % |
| contact | 8192 | 874 → 954 (1.09) | 100 % | 0.1366 → 0.0874 | 100 % |
| He-4 | 1024 | 100.9 → 106.2 ms (1.01) | 0 % | 0.163 → 0.162 | 0 % |
| He-4 | 2048 | 132.9 → 128.8 ms (0.97) | 0 % | 0.716 → 0.711 | 0 % |
| He-4 | 4096 | 156.4 → 153.2 ms (1.04) | 41 % | 2.88 → 0.141 | 100 % |
| He-4 | 8192 | 90.6 → 98.4 ms (0.99) | 100 % | 0.358 → 0.252 | 100 % |

The slab walk is the one of base (nearest slab first, the shrinking horizon, the early stop) and the
per-attempt time is dominated by the event solvers of the candidates (89 % of the samples of a
profile at contact N = 4096 are in `pair_event_distance`), which this change does not touch. The
three-pass ratios scatter by ±10 % from one pass to the next on the nodes of the cluster, and
contact N = 4096 and 8192 read 1.09 in them; a repeat of contact N = 4096 with six alternations in one
job (`eq_4096_1224033908_3284699`) gives pass ratios 0.997, 0.934, 1.032, 1.107, 0.959, 1.041, a
median of 0.996 and a ratio of minima of 1.033. The gate of 3 % is therefore met on the median of
that repeat and not resolved by three passes; He-4 N = 4096 (1.04 in three passes) was
not repeated. Contact N = 8192, alternated in one job and cut after two pairs
(`eq_8192_1224033909_3284790`): 0.929 and 0.884.
The pair histogram is 35 to 40 % faster at contact and 20 times faster at He-4 N = 4096 (the scan
was the all-pairs sweep).

Sweep at N = 4096, seconds per sweep, base → tip (three passes, minimum of two repeats, median; jobs `es_*`):
contact 2.61 → 2.13 (0.82), He-4 13.3 → 11.0 (0.83), Gaussian trap 2.98 → 2.55 (0.86).

The counter (`query_paths`): small-system benchmark (40 `Moves` and `Sweeps` cases, three alternations,
one job, ratio of minima, `smallk_1223235355_2962777`): with the counter against the same tree without
it 1.004 median (0.993 to 1.034); the counted tree against base 0.997 median (0.949 to 1.048). On the
final tip (`esmall_1224022458_3205337`) the counter costs 1.002 median (0.974 to 1.052); the counted
tree against base is 1.002 median, and the one case at 1.26 (`AdvanceRecede/worm_contact_N4_M12`) is
a single fast base sample (207 µs against 273 and 277 in the other passes, and 260 to 295 for the
tree without the counter).

Small systems and the event chain at the final tip (`5aa9305b`; base and tip alternating in one job, minimum over
five alternations of the 40 `Moves` and `Sweeps` benchmarks, `hs_small2_1224115710_3742675`): ratio of minima
0.977 to 1.026, median 0.999; the slowest are `AdvanceRecede/worm_contact_N4_M12` 1.026, `Swap/worm_contact_N4_M12`
1.016 and `AdvanceRecede/helium_N4_M20` 1.016. The three worm moves of `worm_contact_N4_M12` alone, six
alternations (`hw_worm2_1224115649_3738541`): AdvanceRecede 1.021, Swap 1.019, OpenClose 1.011 (base 401, 1886, 1013 µs per
1000 attempts); without the counter in `query_window` 1.015, 1.020, 1.010 (ablation job of the same run), so the counter
is about 0.5 % and the rest of the 1 to 2 % is not attributed. Two changes shortened it (a scan answers at once when no
window of the grid can be cheaper than the particles; a write that leaves the centre bead and the bound as they were
stores nothing); the cell list of four particles on a grid of four cells per axis is maintained, as it was by
the linked list, and the cost per attempt is about 8 ns. The decision of the pair histogram reads at most 64
worldlines. `PairCorrelation` per call (rmax 5, `hp2_contact_4096_1224115711_3742870`, `hp_contact_2048_1224101947_3645110`,
`hp2_helium_4096_1224115712_3743074`): contact 2048 0.75, contact 4096 0.62, He-4 4096 0.05.

Event chain per attempt at the final tip (`ca9ebe7e`), tip against base. In each pass one state is thermalised once by
base and both read it back (`read_state!`), so both time the same configuration; the order alternates; the table gives
the geometric mean of the pass ratios with its standard error over the passes (each pass the median of three
repetitions). Base is 873 µs per attempt (contact 4096), 806 (contact 8192), 113 ms (He-4 2048), 105 ms (1024), 134 ms
(8192), 129 ms (4096).

| workload | N | passes | tip / base | tags |
|---|---|---|---|---|
| contact | 4096 | 8 | 0.992 ± 0.009 | `ec2_contact_4096_1224141345_3874736` |
| contact | 8192 | 8 | 1.022 ± 0.014 | `ec2_contact_8192_1224141346_3875346` |
| He-4 | 1024 | 8 | 1.035 ± 0.024 | `ec2_helium_1024_1224141343_3874346` |
| He-4 | 2048 | 8 | 1.006 ± 0.011 | `ec2_helium_2048_1224141342_3874151` |
| He-4 | 4096 | 8 | 1.034 ± 0.028 | `ec2_helium_4096_1224141342_3873949` |
| He-4 | 4096 | 10 | 0.995 ± 0.012 | `ec3_helium_4096_1224143924_3900019` |
| He-4 | 8192 | 8 | 1.000 ± 0.023 | `ec2_helium_8192_1224141344_3874540` |

He-4 4096 pooled over the 18 passes of the two jobs: 1.012 ± 0.014 (median 0.994). Every entry is within two standard
errors of 1. At the commit before (`40855d22`, cost count for the slab; `ecp_contact_1224133401_3833359`,
`ecp_helium_1224133402_3833585`, ten passes each) contact 4096 was 1.012 ± 0.010 and He-4 4096 1.026 ± 0.019 with the
slabs on the cells in 64 % of the searches; pinned, the same He-4 passes gave cells 1.014 ± 0.020 and scan 1.129 ± 0.021
(contact 4096: cells 1.008 ± 0.011, scan 2.816 ± 0.037). The cost count thus never beat the pure cells path on either
workload, which is why the slab no longer counts.

The queries alone
(desktop core pinned, three alternations, minimum, `Reshape` and `Displace` queries and the
`Permute` partner query on a thermalised state):

| workload | N | near, `Reshape` µs | near, `Displace` µs | partner µs |
|---|---|---|---|---|
| contact, base → fixed slots | 1024 | 3.99 → 2.57 | 13.6 → 6.47 | 5.55 → 2.86 |
| contact, base → fixed slots | 8192 | 3.05 → 1.86 | 9.64 → 4.79 | 4.91 → 2.13 |
| He-4, base → fixed slots | 1024 | 5.95 → 6.13 | 7.69 → 7.99 | 3.82 → 3.78 |
| He-4, base → fixed slots | 8192 | 29.1 → 13.8 | 39.2 → 40.1 | 77.2 → 45.6 |

The per-cell bound of issue #325 item 2 is in this change; the query timings above predate it, and the small-system comparison of the final tip is below. Small systems (cells
inactive or two to four slots per cell; `Moves` and `Sweeps` categories of `benchmark/run.jl`,
three alternations in one job, final tip, `smallz_1223223127_2879372`): the ratio of minima is 0.971 to 1.035 over 40 benchmarks with a median of 1.001 (`AdvanceRecede/worm_contact_N4_M12` 1.035, `Swap/worm_contact_N4_M12` 1.031); in the first version, two alternations: 0.89 to 1.12, median 0.95; the three at 1.07 or above are `AdvanceRecede/worm_contact_N4_M12`, `Displace/worm_N4_M16` and
`AdvanceRecede/worm_N4_M16`. The first has the cells active (`refresh_bounds!` patches the slot
centre and the bound of every write; 1.12 in this run, 1.017 in a later one); the other two have
them inactive and the difference is the noise of the job.

## Not adopted

- **The compact array sorted by cell (A1) with a rebuild per sweep or a skin.** 9 to 12 % faster
  than fixed slots in the estimated sweep and viable only for He-4 (15 % of the worldlines leave
  their cell in a sweep; contact gas centres move several cells per `Displace`), so two structures
  would be needed.
- **Worldline beads in cell order (B, E) and slice-major storage (C).** 0 to 6 % beyond A1 for a
  label indirection at 360 sites, a periodic reorder and a second index for `pot`; C is slower for
  every gather and 8 times the cache lines for a whole-worldline write.
- **A Verlet list over centres.** Its members are those of the cell box (7 to 14 times the kept
  list for He-4).
- **The sentinel scan of whole x-runs** (an empty slot has bound minus infinity): slower than the
  linked list at 0.5 worldlines per cell.
- **Headroom allocated once and growth inside `sweep!`** (an earlier version: four times the
  planned slots, `maintain_cells!` before every step). It cost 860 B per worldline against 27 B
  for the linked list, hid a cliff beyond the ceiling, and missed the workgroup kernel,
  `sweep_from!` and `to_sector!`. Growth now happens at the entries of a run (`fit_cells!`),
  where allocation is allowed, and the arrays hold the planned slots, so the loop is
  allocation-free and the flag plus the scan keep every answer exact in between.
- **Slots for the worst case** (`capacity` per cell) are 4 N² entries.

## Memory

The slots are paid in every cell and their number is set by the densest one, so the cost per worldline
is that of a uniform density only for a uniform system: 180 B per worldline for the 3D gas of rmax 5 Å at
N = 1024 and 8192 (104 B at 10⁶), against 27 B for the linked list. Measured on non-uniform systems
(bytes per worldline of the cell list): Gaussian trap at N = 4096 840 B; a 2D contact gas in a trap
3024 B at N = 4096 and 2128 B at N = 16384, because the slot count follows the dense centre. A
positive `cell_slots` pins the count and with it the memory; the worldlines of a cell that is
full are scanned (`spilled_worldlines`).

## Consequences

- `rebuild_cell_links!` is deleted; `rebuild_cells!` is the one rebuild and `fit_cells!` the one
  growth, called at the entry of every run-level path.
- `near_worldlines`, `partner_candidates`, `cells_ready` and `spilled_worldlines` are `public`,
  so that the neighbour sets can be tested against a brute-force scan through the public
  interface (`test/system/cell_list_slots.jl`: one, two and three dimensions, random and
  clustered configurations, grand-canonical inserts and removes, a batch with a full cell, a
  pinned list); `test/moves/cell_list_spill.jl` runs the event chain with spills and
  `test/moves/chains.jl` the host loop against the workgroup kernel through a spill.
- The state of a worldline held twice (in `r` and `radius`, and in its slot) has one writer,
  `refresh_bounds!`; `check_invariants` compares the slot with the live values bit for bit.
- Not done here: the unification of the checkerboard's cell list (issue #322), and growth of
  the cells of a `Chains` batch within one call (they place the worldlines again after the step, as the host does).

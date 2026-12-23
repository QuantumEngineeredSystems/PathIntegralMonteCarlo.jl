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
3. **Capacity, overflow and growth.** The arrays hold exactly the planned slots: the mean
   occupancy plus four Poisson standard deviations plus two (`System(...; cell_slots)` sets the
   count instead, and a positive count pins it, which bounds the memory of the list). A worldline
   that finds its cell full is not stored: it is counted in `spilled`, `slot[p]` is 0, and
   `cells_ready(s)` is false. **Every query decides cells or scan at the moment it runs**
   (`mark_within!`, `collect_partner_candidates!`, `pair_histogram_uses_cells`, and
   `ec_find_partner` once per partner search, so that the spill of a worldline moved by a chain
   is seen by the next search; an earlier version read the flag once per attempt and missed the
   spilled worldlines, a bias that the test of `test/moves/cell_list_spill.jl` catches). The two
   paths return the same sets, so nothing is truncated and nothing throws in a query or a write.
   Growth is not part of a step. `fit_cells!(s)` counts the fullest cell, takes room for half
   again and places every worldline; it does nothing when nothing is spilled. It is called where
   a run begins and between its chunks, through the one function on every path: `thermalise!`,
   `measure!` (and between the chunks of `Until`), `to_sector!`, the chunks of local tempering,
   the sweeps of the Carlo and MPI extensions, and the construction of a `Chains` batch (which
   takes the slots of its fullest replica, since the arrays of a chain are views that cannot
   grow). `sweep!` itself never rebuilds, so a host system and the chains of a batch, on the
   host loop or the workgroup kernel, see the same cells for the whole of a call and make the
   same chain. The allocation gate proves `sweep!` and the steps of `thermalise!`; the entry
   that may grow the arrays is outside the proof. `spilled_worldlines(s)` reports what the list
   does not hold, so that the performance cliff of a crowded configuration is visible, and a
   pinned list stays on the scan while it is positive.
4. **Order.** The near list is sorted ascending as before (insertion sort of the cell
   queries), so every chain that does not read the order of candidates is bit-identical. The
   partner candidates of `Permute` and `Swap` through the cells come in slot order (rows of cells
   along x, slots in order of arrival) instead of last-inserted-first, and the pair histogram and
   the event-chain slabs visit candidates in that order: chains that draw a partner or an event
   from the candidate list change (the event chain draws one random number per candidate event),
   and the golden record of `contact_box_N256_M20` is recorded again. The distribution of the
   partner is that of the weights and is unchanged, shown by `test/moves/cell_path_stationarity.jl`:
   `Permute` and `Swap` dominating a system of 49 ideal bosons on a torus whose grid is wide enough
   for the partner queries to read cells (verified by counting the second-stage calls: 1.6 × 10⁵),
   against the exact energy of the ideal Bose gas. The two-trapped-boson cases of
   `detailed_balance_permute` have the cells inactive and do not cover the cell path.
5. **Queries.** The arrays a cell visit reads are taken from the system once per query and passed
   as arguments: read through `s` in every visit the compiler reloads them after each store to
   the near list (a factor 3 in the near query). The near and the pair queries append branch-free
   (`near[n + 1] = label; n += keep`), which needs one spare entry, `near` has `N + 1` entries. A
   cell whose nearest point is farther than the reach plus the largest bound of that cell is not
   read (issue #325 item 2): the visited box is still set by the global largest bound, but a
   worldline that is far outside the reach is not a candidate. The partner query tests the
   centre and the bound of a slot, which are contiguous, before it reads the bead of the slice
   (`r[:, α, q]`, one cache line per candidate), and decides the survivors by `squared_distance`
   in a second pass over `near`, which a move marks only after its partners.
6. **Public surface.** `near_worldlines(s, centre; radius)` and `partner_candidates(s, origin;
   slice, time, radius, skip)` return new vectors, check their arguments at entry and
   do not alias the buffers of a system; `cells_ready` and `spilled_worldlines` report the state.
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

Final commit (per-cell worldline bound and slot-centre prefilter), larger N, one job per row,
base and branch alternating (base, branch, branch, base), one core, `therm=6 chunks=2 sweeps=1
repeats=3`, seconds per sweep (median of the repeats of both alternations); cluster tags
`sw_<workload>_<N>_1223162445` to `1223162451`, He-4 at 4096 `he4096_1223161432_2239271`:

| workload | N | base | branch | ratio |
|---|---|---|---|---|
| contact | 1024 | 0.512 | 0.440 | 0.86 |
| contact | 2048 | 1.228 | 1.056 | 0.86 |
| contact | 4096 | 1.743 | 1.373 | 0.79 |
| contact | 8192 | 4.13 to 4.41 | 3.14 to 4.83 | about 0.9, the repeats of one process differ by 30 % on that node |
| He-4 | 1024 | 2.85 | 2.85 | 1.00 |
| He-4 | 2048 | 6.1 | 6.1 | 1.00 |
| He-4 | 4096 (previous commit, branch, base) | 24.9 / 24.9 / 24.9 | | 1.00 |
| He-4 | 8192 | 71.5 to 79.2 | 53.6 to 61.2 | 0.75 to 0.8, one job on one node |

He-4 at N ≤ 4096 does not gain, with or without the per-cell bound: base, previous commit and
final commit agree to 1 % (step 95.1 / 94.4 / 94.9 µs; `Displace` 1640 µs, `Reshape` 66 µs,
`Permute` 70 µs per attempt). The model assumed that the queries are a third of the sweep. They are
not: the pair action of the 100 to 200 kept neighbours of a `Displace` (1.6 ms per attempt) and the
bead reads of the kept candidates dominate, and the queries that the layout speeds up cost 5 to 40 µs
per attempt. The earlier 47 → 52 µs for `Permute` at 4096 is not reproduced in one job (70.8 base,
70.6 branch). The gain appears when the cells carry more than a few worldlines per cell, at
N = 8192.

The sweep of He-4 does not change: the pair action of the kept neighbours dominates, and at
N ≤ 2048 a cell holds 0.5 to 1 worldline with 7 to 10 cells per axis. The queries alone
(desktop core pinned, three alternations, minimum, `Reshape` and `Displace` queries and the
`Permute` partner query on a thermalised state):

| workload | N | near, `Reshape` µs | near, `Displace` µs | partner µs |
|---|---|---|---|---|
| contact, base → fixed slots | 1024 | 3.99 → 2.57 | 13.6 → 6.47 | 5.55 → 2.86 |
| contact, base → fixed slots | 8192 | 3.05 → 1.86 | 9.64 → 4.79 | 4.91 → 2.13 |
| He-4, base → fixed slots | 1024 | 5.95 → 6.13 | 7.69 → 7.99 | 3.82 → 3.78 |
| He-4, base → fixed slots | 8192 | 29.1 → 13.8 | 39.2 → 40.1 | 77.2 → 45.6 |

The per-cell bound of issue #325 item 2 is in this change; the query timings above predate it. Small systems (cells
inactive or two to four slots per cell; `Moves` and `Sweeps` categories of `benchmark/run.jl`,
two alternations in one job): the ratio of minima is 0.89 to 1.12 over 40 benchmarks with a
median of 0.95; the three at 1.07 or above are `AdvanceRecede/worm_contact_N4_M12`, `Displace/worm_N4_M16` and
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
  the cells of a `Chains` batch within one call (they scan until the next call, which refits).

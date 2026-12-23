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
   (`cell_relabel_last!`) without touching its slot; insertion appends. A rebuild
   (`rebuild_cells!`, from `refresh_bounds_and_cells!`, `copy_system!`, a tempering swap of
   unequal slot counts and state input) places the worldlines of every cell in ascending label order.
3. **Capacity and overflow.** The arrays hold `max_cell_slots` slots per cell, four times the
   initial `slots[]`, which is the mean occupancy plus five Poisson standard deviations plus
   three, in multiples of 4 (8 for the contact gas of `benchmark/large_n.jl`, 12 to 16 for
   He-4); only the first `slots[]` of every cell are in use. A worldline that finds its cell
   full is not stored: it is counted in `spilled`, `slot[p]` is 0, and `cells_ready(s)` is
   false. Every query that reads the cells (`mark_within!`, `collect_partner_candidates!`,
   `PairCorrelation` and `PairDistance` through `pair_histogram_uses_cells`, the event-chain
   slabs) tests `cells_ready` and otherwise takes the scan that it already has for a
   neighbourhood that covers most of the grid, which returns the same sets. Nothing is
   truncated and nothing throws in a query or a write. The growth happens outside them:
   `sweep!` calls `maintain_cells!` before every step, which for a system with `spilled > 0`
   and `slots[] < max_cell_slots` runs `rebuild_cells!`; that counts the occupancy, sets
   `slots[] = min(4 ⌈(1.5 need + 1) / 4⌉, max_cell_slots)` for the fullest cell and places all
   worldlines. The growth only moves a counter, so it allocates nothing, works on the views of
   a `Chains` batch as on a host system, and is covered by the allocation gate. Beyond
   `max_cell_slots` (a cell holding four times the planned occupancy) the system stays on the
   scan, exact and slower, until the crowding dissolves. The spill count is exact: it follows
   removal, relabelling and moves out of the cell, so it returns to zero when the crowding
   dissolves. The price is 4 times the slot memory of what a configuration needs (He-4 at
   N = 8192: 14^3 cells × 64 slots × 5 words).
4. **Order.** The near list is sorted ascending as before (insertion sort of the cell
   queries), so every chain that does not read the order of candidates is bit-identical. The
   partner candidates of `Permute` and `Swap` through the cells come in slot order (rows of cells
   along x, slots in order of arrival) instead of last-inserted-first, and the pair histogram and
   the event-chain slabs visit candidates in that order: chains that draw a partner or an event
   from the candidate list change, and the golden record of `contact_box_N256_M20` is recorded
   again. The distribution of the partner is that of the weights and is unchanged: the stationarity
   tests of `Permute` and `Swap` with the cells passed on the new order.
5. **Queries.** The arrays a cell visit reads are taken from the system once per query and passed
   as arguments: read through `s` in every visit the compiler reloads them after each store to
   the near list (a factor 3 in the near query). The near and the pair queries append branch-free
   (`near[n + 1] = label; n += keep`), which needs one spare entry, `near` has `N + 1` entries; the
   partner query does the same for the slack test and decides the survivors by `squared_distance`
   in a second pass over `near`, which a move marks only after its partners.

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

The `Displace` query of He-4 is the pad by the global worldline radius: the cells visited number
the same, and the per-cell bound of issue #325 item 2 is what reduces it. Small systems (cells
inactive or two to four slots per cell; `Moves` and `Sweeps` categories of `benchmark/run.jl`,
two alternations in one job): the ratio of minima is 0.89 to 1.12 over 40 benchmarks with a
median of 0.95; the three at 1.07 or above (`AdvanceRecede/worm_contact_N4_M12`,
`Displace/worm_N4_M16`, `AdvanceRecede/worm_N4_M16`) run no cell code.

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
- **Reallocating the arrays on growth.** A resize allocates in `sweep!`, which the allocation
  gate forbids, and the arrays of a batch cannot grow in a kernel; headroom allocated once, with
  the flag and the scan beyond it, keeps the write O(1) and the answer exact.
- **Slots for the worst case** (`capacity` per cell) are 4 N² entries.

## Consequences

- `rebuild_cell_links!` is deleted; `rebuild_cells!` is the one rebuild. `sweep!` calls
  `maintain_cells!`.
- `mark_within!`, `near_particles`, `collect_partner_candidates!`, `partner_particles` and
  `cells_ready` are `public`, so that the neighbour sets can be tested against a brute-force
  scan through the public interface (`test/system/cell_list_slots.jl`: one, two and three
  dimensions, random and clustered configurations, grand-canonical inserts and removes, a batch
  with a full cell).
- The state of a worldline held twice (in `r` and `radius`, and in its slot) has one writer,
  `refresh_bounds!`; `check_invariants` compares the slot with the live values bit for bit.
- Not done here: a bound on the radius per cell (issue #325 item 2, see below), the unification
  of the checkerboard's cell list (issue #322), and a cell that outgrows `max_cell_slots`.

# 0137: Pair work at large N

Date: 2026-12-23
Status: Draft
Related: #325, #339, ADR 0096, ADR 0121, ADR 0127

## Context

ADR 0127 measured no sweep gain for 3D He-4 at N = 1024 to 4096 and took the pair action of the
moved worldline for the cause. A profile of every canonical move alone on a thermalised state
(`benchmark/pair_work_profile.jl`, logs in `benchmark/pair_work_results/`) gives a different split.
One core of an Intel node, seconds in µs per attempt, weights of the sweep 1 : 32 : 32 (He-4), 1 : 10 : 10
(contact), 1 : 12 : 12 (soft Gaussian in a trap).

| workload, N | move | µs/attempt | query | geometry | potential | rest | share of the sweep |
|---|---|---:|---:|---:|---:|---:|---:|
| He-4 4096 (skylake) | Displace | 2896 | 5 % | 41 % | 40 % | 14 % | 30 % |
| | Reshape | 93.5 | 41 % | 29 % | 20 % | 9 % | 31 % |
| | Permute | 117 | 61 % | 20 % | 11 % | 6 % | 39 % |
| He-4 1024 (broadwell) | Displace | 1183 | 2 % | 32 % | 52 % | 14 % | 38 % |
| | Reshape | 50.0 | 15 % | 32 % | 35 % | 16 % | 51 % |
| | Permute | 25.5 | 26 % | 33 % | 21 % | 15 % | 11 % |
| contact 4096 (broadwell) | Displace | 420 | 13 % | 35 % | 23 % | 28 % | 61 % |
| | Reshape | 15.7 | 17 % | 33 % | 22 % | 23 % | 23 % |
| | Permute | 11.1 | 46 % | 20 % | 10 % | 15 % | 16 % |
| Gaussian trap 4096 (broadwell) | Displace | 947 | 9 % | 35 % | 28 % | 29 % | 47 % |
| | Reshape | 63.0 | 30 % | 22 % | 34 % | 13 % | 38 % |
| | Permute | 25.2 | 75 % | 15 % | 6 % | 3 % | 15 % |

Categories are the first categorised frame of the stack of each sample: `query` is `mark_within!`,
`collect_partner_candidates!` and the scans under them, `geometry` the minimum-image separations and link
geometry, `potential` `pair_action` with its table interpolation, `rest` loop bookkeeping, `apart`, and the
remaining package frames. The `cache` category is zero in every row: above N² M · 8 B = 2 MiB the pair
cache of ADR 0096 is off (`default_cache_pairs`), so at large N every move evaluates the old pair action
again, and there is no cache read or write to split out.

Counts per attempt (`count_attempts = 3000`, wrappers on `pair_action`, `mark_within!` and the loop bodies):

| workload, N | move | neighbours evaluated | `pair_action` beyond the table | `pair_action` in the table |
|---|---|---:|---:|---:|
| He-4 4096 | Displace | 501 (3.6 queries) | 60 091 | 4 045 (6 %) |
| | Reshape | 72 listed | 639 | 99 |
| | Permute | 13 listed (0.08 queries) | 769 | 48 |
| contact 4096 | Displace | 543 | 21 493 | 212 (1 %) |
| Gaussian trap 4096 | Displace | 1 267 (1.09 queries) | 60 475 | 331 (0.5 %) |

A link is evaluated and discarded when either end is beyond the table radius; 94 to 99.5 % of the terms
that a `Displace` evaluates are of that kind. At the level of a neighbour, 82 % (He-4 4096), 96 % (contact)
and 98 % (Gaussian trap) of the kept neighbours have no link in the table, new or old.

### The query is a scan up to N = 4096

`mark_within!` reads cells only when `span < ncells` and `4 span^dim <= ncells^dim`, with
`span = 2 floor(D / cell) + 3`, `D = R + range + max_radius` and `max_radius` the largest bound of any
worldline. For He-4 (cell 5.2 Å, `max_radius` 6.5 Å) the reach is 2.5 cells, `span = 7`, and the second
condition fails below 14 cells per axis (7 at N = 1024, 11 at N = 4096). Counting the queries that take the
cell branch (`cellpath_1223182030_2505961`): 0 % at N = 4096 for all three moves; at N = 8192 (14 cells per
axis) 100 % for `Reshape`, 70 % for `Displace` (reach 2.93 cells on average, over 3 for the rest) and 55 % for
`Permute`. So the cell list of ADR 0127 changed nothing for He-4 at N ≤ 4096 because it was not read, and at
N = 8192 a third of the queries still scan, depending on the reach of the query. Forcing the cell branch for
every query with `span < ncells` (timing patch, MODE 16, `kernq_helium_4096_1223182714_2521318`) takes
`Reshape` from 88.4 to 53.0 µs and `Permute` from 73.2 to 57.4 µs at N = 4096 (haswell).

### The bimodal sweep at N = 8192

Neither the cell structure nor the chain explain the 46 to 51 s against 73 to 75 s sweeps of
`big_helium_8192_1223145758_2099120`: its two "new" processes made the same chain (Displace step 0.1565,
acceptance 0.49533) and timed 48 to 51 s per sweep in one and 73 to 78 s in the other, and the first process
switched from 73 to 48.6 s per sweep between two thermalisation chunks and back to 73 s in its timed repeats.
`bimodal_1223180157_2470378` ran six processes on one state on a quiet haswell node: 82 to 88 µs per step in
all 60 pieces, no spilled worldline, `cells_ready` true, constant yardsticks. The switching therefore comes
from outside the process, most likely another job on the node sharing the L3 and the memory bandwidth (the
beads of N = 8192 take 12.6 MiB against a 30 MiB L3 shared by the node), which this experiment cannot
prove. A comparison at N = 8192 needs base and branch passes alternating more than twice, with the L3 yardstick of
`benchmark/pair_work_bimodal.jl` in the log; the quoted ratios of 0.55 to 0.85 are one such pair each.

### The `BoundsError` of `benchmark/large_n.jl`

It is `median` of an empty sample for `obs_repeats=0`, in the script, at any N and on both branches. It
read and wrote no package array; no observable result was ever affected. Fixed in the script.

## Measurements of candidate kernels

Outside the hot path (`benchmark/pair_work_kernels.jl`): methods of the package replaced in the process by
versions with a switch, the modes alternate inside one process on the same state, and the checksum of the
positions after the attempts is equal for the bit-identical modes. Haswell E5-2680 v3, N = 4096
(`kern_helium_4096_1223181137_2483479`, `kernq_helium_4096_1223182714_2521318`), µs per attempt:

| mode | Displace | Reshape | Permute | modelled sweep |
|---|---:|---:|---:|---:|
| reference | 2273 to 2399 | 98.6 to 100.3 | 87.0 to 90.0 | 1.00 |
| compact: skip the links that are exact zeros | 1306 to 1351 | 88.4 to 89.9 | 73.2 to 75.8 | 0.79 |
| compact and the cell branch for every narrow query | 1215 | 53.0 | 57.4 | 0.58 |
| compact and the old side free (timing only, other chain) | 870 to 906 | 66.5 to 69.7 | 54.2 to 56.1 | 0.58 |

Compact lists, for each neighbour, the links of the new or the old worldline with both ends inside the
table radius (or one inside a core), by a branch-free compaction of the vectorised separations, and calls the
package's link geometry and `slice_pair_action` for those only. It adds the same nonzero terms in the same
order, so the chain is bit-identical (equal checksums). Its sites are `displace_worldline_links_uncached_dim!`
and the scalar loops of `pair_sum_trial!` and `cached_pair_sum` (both skip when `!cached`). Other classes:

| workload, N | Displace | Reshape | Permute | modelled sweep |
|---|---:|---:|---:|---:|
| He-4 1024 (cascadelake), reference to compact | 2653 to 1738 | 73.7 to 62.9 | 69.0 to 56.1 | 0.79 |
| contact 4096 (cascadelake), reference to compact | 346 to 217 | 15.8 to 14.3 | 10.0 to 9.2 | 0.75 |
| Gaussian trap 4096 (cascadelake), reference to compact | 1135 to 504 | 38.3 to 34.1 | 4.14 to 3.80 | 0.58 |

Further levers on the pair part of `Displace` (µs per proposal, haswell, N = 4096, reference 2012, compact 1093):

| lever | measured | change in rounding | what it needs |
|---|---|---|---|
| table interpolation with the four angular nodes as one 4-wide accumulator | 965 (compact and simd) | 8e-14 relative | `interpolate_link` only |
| two threads over the neighbours of one attempt | 887 to 483 µs (1.84), contact 1.75, Gaussian 1.82 | rounding of the partial sums | a per-task workspace |
| old side free (a pair cache bound) | 33 % of compact | none | a sparse per-pair cache, kept by every move |
| delayed acceptance, links within 0.6 of the table radius as the surrogate | cost 0.66, acceptance 0.512 to 0.465, efficiency 1.37; contact 1.02, Gaussian 1.00 | none (exact two-stage rule) | stage-1 and stage-2 split of the neighbour loop |

The two-stage rule for a symmetric proposal is `a1 = min(1, e^{Δs})` and `a2 = min(1, e^{Δ - Δs})`, with Δ the
log ratio of the move and Δs that of the surrogate, a function of the configuration alone (the links with the
longer end inside the fraction of the table radius, the rest replaced by zero, evaluated at the new and at the
old geometry); it keeps the target invariant for any positive surrogate and accepts with
`min(1, e^{Δs}) min(1, e^{Δ - Δs})`, never more than `min(1, e^Δ)`. The efficiency column is the ratio of
acceptance times the inverse cost per attempt, against compact.

The magnitude of the terms (a report; physics unchanged): at N = 4096 the 57 closest of 336 neighbours hold
1 - 1e-12 of the summed magnitude of the pair terms of a proposal, 40 hold 1 - 1e-3, and 20 % of the links in the
table are below 1e-3 of the total.

### Vectorisation and the layout of the separations

`worldline_separations!` (M = 64, dim 3) vectorises across the beads (ymm, 66 to 129 instructions) and costs
137 ns on a Zen 3 core and 1160 ns on a cascadelake core, with or without `JULIA_CPU_TARGET=native`: the
stride-3 loads of the three coordinates compile to `vgather` there (12 in the kernel). The same work on the
contiguous 3 × M block as one elementwise pass followed by the sums of the triples (`flat_separations!`) takes
40 ns on Zen 3 with no gather, with equal values (the cluster timing job `vec2_1223183652_2534253` never started and was deleted, so the cluster value is unmeasured). The scalar
parts do not vectorise: `pair_action` and `interpolate_link` have no ymm instruction, 99 to 104 scalar double
operations and 19 to 29 conditional branches, and the geometry of `Reshape` and `Permute`
(`indexed_slice_pair_link_geometry!`, `@simd`) uses 2-wide vectors and no ymm. What prevents more: the table
interpolation has 64 data-dependent loads per link (a 4 × 4 × 4 stencil at an index that depends on the
distances), the beyond-table and core tests are branches, and the stride-3 array-of-structures layout of the
beads needs gathers or shuffles.

Bytes touched per attempt (computed): `Displace` reads the 3 M doubles of every kept neighbour, 1.5 KB for
M = 64, 24 cache lines, and the interpolation reads 16 runs of 32 B in a 450 KB table that stays in L2:
about 0.5 to 0.75 MB per attempt for 340 to 500 neighbours, from the L3 for N ≥ 2048 (the beads of N = 4096
take 6.3 MiB). `Reshape` and `Permute` read the beads of the window of each listed particle, 24 B per bead.

## Decision (proposed, a separate change after the move bodies of the lane primitives land)

In this order, each measured above:

1. **Read the cells whenever they are narrower than the grid, and bound the reach by the worldlines near the
   query, not by `max_radius`.** The per-cell bound of ADR 0127 gives the box. Condition on the cost
   (cells visited against N), not on `4 span^dim <= ncells^dim`. Bit-identical sets, so bit-identical chains
   except the partner order of `Permute`. Measured: `Reshape` 88 to 53 µs, `Permute` 73 to 57 µs at N = 4096,
   a sweep factor of 0.73 on top of compact, and the removal of the dependence of the N = 8192 sweep on the
   reach of the query. It belongs to PR #339's branch.
2. **Compact evaluation of the links** in `displace_worldline_links_uncached_dim!`, `pair_sum_trial!` and
   `cached_pair_sum`. Sweep 0.79 (He-4 4096), 0.75 (contact), 0.58 (Gaussian trap), bit-identical, no change of
   probability. It helps every class that has a finite-range table, most where the worldline bounds are wide
   against the range.
3. **The old side of the pair action from a sparse per-pair cache** (bound 0.73 of compact; cache upkeep
   by every move and by the worm moves is not measured). A design of its own; decide after 1 and 2.
4. **A layout of the beads or a separations kernel without stride-3 gathers** on Intel nodes (3.4 times
   locally on the kernel; the cluster timing decides), and the 4-wide interpolation (12 % of the Displace pair
   part for He-4, nothing for the contact and Gaussian classes).
5. **Hierarchical bounds** (bounds per segment of the worldline) to skip the neighbours with no link in the
   table: 82 to 98 % of the neighbours, which after compact are 37 % (He-4) to 85 % (Gaussian trap) of the time
   of a `Displace`.

Not recommended now: delayed acceptance (5 % of the He-4 sweep after compact, nothing elsewhere, and it
lowers the acceptance), threading one attempt (1.8 times on a fifth of the sweep; the parallel work is across
replicas, #144), a shorter list or a different cutoff (physics).

## Alternatives not adopted

- Cell list as the lever for dense long-range systems (ADR 0127's expectation): a scan under N = 4096 is
  the cost, not the cells' layout.
- Evaluating the potential from a table in r²: the He-4 and contact actions are already tables
  (`PairPotentialPropagator`, `ContactPropagator`), cubic in three variables and bilinear with an exponential;
  `PrimitivePairInteraction` has no pruning, so it is not a large-N class.
- A staged acceptance with an exact bound on the remaining terms: the extremes of the table beyond a radius
  give bounds many orders wider than Δ; only the two-stage rule is exact and it costs acceptance.

## Consequences

- The ADR 0127 table for He-4 at N ≤ 4096 measures a scan. The claim that the pair action dominates a
  `Displace` stays true (30 to 61 % of the sweep), but `Reshape` and `Permute` are 51 to 70 % of it and their
  cost is the query up to N = 4096.
- Reference results are unchanged by 1 (except the partner order of `Permute`) and by 2 and 4 to the
  rounding of the interpolation.
- Every claim of a speed-up at N = 8192 needs base and branch alternating in one job more than twice.

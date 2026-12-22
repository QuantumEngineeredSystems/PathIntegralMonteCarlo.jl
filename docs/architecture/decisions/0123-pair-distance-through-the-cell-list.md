# 0123: `PairDistance` through the cell list, and its mean square distance in O(N log N)

Status: accepted

## Context

Decision 4 of ADR 0121 named `PairDistance` as term 4 of the cost at large N: one call costs 54 s at He-4 N = 8192, more than the 4 N attempts between two samples (13.8 s), and its time grows as N^2.0. The observable returns two things from one loop over all M N (N - 1)/2 bead pairs: the histogram of the pairs closer than `rmax`, and the mean square minimum-image distance of all pairs, which `estimate(g)` reports. ADR 0100 left it at N² because truncating the loop to `rmax` would silently break `estimate(g)`.

`PairCorrelation` already served its histogram through the cell list (ADR 0100): `collect_pairs_within_cells!` lists the worldlines q > p with a bead possibly within `rmax` of a bead of p. The list indexes the worldline centre bead padded by the radius of the worldline, not the beads of each slice, so it cannot say which slice a close pair is on. A per-slice g(r) can still skip exactly every worldline pair whose centres are farther apart than rmax + radius(p) + radius(q): by the triangle inequality none of their beads is closer than rmax on any slice. What it cannot skip is the M slices of a listed pair. The list is a superset of the pairs in range (the near list is 11 times the ideal in ADR 0121), the slice loop over a listed pair then decides exactly.

## Decision

1. **The histogram uses the cell list wherever `PairCorrelation` does.** One predicate `pair_histogram_uses_cells(rmax, s)` replaces `pair_correlation_uses_cells`: the cell list is active, the action is `Primitive` (the other actions read shifted beads that the list does not index), at least two particles are present, and the neighbourhood of a worldline covers at most half of the grid (2 span^d ≤ ncells^d). Two folds, `fold_slice_pairs` (scan of one slice) and `fold_cell_pairs` (listed worldline pairs, then slices), are shared by `PairDistance` and `PairCorrelation`; each observable keeps only its own bin rule. A pair enters the histogram by the same test in both paths, `floor(sqrt(rr)/Δ) + 1 ≤ nbins`, so the counts are those of the scan; for the Primitive action every pair adds the same value to its bin, so the histogram is bit-identical. The padding keeps the 10⁻⁹ margin of ADR 0100.

2. **The rule is relaxed from 25 % to 50 % of the grid.** Forcing the cell path against the scan (contact gas, M = 20, one call): at 82 % of the grid it is 1.13 times slower (N = 256, rmax = 4: 1.55 ms against 1.37 ms); at 48 % it is 1.2 times faster (N = 1024, rmax = 12: 25.2 ms against 30.1 ms); at 16 % (N = 1024, rmax = 4) the whole call is 6.3 times faster than before the change. Break-even is at about 80 %, and 50 % keeps a margin. The 25 % rule of ADR 0096 compares one centre query against a linear scan of centres; here the alternative is a scan of M slices of every pair, so the cell path pays at a larger neighbourhood. `PairCorrelation` takes the new rule with the shared predicate and its counts do not change.

3. **The mean square distance is summed in O(N log N) per slice, in every path.** The squared minimum-image distance is a sum over axes, so Σ_{p<q} |x_p - x_q|²_min = Σ_axes Σ_{p<q} f(x_p - x_q) with f(d) = (d - L round(d/L))². On one axis the coordinates folded into [-L/2, L/2] and sorted give each pair a distance d ∈ [0, L] with f = d² for d ≤ L/2 and (d - L)² beyond. For each q the partners at d ≤ L/2 are a contiguous run of the sorted order that moves forward with q, so Σ f over the partners follows from running sums of y and y² of the run and of the rest (`sum_pair_squared_distances!`, the sort is `QuickSort` in the existing `work.pair_rr` buffer). This is an exact reorganisation up to floating-point rounding: against the double loop over all pairs it differs by 2 × 10⁻¹⁵ in relative terms (1, 2 and 3 dimensions, N = 40 to 80, M = 6). It is not bit-identical to the old estimate, which `ThermodynamicEnergy`, the chain and the recorded results do not depend on: the golden records hold chains and energies only and are unchanged. One implementation serves every action and every N, instead of the sum riding in the histogram loop of one path and not the other.

4. **The scan stays where it is the only correct or the cheaper path**: `Chin` and `TakahashiImada` (shifted beads), systems without a cell list (in 1D the hard-core pair potentials, `HardRodInteraction` and `LiebLinigerInteraction` have an infinite `interaction_range`, so no cell list exists there; so too with fewer than four cells per axis), and ranges whose neighbourhood covers more than half of the grid, in particular the default `rmax = L/2`. The scan now skips pairs with rr above (1 + 10⁻⁹) rmax² before the square root and the division.

## Measured

Contact gas of ADR 0121 (2D, density 1/4, M = 20, β = 2, `canonical_moves`, 3 to 4 sweeps of thermalisation, so the radii are not fully relaxed), one call of `observe!` on the development desktop, not the cluster CPU of ADR 0121 (best of 15 or 3), before and after, in ms, no allocation in either. `rmax = 4` is a range of the order of the interaction (histogram in 16 bins of the default 100); `rmax = L/2` is the default.

| N | rmax = 4, before | rmax = 4, after | path after | rmax = L/2, before | rmax = L/2, after |
|---:|---:|---:|---|---:|---:|
| 256 | 2.74 | 1.09 | scan | 4.57 | 3.19 |
| 1024 | 39.0 | 6.20 | cells | 79.8 | 50.5 |
| 4096 | 612 | 30.4 | cells | 1302 | 808 |

The slope of the call with rmax = 4 is 1.25 and 1.15 (N = 256 to 1024 to 4096) after, 1.9 and 2.0 before. At rmax = L/2 the histogram holds about π/4 of all pairs, so the cost stays proportional to the number of pairs in range, which is the number of pairs. The scan with the early filter is faster than before even there, because the old loop also summed the squared distances.

He-4 (3D, M = 64, shifted-force cut at 5 Å, 3 sweeps of thermalisation), ms, rmax = 5 Å and rmax = L/2:

| N | rmax = 5, before | rmax = 5, after | rmax = L/2, before | rmax = L/2, after |
|---:|---:|---:|---:|---:|
| 256 | 9.9 | 5.3 | 25.5 | 13.3 |
| 1024 | 149 | 98.7 | 449 | 250 |

Here the cell list has 4 and 7 cells per axis, the neighbourhood of rmax = 5 Å plus twice the maximum radius does not fit, and the scan runs; the gain is the early filter. At N = 8192 the neighbourhood (14 cells per axis, reach 4 cells) covers 27 % of the grid and takes the cell path under the new rule, which the old rule excluded; at N = 4096 it covers 55 % and the scan runs under both rules. Neither size was run locally (see the commands in the consequences).

**Equality.** `test/system/simd_cell_list_gr_adaptive_staging.jl` compares the histogram of `PairDistance` against a plain loop over `positions(s)` (counts, after a thermalisation, 1D, 2D and 3D, with the cell path in two 2D cases and one 3D case, and the scan with rmax close to L/2 and in every 1D case) and the mean square distance against the same loop (relative 10⁻¹⁰). With the padding of the neighbourhood removed from the cell query the test fails, so it detects a pair that the list misses. The existing exact-reference tests of `PairDistance` (harmonic pair, free particles on the torus, free bosons, grand-canonical mixture), the Takahashi-Imada and Chin scenarios, and the golden, allocation and inference gates pass.

## Not adopted

- **A per-slice cell list.** It would remove the M-fold slice loop over listed pairs and the factor 11 of the near list, but it needs one list per slice, updated by every move (ADR 0096, ADR 0121 decision 2). The call with rmax = 4 at contact N = 4096 now costs 30 ms against about 2.3 s for the 4 N attempts between two samples (140 µs per attempt, ADR 0121); a per-slice list can gain at most that 30 ms.
- **Dropping the half-grid rule.** At 82 % the cell path is 1.13 times slower than the scan.
- **Skipping the global mean for pairs beyond `rmax`, or sampling pairs.** `estimate(g)` stays the exact mean over all pairs; the sorted sum makes it O(N log N) without sampling or a change of the estimator, which decision 4 of ADR 0121 had expected to need.
- **Keeping the sum in the histogram loop of the scan.** It would leave two implementations of the same estimator that differ in rounding.
- **Cell-guided histograms for `Chin` and `TakahashiImada`.** The beads are read after a shift by a force that the list does not index; the list would need the padding enlarged by the largest shift, and the gain is bounded by the scan with the early filter.

## Consequences

- The cost of a `PairDistance` sample with a range of the order of the interaction grows as N^1.15 to 1.25 where the cell path serves it, so it no longer dominates the time between samples (30 ms at contact N = 4096). With the default `rmax = L/2` it remains proportional to the number of pairs, N², by construction; set `rmax` to the range of interest for large systems.
- `PairCorrelation` and `PairDistance` share one predicate and two folds; `pair_correlation_uses_cells` is gone. The unused helpers `bead_squared_distance` and `matrix_pair_squared_distance` of `observables.jl` predate this change and were left alone.
- `benchmark/large_n.jl` times a second `PairDistance` at `pd_rmax` (default 5 Å) next to the default one, so the report shows both ranges.
- Still to run on the cluster (He-4, the cell path at N = 8192 and the scan at 4096), before and after, from this commit and from its parent: `julia --project=. benchmark/large_n.jl helium <N> therm=8 chunks=1 drift=0 sweeps=1 repeats=1 obs_repeats=3 move_budget=2` for N = 4096 and 8192, reading `observable_PairDistance_s_per_call` and `observable_PairDistance_rmax5.0_s_per_call`.

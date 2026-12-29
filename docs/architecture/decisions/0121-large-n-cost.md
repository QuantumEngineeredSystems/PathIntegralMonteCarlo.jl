# 0121: The cost of one chain at N = 256 to 8192, its O(N) terms, and what the large-N core removes

Status: accepted

## Context

Roadmap item N7 of #146 asks for a measurement of one chain on near lists at N = 1024 to 8192, an account of the terms that grow with N, and a choice of the pair cache and the neighbourhood. It feeds Q1 (large-N core: cost slope at most 1.1 for N = 256 to 8192, under 1 GB at N = 8192 and M = 64) and replaces the 10⁴ to 10⁵ core-hours of Y1 (He-4 λ point) by a measured cost per sweep.

ADR 0096 chose `cache_pairs = false` above 2 MiB and a worldline-centre `CellList`; ADR 0100 truncated `Swap` and the observables on that list. ADR 0096 measured up to N = 4096 and its table already shows a per-step cost that grows with N (157 k steps/s at N = 64, 79 k at 1024, 24 k at 4096). Nothing was measured at N = 8192, no slope was fitted, and the issue lists the untruncated `Permute` and the O(N) bound scan as the remaining O(N) pieces.

## Method

**Workloads, fixed density, one chain, one thread, `canonical_moves` (`Displace`, `Reshape`, `Permute`).**

- *Contact gas*: the 2D gas of `benchmark/scaling.jl` and ADR 0096, `ContactInteraction(1.0; rmax = 1.5, ngrid = 32)`, density 1/4 (L = 2√N), M = 20, β = 2.
- *Bulk He-4*: `PairPotentialInteraction(AzizPotential(); rmax = 5.0, ngrid = 60, nangle = 16, nsquare = 8, cutoff = CutoffMode.ShiftedForce)`, n = 0.02198 Å⁻³ (L = (N/n)^(1/3) from 18 Å at N = 256 to 72 Å at N = 8192), λ = 6.0596 K Å², T = 2.17 K (β = 1/2.17 K⁻¹), M = 64, τ = 0.0072 K⁻¹. The cut at 5 Å is the established setup of `workloads/workloads.jl` (squared table, shifted-force cut so that the virial estimators exist); its shift changes the Hamiltonian, so the energies here (+6.7 to +7.4 K per particle) are not the physical ones and only the cost is the subject. A cut at 7 Å is timed as well.

**A sweep** is N (1 + 2 max(1, M/2)) attempts of `canonical_moves`, that is 21 N attempts for the contact gas and 65 N for He-4: on average every particle is displaced once and each window move is attempted M/2 times per displacement, as in `benchmark/scaling.jl`. Moves are chosen by their weights, so the number of each move in a sweep fluctuates. The timed sweeps run after thermalisation with the step sizes frozen (`measure!` without observables). The library's `sweep_steps` (4 N attempts) is the sampling interval of the observables and is not the sweep used here.

**Thermalisation.** 40 sweeps (contact, every N; He-4 at N ≤ 1024), 16 sweeps (He-4 at N = 2048 and 4096) and 8 sweeps (He-4 at N = 8192), in chunks with an energy check after each. A run of 2000 sweeps at N = 256 and of 400 sweeps at N = 1024 (He-4) times the same: 1.13 s and 7.7 s per sweep against 1.40 s and 6.6 s, with the same cycle statistics (mean cycle length seen by a particle 3.4 against 5.3 and 6.4 against 2.8), so the cost does not depend on how long the random start was relaxed. In every run the winding estimate is zero and the mean cycle length seen by a particle is 3 to 6 (longest cycle 62 at N = 1024), so these chains do not carry the long cycles of a superfluid; a `Displace` of a long cycle is therefore not measured here.

**Hardware.** Cluster `scc`, SGE queue `scc`, `-l cputype=haswell`: Intel Xeon E5-2680 v3 at 2.50 GHz (24 cores per node; the nodes are shared with other users' jobs), Julia 1.13.5, `JULIA_CPU_TARGET="generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1)"`, `JULIA_NUM_THREADS=1`, two slots requested per job, no precompilation on the compute nodes (`grep -c Rejecting` = 0 in the probe). All numbers below are from this CPU. The same job repeated on another node of the type differs by 10 to 30 % (contact N = 8192: 54.9, 43.3 and 48.5 s per sweep; He-4 N = 4096: 62.9 and 68.8 s; He-4 N = 8192: 224.5 and 313.5 s; the three repeats inside one job agree to 1 to 3 % for N ≥ 1024), so the slope uncertainties below include that spread only through the fit residuals. Exclusive nodes were requested for a second round and never started; the scatter above is the only measure of node noise.

**Scripts** (public API only): `benchmark/large_n.jl` (sweep time, time per move, observables, memory), `benchmark/large_n_profile.jl` (sampling profile with the samples of each move separated), `benchmark/large_n_common.jl`. The profile attributes each sample to the innermost frame of the package. Three further scripts used internals or patched them and are kept in the appendix as descriptions: a neighbourhood diagnostic, a cache-layout microbenchmark and a timing prototype of the proposed changes.

## Measured

### Baseline: time per sweep and memory

| workload | N | attempts per sweep | s per sweep (min to max of 3 in one job) | µs per attempt | `System` (MiB) |
|---|---:|---:|---|---:|---:|
| contact | 256 | 5 376 | 0.148 (0.139 to 0.160) | 27.6 | 0.31 |
| | 1024 | 21 504 | 1.09 (1.04 to 1.16) | 50.8 | 1.12 |
| | 2048 | 43 008 | 3.41 (3.34 to 3.43) | 79.4 | 2.21 |
| | 4096 | 86 016 | 12.0 (11.7 to 12.5) | 139.8 | 4.38 |
| | 8192 | 172 032 | 54.9 (54.3 to 55.6) | 319 | 8.72 |
| He-4 | 256 | 16 640 | 1.40 (1.26 to 1.65) | 84.2 | 1.93 |
| | 1024 | 66 560 | 6.60 (6.49 to 6.77) | 99.2 | 5.03 |
| | 2048 | 133 120 | 18.5 (18.45 to 18.58) | 138.8 | 9.18 |
| | 4096 | 266 240 | 62.9 (62.6 to 63.4) | 236 | 17.5 |
| | 8192 | 532 480 | 224.5 (223.4 to 227.7); 313.5 in a second job | 422; 589 | 34.0 |

The peak resident set of the process is 541 to 575 MiB at every N and in both workloads: the Julia runtime and the table, independent of N. With `cache_pairs = false` the memory criterion of Q1 (under 1 GB at N = 8192, M = 64) is met by 34 MiB of state and 0.57 GB at peak; the dense cache of ADR 0096 would be 69 GB.

### Cost slope per sweep

OLS of ln(time per sweep) on ln N through the medians of the first job at each N (both He-4 jobs at N = 8192 enter as separate points), with the standard error of the slope; "local" is the slope between neighbouring N.

| fit | contact | He-4 |
|---|---|---|
| N = 256 to 8192 | 1.69 ± 0.09 | 1.54 ± 0.11 |
| N = 1024 to 8192 | 1.88 ± 0.09 | 1.80 ± 0.10 |
| N = 2048 to 8192 | 2.00 ± 0.11 | 1.94 ± 0.16 |
| local slopes, 256 to 8192 | 1.44, 1.64, 1.82, 2.19 | 1.12, 1.48, 1.77, 1.84 to 2.32 |
| all repeats as separate points | 1.70 ± 0.05 | 1.54 ± 0.10 |

The slope rises with N toward 2 in both workloads: the cost per attempt grows without bound, and Q1's criterion of 1.1 is far from met (the contact gas reproduces the trend of ADR 0096, 24 k steps/s at 4096, here 7.2 k on a slower core). A cut at 7 Å costs 1.6, 1.2 and 1.5 times as much at N = 1024, 4096 and 8192 (10.8, 75.3 and 343 s per sweep).

### Time per move and per observable

Microseconds per attempt of one move alone on the thermalised configuration (acceptance in brackets), and seconds per call of the observables (the default sampling interval is 4 N attempts):

| workload | N | `Displace` | `Reshape` | `Permute` |
|---|---:|---|---|---|
| contact | 256 | 144 (0.55) | 15.1 (0.87) | 22.1 (0.24) |
| | 1024 | 196 | 16.0 | 69.3 |
| | 2048 | 156 | 16.8 | 127 |
| | 4096 | 349 | 18.6 | 240 |
| | 8192 | 477 (0.50) | 33.6 (0.87) | 562 (0.25) |
| He-4 | 256 | 1911 (0.41) | 50.5 (0.70) | 56.3 (0.002) |
| | 1024 | 1716 | 56.4 | 91.9 |
| | 2048 | 1424 | 62.5 | 175 |
| | 4096 | 1984 | 82.2 | 326 |
| | 8192 | 1920 (0.49) | 78.9 (0.70) | 690 (0.012) |

| workload | N | `ThermodynamicEnergy` | `CentroidVirialEnergy` | `PairDistance` | `WindingSuperfluidFraction` |
|---|---:|---:|---:|---:|---:|
| contact | 1024 | 0.0093 | | 0.149 | 0.00015 |
| | 4096 | 0.046 | | 2.72 | 0.00064 |
| | 8192 | 0.170 | | 11.8 | 0.0020 |
| He-4 | 1024 | 0.102 | 0.163 | 0.723 | 0.00067 |
| | 4096 | 0.586 | 0.844 | 12.7 | 0.0031 |
| | 8192 | 1.49 | 2.05 | 54.0 | 0.0063 |

Slopes: `Reshape` per attempt grows as N^0.1 to 0.2, `Displace` as N^0 (He-4) to N^0.3 (contact), `Permute` as N^0.86 (contact) and N^0.63 (He-4) over the range and as N^1.1 to 1.2 between 4096 and 8192; the energies, the virial and the winding as N^1.0 to 1.2; `PairDistance` as N^2.0 (±0.04). At the default sampling interval one sample at He-4 N = 8192 costs `ThermodynamicEnergy` 1.5 s and `CentroidVirialEnergy` 2.1 s against 13.8 s for the 4 N attempts between samples (11 % and 15 %), and `PairDistance` 54 s (390 %).

### The neighbourhood

`ncells` is the grid per axis of the cell list, `k` the integer reach of the query, `near` the mean length of the near list of a worldline (the exact `mark_within!` result), `ideal` the number of worldline centres within the interaction range of a centre, `t` one call of `mark_within!`. "Cells" says whether the query takes the cell path (needs 2k + 1 < ncells and 4 (2k + 1)^d at most the number of cells, ADR 0096).

| workload | N | ncells | k | cells | near | ideal | t (µs) | worldline radius, mean / max |
|---|---:|---:|---:|---|---:|---:|---:|---|
| contact | 256 | 21 | 5 | no | 20.0 | 1.8 | 1.5 | 1.6 / 4.0 |
| | 1024 | 42 | 5 | yes | 20.1 | 1.8 | 5.0 | 1.6 / 3.6 |
| | 4096 | 85 | 6 | yes | 19.1 | 1.8 | 7.3 | 1.6 / 3.9 |
| | 8192 | 120 | | yes | 18.5 | 1.8 | 4.7 | 1.6 / 4.2 |
| He-4 | 256 | 4 | 3 | no | 124 | 11.5 | 1.8 | 3.0 / 5.3 |
| | 1024 | 7 | 3 | no | 123 | 11.5 | 10.8 | 2.9 / 6.2 |
| | 2048 | 9 | 3 | no | 124 | 11.5 | 17.8 | 3.0 / 6.1 |
| | 4096 | 11 | 3 | no | 127 | 11.5 | 39.8 | 3.0 / 6.6 |
| | 8192 | 14 | 4 | no | 130 | 11.5 | 86.4 | 3.0 / 7.4 |

Three facts follow. (i) The near list is 11 times the ideal for both workloads, at every N: a window is listed against every worldline whose centre lies within the window radius, the interaction range, the radius of the worldline and `max_radius`, and worldline radii (He-4 median 2.8 Å, 99th percentile 5.3 Å, maximum 6 to 7 Å) are of the order of the range. (ii) For He-4 the cell path is off at every N of the study, because the 25 % rule 4 (2k + 1)³ ≤ ncells³ needs ncells ≥ 15 at k = 3 and 4, that is N ≥ 10⁴; `mark_within!` is then the linear scan, 1.8 µs at N = 256 and 86 µs at N = 8192 (slope 0.9). At N = 8192 the reach flips between 3 and 4 with `max_radius`, so the path taken depends on the configuration. (iii) The maximum radius, which pads every query, grows with N (He-4 5.3, 6.2, 6.1, 6.6, 7.4 Å), because it is an extreme of N worldlines. `recompute_max_radius!`, the O(N) rescan when the holder of the maximum shrinks, costs 4.7 µs at N = 8192 and is below 0.05 % of the samples; `refresh_bounds!` and `cell_update!` are below 0.2 %.

### Profile: where the time goes

Share of the samples of `measure!` in which a function is on the stack, in percent (profile jobs of 60 to 300 s after 12 sweeps of thermalisation).

| workload | N | `attempt!(Permute)` | of it: `torus_log_propagator` | of it: `normalise_weights!` | `attempt!(Reshape)` | `attempt!(Displace)` | `mark_within!` | `cached_pair_sum` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contact | 256 | 43.2 | 22.6 | 6.8 | 29.6 | 27.1 | 8.6 | 13.3 |
| | 1024 | 62.7 | 38.6 | 13.2 | 15.9 | 21.1 | 11.9 | 5.9 |
| | 4096 | 85.4 | 59.2 | 16.4 | 6.4 | 8.2 | 5.4 | 2.2 |
| | 8192 | 88.8 | 64.2 | 16.9 | 3.6 | 7.5 | 3.5 | 1.2 |
| He-4 | 256 | 30.0 | 20.9 | 1.5 | 24.0 | 45.9 | 1.9 | 13.1 |
| | 1024 | 58.0 | 46.1 | 3.2 | 23.1 | 18.8 | 4.5 | 10.9 |
| | 4096 | 72.5 | 50.5 | 11.9 | 16.4 | 11.0 | 9.2 | 6.2 |
| | 8192 | 81.8 | 58.5 | 14.4 | 10.6 | 7.6 | 6.6 | 4.2 |

The permutation weights are the O(N) term: `Permute` runs four passes over all N particles per attempt (two torus propagators per particle for the forward weights, an exponential and a running sum, and the same for the weights of the proposed configuration). One pass of propagators and exponentials costs 13, 51, 99, 184 and 338 µs at N = 256 to 8192 for the contact gas and 33, 81, 132, 285 and 557 µs for He-4: exactly linear above N = 1024. Together with `normalise_weights!` and `draw_categorical` they are 82 % (contact) and 74 % (He-4) of the sweep at N = 8192. Everything else in a move (`Displace` and `Reshape` and the rest of `Permute`) works on the near list and is N-independent per attempt up to the cache effect below.

### Memory layout

A pass over one slice of all N worldlines, the access of the permutation weights and of `slice_squared_distances!` (a throwaway microbenchmark run on the same CPU): positions stored as (dim, M, N), as `System` does, against (dim, N, M).

| (dim, M) | N | worldline-major (ns per particle) | slice-major (ns per particle) |
|---|---:|---:|---:|
| (2, 20) | 256 | 3.05 | 3.03 |
| | 1024 | 3.21 | 2.94 |
| | 4096 | 4.97 | 2.94 |
| | 8192 | 4.98 | 2.92 |
| (3, 64) | 1024 | 6.32 | 3.28 |
| | 4096 | 6.16 | 3.24 |
| | 8192 | 6.16 | 3.25 |

The strided pass is 1.7 (contact) to 1.9 times (He-4) slower than the contiguous one once the positions leave the second-level cache (the He-4 array is 1.6 MB at N = 1024 and 12.6 MB at N = 8192).

### What removing the terms buys (timing prototype, not a sampler)

To measure the sweeps that Q1 aims at before writing Q1, `Permute` was replaced outside `src/` by a version that takes the weights over the candidates within 6σ of the window start (`collect_swap_candidates!`, the same routine as the truncated `Swap`), and the cell predicate and the padding were relaxed in steps. The prototype omits the reverse-membership rejection, so it does not satisfy detailed balance; it times the code path. Seconds per sweep, same protocol:

| N | contact: baseline | A: truncated `Permute` | He-4: baseline | A: truncated `Permute` | B: A and the 25 % rule dropped | C: B and the padding fixed at 5.5 Å (unsafe, timing only) |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.148 | 0.093 | 1.40 | 0.96 | | |
| 1024 | 1.09 | 0.584 | 6.60 | 5.71 | 4.58 | 4.62 |
| 2048 | 3.41 | 1.74 | 18.5 | 12.7 | 12.3 | |
| 4096 | 12.0 | 2.63 | 62.9 | 35.5 | 24.0 | 27.7 |
| 8192 | 54.9 | 5.83 | 224.5 and 313.5 | 68.9 | 67.3 | 57.9 |
| slope, 256 to 8192 | 1.69 ± 0.09 | 1.19 ± 0.08 | 1.54 ± 0.11 | 1.25 ± 0.03 | 1.26 ± 0.07 (1024 to 8192) | 1.23 ± 0.06 (1024 to 8192) |
| last local slope | 2.19 | 1.15 | 1.84 to 2.32 | 0.96 | 1.49 | 1.07 |

Truncating `Permute` gives 9.4 times at contact N = 8192 and 3.3 to 4.5 times for He-4 (against the two baseline jobs). For He-4 it leaves the linear scans of `mark_within!`, `slice_squared_distances!` and of the candidate collection (the cell path is off), which are about 40 % of the sweep at N = 4096 in profile A (`mark_within!` 18 %, the truncated `Permute` 40 %, most of it its candidate scan: `squared_distance` and `min_image` are 21 % of the samples as innermost frames); dropping the 25 % rule (B) removes them and gains 1.5 times at N = 4096 and 1.25 times at N = 1024, but at N = 8192 the cell path is already taken at times and B equals A. With the cells on, neighbour visits are 47 % of the He-4 sweep at N = 8192 (`fold_neighbor_cells`: `mark_within_cells!` 22 %, `visit_swap_cell!` 21 %), because a query of reach 3 to 4 visits 343 to 729 cells of 5 Å for 130 listed worldlines. A fixed padding (C) gains at most 15 %, within the node scatter, so the growth of `max_radius` is not the limiting term. What remains after A to C is a growth of the cost per attempt by about 2 between N = 256 and 8192 (contact 17 to 34 µs, He-4 58 to 109 to 129 µs), concentrated in `Reshape` (48 to 80 µs) and `Displace` (1.25 to 1.9 ms) of He-4, whose near lists have the same length at every N. The layout measurement above is the only candidate it identified (the factor 1.7 to 1.9 per streamed element has the right size); no experiment isolated it, since the layout cannot be changed outside `src/`.

### Ranked O(N) terms at N = 8192 (He-4, with the contact gas in brackets)

| # | term | where | share of the sweep | own scaling | removal |
|---:|---|---|---:|---|---|
| 1 | permutation weights: 4 passes over all N particles per attempt | `attempt!(::Permute)` | 74 % (82 %) | N¹ | truncated `Permute` with Σ/Σ′ (prototype A: 3.3 to 4.5× He-4, 9.4× contact) |
| 2 | linear scan of centres behind the 25 % rule: `mark_within!`, `slice_squared_distances!`, the `Swap`-style candidate scan | `pruning.jl` | 7 % at 8192, 9 % at 4096, about 40 % at 4096 once 1 is gone | N^0.9 | drop the rule (prototype B: 1.25 to 1.5× at N = 1024 to 4096) |
| 3 | cache and memory layout of the per-attempt work | `Displace`, `Reshape`, `Permute` bodies | the residual growth by about 2 of the cost per attempt | N^0.2 to 0.3 per attempt | unmeasured; test a cell-ordered storage |
| 4 | `PairDistance` (all pairs) | `observables.jl` | 390 % of the time between samples, 113 % (contact) | N² | cell histogram, global mean by subsampling |
| 5 | `ThermodynamicEnergy`, `CentroidVirialEnergy` | `observables.jl` | 11 % and 15 % of the time between samples | N^1.1 to 1.2 | none needed; thin the sampling |
| 6 | cell neighbourhood visits (after 2) | `fold_neighbor_cells` | 47 % after B, per attempt independent of N | N⁰, grows slowly with `max_radius` | smaller cells or per-bead grid, not justified yet |
| | **not O(N)** | `recompute_max_radius!`, `refresh_bounds!`, `cell_update!`, `collect_cycle!`, `commit_*`, the old-link evaluation of `cached_pair_sum` | below 0.2 % (the last 4 % at 8192, 14 % after B) | | |

The audit of the issue is thus confirmed for `Permute` (1) and for the bound scan (2), and the other suspected terms are measured to be negligible: the maintenance of `max_radius` (0.0 %), the bound refresh (0.1 %), the cell update (0.0 %) and cycle collection (0.0 %, cycles are short here).

## Decision

1. **Truncate `Permute` (term 1).** The weights run over C = {k : d_torus(x₁, E_k) ≤ R} with R = 6σ, σ² = 2λ m τ (m links of the window), found through the cell list as `collect_swap_candidates!` does for `Swap`. The acceptance keeps the form of ADR 0100 and the present code, min(1, Σ/Σ′ · exp(…)), with Σ over C in the old and Σ′ over C′ = {k : d_torus(x₁, E′_k) ≤ R} in the new configuration, and rejects when d_torus(x₁, E₁) > R, which is the condition that n₂ is in C′ (in the new configuration the chain n₂ ends where the chain n₁ ended). The truncation changes the proposal only, so it is exact whatever R; R only sets the acceptance. It must come with a stationarity test with `Permute` dominating the chain against an exact finite-M result, and its derivation in `docs/derivations.md`, as the rules of AGENTS.md require. The measured gain at N = 8192 is a factor 3.3 to 4.5 (He-4) and 9.4 (contact gas) on the sweep, and the slope between 4096 and 8192 drops from 1.8 to 2.3 to 1.0 to 1.15.

2. **Drop the 25 % rule of the cell predicate (term 2), keep the worldline-centre `CellList` of ADR 0096 as the neighbourhood.** *Withdrawn by ADR 0122: against the vectorised scan that came with the truncated `Permute`, the cell query without the rule is slower at every N measured.* The query takes the cell path whenever 2k + 1 < ncells, and the scan below that. Prototype B gains a factor 1.25 to 1.5 at N = 1024 to 4096 for He-4. The list stays a list of worldline centres padded by the radius: a per-bead (per-slice) grid is not adopted, because the largest gain an ideal neighbourhood could bring is bounded by the time spent on listed worldlines that turn out to be out of range, which the profile puts at 10 to 15 % (`indexed_slice_pair_link_geometry!` and the rejected part of the pair loops), plus the 47 % of the neighbour visits, and it would add a cell update to every accepted bead write at every N, which ADR 0043 and ADR 0096 rejected for the same reason. A fixed padding with an outlier list instead of `max_radius` is not adopted: prototype C is within the scatter of B.

3. **No pair cache at large N (the slot-indexed cache of Q1 is dropped from its scope).** `cache_pairs = false` stays the rule above the budget of ADR 0096. The memory criterion is met without a cache (34 MiB of state, 0.57 GB at peak, N = 8192, M = 64), and the evaluation of the old links, which a cache would save, is 4 % of the sweep at N = 8192 now and 13 to 14 % after the changes 1 and 2 (`cached_pair_sum` 12.7 % and 14.2 % in the profiles of prototype B). A slot-indexed cache would replace those links by reads of memory that is cache-cold at that size, needs invalidation on every accepted move of a neighbour, and cannot save more than that share. It is to be reconsidered only if the old-link share exceeds 20 % of a sweep after Q1.

4. **Make the O(N²) observable cheap or rare (term 4).** `PairDistance` costs 54 s per call at He-4 N = 8192, more than the 4 N attempts between samples at the default interval. Q1 splits it into the histogram of pairs below `rmax`, accumulated by the cell list, and the global mean-square distance, which is the only reason ADR 0100 left it at N². The global mean is computed from a random sample of pairs of fixed size, or dropped from the default estimates; this is a change of an estimator and needs its own ADR. The other observables stay as they are and are sampled at an interval chosen for the cost (a few percent of the sweep).

5. **First experiment of Q1 after 1 and 2: the memory layout (term 3).** The cost per attempt still grows by about 2 between N = 256 and 8192 in the prototypes. The test is a storage order of the worldlines by cell, with a label indirection that keeps the labels, the permutation and the ascending order of the near lists unchanged, against a slice-major array for the passes that read one slice of many worldlines. The measure is microseconds per attempt at N = 1024 and 8192 on the same CPU, not the layout microbenchmark. If the growth stays above 1.3, the slope of 1.1 is out of reach at this memory size and the criterion is to be restated.

6. **State the criterion of Q1 against what the prototypes reach.** The prototypes A to C have a slope of 1.19 ± 0.08 (contact) and 1.23 to 1.26 (He-4) between N = 256 and 8192, and about 1.0 to 1.15 between 4096 and 8192. The criterion of at most 1.1 for N = 256 to 8192 therefore needs decision 5 to succeed as well; until that is measured, Q1 reports the slope for 256 to 8192 and for 2048 to 8192 side by side, with the spread of repeats on at least two nodes, and the memory criterion is already met.

## Not adopted

- **A dense or slot-indexed pair cache** (decision 3): at most 13 to 14 % to gain, N-dependent invalidation, cache-cold reads.
- **A per-slice cell list** (decision 2): the bound on its gain is smaller than its update cost at small N, as in ADR 0043 and ADR 0096; the 47 % of neighbour visits after the change 2 is the number to beat if it is revisited.
- **A cap on the worldline radius with an outlier list** (decision 2): no gain beyond the scatter (prototype C).
- **Truncating `PairDistance` to `rmax` and keeping the global mean as it is** (decision 4): breaks `estimate(g)`, as ADR 0100 found.
- **Sampling the observables less often as the whole answer to term 4:** the cost of one `PairDistance` sample is N², so no interval makes the slope 1.
- **Hard-wiring R = 6σ for `Permute`:** the radius only enters the acceptance and may be tuned by measurement; 6σ is chosen as in ADR 0100.

## Consequences

- The measured per-sweep cost of one chain on one Haswell core (Intel Xeon E5-2680 v3, 2.5 GHz) is the table of the Measured section; the numbers for Y1 follow below.
- Q1 changes: truncated `Permute` with its stationarity test and derivation (1), the predicate of the cell path (2), no pair cache (3), the cheap `PairDistance` (4), the layout experiment (5), and its criterion stated as in (6).
- Nothing in `src/` changes with this ADR.

### Cost of the He-4 λ-point run (Y1)

Core-hours per 10⁴ sweeps of one chain at T = 2.17 K, M = 64, shifted-force cut at 5 Å, on the CPU above (sweep = 65 N attempts; one core-hour is 3600 s on one core). "Now" is the baseline; "after Q1" is the prototype B or C at N ≤ 8192 (the faster of the two where both exist) and for N = 16384 an extrapolation with the fitted slope; the baseline at N = 8192 is the mean 269 s of the two jobs and at N = 16384 it is extrapolated with the slope 1.9 of the fit from 2048.

| N | s per sweep now | core-h per 10⁴ sweeps now | s per sweep after Q1 (prototype) | core-h per 10⁴ sweeps after Q1 |
|---:|---:|---:|---:|---:|
| 1024 | 6.6 | 18 | 4.6 | 13 |
| 2048 | 18.5 | 51 | 12.3 | 34 |
| 4096 | 62.9 | 175 | 24.0 | 67 |
| 8192 | 269 | 747 | 57.9 | 161 |
| 16384 (extrapolated) | 1000 | 2780 | 140 | 390 |
| sum of the five sizes | | 3770 | | 663 |

The number of sweeps is not measured here (no autocorrelation time of the superfluid density was measured, and the chains above have no winding), so the estimate is a rate, not a total: a finite-size scan over these five sizes and eight temperatures costs 3.0 × 10⁴ core-hours per 10⁴ sweeps per point now and 5.3 × 10³ after Q1; at 2 × 10⁴ sweeps per point it is 6 × 10⁴ core-hours now and 1.1 × 10⁴ after Q1, inside the 10⁴ to 10⁵ range of the roadmap, with the lower end reached only after Q1. The same estimate on a newer core scales with its speed, which was not measured. Two things can move it: a run that reaches the superfluid long-cycle regime (a `Displace` of a long cycle moves every member, not measured), and a tail cut larger than 5 Å (7 Å costs 1.2 to 1.6 times as much now).

## Appendix: reproducing

- `julia --project=. benchmark/large_n.jl <contact|helium> <N> [therm=] [sweeps=] [repeats=] [rmax=] [cutoff=sf|hard] [chunks=] [drift=] [obs_repeats=] [move_budget=]` prints the sweep, move and observable timings of the tables. The baseline used `therm=40 sweeps=3 repeats=5` for the contact gas at every N, `therm=40 sweeps=3 repeats=5` for He-4 at N ≤ 1024 and `therm=16 sweeps=2 repeats=3 obs_repeats=3` for He-4 at N ≥ 2048 (the 313.5 s job at N = 8192); the 224.5 s job at N = 8192, whose per-move and observable timings are tabulated, used `therm=8 chunks=1 drift=0 sweeps=2 repeats=3 obs_repeats=1 move_budget=2`. The repeats at N = 4096 and 8192 of the contact gas used `therm=16 sweeps=2 repeats=3`.
- `julia --project=. benchmark/large_n_profile.jl <workload> <N> therm=12 seconds=60|300` prints the three profile tables (inclusive, self, and inclusive within each move).
- Neighbourhood diagnostic: builds the system as above and calls `cells_active`, `mark_within!`, `recompute_max_radius!`, `refresh_bounds!` and the weight loop of `Permute` through the module's internals, with the cell predicate evaluated as in `pruning.jl`.
- Layout microbenchmark: one pass of squared distances over slice j of an array (dim, M, N) against (dim, N, M), 2000 repetitions, eight slices.
- Timing prototypes: `attempt!(::Permute, ::System)` re-evaluated in the module with the two N-loops replaced by the candidates of `collect_swap_candidates!` with R = 6σ, for A; the condition `span < nc && 4 * span^s.dim <= length(cl.head)` replaced by `span < nc` in `mark_within!` and `collect_swap_candidates!`, for B; and `cl.max_radius[]` replaced by `min(cl.max_radius[], 5.5)` in those two, for C. Not samplers: A to C accept `Permute` without the reverse-membership rejection and C prunes worldlines of radius above 5.5 Å that it should not.
- Jobs: `qsub -q scc -pe smp 2 -l cputype=haswell -l h_rt=...`, one job per N and workload, Julia 1.13.5 from juliaup with `--compiled-modules=strict`, a clone of the branch at the commit that holds the scripts, `Manifest.toml` copied from the development machine.

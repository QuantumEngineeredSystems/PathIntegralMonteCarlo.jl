# 0171: Point-to-cell bounds of the cell list and two-ball Displace queries

Date: 2026-12-29
Status: Accepted
Related: ADR 0121, ADR 0127, ADR 0129, ADR 0153, ADR 0164, ADR 0170

## Context

Every finite-range query should cost O(1) per attempt at fixed density. Three things stood in the way.

- A query bounded the distance to a cell by the gap between that cell and the cell of the query point, as if the point sat on the nearest border. The 27 cells around the point then all have distance zero, and about half of the cells that are read cannot hold a worldline in range.
- The slabs of the event chain did not use `cell_radius`, the largest worldline bound of a cell, and read the centre bead and bound of every candidate from the configuration arrays.
- `Displace` listed one ball of radius r_p + δ around the old centre, which covers the box for a long shift δ. A dilute gas accepts more than the 20 to 30 % target of ADR 0129 at every step, so tuning drives the step to L/2, where the move costs O(N).

## Decision

### 1. The distance from a point to a cell

On each axis the query point x lies in cell c0, at distances `below` and `above` from its two borders (`cell_offset`). The distance along the axis to any point of another cell c, for nc cells of width w, is at least (`point_axis_gap`)

- on a periodic axis, min((n - 1) w + above, (nc - n - 1) w + below) with n = mod(c - c0, nc);
- on an open axis, (c - c0 - 1) w + above for c > c0 and (c0 - c - 1) w + below for c < c0.

On an axis with one cell the only cell is c0 and the bound is zero; with two cells both ways round are counted.

The edge cells of an open axis hold every bead beyond the grid. As a target, such a cell faces the point with its inner border, which is its nearest part wherever its beads are. As the cell of the point, the clamp in `cell_offset` puts a point beyond the grid on the outer border, which is closer to every other cell than the point is. The bound is a lower bound in both cases.

A worldline q stored in the cell has its centre bead there, and its bound is at most `cell_radius` of the cell, which every write of a worldline keeps exact. So a cell whose squared distance, summed over the axes, exceeds (R + range + `cell_radius` + pad)² holds no worldline within reach of the ball (x, R). The pad of 10⁻⁹ cell widths covers the rounding of the borders: with at most 65536 cells, that is above 10⁻¹⁴ of the axis. Planes and rows of cells are left out by the same test with `max_radius`, before their cells are visited. While a worldline is spilled the queries scan, as before.

### 2. The slabs of the event chain

`ec_collect_slab!` leaves out a cell when it is transversely farther from p than reach + `cell_radius` + pad, or when it lies farther than that behind p and farther than that plus the horizon ahead of it. On a periodic axis both ways round are measured; on an open axis a cell is either ahead or behind (`ray_gaps`). The remaining candidates are read from the slots of the cell.

### 3. The candidates of a displacement

A pair (p, q) has a nonzero action before the shift only if q is within reach of the old worldline, and after it only if q is within reach of the shifted one. The shift is rigid, so the shifted worldline has the bound r_p up to the rounding ε of the shift (`shift_rounding`). `apart_displaced` tests both, and a pair apart in both has exact zeros in both configurations: the same candidates serve the old and the new weight, and the reverse move has the same set.

`mark_displaced!` lists the candidates for `Displace`, for the trials of `MultiTryDisplace` on the host and for the stages of `DelayedAcceptance` around it, on the host and in a workgroup kernel. Below a shift of 0.4 (r_p + range) it lists one ball of radius r_p + δ + ε, and beyond it the union of the two balls, whose cost does not depend on δ. The second pass leaves out what the first one listed, by the same test, so the list needs no further memory.

## Measured

One chain, one thread, the workloads of `benchmark/large_n_common.jl` with `canonical_moves`. The code before and after ran alternately in one job on one node, each run twice; the two times of a pair agree to 5 % or better, and their mean is given.

Tuned steps, frozen while measuring. Both codes make the same chain, so the step, the energy and its error are equal, and the ratio of the times is the ratio of the efficiencies:

| workload | N | step | s per sweep | gain | µs per `Displace` |
|---|---:|---:|---|---:|---|
| contact gas (2D) | 1024 | 32.0 | 2.81 to 0.755 | 3.7 | 1502 to 157 |
| contact gas (2D) | 4096 | 64.0 | 29.8 to 3.28 | 9.1 | 6590 to 218 |
| soft gas in a trap (3D) | 4096 | 22.4 | 20.1 to 5.82 | 3.5 | 3383 to 133 |

A second job, on another node:

| workload | N | step | s per sweep | gain | µs per `Displace` | µs per `Reshape(4)` |
|---|---:|---:|---|---:|---|---|
| contact gas (2D), fixed step | 4096 | 6.5 | 2.12 to 1.76 | 1.21 | 184 to 111 | 7.4 to 7.0 |
| He-4 (3D), tuned | 4096 | 0.276 | 23.1 to 21.4 | 1.08 | 1624 to 1550 | 35.8 to 30.7 |

The large gains are those of long shifts, whose query no longer covers the box. A short shift, as in the liquid, gains from the point-to-cell bounds alone. An `EventChainDisplace(1.0)` in He-4 fell from 34.8 to 25.8 ms.

## Not adopted

- **A cap on the tuned step** at twice the larger of the cell width and the mean spacing of the worldlines. With the two-ball query a `Displace` at step 64 in the contact gas costs 1.4 times one at step 4, and the cap gains nothing overall. At N = 4096, time × (error of E/N)² is 0.00106 s at step 64 and at step 4 in the contact gas, and 0.17 s at step 22 and 0.15 s at step 7.5 in the trap, equal within the uncertainty of the error estimate. The capped chain in the trap needed about twice as many sweeps to equilibrate.
- **Listing both balls and removing duplicates.** The list could exceed its N + 1 entries and would need a second buffer.

## Consequences

- A query returns the same set on the cells and on the scan, and a chain is the same on both, and the same as without pruning.
- `MultiTryDisplace` queries each trial and each reference on its own, as `Displace` does, with twice the rounding for a reference, which is shifted twice. A workgroup kernel lists one ball that holds all its trials, since its lanes share one list, so there the cost still grows with the step.

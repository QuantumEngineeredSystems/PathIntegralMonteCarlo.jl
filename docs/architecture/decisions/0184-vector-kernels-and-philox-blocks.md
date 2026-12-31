# 0184: Vectorised tabulated potential kernels and full-block Philox draws

Date: 2026-12-30
Status: Accepted
Related: ADR 0087, ADR 0098, ADR 0114, ADR 0128, ADR 0153, ADR 0163

## Context

1. **Tabulated pair actions.** Liquid helium on a `PairPotentialPropagator` spends most of its time
   in the 4 x 4 x 4 Lagrange stencil of the table. A nested scalar loop over three indices, with a
   division by the radial step per lookup, is not vectorised. A link with an end beyond the range
   passes through the link geometry and the pair action before it returns zero. The four spline
   coefficients of a `TabulatedPairPotential` interval, kept in four vectors, are read from four
   cache lines.
2. **Philox blocks.** A Philox4x32-10 block holds 128 bits, enough for two `Float64` deviates. A
   scalar draw reads one half and discards the other, apart from the wedge test of the ziggurat.

## Decision

1. **Contraction along the angle.** `contract4_tricubic` and `contract4_tricubic_and_derivs` contract
   the two radial axes first and keep the four consecutive angular nodes as lanes, written with
   `muladd`. They dispatch on `IndexStyle`: linear indices for dense tables, views of one level of a
   multi-τ table included, and Cartesian indices otherwise. `PairTableGrid` stores `inv_Δr`. The
   single-τ and multi-τ lookups share `pair_action_table` and `pair_action_derivative_table`. The
   stencil has a fixed width of four, so there is no remainder loop.
2. **Links beyond the range.** `link_zero_beyond_range(U)`, `false` by default, declares that a link
   with an end beyond `interaction_range(U)` has zero action. It holds for the contact and
   pair-potential propagators without a core, for a scaled interaction that is zero or wraps one of
   them, and for an `InteractionSum` when it holds for every term. The pair loops skip such links. A
   core is never skipped, not even one that a user type encodes in `pair_action == -Inf` alone.
3. **Packed spline.** `TabulatedPairPotential` stores its coefficients in one `4 x (n - 1)` matrix, a
   column of 32 bytes per interval.
4. **Paired draws.** `draw_uniform2` and `draw_normal2` turn both halves of a block into two
   deviates; a normal whose half falls outside the fast path of the ziggurat draws blocks of its own.
   For any other generator they are two scalar draws in sequence. The bridges and free walks
   dispatch on the generator: a `PhiloxStream` writes its deviates ahead by pairs, and any other
   generator draws each one at its step, so the chains of a `System` on `Xoshiro` keep their draw
   order and their speed. `draw_shift!` and `draw_shift_and_uniform!` serve the host moves and the
   workgroup kernels; `cb_draw_normals`, `cb_draw_shift` and `cb_draw_shift_and_uniform` serve the
   checkerboard.
5. **No `@fastmath`.** `muladd` lets the compiler fuse a product and a sum, which changes the rounding
   of the last bits between processors with and without fused operations, and nothing else. A kernel
   and the host may fuse differently, so `check_invariants` compares a cached pair action with a
   tolerance relative to the largest action of the configuration and to the terms that the shift of
   a cutoff cancels. Between a host without fused operations and a fused kernel the
   largest difference measured is 2.4 machine epsilons of the largest cancelling term for a tabulated
   potential with a shifted force, and 3 % of the tolerance for a helium table.

## Not adopted

- **Batches of four active pairs for `TabulatedPairPotential`.** Most candidate pairs lie beyond the
  range, and the branches and buffer writes of the batching cost more than the evaluation saves.
- **Three-dimensional indices in the dense contraction**, which the compiler vectorises less well.
- **An inlined slow path of `draw_normal2`**, which spills registers in the bridge loop.
- **An anisotropic propagator that declares `link_zero_beyond_range`.** Its lookup is a different
  kernel.

## Consequences

- The draw order of `PhiloxStream` and `CellStream` chains is that of the pairs, which the records
  `checkerboard_2D_chain`, `checkerboard_3D_chain` and `tempering_batch_chain` hold.

Times without and with the change in one job on a Haswell Xeon (E5-2680 v3, Julia 1.13.5), the
best of three processes each:

| quantity | without | with | ratio |
|:--|--:|--:|--:|
| `pair_action`, helium table | 122 ns | 75.3 ns | 1.62 |
| `pair_action_derivative` | 121 ns | 74.5 ns | 1.62 |
| `pair_action_derivative_and_gradients` | 108 ns | 67.4 ns | 1.60 |
| `TabulatedPairPotential` bead term | 19.1 ns | 18.0 ns | 1.06 |
| bridge of 32 points, Philox, 1D / 2D / 3D | 782 / 1308 / 1908 ns | 817 / 1219 / 1756 ns | 0.96 / 1.07 / 1.09 |
| bridge of 32 points, Xoshiro, 1D / 2D / 3D | 492 / 699 / 979 ns | 490 / 700 / 980 ns | 1.00 / 1.00 / 1.00 |
| free walk of 32 points, Philox, 1D / 2D / 3D | 959 / 1547 / 2155 ns | 639 / 1054 / 1581 ns | 1.50 / 1.47 / 1.36 |
| free walk of 32 points, Xoshiro, 1D / 2D / 3D | 371 / 616 / 877 ns | 345 / 551 / 817 ns | 1.08 / 1.12 / 1.07 |
| helium table, one step, N = 64 / 256 / 1024 | 22.5 / 54.4 / 68.1 µs | 16.8 / 37.0 / 50.5 µs | 1.34 / 1.47 / 1.35 |
| `ThermodynamicEnergy`, N = 64 / 256 / 1024 | 4.42 / 24.5 / 108 ms | 2.69 / 15.0 / 68.8 ms | 1.64 / 1.64 / 1.57 |
| `CentroidVirialEnergy`, N = 64 / 256 / 1024 | 11.3 / 68.5 / 289 ms | 8.70 / 55.8 / 241 ms | 1.30 / 1.23 / 1.20 |
| helium spline, one step, N = 64 / 256 | 10.4 / 45.3 µs | 9.97 / 43.5 µs | 1.04 / 1.04 |
| checkerboard step, contact in 2D / free in 3D | 7.01 / 2.36 ms | 6.64 / 2.27 ms | 1.05 / 1.04 |

The three processes of one version of the checkerboard step differ by 9 to 15 %, more than the two
versions do, so the table shows no gain there. On processors with 512-bit vectors the pair-action
kernels gain more, a factor 1.9 to 2.2 (Xeon Gold 6130 and Platinum 8360Y).

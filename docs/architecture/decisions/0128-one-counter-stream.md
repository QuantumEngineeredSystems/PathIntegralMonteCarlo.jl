# 0128. One counter stream: the draws are written once

Date: 2026-12-23
Status: Accepted
Related: ADR 0087, ADR 0126

## Context

The numbers a chain draws come from a Philox4x32-10 block, and four things turn blocks into
decisions: the block-to-uniform map, the ziggurat normal, the draw of a periodic image, and the
Metropolis test. They existed twice. `PhiloxStream` (`src/random.jl`) advances a counter cell in
place and serves the moves of a system and the workgroup kernels. The checkerboard keeps one
stream per cell in registers, because a kernel allows no mutable cell, and so re-wrote all four
(`cb_philox_block`, `cb_philox_uniform`, `cb_philox_normal`, `cb_draw_image`, `cb_metropolis`)
with the counter threaded through the return values. A change to one copy had to be repeated in
the other: the acceptance rule of ADR 0126 was edited in two places, and the swap of the GPU
tempering (`deo_swap_pair!`) accepted with `log(u) < Δ` instead of calling `metropolis` at all.
Copies that must agree bit for bit are the rule of ADR 0087 (chains of different executors take
the same decisions) kept up by hand.

A mutable counter cell on the host costs the same as a threaded counter (20.8 against 20.4 ns
for one normal and one uniform, no allocation), so the choice is not one of speed; it is that
the checkerboard also runs inside KernelAbstractions kernels, where a `Ref` is not allowed.

## Decision

Every draw is written once, on a single primitive, `draw_block(stream) -> (block, stream′)`,
defined for `PhiloxStream` and `CellStream`. `draw_uniform`, `draw_normal`, `draw_image` and
`draw_metropolis` return the value and the stream after the draw (for the uniform, the image and
the acceptance, any `AbstractRNG` is also accepted: it advances in place and is returned as it is).

- `PhiloxStream` (mutable counter cell) implements `draw_block` by advancing its cell and
  returning itself. `uniform`, `normal` and `rand` are the first component of the shared draws.
- `CellStream` is an immutable isbits value `(key, c1, sweep, c3, counter)` whose `draw_block`
  returns the successor with the counter advanced. The checkerboard passes build one per cell
  and thread it through the shared draws. Its block is
  `philox4x32((counter, c1, sweep, c3), key)`, the words the cell stream produced before, so every
  checkerboard chain is bit-identical.
- `metropolis(rng, logratio)` is the first component of `draw_metropolis`; the workgroup kernels
  and `deo_swap_pair!` call it, so the rule and its one draw exist once.

`cb_philox_block`, `cb_philox_uniform`, `cb_philox_normal`, `cb_draw_image` and `cb_metropolis`
are deleted. The new names are `public`.

The swap of the GPU tempering now accepts with `u < exp(Δ)` instead of `log(u) < Δ`. The two
differ only for a uniform within the last bits of the acceptance probability; the number of draws
(one per attempt) is unchanged.

A stream that is a value must not be dropped. `CellStream` is therefore not an `AbstractRNG`,
and the functions that return only the value (`uniform`, `normal`, `metropolis`, `rand`,
`randn`, `next_block!`) exist for the stream that advances in place only; a call that would
discard the successor of a `CellStream`, and so repeat the same draw, is a `MethodError`
(tested). `draw_uniform` and `draw_normal` are one method per stream type over a shared
function, since a type cannot be both an `AbstractRNG` and the subtype of a common
supertype.

## Alternatives not adopted

- **Keep the threaded counter in the checkerboard and share only the block function.** The
  block-to-uniform map, the ziggurat and the image draw are loops over blocks; sharing only the
  block leaves three copies of them.
- **A `Ref` counter in the checkerboard.** Not allowed in a device kernel.
- **A stream that is mutable on the host and a value on the device, behind two interfaces.** Two
  interfaces are two implementations. One functional interface serves both: a mutable stream
  returns itself.
- **`CellStream <: AbstractRNG`, with the value-dropping functions defined generically.** It
  compiles and silently returns the same draw on every call; the type system must forbid it.
- **A macro that generates the threaded versions.** It hides one definition behind a code
  generator; the functional form is plain Julia and needs none.

## Consequences

- A change to the uniform, the normal, the image weights or the acceptance rule is made once and
  reaches the host moves, the workgroup kernels, the tempering swap and the checkerboard on
  host and device.
- The host moves and the checkerboard cannot drift apart in their draw counts, because they run
  the same functions.
- `draw_image` returns `(n, rng)`; `levy_bridge!` takes the first component.
- The returned stream of a draw on a `PhiloxStream` is the stream itself and is dropped by the
  callers that use `uniform`, `normal` and `metropolis`; the compiler removes it, and a draw
  allocates nothing.
- The ziggurat is split into a fast path of one block and a slow path (wedge and tail) entered
  with the refused block. Wrapping both in one loop on a returned stream slows the fast path by a
  fifth; the split is faster than the loop it replaces, with the same words and the same draw
  count.

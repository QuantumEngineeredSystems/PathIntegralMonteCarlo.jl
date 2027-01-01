# 0164: Box cells and per-axis boundary conditions

Date: 2026-12-29
Status: Accepted
Related: ADR 0091, ADR 0163

## Context

Previously, `System`, `SystemFacts`, and box-dependent observables (`Density`,
`PairCorrelation`, `LocalWinding`, `GreensFunction`, `DensityITCF`,
`OneBodyDensityMatrix`, `RegionDensityMatrix`, `StructureFactor`) represented the
simulation geometry as two separate fields, `dim::Int` and `L::Float64`, assuming a cubic
periodic torus `[ -L/2, L/2 )^dim`. Users passed `L` and `dim` as separate keywords to
`System(...)` and `system_facts(...)`.

Supporting orthorhombic periodic cells (different lengths per axis, such as elongated rings,
quasi-1D tubes, and anisotropic lattices) and open or mixed boundary conditions (trapped
clouds without an artificial periodic box seam, slabs periodic in `x, y` and open in `z`)
requires a single geometry value that owns both dimensionality and per-axis boundary
conditions across `System`, `SystemFacts`, geometry arithmetic, observables, parameter
hashing, and state serialization.

## Decision

1. **Boundary and cell types (`src/geometry.jl`).**
   Introduce an extension-closed boundary hierarchy and a concrete `Box` value type:
   - `abstract type AbstractBoundary end` (non-exported, `public`).
   - `struct Periodic <: AbstractBoundary; length::Float64; end` (exported), validating
     `0.0 < Float64(L) < Inf` in an inner constructor.
   - `struct Open <: AbstractBoundary end` (exported).
   - `struct Box` (exported) with concrete `isbits` fields:
     ```julia
     struct Box
         dim::Int
         length::NTuple{3, Float64}   # period per axis; Inf on open axes and beyond dim
         fold::NTuple{3, Float64}     # period on periodic axes; 0.0 on open axes and beyond dim
         inverse::NTuple{3, Float64}  # inv(length) on periodic axes; 0.0 on open axes and beyond dim
     end
     ```
   Constructors validate `dim in 1:3` at the boundary and throw `ArgumentError` otherwise:
   - `Box(axis::AbstractBoundary; dim::Integer = 1)` repeats `axis` on all `dim` axes.
   - `Box(a1::AbstractBoundary, a2::AbstractBoundary)` builds a 2D cell.
   - `Box(a1::AbstractBoundary, a2::AbstractBoundary, a3::AbstractBoundary)` builds a 3D cell.

   Export `cell(s::System) = s.cell` alongside `nparticles`, `nslices`, `positions`,
   `permutation`, and `timestep`. Implement `Base.ndims(b::Box) = b.dim` and trim-safe
   `Base.show(io::IO, b::Box)`. Declare `public AbstractBoundary, box_length, is_periodic,
   is_all_periodic, is_cubic, volume`.

2. **Branch-free per-axis arithmetic with bit-identical cubic results.**
   On a periodic axis of length `L`, `(length, fold, inverse) = (L, L, inv(L))`. On an open
   axis (and on unused slots beyond `dim`), `(length, fold, inverse) = (Inf, 0.0, 0.0)`.
   Two branch-free primitives unify periodic and open axes without `Union` types or
   per-coordinate branches:
   - `min_image_axis(dx, fold, invL) = dx - fold * round(dx * invL)` is bit-identical to
     `dx - L * round(dx * inv(L))` on a periodic axis and returns `dx` unchanged on an open
     axis (`fold = 0.0, invL = 0.0`) for every finite `dx`.
   - `wrap_axis(x, len, fold)` computes `h = len / 2`, `y = x - fold * round(x / len)`,
     `a = y + fold`, and `ifelse(y < -h, ifelse(a < -h, -h, a), ifelse(y >= h, -h, y))`,
     which is bit-identical to `wrap(x, L)` on a periodic axis and returns `x` unchanged on
     an open axis (`h = Inf`, `x / Inf == 0.0`).

   `Box` is a single non-parametric `isbits` type (80 bytes), `Adapt`-transparent for
   KernelAbstractions device kernels, and trimmable under `juliac --trim=safe`.

3. **Immediate replacement of `System.L` and `L`/`dim` keywords.**
   Replace `L::Float64` with `cell::Box` in `System`, `SystemFacts`, and the eight
   box-dependent observable structs (`Density`, `PairCorrelation`, `LocalWinding`,
   `GreensFunction`, `DensityITCF`, `OneBodyDensityMatrix`, `RegionDensityMatrix`,
   `StructureFactor`). Keep `System.dim::Int` equal to `cell.dim` as a cached dimension
   read. Remove the `L` and `dim` keyword arguments from `System(...)` and
   `system_facts(...)` and require `cell::Box`. Do not keep compatibility shims or dual
   fields.

   `System` accepts every cell, cubic, rectangular, open or mixed; an open axis needs a
   potential that confines along it (ADR 0170). `CheckerboardEx` takes every cell with four
   cells of the cutoff along each axis, and the Ewald sums every all-periodic cell and the slab cell (ADR 0181); both throw
   an `ArgumentError` otherwise (ADR 0175).

4. **State file format (`STATE_VERSION = 9`) and parameter hashing.**
   Bump `STATE_VERSION` in `src/state_io.jl` from `UInt32(8)` to `UInt32(9)`. Write and read
   all three axis lengths `cell.length[1:3]` as `Float64` alongside `s.dim` and verify
   `lengths === s.cell.length` on load (`===` matches `Inf === Inf` for open axes without
   special cases). This prepares the binary state format for orthorhombic and open cells so
   later steps need no second format bump. Hash `(b.dim, b.length)` in `parameter_hash(b::Box, h)`
   (omitting the derived `fold` and `inverse` tuples).

## Alternatives not adopted

- **Parameterising `Box` on dimension (`Box{D}`) or per-axis boundary types
  (`Box{B1, B2, B3}`).**
  Dimension and boundary choices are problem data, not model families. Parameterising `Box`
  would propagate extra type parameters into `System`, `Chains`, observables, and every GPU
  kernel, multiplying compile time and binary size without measured hot-path benefit because
  hot geometry loops already branch once on `cell.dim in 1:3` outside the inner loop.
- **Keeping `L` and `dim` keywords as aliases alongside `cell::Box`.**
  The package has no release or external users to migrate. Keeping both paths would violate
  the single-source-of-truth and deletion-over-accumulation rules and double validation logic.
- **Storing boundary descriptors as `NTuple{3, Union{Periodic, Open}}` or a `Vector`.**
  Violates the zero-`Union` and concrete-`isbits` rules, breaks `Adapt` device transfer, and
  adds heap allocation or boxing.
- **Omitting `fold` and `inverse` from `Box` and branching on `isfinite(length[d])`.**
  Forces either a per-axis branch or repeated divisions/reciprocals inside minimum-image and
  wrapping loops; storing `(length, fold, inverse)` makes both operations branch-free while
  keeping `Box` small and immutable.

## Consequences

- Every `System` and box-dependent observable now owns a single `cell::Box` value, and every
  internal geometry helper (`Separation`, `squared_distance`, `squared_distance_and_reach`,
  `max_distance`, `slice_squared_distances!`, `matrix_squared_distances!`,
  `worldline_squared_distances!`, `worldline_separations!`, `slice_pair_link_geometry!`,
  `indexed_slice_pair_link_geometry!`, `free_walk!`, `link_image_moments`, `bead_term_at`)
  consumes `cell::Box` directly.
- Cubic periodic simulations produce bit-identical floating-point results and identical RNG
  sequences to the prior `System.L` representation.
- Binary state files written before `STATE_VERSION = 9` are rejected with a clear version
  mismatch error.
- Subsequent steps can unlock orthorhombic periodic cells and open/mixed boundaries by
  relaxing the `check_box_and_beads` gate and migrating per-axis physics and observables
  without touching `Box`, `System`'s constructor signature, or `STATE_VERSION`.

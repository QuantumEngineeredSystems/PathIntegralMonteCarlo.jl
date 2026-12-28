# 0091: Versioned binary state files and offline pooling

Status: accepted

## Context

Cluster runs are bounded by wall-clock limits and often split across independent job-array
tasks (#144, items 3 and 4). Two capabilities are needed:

1. Checkpointing a running simulation so that an interrupted run can resume bit-identically,
   including open worms, grand-canonical runs, and partially thermalised moves.
2. Saving observables from independent runs and pooling them offline into a single combined
   result with blocked errors and between-replica errors (`replica_error`), matching
   in-memory `pool!` bit for bit.

Both must preserve PIMC.jl's core constraints: zero new dependencies, concrete types, no
`Union` types, no runtime dispatch, and full compatibility with `juliac --trim=safe`.

## Decision

**Versioned, length-prefixed binary format in pure Base IO.** `src/state_io.jl` defines a
compact little-endian binary format using only `Base.write` and `Base.read` on `IO`:

- Header (16 bytes): 8-byte magic `PIMCSTAT`, `UInt32` version (`1`), and `UInt32` section
  bitmask (`SECTION_SYSTEM = 1`, `SECTION_MOVES = 2`, `SECTION_OBSERVABLES = 4`).
- Each present section is framed by its `UInt32` tag and `UInt64` payload byte length,
  written via an `IOBuffer` so that the format works on both seekable and non-seekable `IO`
  streams.

Length-prefixed sections allow one format to serve full checkpoints (`save_state(path, s,
moves, obs)`), partial checkpoints (`save_state(path, s)` or `save_state(path, s, moves)`),
and lightweight observables-only outputs (`save_state(path, obs)`). `read_observables!` and
`pool_state!` skip any leading system and moves sections in fixed-size chunks without
constructing a `System` or moves.

**Minimal public API.** Six functions are exported:

- `write_state(io, ...)` and `read_state!(io, ...)`: stream-level write and restore.
- `save_state(path, ...)` and `load_state!(path, ...)`: file-level atomic write and restore.
- `read_observables!(io, observables)`: restore only the observables section from a stream.
- `pool_state!(observables, path_or_io)`: pool the observables section of a saved state
  directly into `observables` via `pool!`.

All observable-taking entry points accept both `Tuple` and `NamedTuple` via separate
methods, avoiding `Union` types.

**System state and cache recomputation.** The system section records validation metadata
(`dim`, `M`, `capacity`, ensemble flag, `β`, `L`, `λ`), active particle count `N`, the
original `seed` (as provenance), the five `UInt64` words of `Xoshiro`, the four `Worm`
fields, `next[1:N]`, and `r[:, :, 1:N]`. On `read_state!`, metadata and bounds (particle
count, worm invariants, permutation bijection, and box coordinates in `[-L/2, L/2)`) are
validated before committing, and `s.rng` is restored directly so the caller does not need to
re-supply the original seed when constructing the target `System`. Unused particle slots
`(N+1):capacity` are zeroed, and all derived caches (`pot`, `radius`, `pairs`,
`force_cache`) are recomputed so `check_invariants(s)` passes cleanly.

Because `pot`, `radius`, and `pairs` are pure functions of `r`, `next`, and `worm`,
recomputing them reproduces the uninterrupted chain bit for bit across canonical, worm
(closed and open), grand-canonical, pair-propagator, and non-coupled `TakahashiImada`
workloads. For coupled-force `TakahashiImada` (where incremental `move_bead!` updates
accumulate rounding of order machine epsilon in `force_cache`), recomputing `force_cache`
from `r` removes that drift while preserving positions and estimates to machine precision.

**Moves and observables via static traversal.** Each move writes a `UInt8` type tag, its
`MoveStats`, and its parameters and tuning state (`Displace.step`, `Reshape.slices`, and
`OpenClose`'s `sector_weight`, `level`, `window_open`, `tuned`, and `visits` histogram),
traversed by static tuple recursion. Observables use the same `@generated` fieldwise
traversal as `pool!`: only `BinningAccumulator` (including `parts`, `part_deviations`, and
`part_squares` for `replica_error`), `RatioAccumulator`, and `HistogramAccumulator` are
serialized; scratch arrays, `OpenClose` references, and immutable setup parameters are
skipped. `pool_state!` reads each accumulator into a temporary accumulator and calls
`pool!`, producing results bit-identical to in-memory `pool!`.

**Atomic file writes.** `save_state` writes to a temporary file created in
`dirname(abspath(path))` via `mktemp`, flushes and closes it, and renames it into place with
`mv(tmp, path; force = true)`, removing the temporary file if an error occurs. Because both
paths live in the same directory, the rename is atomic on POSIX filesystems, so a job killed
mid-write never corrupts an existing checkpoint.

**Tempering ladders (version 6).** A `Tempering` or `TemperingBatch` is written whole under a fourth
section flag, `SECTION_LADDER = 8`: the ladder section (kind, number of rungs and ladders, the ladder
seed or swap key, the seed of the rungs and the points of a ladder built from a rung constructor or
the inverse temperatures of a batch, parity, round count, frozen flag, the Philox counters of the
swap streams, and the swap statistics), then one system payload and one move payload per rung in the
system and moves sections, and one observables payload per entry of the observables vector. The
caller builds the ladder the same way, as for a `System`; a ladder whose interior points moved is
rebuilt at the stored points before its rungs are read, so each rung has the Hamiltonian its
configuration was drawn with, and its observables are made from the rungs after a first
`read_state!` of the ladder. The same-seed rule holds for the ladder seed and the seed of the rungs.
The single-system readers, `read_observables!` and `pool_state!` refuse a ladder state.
`run_checkpointed!` of a ladder shares the loop of the single system and needs chunks that are
multiples of `swap_every` as well as of `every`. Under `MPIEx` every rank holds the whole ladder after
a call (ADR 0150), so rank 0 writes the checkpoint of the run and it is the `SerialEx` one.

**The observer counter (version 7).** The system payload holds, after the worm, the block from which
the observables of the next sample draw (ADR 0152); their key is a function of the seed, which the
payload already checks. Every rung of a ladder has its own payload, so a resumed ladder draws for its
observables what the uninterrupted one draws, on `SerialEx`, a `TemperingBatch` and every rank of
`MPIEx`, whose rung transport is this payload. The counter is state, not weight: it does not enter
`hamiltonian_hash`. Version 7 holds the ladder sections and the observer counter in one layout.

**Histogram projections and chains (version 8).** Each `HistogramAccumulator` payload writes its
full state vector (block length, complete count, filling, sample count, stride, next read sample,
axis extents), numerator and denominator blocks, per-chain totals and chain labels (`streams`), and
all thirteen projection `BinningAccumulator` records (ADR 0147). Reading validates the whole record
before mutating the target accumulator. Version 8 combines version 7's ladder sections and observer
counter with this histogram layout in one format.

**The Hamiltonian of a system payload (version 6).** The system payload ends with a 64-bit hash of
the parameters that define the weight of a configuration: dim, M, β, τ, L, λ, the action, the
potential, the interaction and the ensemble (`hamiltonian_hash`). Reading compares it with the hash of
the receiving system before anything is committed, so a state read into a system of another chemical
potential, interaction or potential, or into a rung of a ladder of other coordinates, is refused. The
hash is O(1) in the configuration. It is built by the public `parameter_hash(x, h)`: numbers by their
bits, arrays by shape and elements, tuples by entries, and any other struct by its type name and its
fields in order, through a `@generated` method that unrolls the fields of the concrete type at compile
time, so it is resolved statically and compiles under `--trim=safe` (no runtime reflection over
`fieldnames`, no `Base.hash`, whose values are not promised across versions). No floating-point
result enters a hash: its inputs are the bits the user gave, so a file moves between machines however
they round. The one derived input is the dipole axis of `EwaldDipolarInteraction`, normalised by a
square root and a division, which IEEE 754 rounds correctly and so alike on every machine. A value computed from its arguments stores, at construction, one `UInt64`, the
`parameter_hash` of those arguments, and its `parameter_hash` returns it: a contact propagator or
pair-potential table the hash of its interaction (with the potential, grid, rmax, tolerances and
cutoff mode), dim, τ and λ; Ewald sums that of their interaction and box side; a tabulated pair
potential that of the r, u and core it was fitted to; an optical lattice or standing waves that of
the depth and angles (with scale or spacing) or the wave vectors they were built from. A primitive pair
interaction or a pair-potential interaction leaves out the V(rmax) and V′(rmax) it derives for its cutoff. The field is
a bits value, so the structs stay concrete and pass through `Adapt` to a device unchanged. One
consequence: the same lattice built from angles and from the wave vectors they give has two hashes, so
a file is continued only by a system built the same way. A user's potential or interaction gets the
generic method; one whose fields hold values computed from its arguments stores the hash of those
arguments the same way (the extension interface says so). Not adopted: a fingerprint of the computed
table (its grid and the sum of its action rounded to a number of digits), which would refuse a valid
file whenever two machines round the sum across a digit boundary. Not adopted either: the log
weight of the stored configuration recomputed on reading, which needs no per-model code but is the
reference O(N²M) evaluation per rung on every write and read (seconds and GiB per rung at N = 1024 under
Chin, ADR 0150), and needs a tolerance on a difference of large terms.

**Atomic reads.** Every `read_state!` of a system or a ladder first writes the state of its targets
to a buffer and, when the read is refused, reads that buffer back, which restores them bit for bit,
so that a refused read leaves them as they were (as `pool_state!` does). Not adopted: reading into
copies first, since `deepcopy` does not compile under `--trim=safe`, and a parse into staged payloads
cannot check the Hamiltonian of a configuration without a system to hold it.

**Errors at the boundary.** Invalid magic bytes, unsupported versions, unknown section
flags, missing sections, truncated streams (`EOFError`), dimension/parameter mismatches,
corrupt counts, and mismatched move or observable types all throw `ArgumentError`.

## Not adopted

- **`Serialization.serialize`.** Not stable across Julia versions, incompatible with
  `juliac --trim=safe`, and would serialize immutable setup products and derived caches.
- **`HDF5.jl` or `JLD2.jl`.** Adds heavy external dependencies and native library
  footprint, and breaks `--trim=safe`.
- **Reconstructing `System` from the file alone.** Potentials, interactions, actions, and
  user-defined extensions are Julia types rather than a closed schema. Having the caller
  construct the typed `System` and restoring dynamic state into it keeps the binary format
  small, type-stable, and extensible without a type-serialization registry.
- **Saving derived caches.** Storing `pot`, `pairs`, `radius`, or `force_cache` would
  enlarge checkpoints and allow inconsistent state on load; recomputing them is fast and
  guarantees `check_invariants(s)`.

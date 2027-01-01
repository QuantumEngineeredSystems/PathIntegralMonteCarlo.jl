# 0186: Settings, samples and buffers of an observable declared once

Status: accepted

## Context

An observable holds samples (its accumulators), settings (bins, cutoff, order, the temperature its estimate uses) and
buffers. Copying, pooling, chain handling, writing, reading and pooling from a file each walked its fields with their
own generated function and their own exceptions, and every walk skipped plain data. Two `PairDistance` of cutoffs 2 and
4 with the same number of bins were pooled, counts at different radii added, without an error; a state file held no
settings at all, so a file of another cutoff, order or temperature was read or pooled as if it matched.

## Decision

**Every field is a setting unless its type declares otherwise.** `src/fields.jl` holds the declarations:

- a field of a `SampleStore` type (`BinningAccumulator`, `HistogramAccumulator`, the weights of a
  `ControlVariateEnergy`) holds samples, found by its type, also inside a tuple, a nested struct or an array of them;
- `derived_fields(T)` names the buffers, tuned values and values computed from the other fields: neither compared nor
  written. It is `public`, since an observable of a user with a buffer needs it to be pooled;
- `setup_fields(T)` names the fields that contain arrays or accumulators and are settings all the same: the observable
  inside a `ParameterDerivative` or `CanonicalProjection`, the operators of an `OperatorITCF`, the screen of a move. It is
  `public` too: a move of a user with an array as a setting needs it, or a file would overwrite that array.

A field that nobody classified is compared, so a forgotten buffer shows as a refusal, not as a wrong number.

**Settings are compared by hash.** The hash of a type covers its module, its name and the parameters that are not the
type of a field, so a setting held in a type parameter counts. An anonymous function has a generated name that differs
between sessions, so a state file refuses an observable or move that holds one; `pool!` within a session takes it.
`parameter_hash`, which identifies the Hamiltonian in a state file (ADR 0091), leaves out the derived fields and the
samples, so the same function identifies an observable. `pool!` compares two hashes; a state file stores one per
observable, and a mismatch throws an `ArgumentError` that names the type. Values computed in floating point are derived fields, so that files move between machines that round differently. The shape
of a histogram is a setting. An observable inside `ParameterDerivative` or `CanonicalProjection` enters by its
`stateless_sample_token`, since the bins and cutoff of its unused histogram do not affect the scalar it is read for.

**One walk.** `each_part(f, L, x)` and `each_part(f, L, x, y)` call `f` on the parts of type `L`, resolved at compile
time. `pool!`, `load_chains!`, `store_chains!`, `select_stream!`, the state files and the MPI gather are one line each
on it, with `L = SampleStore`. Plain data is not entered, because recursion into a plain tuple is not always resolved
at compile time, which allocates and fails the trim gate.

**Moves use the same declarations.** The arrays of a move are its tuned values and statistics; `each_part` with
`L = AbstractArray` copies, writes and reads them, and every other field is fixed. A state
file holds the hash of each, so that a refusal names the field. The selection weight and the targets of the tuning leave
the stationary distribution unchanged and may differ on a restart. A tuned size is a zero-dimensional array, so that a
move and its view in a batch are copied alike.

`load_chains!` and `store_chains!` do not compare settings: their two sides are an observable and a copy made from it,
and in a ladder the batch holds the temperature of its first rung.

**The samples know their system.** The label of a chain holds its stream and the `hamiltonian_hash` of the system that
`measure!` sampled, particle number or capacity included, written where the stream is written. `pool!` and a further
`measure!` refuse samples of another system, `ThermodynamicEnergy` at two temperatures for one. The label travels with
the chain, so replicas, ranks, rungs (an observable belongs to a rung, whose parameters are fixed while it measures) and
restarts need nothing of their own; step sizes and the sector weight are not in it. Samples pushed by hand or by
`observe!` have the system hash 0, unknown, and pool with any.

## Not adopted

- **The values of the settings in the file.** The error could name the field, but every setting type would need a
  reader, and user operators have none.
- **A comparison method per observable.** It is what was forgotten for most of them.
- **A default that skips unclassified fields.** It turns an omission into a wrong number.
- **The Hamiltonian in the settings of every observable.** An observable is built from a system, but what matters is the
  system its samples came from, which only `measure!` knows; the chemical potential may be tuned in between.

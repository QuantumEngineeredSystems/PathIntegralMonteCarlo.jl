# 0150: Every observable runs on every batch executor; the kernel path is a trait a type declares

Status: accepted

## Context

`KernelEx` and `CheckerboardEx` took only the observables of a closed list (`is_batchable_observable`), and on a device backend a second list excluded `Pressure`, `SpecificHeat` and `RegionDensityMatrix` with `Shell` or `OscillatorBasis` regions (`check_gpu_observables`). An observable of the user's own with a method of the public `observe!`, which `SerialEx` and `ThreadedEx` run, was refused (#404), and so were the three observables on every device backend, `KernelAbstractions.CPU()` included (#403). A batch holds an observable with a chain index (`batched`, `chain_observable`), which needs a method per type, and a device kernel needs an `observe!` without allocation or exceptions, which an arbitrary type does not promise.

## Decision

- **`kernel_observable(o)`, public, `false` by default.** The package's observables that have batched storage and a kernel `observe!` declare `true`; `Pressure`, `SpecificHeat`, `RegionDensityMatrix` with `Shell` or `OscillatorBasis` regions and a `ParameterDerivative` of one of them do not. A type of the user's own declares `true` together with methods of `batched` and `chain_observable` (both public now) and an `Adapt.adapt_structure`.
- **An observable without the trait is held as one copy per chain** (`ChainCopies`), made by `fresh` with the moves of its replica, as `Replicas` makes the parts of `SerialEx`. The copies stay on the host with those moves; a G-sector estimator reads the sector weight of its `OpenClose`, which `measure!` freezes, so it is the weight of the chain throughout; the copies take over and hand back the chains of their streams through `load_chains!` and `store_chains!` like any part, so a measurement continues across executors.
- **On `HostLoop`** the copy of chain `c` is in the observable tuple of `sweep!` on `chain(b, c)`, inside the threaded loop: no extra cost, no second code path. The checkerboard on the host calls `observe!` on the copy through its generic branch.
- **On a device backend** the kernel observables are launched as before, and at a sample time with a copy among the observables the host waits for the device, copies the batch to the host (`adapt(Array, ...)`, the identity on `KernelAbstractions.CPU()`) and calls `observe!` on each chain. This costs a transfer of the batch per sample; the docstrings of `kernel_observable`, `KernelEx` and `CheckerboardEx` say so and name the package's observables that take it. `KernelEx`, `CheckerboardEx` and `TemperingBatch` on a device share the one function that does it.
- **The three observables of #403 take the host path** in this first version, on every batch executor, which deletes their batched storage (`batched`/`chain_observable` of `Pressure`, `SpecificHeat`, the `Shell` vector and `PreparedOscillator`, and its `Adapt` method). The composition matrix compares them on `KernelEx` with the KernelAbstractions CPU backend with the host on fixed configurations to 1e-10.

## Considered and not adopted

- **Keep the closed list and add the user's types to it by a registration function.** It still needs batched storage and a kernel-safe `observe!` per type, which is what the trait states, and it refuses everything else.
- **Batched storage by reflection** (a generated `batched` over the fields of any type). The fields of an arbitrary observable need not be arrays or accumulators with a chain layout, and its `observe!` may allocate, so a kernel launch would fail on a device at run time instead of taking a path that works.
- **Run the non-kernel observables on lane 1 of the device kernel.** That is the target of #322 step 7 (`items(o)` and `term(o, s, item)`): it needs an `observe!` that is kernel-safe, which a user's `observe!` is not in general. The copy per chain is the path that works for every observable today; step 7 accelerates the ones that state their items and terms.
- **A device path for `Pressure`, `SpecificHeat` and the `Shell` and oscillator regions now.** Each needs a kernel-safe estimator of its own; the host path makes them correct on every backend first, and a device path is a later speed change that declares the trait.

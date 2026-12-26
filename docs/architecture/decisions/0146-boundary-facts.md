# 0146: The API boundary reads the facts of a system, not the System

Status: accepted

## Context

Every method that takes a `System` is compiled again for every type of system, and a type of system is a combination of potential, interaction, action and ensemble. The observable constructors, their `check_observable` methods and the checks that `thermalise!` and `measure!` make before their loop took the whole `System`, although they read a few numbers (dimension, bead count, β, τ, L, λ, capacity), the ensemble, the worm state and some traits of the potential, interaction and action. Each of them, and every helper they called with the system (`capacity`, `check_cloud_in_box`, `fits_ensemble`, `winding_span`, `largest_gap`, `check_force_continuity`, ...), was a method instance per type of system. A method instance that takes a `System` costs a few milliseconds of inference whatever its size, and its optimiser also processes again everything it inlines. The composition matrix (#384), which builds 213 types of system and every observable on each without a sweep, spent 170 of its 190 s in that compilation (#398). On a desktop with 36 types of system, measured per type after the first two: 0.50 s for the 22 observable constructors, 0.23 s for `check_measure` and 0.57 s for the `System` keyword constructor.

`Base.@nospecializeinfer` with `@nospecialize` on the system argument removes the per-type inference, but the fields of a `System` then have abstract types, so every trait call and every field access is a dynamic dispatch. `juliac --trim=safe` rejects that: a toy module whose `@nospecialize` function calls a method on its argument fails the trim verifier with "unresolved call", and the observable constructors and the pre-loop checks are among the public calls that the trim gate compiles (`test/trim/public_calls.jl`). A dynamic `getproperty` on a concrete `System` also costs about 23 ms to compile.

## Decision

`SystemFacts` is a concrete, non-parametric struct of the plain values the boundary reads: the shape of the system, its ensemble and sector, the largest gap of an open worm, and the traits of its potential, interaction and action evaluated once (confinement, cloud size, gradients and Hessians, virial support, cutoff, the weighted jump of a pair table at its cutoff, the parameter-derivative traits, whether the action couples the forces or alternates its slice weights, and the types for the messages). `SystemFacts(s)` is the one method of the boundary specialised on the type of the system, and it is not inlined.

Every public constructor of an observable keeps its `System` method as a shell of one line that calls `SystemFacts(s)` and the method of the same constructor on the facts, which does the validation and allocates the buffers. The facts method is not inlined, so that the shell stays one call. Where the type of the observable depends on the system, which is the accumulator of the ensemble (`per_particle_accumulator`), the shell passes the accumulator, so that the facts method returns a concrete type. `check_observable`, `check_move`, `check_regions`, `check_virial`, `check_parameter_support` and `check_observable_derivative_support` take the facts; `check_thermalise(s, moves)` and `check_measure(s, moves, observables)` are shells to their methods on the facts. `check_virial_boundary(U)`, which threw from a method per interaction, became `virial_boundary_jump(U)`, a number that the facts hold and `check_virial_boundary(f)` compares with `VIRIAL_BOUNDARY_TOL`.

The `System` keyword constructor moves the checks of its plain values (`check_box_and_beads`) and the allocation of its arrays, generator and caches (`system_buffers`) into two functions of plain arguments that are not inlined; the part that remains specialised prepares the interaction, runs the checks of the potential, interaction and action, and assembles the system.

Nothing on the Monte Carlo path changes: `observe!`, the moves and `sweep!` take the `System` as before, and the observables have the same concrete types. With 36 types of system on the desktop the per-type compile time is 0.17 s for the observable constructors (each 5 to 13 ms, the floor of one method instance on a `System`), 0.05 s for `check_measure` and 0.44 s for the `System` constructor; the cluster measurement is in the pull request.

## Considered and not adopted

- **`@nospecialize` on the system argument.** Fails `--trim=safe` (above) and compiles a dynamic `getproperty` per type anyway.
- **A boundary description parametrised on the potential, interaction and action.** A type of system in the composition matrix is a distinct combination of them, so the number of method instances would not fall; it falls only when the boundary code takes no type of the system at all.
- **Error messages built from the components.** A message that names the type of the potential or the interaction now prints it from a `DataType` field of the facts, which prints as `typeof` did. The message of a discontinuous pair table names the type of the interaction and no longer repeats its rmax value, and advises `CutoffMode.ShiftedForce` where the interaction takes one.
- **Keeping the facts inlined into the shells.** Every shell then optimised the whole facts method again: 10 ms per constructor and type against 5 ms.

## Remaining cost

The `System` constructor still compiles, per type, the placement and initialisation of the paths (`place_paths!`, `initialise_paths!`, `has_forbidden_link`, `cell_update!`, `link_action`), which evaluate the potential and the pair action and so are specialised by nature; with the shells of the observables (one method instance each per type) this is the floor of the approach.

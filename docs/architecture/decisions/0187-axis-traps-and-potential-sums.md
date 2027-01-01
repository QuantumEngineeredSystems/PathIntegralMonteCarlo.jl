# 0187: One strength per axis in HarmonicTrap, and a sum of external potentials

Date: 2026-12-31
Status: Accepted
Related: #318, #326, ADR 0140, ADR 0157, ADR 0170, docs/derivations.md §12.8, §27, §40.3

## Context

A slab, a tube, or a trap with a lattice needed a potential type written by the user. Such a type has no event
rate, so `EventChainDisplace` refused it, and every author had to repeat the confinement, the cloud size, the
gradient and the Hessian.

## Decision

1. **`HarmonicTrap` takes one strength or one per axis.** `HarmonicTrap(k)` holds a `Float64` and
   `HarmonicTrap(k₁, k₂[, k₃])` a tuple, in the one parameter of the type, so the isotropic trap keeps its
   arithmetic and its chains. Zero leaves an axis free.
2. **`PotentialSum(V₁, V₂, …)` is the counterpart of `InteractionSum`** (ADR 0140): a tuple of concrete terms,
   visited statically. Values, gradients, Hessians and event-chain bounds add. A term that lacks the gradient,
   the Hessian or an event rate makes the sum lack it, so the checks of the actions, estimators and moves refuse
   the sum as they refuse the term.
3. **The trap terms of a sum act as one trap.** Confinement, cloud size and rotation invariance follow from the
   sum of the strengths of each axis, so two traps that cancel along an axis do not confine it.
4. **`is_confining(V, d)` is the only form.** The form without an axis was a second definition that a potential
   could contradict. "Along every axis" is computed from the axes of the system.
5. **The tail of Insert is Gaussian with a width per axis** for the trap and the sum. The sum uses the cloud of
   its narrowest confining part; any positive density is exact, only the acceptance depends on it.
6. **The parameter of a sum is the common scale of its terms**, as for `StandingWaves` and the trap with one
   strength per axis.
7. **Uncoupled fourth-order forces of a sum are thinned bead by bead** with a local bound on the whole |∇V|².

## What was not adopted

- **A second type for the anisotropic trap.** Every rule of the trap (event rate, tail, cloud, coupling to an
  attractive `HarmonicInteraction`) would exist twice.
- **A tuple of strengths for the isotropic trap too.** The dimension would have to be given for `HarmonicTrap(k)`,
  and the sum of squares would be computed in another order than the recorded chains.
- **One event-chain factor for each pair of terms of |∇V|².** The number of factors grows with the square of the
  number of terms, and their rates add up to more than that of the whole.
- **A scratch array for the gradient of a term.** The entries of the later terms are held in registers while the
  first term writes, which needs no buffer from any caller.

## Consequences

A user potential that lacks a method of the interface can still be a term; the sum then has the capabilities that
all its terms share. The derivative with respect to the strength of a single term is not provided.

# 0148: The parameter of one term of an interaction

Status: accepted

## Context

`Parameter.Interaction` on an `InteractionSum` differentiates the common strength α of `α Σₖ uₖ` (ADR 0140), so the derivative of the free energy or of an estimator with respect to the strength of one term (the dipole strength of contact plus dipolar, the Tan contact of a short-range term next to a long-range tail) was not available (#373). `Parameter` was an enumeration of three kinds, held in a field of `FreeEnergyDerivative` and `ParameterDerivative`, and the derivative code read the parameter-derivative interface of `s.interaction` directly in every function of the `Parameter.Interaction` branch.

## Decision

`Parameter.T` is a concrete struct of a kind (`Interaction`, `Potential`, `ChemicalPotential`) and a term index, 0 for the whole. `Parameter.Interaction`, `Parameter.Potential` and `Parameter.ChemicalPotential` are its values with term 0, and `Parameter.InteractionTerm(k)` is the parameter of `Parameter.Interaction` of the term k of `interaction_terms(U)` alone, the other terms held fixed. The definition reads through the existing composition of the interaction: a term of a nested sum is a term of the flattened sum, a term of `ScaledInteraction(S, α)` of a sum is `ScaledInteraction(Sₖ, α)`, whose parameter is its own scale, and an interaction that is not a sum is its one term, so `Parameter.InteractionTerm(1)` is `Parameter.Interaction` there. The parameter stays one value in one field: no second argument names the term.

The derivative code takes the differentiated interaction `D` as an argument (`with_differentiated`): `s.interaction` for `Parameter.Interaction` and its term k otherwise, found by unrolling the tuple of terms so that each branch is compiled for its concrete type. Every derivative-interface call of the interaction branch reads `D`; the geometry, the total force and the slice weights read the system. The link reading of the system's interaction is handed to `D` through `term_link`, so a term reads the link in its own image convention (§36); the Chin slice weights apply where `D` is a pair potential (`coupled_forces(action, D)`), and the force term of the fourth-order actions contributes 2 F · ∂_θ F_D with F the total force of the sum, which is zero for an exact propagator. For `D = s.interaction` every branch is the former code, bit for bit.

The facts of the boundary (ADR 0146) hold the derivative traits of the interaction as bit masks: bit 0 for the whole interaction and bit k for term k (`term_facts`), with the number of terms. This is the one place where the facts iterate over the terms of a sum, an unrolled reduction of constant cost; every other fact keeps the reduction of the trait of the sum.

The tempering swap needs no change: the fast path of a ladder in the scale of one `ScaledInteraction` reads the cached pair sums when the rungs share the wrapped interaction (a sum included), and rungs that differ in one term of a sum take the cross pair sums, which is exact. Both are checked against the four weights of the oracle.

## Considered and not adopted

- **A keyword `term` next to `parameter`.** A parallel argument that means something only for one kind of parameter, which every constructor would validate against the other.
- **A type per parameter kind, dispatched on.** Each of the nine `observable_sample_and_derivative` methods, the four support checks and the three energy derivatives would need a method per type, where the struct keeps one method with one branch on the kind.
- **The term's natural coupling inside a scaled sum** (the D of the dipolar term of `ScaledInteraction(contact + dipolar, α)`). It would make the term of a scaled sum differ from what `interaction_terms` returns for it, and from what `Parameter.Interaction` differentiates for that term alone.
- **A per-term cache of the pair sums**, for a fast swap of rungs that differ in one term. It would add a cache per term to every move for a ladder that the cross pair sums already handle exactly; measured need first.

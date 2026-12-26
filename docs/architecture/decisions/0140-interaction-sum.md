# 0140: A sum of interactions is one interaction type

Status: accepted

## Context

Every interaction of the package is one pair term. A system with contact and dipolar interactions, a short-range pair table with a power-law tail, or Coulomb with a dipolar term had no way to be built, although the interaction interface of ADR 0135 states every quantity that the moves and the estimators read, and the weight factorises over the terms (docs/derivations.md §36).

## Decision

`InteractionSum(U₁, U₂, …)` is an `AbstractInteraction` whose terms are a tuple of concrete types, flattened when nested or scaled. It implements each function of the interface by composing its terms, so no move, estimator, executor or kernel has a case for it:

- the pair action, its derivatives, the bead terms and the virials are sums over the terms; the traits are conjunctions or disjunctions of those of the terms (`has_gradient` and the others need every term that has a force, `is_exact_propagator` holds if any term is one, which selects the joint reading of the link geometry);
- the force term of the fourth-order actions is built from the summed gradient of the potential terms, so the cross terms of the squared force are present; exact propagators are not part of it, and the Chin slice weights apply to the potential terms only (`coupled_forces` of a term);
- the range, the cutoff and the core radius are the largest of the terms, which gives the cell list and the pruning their reach;
- the estimators that branch on the category of the interaction take each term in turn (`fold_terms`), those linear in the action sum the terms (`sum_terms`);
- the event chain draws one budget per term and takes the first event (factorised filter; the stationary distribution is that of the sum, §36);
- `Parameter.Interaction` differentiates the common strength of the sum, and the sum has its own explicit methods of the parameter-derivative interface with `has_strength_parameter` false, so that `strength_family` is not used;
- `interaction_terms(U)` is public: `(U,)` for every other interaction, so that code acting term by term, the exact references of the tests among it, needs no case for the sum;
- `prepare_interaction` prepares each term and refuses, at the boundary, an anisotropic term summed with a term without bead terms, and a pair potential whose cutoff leaves less than 8√(2λτ) between its reach and the antipode (L - 2R < 8√(2λτ)) next to an exact propagator, since the sum then reads the potential through the joint link geometry of the propagator (§36, #371).

The oracle `log_weight` evaluates a sum term by term, independently of the sampler's cached forces.

## Considered and not adopted

- **A per-term estimator interface** (one method per estimator and per term). It would put the knowledge of the sum in every estimator; composing at the interface keeps one implementation per meaning.
- **A pair action for the sum alone that folds the potential terms into one table.** It would build a second prepared type per combination and lose the terms (the event rates and the derivative interface act on them).
- **A common event rate on the summed potential.** The factorised filter needs only the rate of each term, which every term of the package has, where the rate of a sum of an exact propagator and a potential has no closed form. The factorised filter is valid for the product weight.
- **The strength derivative per term.** `Parameter.Interaction` has one scalar; a term-selecting parameter is a separate interface (#373).
- **Hybrid anisotropic and path terms** (contact plus dipolar in a periodic box) are refused: the anisotropic link action reads the displacement vector and the path terms read the link geometry, and a hybrid needs both in every move, estimator and kernel (#370).

## Consequences

Every pair of interactions of the package combines, subject to the refusals and approximations listed in the pull request: #370 (anisotropic with path terms), #371 (an unbounded or long-range potential next to an exact propagator; the refusal region, to be lifted by a second geometry in the pair loops), #372 (virials of the fourth-order actions with an anisotropic term, pressure and specific heat with an exact term), #373 (derivative of one term). The shared workloads, the derivative matrix, the stationarity matrix and the interface contract include sums.

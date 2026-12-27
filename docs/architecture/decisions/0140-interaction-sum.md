# 0140: A sum of interactions is one interaction type

Status: accepted

## Context

Every interaction of the package is one pair term. A system with contact and dipolar interactions, a short-range pair table with a power-law tail, or Coulomb with a dipolar term had no way to be built, although the interaction interface of ADR 0135 states every quantity that the moves and the estimators read, and the weight factorises over the terms (docs/derivations.md §36).

## Decision

`InteractionSum(U₁, U₂, …)` is an `AbstractInteraction` whose terms are a tuple of concrete types, flattened when nested. It implements each function of the interface by composing its terms, so no move, estimator, executor or kernel has a case for it:

- the pair action, its derivatives, the bead terms and the virials are sums over the terms; the traits are conjunctions or disjunctions of those of the terms (`has_gradient` and the others need every term that has a force, `is_exact_propagator` holds if any term is one);
- the force term of the fourth-order actions is built from the summed gradient of the potential terms, so the cross terms of the squared force are present; exact propagators are not part of it, and the Chin slice weights apply to the potential terms only (`coupled_forces` of a term);
- the range, the cutoff and the core radius are the largest of the terms, which gives the cell list and the pruning their reach;
- the estimators that branch on the category of the interaction take each term in turn (`fold_terms`), those linear in the action sum the terms (`sum_terms`);
- the event chain draws one budget per term and takes the first event (factorised filter; the stationary distribution is that of the sum, §36);
- `Parameter.Interaction` differentiates the common strength of the sum, and the sum has its own explicit methods of the parameter-derivative interface with `has_strength_parameter` false, so that `strength_family` is not used;
- `ScaledInteraction(S, α)` of a sum stays a `ScaledInteraction`: its weight is `α Σₖ uₖ`, evaluated term by term with the scale on every term (`interaction_terms`, `summed` and the link reading see through the scale), and its parameter is α, as for every other scaled interaction (`derivative_interaction` gives the sum with factor 1). The rungs of a tempering ladder over a sum share the sum, so the swap reads the cached pair sums, and the refusal at α = 0 behind a hard core holds for a sum as for a single interaction;
- `interaction_terms(U)` is public: `(U,)` for every other interaction, so that code acting term by term, the exact references of the tests among it, needs no case for the sum;
- in a periodic cell each term reads a link with the image convention it has on its own: the link reading of a sum carries the joint reading of its exact propagators and the minimum-image ends of its pair potentials, five numbers where every other interaction has three (`link_reading`, `term_link`, §36);
- `prepare_interaction` prepares each term into a sum of one type, the prepared terms, and refuses at the boundary an anisotropic term summed with a term without bead terms.

The oracle `log_weight` evaluates a sum term by term, independently of the sampler's cached forces. The reading of every term is checked deterministically against it: the ratios of the moves, the τ ratio and the energy estimators on configurations whose links cross the antipode, where a term read in the convention of the other fails at once, with one such link in closed form.

## Considered and not adopted

- **Flattening `ScaledInteraction(S, α)` into the sum of the scaled terms.** It gives the same weight, but the flattened sum has the common strength of its scaled terms as its parameter, so that `Parameter.Interaction` differentiates at the wrong point: a factor α off (zero at α = 0), where every other `ScaledInteraction` differentiates with respect to α. It also loses the hard-core refusal at α = 0 and the shared interaction of the tempering rungs. One meaning for `ScaledInteraction` outweighs the three methods that let the scale through to the terms.

- **A per-term estimator interface** (one method per estimator and per term). It would put the knowledge of the sum in every estimator; composing at the interface keeps one implementation per meaning.
- **A pair action for the sum alone that folds the potential terms into one table.** It would build a second prepared type per combination and lose the terms (the event rates and the derivative interface act on them).
- **A common event rate on the summed potential.** The factorised filter needs only the rate of each term, which every term of the package has, where the rate of a sum of an exact propagator and a potential has no closed form. The factorised filter is valid for the product weight.
- **The strength derivative per term as the meaning of `Parameter.Interaction`.** `Parameter.Interaction` keeps the common strength, the parameter of the sum as one interaction; the parameter of one term is `Parameter.InteractionTerm(k)` (ADR 0148).
- **One reading for all terms.** Reading every term through the joint geometry of an exact propagator gives a pair potential a value other than its own on every link through the antipode (wrong by κ/2 (|r + D|² - |r′|²) for a harmonic one), and refusing the potentials that reach the antipode refuses a contact propagator next to any long-range potential in a periodic cell. The wider reading costs nothing for other interactions, whose reading stays three numbers.
- **A per-term geometry evaluated from the positions in every pair loop.** It would replace the vectorised readings of the pair loops; the two extra numbers come from those loops for free, as the minimum images precede the joint reading.
- **Refusing hybrid anisotropic and path terms** (contact plus dipolar in a periodic box). The anisotropic link action reads the displacement vector and the path terms read the link geometry; the link of such a sum carries both, the reading of its other terms followed by the two separation vectors (`vector_link`), so that every pair loop passes one link and each term takes its own part. Only such a sum fills the vectors.

## Consequences

Every pair of interactions of the package combines, subject to the refusals and approximations listed in the pull request: #372 (pressure and specific heat with an exact term). The virials of the fourth-order actions with an anisotropic term read the Hessian tensor of the sum (ADR 0149). The derivative of one term is `Parameter.InteractionTerm` (ADR 0148). The shared workloads and the interface contract include sums; the composition matrix of the tests does not yet.

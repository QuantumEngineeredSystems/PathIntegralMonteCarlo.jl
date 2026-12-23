# 0130. A brute-force `log_weight` as the definition every incremental formula is checked against

Date: 2026-12-23
Status: Accepted
Related: #323 (item 1), #326, #146 (Q2), ADR 0118

## Context

The package has two kinds of formulas for the weight of a configuration. The definition is
docs/derivations.md §1, §12, §17 and §23. The incremental forms are what runs: the cached
bead potentials, the pair-action table, the force sums, the move-specific differences of every
acceptance ratio, and the estimators, each of which is an analytic derivative of the weight written
out per action, per interaction family and per parameter. Nothing in the package evaluated the
definition itself. `log_weight_ratio` is incremental too (it reads the caches), and the exact tests
compared the chain with transfer matrices only in cases where one exists, with Monte Carlo errors.

#323 asks for every estimator to be written once against the interfaces of the weight, and the
roadmap (#326, rule 5) asks that every estimator be tested against a finite difference of the
weight and every move against the change of the weight. Both need the weight as a function.

## Decision

`log_weight(s; τ, scale, scale_cell, about, V, U, μ, sector_weight)` is public. It evaluates
the logarithm of the sampled finite-M weight of the current configuration in one O(N² M) pass
from the positions and the permutation alone: kinetic links with the torus image sum and the
link normalisation, the potential term of the action per bead (Takahashi-Imada and Chin
gradient terms, Chin slice weights, the self energy of an interaction), the squared total forces of
the slices where they are coupled, the pair action of every pair of links on a slice (bead terms
and Ewald through `bead_pair_action`, the Chin slice weights where they apply), the grand canonical factor
and, with a worm open, the constant C of §12. It shares with the moves and estimators no
cache and no difference formula, only the functions that define the physics (`potential`,
`potential_and_gradient!`, `pair_action`, `bead_pair_action`, `link_geometry`, `torus_log_propagator`,
`slice_weights`). The worm is read from the head, slice and gap alone, not through `link_present`.

The keywords evaluate the same configuration at another value of what the estimators
differentiate with respect to: the time step at fixed M, a scaling of all lengths about the origin or
about the cycle centroids (the flows of the virial and centroid-virial estimators), with the cell
fixed or scaled along, and another external potential, interaction or chemical potential for a
parameter θ. A prepared interaction holds a table for one τ and, for Ewald, one box, so `log_weight`
prepares the interaction it is given at the τ and L of the evaluation
(`prepare_interaction`), which requires the interaction as the user gave it for any other τ; a
prepared one at another τ is refused by the table's own check.

`test/system/derivative_matrix.jl` compares per configuration, with no Monte Carlo statistics, the
samples of the estimators with Richardson-extrapolated central differences of `log_weight`
over action × interaction × ensemble × external potential, with the refusals of the package listed
with their reasons, and `log_weight_ratio` against the difference of two evaluations. The identities used
are in docs/derivations.md §34, with the statement of which hold per configuration and which on average.
The table `ESTIMATORS` of `test/helpers/derivative_check.jl` takes the next estimators (the pressure,
the specific heat) as rows. Two small public names support it: `copy_configuration!` (the same
configuration under another Hamiltonian, for the θ derivative of an estimator sample) and
`log_weight_ratio` (the incremental form, with a docstring).

The oracle is the definition: where an incremental formula and `log_weight` differ, the
incremental formula is wrong until the definition in §1 to §23 is shown to differ from `log_weight`.

## Not adopted

- **Automatic differentiation in the package.** The derivatives of the weight are needed
  for estimators in the hot path, which the rules on trimmability, concrete types and no allocation exclude,
  and the tables of the pair propagators are built by quadrature and interpolated, so a dual number would
  differentiate the interpolant and not the quantity the estimator defines. A dual-number check in a test
  extension stays allowed; the finite difference with Richardson extrapolation reaches 10⁻⁹ of the terms, three orders under the
  tolerance, without a dependency, and also differentiates through the table builds (τ, L and θ enter
  `prepare_interaction`).
- **Replacing `log_weight_ratio` by differences of `log_weight`.** Tempering and annealing evaluate the ratio
  per swap from the caches at O(N M); the oracle is O(N² M) and allocates. One function evaluates the
  definition and one the incremental form, and the test ties them. There is no parallel implementation of
  the definition.
- **A second oracle for the moves' differences.** The move check needs the log-ratio each move computes, which
  `attempt!` does not expose: it proposes, evaluates, decides on one uniform and commits in one function. Reading the
  ratio from outside means duplicating the body of a move, which is the thing the check is meant to test. It waits for the
  propose, log ratio, commit split of the move protocol (#146 Q2, #322 step 5), and this ADR fixes what the split must return:
  the log of the acceptance ratio as two numbers, Δ ln π of the unlabelled weight that `log_weight` evaluates and the log proposal
  ratio, so that `Δ log_weight` equals the first for every move and the labelling and normalisation factors of the worm moves
  (§12.8 to §12.10) are visible.
- **The oracle taking the Hamiltonian from a table of parameters (`with_parameter(U, θ)` per type).** It adds a method per interaction and
  potential for the sake of a test; the caller passes the changed object instead, and the matrix lists the constructor of the parameter beside each
  interaction.

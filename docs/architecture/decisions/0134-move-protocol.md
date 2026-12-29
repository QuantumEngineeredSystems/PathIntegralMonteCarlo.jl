# 0134. The move protocol: propose, commit, release under one driver

Date: 2026-12-23
Status: Accepted
Related: ADR 0126, ADR 0128, issue 322 (steps 3 and 5), issue 326, issue 341

## Context

Every Metropolis move proposed, evaluated its log ratio, drew the acceptance uniform, wrote or
discarded the proposal, finished the force cache and returned the decision in one function. The
lines that repeat (`metropolis`, `finish_force_proposal!(s, accepted)`, the release of a collected
cycle, `return accepted`) stood in fifteen bodies, and the workgroup kernels
(`ext/PIMCKernelAbstractionsExt/workgroup.jl`) and the checkerboard restate those bodies because
a body that decides cannot be driven by another executor. Two needs follow. A move must be written
once and driven by different executors (issue 322), and the acceptance ratio of each move must be
checkable against the brute-force weight (`log_weight`, pull request 329), which needs the log
ratio split into the target part and the proposal part without the decision.

## The moves as implemented

The log acceptance ratio is `target + proposal`, with `target` = ln W(after) - ln W(before) of the
finite-M weight of unlabelled worldlines and `proposal` = ln q(reverse) - ln q(forward) over the
selection of the site, window, partner or step and the densities of everything drawn. The moves
evaluate it with the free-particle densities cancelled: a bridge or walk is drawn from the
kinetic weight of its links, so neither side carries it. κ(chain) below is the kinetic weight
Σ_links [-(d/2) ln(4πλτ) + ln ρ_T(x, y; τ)] of a chain on the torus, ρ_T the torus propagator
(`torus_log_propagator`), and B the bridge density Π ρ_T / ρ_T over the common ends. "As
implemented" is what `propose!` stores as `logratio` and the driver passes to `metropolis`.

| Move | Proposal | Implemented log ratio | Proposal part (`log_ratios`) | Stages | Commit; restore | Refusals (draws before) |
|---|---|---|---|---|---|---|
| `Displace` | particle p (choice stream), shift δ uniform in the box of the step, its cycle moves rigidly | -τ ΔΣV + Δ Σ pair + force terms; -Inf for a hard core | 0: the draw is symmetric and the kinetic weight of a rigid shift is unchanged | collected cycle, moved cycle, bead potentials, pair trial, partner lists | `move_worldline!`, `commit_worldline_pairs!`; release the cycle flags | none but N = 0 (before any draw); -Inf still draws the uniform |
| `MultiTryDisplace` | K trials δ_k, one chosen by its weight, K - 1 reference points around it | ln Σ_k w(y_k) - ln Σ_m w(x_m*) | target = ln w(y) of the chosen trial y; proposal = ln Σ_k w(y_k) - ln w(y) - ln Σ_m w(x_m*), the quotient of the reverse and forward selection probabilities (below) | cycle, chosen shift (column 1 of `old_a`) | recompute and write the cycle; release the cycle | N = 0; all trial weights zero (after the 2K draws of step 1, before the reference draws; the cycle is released in `propose!`) |
| `Reshape` | window of m links from bead (p0, j0): m, p0, j0 on the choice stream, interior a free bridge between the old ends | -τ ΔΣV_interior + Δ Σ pair + force terms (the kinetic part cancels) | κ(old window) - κ(new window) | old and new window, bead potentials, bead terms, pair trial layer 1 | `write_chain!`, `commit_pairs!`; nothing | N = 0; window meets the gap of an open worm (after the 3 choice draws, before bridge draws) |
| `Permute` | n1, j0 (choice stream); partner n2 by ρ(x₁, E_k) ρ(x_k, E₁) over the partners within the cutoff; both windows regrown as bridges onto each other's ends | ln Σ - ln Σ′ + Δ(-τV + pair + forces) | (ln Σ - ln Σ′) + κ(old windows) - κ(new windows): the ρ(mτ) of the weights of the partner cancel those of the bridge densities | both old windows, both bridges, partner weights, pair trial layers 1 and 2, mutual link actions | `exchange_tails!`, `write_chain!` ×2, `commit_pairs!`, `commit_mutual_pairs!`; nothing | N < 2; E₁ beyond the cutoff; no candidate; n2 = n1 (after the categorical draw on the system's generator) |
| `Swap` (G) | k = d by χ_k = ρ(head, α_k) over the partners within the cutoff; the path from d to α_d is replaced by a bridge from the head | ln Σ - ln Σ′ + Δ(-τV + pair + forces) | (ln Σ - ln Σ′) + κ(old window of d) - κ(new bridge) | old window, bridge, partner weights | `exchange_tails!`, `write_chain!`, `set_worm!`, `clear_links!`, `commit_pairs!`; nothing | N < 2; no candidate; reverse could not choose the old head (both after the categorical draw where it applies) |
| `OpenClose` open (Z → G) | p, j, g uniform over N, M, 1..m̄ (generator of the system) | -[(d/2) ln(m̄/g) + ln ρ_T(h, t; gτ) - ln w] + τ ΣV_removed - Σ pair_removed + force | κ(removed g links) - ln B-end density + ln(N M m̄) | none beyond the gather of the window | `set_worm!`, `clear_links!`; nothing | N = 0 (before any draw); the draw of the grand-canonical choice (below) precedes it |
| `OpenClose` close (G → Z) | the bridge between head and tail | (d/2) ln(m̄/g) + ln ρ_T(h, t; gτ) - ln w, - τ ΣV_new + Σ pair + force | -ln(N M m̄) - κ(new bridge) + ln of the end density | bridge, bead potentials, pair trial layer 1 | `write_chain!`, `set_worm!`, `commit_pairs!`; nothing | none |
| `OpenClose` insert (Z → G, N → N + 1) | slice jt, gap g, tail x from q, walk of M - g links | βμ + ln C(N + 1) + ln(M m̄) - ln q(x) + new ΣV + Σ pair + force | ln(M m̄) - ln q(x) - κ(walk) | walk, bead potentials, pair trial | `insert_worldline!`, `set_worm!`, `commit_pairs!`; nothing | at the capacity (after the choice draw) |
| `OpenClose` remove (G → Z, N → N - 1) | the open worldline of its own | the inverse of insert, q at its tail | -ln(M m̄) + ln q(x) + κ(removed links) | none | `set_worm!`, `remove_worldline!`; nothing | worm spans other particles (after the choice draw) |
| `AdvanceRecede` head or tail by k | at_head, advance (1/2 each), k uniform in 1..K, free walk from the end | advance: -τ ΔΣV_new + Σ pair + force; recede: the inverse | advance: -κ(walk); recede: +κ(removed links) | walk, bead potentials, pair trial layer 1 | `write_chain!`, `set_worm!`, `commit_pairs!` (advance); `set_worm!`, `clear_links!` (recede); nothing | K < 1 (before any draw); k ≥ gap (advance) or gap + k > m̄ (recede), after the 3 draws |
| `AdvanceRecede` by a worldline (GC) | k = K + 1 with probability 1/(K + 1): a walk of M links onto a new particle, or its removal | advance: βμ + ln(n/(n + 1)) + new terms; recede: -βμ + ln(n/(n - 1)) + removed terms | advance: -κ(M-link walk); recede: +κ(removed M links) | walk, bead potentials, pair trial | `splice_worldline!`, `commit_pairs!` (advance); `excise_worldline!`, `clear_links!` (recede); nothing | at the capacity (advance); cycle of one particle (recede); after the 3 draws |
| `EventChainDisplace` | lifted: not Metropolis | rejection-free events | none | none | none | N = 0, G sector |

The order of the draws is unchanged by the protocol: the draws of a move precede its refusals
exactly as before, and the acceptance uniform is drawn after `propose!` and
only for a plan that is possible, as `metropolis(rng, logratio)` was after the early `return false`
of each body. `OpenClose` and `AdvanceRecede` in the grand canonical ensemble draw their
`rand(rng, Bool)` choices before anything else, so a refusal that follows them has drawn.

The multiple-try proposal part follows from the selection probabilities. With symmetric box
proposals the forward move draws K trials y_k and selects y with probability
p_fwd = w(y)/Σ_k w(y_k). The reverse move draws K - 1 reference points x_m* around y and
selects x, whose weight in the units of the forward weights is w(x) = 1, with probability
p_rev = 1/Σ_m w(x_m*), the sum running over the references and x. The proposal part is
ln p_rev - ln p_fwd = ln Σ_k w(y_k) - ln w(y) - ln Σ_m w(x_m*), and with the target part ln w(y)
the sum is the ratio the move uses.

## Decision

A Metropolis move is three functions and one datum, and one generic function decides.

- `propose!(move, s, ctx)` draws from the generator of `s`, stages the proposal in its scratch and
  returns a `Plan{D}`: `possible::Bool`, `logratio::Float64`, an isbits `data::D` that is the
  move's own type (`CycleData`, `MultiTryData`, `WindowData`, `ExchangeData`, `SwapData`,
  `OpenCloseData`, `WormStepData`), and a `stamp`, the number of the proposal of the system that
  produced it. A move with several updates (`OpenClose`, `AdvanceRecede`)
  has one data type with a scoped enum (`OpenCloseUpdate`, `WormStep`) that `commit!` dispatches
  on, so that `propose!` has one concrete return type. An attempt that has no proposal returns
  `refused(ctx, s, data)`, which stages nothing and claims no scratch: a field, not a sentinel ratio, because a ratio of -Inf is a proposal that
  still draws its uniform.
- `commit!(move, s, plan)` writes the staged proposal into the configuration and the caches
  that the move keeps. `release!(move, s, plan)` frees the scratch that `propose!` claimed (the
  collected cycle of `Displace` and `MultiTryDisplace`) and is empty for the other moves.
- There is no `restore!`: the configuration and its caches are untouched until `commit!`, since
  every proposal is staged in the scratch of the system, so rejecting is the discard of the force
  cache and `release!`. The deviation from the sketch of issue 322, which has `propose!`
  followed by `log_ratio` and `commit!`, is that `logratio` is a field of the plan, not a call:
  the moves evaluate it in the loops that stage the proposal and a second pass would repeat them.
- `accept!(move, s, plan)` is `commit!`, `finish_force_proposal!(s, true)` and `release!`;
  `reject!` is `finish_force_proposal!(s, false)` and `release!`. The public calls first check
  the plan and throw an `ArgumentError` for a refused plan and for a stale one: every `propose!`
  advances a counter of the system and stamps its plan with it, and `accept!` and `reject!`
  advance it again, so a plan that another proposal followed, or that was finished, no longer
  matches. The driver finishes its plan through the same bodies without the check, which its own
  control flow makes true, so the loop pays nothing for it. What the check cannot see is a
  second `propose!` before the first is finished: it leaves the claimed scratch of the first
  behind, so the docstring of `propose!` forbids anything but `log_ratios` and the accessors
  `is_possible` and `log_acceptance` between `propose!` and its finish.
- `attempt!(move, s, ::Lanes)` is the one body: `propose!`, `metropolis(s.rng, plan.logratio)` for
  a possible plan, `accept!` or `reject!`. `step!` keeps the applicability check, `record!` and the
  tuning hook, and takes the context `Solo(s)` (amended in ADR 0136 from a singleton to borrow
  `Workspace.lane_partials`), which `select_and_step!`, `attempt!` and `propose!` thread
  through, so that the lanes of a workgroup can take its place. The workgroup kernels keep their
  own code for moves not yet ported. Only the serial fallback of
  `MultiTryDisplace` (coupled forces, a non-primitive action or more than three dimensions) calls
  `attempt!(move, s, Solo(s))`; `commit_multitry_displace!`, which its kernel calls, finishes the
  force cache itself. `EventChainDisplace` is a lifted kernel that cannot be split into a
  proposal and a decision: it defines its own `attempt!(move, s, ::Solo)` and goes through the
  same `step!`, hence the same `record!` and tuning hook.
- `log_ratios(move, s, plan)` returns `(; target, proposal)`: the proposal part from the
  definitions (`src/proposal_ratio.jl`, off the path of a chain) and the target part as the
  remainder of the implemented ratio, so that the sum holds by construction and checks nothing:
  it is `target` that a test must compare with an independent weight, and the proposal part
  that this comparison then tests. `test/moves/move_protocol.jl` does so with a brute-force
  weight of free and trapped bosons written from the positions and the permutation, canonical
  and grand canonical, both sectors, for every move and update; a flipped sign of the proposal
  part fails it. The comparison with `log_weight` for the interacting systems needs the
  oracle of pull request 329 and lands in the first pull request that has both (issue 341).
  `propose!`, `accept!`, `reject!`, `log_ratios`, `is_possible`, `log_acceptance`, `attempt!`,
  `Plan`, `Solo` and `worm_state` are `public`.

The commit bodies that the kernels also call (`commit_permute!`, `commit_swap!`,
`commit_insert_worm!`, `commit_advance_worm!`, `commit_advance_tail!`, `commit_advance_worldline!`,
`commit_recede_worldline!`, `commit_multitry_displace!`) keep their names and signatures for the
kernels, and `commit!` unpacks the plan into them.

The chains are bit-identical: the golden records are unchanged, since every draw and every
arithmetic operation of the log ratio is the one it was.

## Check against the oracle

On a throwaway merge of `origin/general-b1-log-weight-oracle` (not pushed), every move was
proposed on 8 systems (Primitive, `TakahashiImada` and `Chin`; link-action, bead-term and no
interaction; canonical and grand canonical), accepted by force, and `target` compared with
`log_weight` after minus before. All cells agree to 3·10⁻¹⁴ of max(1, |Δ|) over 40 proposals
per cell and every update of `OpenClose` and `AdvanceRecede` (including the constant C(n) of the
open sector, e^{βμ}, the tail density, Σ/Σ′ and the n/(n ± 1) of a whole worldline). An
independent review repeated it over 464 cells, including boxes of side 1.2 to 3 where the
kinetic images matter, with a largest deviation of 1.2·10⁻¹³. The bridge sampler draws the
winding image exactly (`levy_bridge!`), so no image is approximated.

## Alternatives not adopted

- **A `restore!` per move.** There is nothing to restore: a staged proposal is in the scratch.
  A restore that is empty for every move would be a wrapper that only renames the discard.
- **The proposal part as a field of the plan.** The moves would have to evaluate the free-particle
  densities and the selection probabilities on every attempt (several logarithms and propagators
  per window), and the sum of the two parts would re-associate the log ratio, which changes the
  chain at the last bit. The two parts are evaluated from the definitions on request instead.
- **Moving the draw of the acceptance uniform into `propose!`.** It would put the decision back
  into every move.
- **A union return type or `nothing` for a refused attempt.** AGENTS.md rules both out, and a
  `Plan` with a field keeps the return type concrete.
- **Porting the kernels in this change.** The kernels need the lane primitives (below), which
  are step 3 and 4 of issue 322.

## Consequences

- The acceptance draw, the finishing of the force cache, the release of the cycle and the
  statistics are written once. The workgroup kernels and the checkerboard still restate the move
  bodies; what each needs to be deleted is the input of step 5 of issue 322:
  - `Displace` (250 lines with its pair helpers): `lane_for` over the particles of the cycle, one
    `lane_sum` of the bead potential and of the pair action (`wg_window_pairs!`), `once` for the
    commit.
  - `Reshape` (54): `lane_sum` of the pair delta of the window, `once` for the commit.
  - `Permute` (201): `lane_sum` of the partner weights, a `lane_logsumexp` for Σ and Σ′ (the
    log-sum-exp reduction of `normalise_weights!`), `lane_sum` of the window action, `once` to
    draw the partner and commit.
  - `OpenClose` (168) and `AdvanceRecede` (111): the partial-worm proposal
    (`wg_propose_partial_worm!`) is a `lane_for` over the walk and a `lane_sum` of the window
    action; the branches are `once`.
  - `Swap` (73): `lane_logsumexp` for Σ and Σ′, `lane_sum` of the window pair delta, `once`.
  - `MultiTryDisplace` (306 with its batch helpers): `lane_for` over the K trials, `lane_sum`
    within a trial, `lane_argmin` for the selection by the reservoir, `once`.
  - `EventChainDisplace` (136): `lane_argmin` of the first event, `barrier` between segments;
    it stays a lifted kernel.
  The reductions need one fixed order to agree with the host (step 4).
- `Plan` holds `logratio` as the moves computed it, so a new check of a ratio needs nothing from
  the moves but `log_ratios`.
- The commit helpers that the kernels call stay until their kernel copies are deleted.
- What the next step has to change in the host code so that the lanes of a workgroup can run
  it: the context into every helper that loops (the loops over particles, partners and beads
  are serial today); the body of `Displace` (the `@goto evaluated` out of the link loops, the
  accumulator threaded through them and the serial append of the partner lists in
  `propose!(::Displace)`); the early `break` of `Permute` and `Swap` at a weight of zero, which
  a lane cannot take alone; the running-count compaction of `collect_partner_candidates!`
  (`src/pruning.jl`), which is sequential; and the categorical draw of the partner, which is
  one serial draw.

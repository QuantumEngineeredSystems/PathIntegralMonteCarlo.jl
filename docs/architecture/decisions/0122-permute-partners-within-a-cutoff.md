# 0122: Partners of `Permute` within a cutoff, and the cutoff as a keyword of `Permute` and `Swap`

Status: accepted

## Context

ADR 0121 measured the cost of one chain at N = 256 to 8192 and found that the weights of `Permute` are the largest term that grows with N: the move evaluates w(n₁, k) = ρ₀(x_{n₁}, E_k; mτ) ρ₀(x_k, E_{n₁}; mτ) for all N particles, once for Σ and once for Σ′, which is 74 % of a sweep of He-4 and 82 % of a sweep of the contact gas at N = 8192. Its decision 1 asked for the sums to run over the particles whose end bead lies within R = 6σ, σ² = 2λmτ, of the chosen bead, as ADR 0100 did for `Swap`, with a derivation and a stationarity test.

Two things were open. First, the acceptance for a restricted set: the proposal changes, so the sums of the forward and of the reverse move must run over sets that are each other's image, and an exchange whose reverse cannot be proposed must be rejected. Second, how to test it: at 6σ the dropped propagators ρ₀(x_{n₁}, E_k; mτ) are below e⁻¹⁸ of their maximum, so no stationarity test can tell a correct rule from one without the rejection. The same holds for the restricted `Swap` of ADR 0100, which was tested at 6σ alone.

## Decision

1. **Restricted partner set of `Permute`, in every system.** The partners of n₁ are C = {k : d_T(x_{n₁}, E_k) ≤ R}, found by `collect_partner_candidates!`, which `Swap` shares. The set is defined by the torus distance alone, so it does not depend on how it is found: through the cell list where that is the cheaper query, and by a scan of the distances of one slice otherwise. There is no second path over all particles and no predicate that selects one. An attempt with d_T(x_{n₁}, E_{n₁}) > R is rejected. The exchange then maps C onto itself: the beads do not move and the chains n₁ and n₂ only trade their end beads, both of which lie within R. The acceptance keeps its form, min(1, Σ_C/Σ′_C · exp(…)), with both sums over the same list (`collect_permute_candidates!`, `permute_reverse_weights!`). The derivation is docs/derivations.md §6.1. The second factor of the weight, ρ₀(x_k, E_{n₁}; mτ), is not truncated: it is evaluated for the listed partners only, and a cut on it would add a second condition to the set without lowering the cost.

2. **The cutoff is a keyword of the move.** `Permute(slices; cutoff = 6)` and `Swap(slices; cutoff = 6)` take the radius in units of σ. The move is exact for every positive value, so the keyword tunes cost against acceptance, and it makes the rule testable: at `cutoff = 1.5` the dropped propagators are e^{-9/8} of their maximum and the rejection carries the detailed balance. A cutoff that covers the box gives the sums over all particles.

3. **One implementation for the host and the workgroup kernel.** The workgroup kernel of the KernelAbstractions extension collects the partners and the reverse weights on lane 1 with the same two functions and reduces the sums across the lanes, as it does for `Swap`.

4. **A workload that finds the partners through the cells.** `contact_box_N256_M20` (a two-dimensional contact gas in a periodic box of 32 cells per side, no pair cache, canonical moves) enters the shared workloads, so that the golden, inference, allocation and trim checks cover the cell query of the partners. Seven workloads had an active cell list, but none a box of enough cells for it.

5. **The partners have their own list.** They are collected in `work.cycle`, which no step between the proposal and the commit of `Permute` or `Swap` reads, and not in `work.near`, the list of the particles near the moved window that `mark_near!` owns. With the partner set in every system, a system that does not prune its pairs keeps `near` as the identity, and a shared list would overwrite it.

## Measured

**Stationarity, two bosons** (`test/moves/detailed_balance_permute.jl`): `Permute` at 80 % of the attempts on two bosons in the trap, with and without a harmonic pair interaction, at `cutoff = 6` and `cutoff = 1`; exchange probability and both energies agree with the exact finite-M values. With the rejection of n₁ ∉ C removed, all six comparisons at `cutoff = 1` fail.

**Stationarity, many bosons** (`test/system/cell_list_swap_and_obs.jl`): ideal bosons in a harmonic trap with an interaction of zero strength and range 1, which turns the cell list on; 1D with N = 8 and 2D with N = 16, M = 12, `Permute` of two links at 80 % of the attempts. Energy and the fractions of particles in cycles of length 1 and 2 agree with the exact finite-M values at `cutoff = 6` and `cutoff = 1.5` (acceptance 0.66 and 0.57 in 1D, 0.55 and 0.34 in 2D). The same holds for `Swap` at both cutoffs. At `cutoff = 0.7` in 2D, 36 independent chains give a one-cycle fraction of 0.10342 ± 0.00029 against the exact 0.10362.

**Sensitivity.** With the rejection of n₁ ∉ C removed, the same runs at `cutoff = 1.5` are off by 44 (1D) and 71 (2D) standard errors in the energy and by 13 and 23 in the one-cycle fraction.

**Kernel parity.** Host loop and four lanes on the KernelAbstractions CPU backend give the same energy to rounding at `cutoff = 1.5` (`test/moves/chains.jl`), and the host attempt allocates nothing.

**What the test does not resolve.** A reverse sum over all particles against a forward sum over C biases the chain by the ratio of the dropped fractions of the two configurations, which stays within 2.5 standard errors at 10⁶ steps for cutoffs from 0.7 to 1.5. The two sums share one list by construction, and the check of log α against the difference of the brute-force log weights (roadmap Q2) is the test for it.

**Cost.** One chain of `benchmark/large_n.jl` on one node type (Xeon E5-2680 v3, two slots), the code before this change and the code after it, in seconds per sweep (median over the repeats of two to four runs each) and in µs per attempt of `Permute`:

| N | contact: before | after | `Permute` before | after | He-4: before | after | `Permute` before | after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.135 | 0.091 | 19.8 | 7.7 | | 1.04 | | 28 |
| 1024 | 1.20 | 0.56 to 0.64 | 74 | 15 to 20 | 7.24 | 3.85 to 4.41 | 108 to 131 | 28 to 35 |
| 2048 | 3.85 | 1.44 to 1.50 | 138 | 17 to 21 | 17.8 | 10.2 to 11.0 | 171 | 35 to 38 |
| 4096 | 11.7 | 2.87 | 248 | 18 to 20 | 63.2 | 24.7 to 25.8 | 343 | 48 to 52 |
| 8192 | 43.0 | 5.84 to 6.06 | 470 | 18 to 25 | 230 to 233 | 57.7 to 61.3 | 580 to 750 | 68 to 94 |

A sweep at N = 8192 takes 7.2 times less for the contact gas and 3.9 times less for He-4. The exponent of the sweep time between N = 2048 and 8192 falls from 1.74 to 1.01 (contact) and from 1.85 to 1.25 (He-4). An attempt of `Permute` in the contact gas costs the same from N = 1024 on; for He-4 it still grows, by the scan of one slice up to N = 4096 and by the padding of the cell query with the largest worldline radius. The He-4 runs before the change used 8 thermalisation sweeps and those after it 12, so the two chains are not at the same point of their relaxation. He-4 at N = 256 was not run on the old code (ADR 0121 has 1.40 on another node).

**The 25 % rule stays.** Decision 2 of ADR 0121 was to take the cell query whenever its span fits the grid. Its prototype gained 1.25 to 1.5 times because the scan it replaced called `squared_distance` once per particle; the scan is now one vectorised pass over the slice. With the rule removed from both queries of `src/pruning.jl`, the same runs take 0.135 against 0.091 s (contact, N = 256), 0.63 against 0.59 (1024), 1.68 against 1.47 (2048), and for He-4 3.85 against 3.85 to 4.41 (1024, where neither takes the cells), 11.9 against 10.2 to 11.0 (2048) and 27.7 against 24.7 to 25.8 (4096). A cell query that covers a quarter of the grid or more visits as many particles as the scan, one linked list at a time. The rule is kept, and decision 2 of ADR 0121 is not carried out.

## Not adopted

- **Truncating both factors of the weight.** The set would need d_T(x_k, E_{n₁}) ≤ R as well, the exchange would no longer map it onto itself (the second origin moves from E_{n₁} to E_{n₂}), and the reverse sum would need its own cell query. With the first factor alone the weights are already evaluated for the partners only; what remains per attempt is the query, a few cells or one distance per particle.
- **A cutoff fixed in the source.** It leaves the rule untestable where it matters and gives no handle on the acceptance of a dilute or a dense system.
- **Storing the cutoff in the state file.** A resumed run is exact with any cutoff; the file keeps the checks it had.
- **The worm moves in the new workload.** The worm of a homogeneous gas of this size stays open for about 90 % of the attempts, so the short runs of the gates find fewer than two closed samples. The restricted set of `Swap` therefore stays outside the shared workloads, as it was; its tests are those of `test/system/cell_list_swap_and_obs.jl`.
- **The restricted set only where the cell query applies**, with the sums over all particles elsewhere. This was the first form of the change. It left He-4 at N ≤ 1024 on the old path, where a profile at N = 1024 puts `Permute` at 60 % of the sweep and the image sums of the free propagator, evaluated for particles many σ away, at 40 %. A scan of distances costs one subtraction and one product per particle; the weight it avoids costs a sum over images. It also kept two paths, one of them reached by no workload with a large box and the other by none with a small one.
- **The two-boson stationarity cases of `Swap` at a small cutoff.** They do not detect the missing rejection (with two particles the one partner is drawn or the attempt has no partner), so they would only add time; the many-boson test detects it by 14 to 28 standard errors in the energy.

## Consequences

- `Permute` and `Swap` evaluate their weights for the partners alone, in every system. The partners are found through the cells when the cell list is active and R plus the largest worldline radius covers at most a quarter of the grid (the 25 % rule of ADR 0096), and by a scan of the distances of one slice otherwise.
- The order of the random draws of `Permute` and `Swap` changes, since the partner is drawn from the list and not from all labels. The golden records of 35 workloads are recorded anew, all of them with one of the two moves. Five are bit-identical: `trap_N1_M10` has neither move, `Swap` never acts on the one particle of `oscillator_N1_M8`, and in `hard_rods_N4_M16`, `helium_primitive_N64_M50` and `takahashi_grand_canonical_pair_N2_M8` every draw is unchanged, since the list keeps the order of the labels there and the dropped terms do not change a sum. `contact_box_N256_M20` is new.
- `Permute` and `Swap` have a fourth field, `cutoff`; `swap_cutoff` and `collect_swap_candidates!` are named `partner_cutoff` and `collect_partner_candidates!`, since two moves share them, and `swap_uses_cutoff` is gone.
- In the workgroup kernel the partner count of `Permute` is broadcast in its own scratch slot, because no barrier separates it from the broadcast of (n₁, j₀).
- The next terms of ADR 0121 are the all-pairs `PairDistance` and the memory layout; its decision 2 is withdrawn by the measurement above.

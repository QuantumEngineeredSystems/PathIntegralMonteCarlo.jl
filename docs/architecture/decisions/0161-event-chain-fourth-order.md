# 0161: Event-chain moves for fourth-order actions (`TakahashiImada` and `Chin`)

Date: 2026-12-28
Status: Accepted
Related: #324, ADR 0108, ADR 0153, ADR 0157

## Context

After ADR 0157 closed external potentials and general `Primitive` interactions for
`EventChainDisplace`, the only remaining action-debt rows for `EventChainDisplace` in the
composition matrix (`DECLARED_MOVES` and `DECLARED_EXECUTORS`, `#324` item 6) were the
fourth-order actions `TakahashiImada()` and `Chin(; α)`.

Under `TakahashiImada` and `Chin`, the closed-sector (`Sector.Z`) weight differs from
`Primitive` in two ways:
1. Leading-order external potentials and pair potentials (`!is_exact_propagator(U)`) carry
   per-slice weights `c_j` (`1` for `TakahashiImada`, alternating `2/3` and `4/3` for `Chin`),
   while exact pair propagators retain weight `1`.
2. Every slice `j` with `d_j > 0` carries a fourth-order squared-force energy
   `E_{force,j} = d_j τ³ λ Σ_w |F_{w,j}|²` (or `d_j τ³ λ |∇V(r_{p,j})|²` per bead when forces
   are uncoupled), where `F_{w,j} = ∇V(r_{w,j}) + Σ_{u != w} ∇U(r_{w,j} - r_{u,j})` couples
   triples of particles `(p, q, r)` through pair-force cross terms `∇U(r_p - r_q) ⋅ ∇U(r_p - r_r)`.

Three architectural questions arise:
1. Which lifted transition to execute on a fourth-order force event so that global balance holds
   identically for every coupled and uncoupled system without hurting efficiency or complicating
   the host and workgroup segment loops.
2. How to sample the first force event along a ray with zero discretisation error, strict
   horizon independence (ADR 0153), zero allocations, zero `Union` types, and zero performance
   regression on existing `Primitive` event chains.
3. How to keep `s.force_cache` and `s.pot` race-free and consistent across `SerialEx`,
   `ThreadedEx`, and multi-lane `KernelEx` workgroups (`attempt_wg!`).

## Decision

### 1. Slice weighting for leading terms and factorised velocity reflection for `E_force`

- Every leading-order external-potential solver and non-propagator pair-potential solver
  multiplies slice `j` by `slice_potential_weight(s.action, j)` (`1.0` for `Primitive` and
  `TakahashiImada`, `isodd(j) ? 2/3 : 4/3` for `Chin`). Under `Primitive`, constant folding
  eliminates the multiplication completely.
- For the fourth-order squared-force factor `E_{force,j}`, we use pure factorised velocity
  reflection `(C_a, σ) -> (C_a, -σ)` at rate `λ_{force,j}(R, C_a, σ) = max(0, ∂_{C_a, σ e_α} E_{force,j})`
  (derivation in `docs/derivations.md` §40). Because `max(g, 0) - max(-g, 0) = g` holds
  identically for any scalar many-body factor `E_{force,j}(R)`, exact global balance holds for
  arbitrary `N >= 1`, arbitrary permutation cycles `C_a`, and any combination of external
  potential and pair interaction (including coreless `EwaldDipolarInteraction(rcore = 0.0)`
  where `E_force` alone regularises the attractive `r -> 0` channel).
- Because `E_{force,j}` scales as `O(τ³)` while the leading pair potential scales as `O(τ)`,
  pairwise forward lifting `(C_a, σ) -> (C_b, σ)` continues to dominate the chain while force
  reflections trigger rarely. Reusing the existing `winner = -1` reflection path keeps `attempt!`
  and `attempt_wg!` minimal.

### 2. Pure-register local-bound Lewis-Shedler thinning and key domain `(0, 0)`

- Force budgets use domain `(0, 0)` of the segment key,
  `force_seed(k) = splitmix_draw(splitmix_draw(k.key, 0), 0)`, which is strictly disjoint from
  pair keys `(p >= 1, q >= 1)` and leading external keys `(0, p >= 1)`.
- Uncoupled `HarmonicTrap` uses exact piecewise-quadratic inversion; uncoupled `OpticalLattice`
  and `StandingWaves` use constant-bound Lewis-Shedler thinning with global bounds precomputed in
  `ext_force_context`.
- Coupled forces factorise by slice `j` (`coupled_force_slice_event`). On each slice `j`,
  `particle_force_in_cycle` and `particle_force_outside_cycle` evaluate `F_w(t)` purely in
  registers from the non-stale `s.force_cache.forces` plus the `O(|C| + N)` gradient deltas along
  the ray, with zero heap allocations and no writes to `s.work`.
- On each breakpoint-free sub-interval `[t, t + Δs]`, `coupled_force_slice_step` computes a
  provable local upper bound `M_local` via the Cauchy-Schwarz inequality and mean value theorem
  on `||F_w(u) - F_w(t)||_2` (plus a signed-derivative upper bound `g(t) + L_g Δs` on steeply
  receding rays where `g(t) < 0`), using analytical Hessian and third-derivative bounds
  `pair_hess_and_third_bound` for all force-coupled interactions (`HarmonicInteraction`,
  `PrimitivePairInteraction{AzizPotential}`, `PrimitivePairInteraction{TabulatedPairPotential}`,
  `EwaldCoulomb`, `EwaldDipolar`, `ScaledInteraction`, `InteractionSum`) and adaptive step caps
  `pair_force_step_cap` near singular separations. Breakpoints (box wraps, `r = 0` cusps, Ewald
  `rcut` crossings) are found independently of the search horizon `s_hor`, with exact jump tests
  `coupled_force_slice_energy_diff` at each breakpoint.
- Three public primitives (`force_event_distance`, `force_thinning_step`, `force_thinning_rate`)
  expose the solver for direct survival, horizon-independence, and zero-violation testing.

### 3. Cache consistency and workgroup execution

- `shift_cycle_positions!` calls `invalidate_forces!(s)` (a compile-time no-op when
  `!coupled_forces(s)`), ensuring `s.force_cache` is never stale after any `EventChainDisplace`
  segment on host or device.
- In `attempt_wg!`, `lane == 1` refreshes stale slices of `s.force_cache` with `d_j > 0` before
  the workgroup barrier, after which all `W` lanes evaluate `coupled_force_slice_event` in
  parallel over slices `j = lane:W:M` (or `uncoupled_force_event` over cycle beads `c = lane:W:ncycle`).
- In the uncached coordinate-update branch of `attempt_wg!`, uncoupled fourth-order actions with
  an external potential update `s.pot` on `lane == 1` after the barrier so `bead_potential` never
  races on `s.work.gradient` across lanes.
- Under `Primitive()`, `has_force` is `false` at compile time, preserving exact bit-for-bit RNG
  streams and zero overhead for existing `Primitive` event chains.

## Not adopted

- **Many-body Harland-Michel-Krauth lifting on the three-body force cross terms.** Lifting
  between all three particles in `∇U(r_p - r_q) ⋅ ∇U(r_p - r_r)` requires decomposing every
  pair-force cross term into positive three-body factors and choosing which of `q` or `r`
  receives activity, adding substantial complexity and `O(N²)` factor bookkeeping for an
  `O(τ³)` correction that triggers far less frequently than the leading `O(τ)` pair lifting.
- **Global constant thinning bounds for coupled forces.** Singular interactions (`AzizPotential`,
  `EwaldCoulomb`, coreless `EwaldDipolar`) have unbounded gradients and Hessians as `r -> 0`, so
  no finite global bound exists; local step-wise bounds with adaptive step caps are both exact
  and tight.
- **Reusing mutable `s.work` scratch arrays during `coupled_force_slice_event`.** Would prevent
  parallelising slices across lanes in `attempt_wg!` without per-lane scratch buffers. Pure
  register arithmetic keeps both host and GPU kernels allocation-free and race-free.

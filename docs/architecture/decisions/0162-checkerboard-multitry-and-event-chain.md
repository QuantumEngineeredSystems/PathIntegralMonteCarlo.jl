# 0162: Cell-parallel MultiTryDisplace and EventChainDisplace on CheckerboardEx

Status: accepted

## Context

After ADR 0159 landed fourth-order actions, grand-canonical worm moves, and the wide-worldline fallback on `CheckerboardEx`, only one `CheckerboardEx` debt row remained in the composition matrix (`test/helpers/matrix.jl`, issue #353): `check_checkerboard_moves` refused `MultiTryDisplace` and `EventChainDisplace`. Both are whole-worldline rigid displacement moves that belong naturally in the `worldline_sweeps` pass of `CheckerboardEx`, alongside `Displace`, and must satisfy exact detailed balance (for `MultiTryDisplace`) or exact global balance (for `EventChainDisplace`) on a shifted `2^d`-colour spatial cell region with zero cross-cell data races, full `HostLoop` and `KernelAbstractions` parity, and zero compile-time or memory bloat for canonical `Displace`-only kernels.

## Decision

**1. Exactly one worldline move per `CheckerboardEx` move tuple.**
`check_checkerboard_moves` accepts `Displace`, `MultiTryDisplace`, and `EventChainDisplace` as the worldline move, alongside `Reshape`, optional worm moves (`OpenClose`, `AdvanceRecede`, `Swap`), and `Permute` (present if and only if `permute_sweeps > 0`). Every `CheckerboardEx` move tuple must contain `Reshape` and **exactly one** worldline move (`Displace`, `MultiTryDisplace`, or `EventChainDisplace`). Requiring a single worldline move gives `worldline_sweeps` an unambiguous meaning, reuses the single worldline counter slot and tuning buffer of `CheckerboardState` without extra allocations, and resolves `find_wl_move(b.moves)` to a single concrete move type at compile time (zero `Union`s, zero dynamic dispatch). Existing `EventChainDisplace` constraints (supported potentials and interactions) continue to be enforced by `check_move` before `check_checkerboard`, including on `Tempering`.

**2. Cell-restricted `MultiTryDisplace` with zero boundary normalisation ratio (`docs/derivations.md` §41.1).**
When `wl_mode[c] == 1` (narrow 1-cycles with `h_wl = L / nc_wl > r_cut + 2 * max_radius`, `!coupled_forces(s)`, closed `Sector.Z`, and at least one 1-cycle), `cb_update_wl_cell!(::MultiTryDisplace, ...)` updates each 1-cycle worldline `p` in active cell `C` using the cell-restricted target weight `w_C(z) = (pi(z) / pi(x)) * 1_{z_c in C}`:
- Draw `K = move.trials` forward trial shifts `delta_k ~ Unif([-step, step]^d)` from `CellStream`. Any trial whose shifted centre leaves `C` receives `log_w = -Inf` (`w_C = 0`). Select `y = x + delta*` with probability `w_C(y) / sum_k w_C(y_k)` via exact online weighted reservoir sampling (`logaddexp_exact`, no `@fastmath`). If all `K` forward trials have `w_C = 0`, reject immediately.
- Draw `K - 1` reverse trial shifts `delta*_m ~ Unif([-step, step]^d)` from `y`, set `x*_K = x` (`log_w = 0`), assign `w_C = 0` to any reverse trial outside `C`, and accept with `min(1, sum_k w_C(y_k) / sum_m w_C(x*_m))` in log space.
Because the box proposal `T(x, y) = T(y, x)` is not truncated to `C` and out-of-cell trials are masked in `w_C` identically on the forward and reverse draws, exact detailed balance holds for `pi_C` with no boundary-volume correction factor. The step size tunes through `tuned_step` during `thermalise!` and is frozen during `measure!`.

**3. Cell-confined lifted `EventChainDisplace` with frozen-neighbour velocity reflection (`docs/derivations.md` §41.2).**
When `wl_mode[c] == 1` (which for `EventChainDisplace` also requires `s.action isa Primitive`), `cb_update_wl_cell!(::EventChainDisplace, ...)` treats the `k_1 >= 1` 1-cycles `P_1(C) = {p in C : next[p] == p}` as mobile and every other particle (neighbours in the `3^d - 1` adjacent frozen cells and any multi-particle cycles with `next[q] != q`) as static. It runs `k_1` independent lifted event chains of length `move.chain_length`, each starting from a uniformly chosen `active_p in P_1(C)`, axis `alpha in 1:D`, and direction `dir in {-1, +1}`:
- **Cell boundary wall:** wrap-free signed distance `s_wall = max(0, h_wl / 2 - dir * min_image(x_c - x_mid, L))` triggers velocity reflection `(active_p, dir) -> (active_p, -dir)`.
- **External potential:** reuses `external_event_distance` directly, triggering velocity reflection.
- **Same-cell mobile 1-cycle partner `q in P_1(C)`:** reuses `pair_event_distance` directly, triggering forward pair lifting `(active_p, dir) -> (q, dir)`.
- **Frozen partner `q not in P_1(C)` (neighbour cell or multi-particle cycle):** reuses `pair_event_distance` directly, triggering velocity reflection `(active_p, dir) -> (active_p, -dir)`.
Because `pair_event_distance` and `external_event_distance` never mutate `s.work` or `s.cells`, same-colour cells run concurrently with zero data races and zero duplicated event-chain physics. `EventChainDisplace` keeps its fixed `chain_length` (`cb_wl_tunable(::EventChainDisplace) = false`) and is skipped (`wl_mode[c] == -1`) in `Sector.G`.

**4. Mode-switched fallback and compile-time kernel gating.**
When `wl_mode[c] == 0` (wide worldlines, coupled fourth-order forces, fourth-order `TakahashiImada` or `Chin` actions under `EventChainDisplace` per ADR 0161, open worm for `MultiTryDisplace`, or all particles in multi-particle cycles), each chain synchronises caches via `cb_sync_system_caches!` and runs `worldline_sweeps * nparticles(s)` calls to the canonical `attempt!(wl_move, s, Solo(s))` via `cb_wl_fallback_chain!`, preserving exact balance because rigid worldline moves leave `N`, `next`, `max_radius`, `sector`, `action`, and `coupled_forces` invariant. Because `cb_wl_color_kernel!` and `cb_wl_fallback_kernel!` dispatch statically on `find_wl_move(b.moves)`, canonical `Displace`-only kernels never instantiate or compile `MultiTryDisplace` or `EventChainDisplace` code, keeping PoCL compile time and peak RSS unchanged.

## Considered and not adopted

- **Truncating the `MultiTryDisplace` proposal box to cell `C` and dividing by cell-intersection volume.** Computing per-point truncated box volumes and drawing from variable-width boxes complicates the kernel and adds numerical surface area. Masking out-of-cell trials with `w_C = 0` inside the symmetric untruncated box proposal is simpler, avoids volume ratios completely, and is exact.
- **Allowing multiple worldline moves (such as `Displace` and `MultiTryDisplace` together) in one `CheckerboardEx` move tuple.** That would make `worldline_sweeps` ambiguous, require multiple per-pass step and tuning arrays in `CheckerboardState`, and compile multiple worldline kernels into one launch. `Displace` is the `K = 1` case of `MultiTryDisplace`, so requiring exactly one worldline move keeps the interface and kernels lean.
- **Lifting across cell boundaries in `EventChainDisplace`.** Lifting to a particle in a neighbouring cell would modify a particle owned by another colour and could data-race across concurrent cells or escape the cell-colour decomposition. Treating frozen neighbours as static potentials with velocity reflection preserves exact global balance with zero cross-cell writes.

## Consequences

- The final `CheckerboardEx` debt row (`#353`) is removed from `DECLARED_EXECUTORS` in `test/helpers/matrix.jl`.
- `MultiTryDisplace` and `EventChainDisplace` run on `CheckerboardEx` across `HostLoop` and `KernelAbstractions` backends, `Replicas`, `Tempering`, and `anneal!`, with exact `HostLoop` == `KernelAbstractions.CPU()` parity and zero compile-time overhead on `Displace`-only runs.
- `CheckerboardEx` move validation now explicitly refuses zero or multiple worldline moves with an `ArgumentError`, and the stale `(or Swap)` note in the `CheckerboardEx` docstring is corrected.

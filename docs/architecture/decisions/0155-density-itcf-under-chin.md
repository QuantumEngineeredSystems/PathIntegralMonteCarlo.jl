# 0155. `DensityITCF` under `Chin`: operator similarity shift at all lags

Date: 2026-12-28
Status: Accepted
Related: #344, ADR 0113, ADR 0133, docs/derivations.md §23, §31

## Context

ADR 0133 left `DensityITCF` refused under `Chin` because reading beads through `observed_slice` (the source-derivative shift $(2 d_j / c_j)\tau^2\lambda\mathbf F$, which is $(2\alpha/3)\tau^2\lambda\mathbf F$ on odd slices and $((1 - \alpha)/3)\tau^2\lambda\mathbf F$ on even slices) gives fourth-order accuracy at even lags only when weighted by $c_j$, and leaves an $O(\tau^2)$ error proportional to $\alpha$ at odd lags for every weighting of the two slice parities. At $\alpha = 0$ odd lags were already fourth order, because $(2 d_j / c_j)$ happened to equal $(0, 1/3)$ there.

## Decision

1. **Operator similarity shift in `DensityITCF` under `Chin` (docs/derivations.md §31).**
   Odd slices sit at the boundaries between full fourth-order Chin steps $G(2\tau) = e^{-2\tau\hat H} + O(\tau^5)$, where the outer $e^{-2\tau P}$ factors commute with any position operator, so reading odd slices unshifted gives $O(\tau^4)$ error individually. Even slices sit at the midpoint $G(2\tau) = G_{\mathrm{left}} G_{\mathrm{right}}$ with $G_{\mathrm{right}} = e^{K} e^{-\tau\hat H}$ and $G_{\mathrm{left}} = e^{-\tau\hat H} e^{K^\dagger}$; Hermiticity of the order-$\tau^3$ commutators forces $K_3 \equiv 0$ for every $\alpha \in [0, 1]$, leaving $K = \frac{\tau^2}{6}[V, T] + O(\tau^4)$. Conjugating any smooth position observable $A$ by $e^K$ yields $A(\mathbf R + \frac{\tau^2\lambda}{3}\mathbf F) + O(\tau^4)$ identically (the $\nabla^2 A$ terms cancel). Reading odd slices unshifted and even slices shifted by $(\tau^2\lambda/3)\mathbf F$, with uniform slice weights in `observe!(::DensityITCF, ::System)`, gives $O(\tau^4)$ accuracy at every lag $k = 0, 1, \dots, \lfloor M/2 \rfloor$ (both even and odd) for every $\alpha \in [0, 1]$, preserves sample-by-sample $F(\mathbf q, \beta - t) = F(\mathbf q, t)$ symmetry, and skips gradient/force evaluation on odd slices.
2. **Shared slice-shift helper, no `Union` return types.**
   `shifted_slice(s, j, shift)` is factored out and shared by `observed_slice(::TakahashiImada, ...)`, `observed_slice(::Chin, ...)`, and the even-slice branch of `observe!(::DensityITCF, ...)`. Inside `observe!(::DensityITCF, ...)`, odd and even slices under `Chin` call `@inline accumulate_itcf_slice!` in separate branches so neither branch returns a `Union`, keeping zero allocations and `--trim=safe` compatibility, and leaving `Primitive` and `TakahashiImada` code paths unchanged.
3. **Remove refusal and unused `SystemFacts` field.**
   `check_observable(::DensityITCF, ::SystemFacts)` no longer refuses `Chin`, the `#344` debt row is deleted from `DECLARED_OBSERVABLES` in `test/helpers/matrix.jl`, and the unused `alternating_slices` field is deleted from `SystemFacts`. `DensityITCF` is added to `chin_trap_N2_M8` and `chin_grand_canonical_pair_N2_M8` in `workloads/workloads.jl`.

## Not adopted

- **Restricting `DensityITCF` under `Chin` to even lags $k = 0, 2, \dots, 2\lfloor M/4 \rfloor$.** That would have changed the time axis length and spacing under `Chin` relative to `Primitive` and `TakahashiImada`, thrown away half the imaginary-time resolution (including the shortest lag $t = \tau$ used by the discrete $f$-sum rule), and was unnecessary once the midpoint similarity shift closed the odd-lag derivation.
- **Changing single-time `observed_slice(::Chin, ...)` to the similarity shift.** Single-time observables (`Density`, `PairDistance`, `StructureFactor`, `RotationalSuperfluidFraction`, local `WindingSuperfluidFraction`) are exact finite-$M$ source derivatives of $\ln Z$ when weighted by $c_j$ and shifted by $(2 d_j / c_j)\tau^2\lambda\mathbf F$, which already matches the parameter-derivative estimators and existing finite-$M$ tests.
- **Returning `isodd(j) ? view(s.r, :, j, :) : shifted_slice(...)` from one helper.** That would introduce a `Union{SubArray, Matrix}` return type, violating the no-`Union` rule.

# 0126. The acceptance test always draws its uniform

Date: 2026-12-23
Status: Accepted
Related: #315, ADR 0087, ADR 0119

## Context

`metropolis(rng, logratio)` returned `true` without a draw when `logratio >= 0` and drew a
uniform otherwise. For a move whose log-ratio is zero in exact arithmetic, such as the rigid
displacement of a cycle whose pairs all lie out of range of the contact action, the computed
value is rounding noise of either sign, about 1e-17. The sign decides whether the chain takes a
draw. The exp, log1p and fused multiply-adds of a device library change that noise (on the
PoCL backend `exp` differs from the Julia value for about 10 % of the arguments and `log1p` for
3 %), so `KernelEx(HostLoop())` and `KernelEx(backend)` consumed different numbers of draws
at such a step, and every later draw of that chain differed. In the grand-canonical contact
gas of `test/gpu/worm_warp_multitry.jl` this happened for 3 seeds of 12 within 3500 steps. ADR 0087
promises that the executors take the same decisions until a uniform falls within the last bits
of an acceptance probability; a draw count that depends on a rounding sign breaks that promise at
a far higher rate. Both executors were valid samplers throughout; only the correspondence of the
chains was lost.

## Decision

`metropolis` draws the uniform first, whatever the log-ratio, and accepts when
`logratio >= 0 || u < exp(logratio)`. The number of draws of a step no longer depends on the
rounding of a log-ratio, so two executors diverge only where a uniform falls within the last
bits of `exp(logratio)`, as ADR 0087 states. The decision is the same as before for every `u`,
so the stationary distribution and detailed balance are unchanged; the extra draw is
independent of the state.

This is a change of the random-draw order of every move that uses `metropolis`, hence every
recorded golden chain changes, and the records are re-recorded in a commit of their own that states this
reason.

## Alternatives not adopted

- **A band around zero** (draw when `|logratio| < ε`). The noise scales with the size of the
  terms summed, so no ε is safe, and a threshold is a modelled approximation where the
  always-draw rule is exact.
- **Make the kernel reproduce the host's rounding** (own `exp` and `log1p` on the device). It
  gives up the device libraries for every call, still leaves the fused multiply-adds, and cannot
  be checked on a device that is not at hand.
- **Skip the draw on the host as well when the kernel cannot tell the sign.** The two cannot
  agree on the sign, which is the premise.
- **Keep the conditional draw and accept the divergence.** The chains stay valid, but the
  parity tests of `test/gpu` then fail for seeds whose chain meets such a step, and a
  divergence at the first noise-level move is indistinguishable from a bug.

# 0129. One step-tuning rule for every displacement

Date: 2026-12-23
Status: Accepted
Related: ADR 0041, ADR 0128

## Context

The step of a rigid displacement is tuned towards a window of acceptance during thermalisation
and frozen in measurement. The rule was written four times: in `tune!(::Displace)` and
`tune!(::MultiTryDisplace)` (shrink by 10 % below 40 %, grow by 10 % above 60 %), and in
`cb_tune_step` of the checkerboard, called by the host loop and by the device kernel, with the
window 35 % to 55 %. Nothing in the architecture records a reason for the narrower, lower window
of the checkerboard: ADR 0041 measures that the energy cost of a displacement is insensitive to
the step over acceptances from 15 % to 70 %, so a window of 40 % to 60 % and one of 35 % to 55 %
sample alike, and the difference is an accident of two authors, not a physical choice.

## Decision

`tuned_step(step, rate, step_min, step_max)` is the rule, with the window 40 % to 60 % as its
only constants. `Displace`, `MultiTryDisplace` and the checkerboard (host loop and kernel) call
it. The checkerboard keeps what is its own: the accumulators of attempts and acceptances per
cell, their sum over the cells of a replica, and the number of attempts after which the sum
is tuned (`CB_TUNE_WINDOW`, 64, which counts attempts of all cells of a colour together, where a
`MoveStats` window counts the attempts of one move). `cb_tune_step` is deleted.

The tuned step sizes of the checkerboard change, since its window moves from 35 % to 55 % to
40 % to 60 %. The stationary distribution does not: the step is frozen in `measure!`.

## Alternatives not adopted

- **Keep the window as a parameter of the rule and pass 35 % to 55 % from the checkerboard.**
  There is no reason for the second window, so a parameter would only preserve an accident.
- **One tuning window length for the checkerboard and the moves.** The checkerboard sums the
  attempts of many cells before it tunes; its count is an accumulator concern, not part of the
  acceptance rule.

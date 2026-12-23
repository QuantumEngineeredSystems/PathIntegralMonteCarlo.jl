# 0129. One step-tuning rule, with the window of measured mobility

Date: 2026-12-23
Status: Accepted
Related: ADR 0041, ADR 0128

## Context

The step of a rigid displacement is tuned during thermalisation and frozen in measurement. The
rule was written four times: in `tune!(::Displace)` and `tune!(::MultiTryDisplace)` (window 40 to
60 % acceptance) and in `cb_tune_step` of the checkerboard, called by the host loop and by the
device kernel (window 35 to 55 %). No ADR gives a reason for either window. ADR 0041 measured the
energy of a global `Displace` and found it insensitive to the step; it did not measure what a
displacement exists for, which is to move a particle, and in the checkerboard the tuned step
drives the worldline pass alone (the per-bead pass does not tune), so ADR 0041 does not bear on it.

The objective is the mobility of the centroids: the mean-square displacement of the centroid of a
worldline per sweep (for the host, per `N` steps), which for a rigid displacement is proportional
to acceptance × step². The cost of a step hardly depends on the step, so the mobility per unit
cost is the mobility per step to within the noise of the timings.

## Measurement

The scan script (in the description of the pull request) tunes the step to a target acceptance `a` by
the same rule with the window `a ± 0.075` for `a` from 0.1 to 0.7 during thermalisation, freezes
it, and measures the centroid mean-square displacement per block (host: `N` steps; checkerboard:
one sweep with the worldline pass) over 300 blocks, three seeds per point, on:

- `hc3dil`: 3D hard spheres of diameter 1, `N = 256`, `L = 16`, `M = 8`, `β = 0.3`;
- `hc3dense`: the same with `N = 1024` (packing fraction 0.13);
- `contact2`: 2D contact gas, `N = 512`, `L = 16`, `M = 8`, `β = 0.5`, coupling 1;
- `helium3`: bulk ⁴He, Aziz shifted force, `N = 256` at 0.02198 Å⁻³, `M = 8`, `β = 0.25`;
- `trap2`: 16 trapped bosons with contact interaction in 2D (host only: the box is too small for a worldline cell);
- `lattice2`: 16 bosons in an optical ring lattice in 2D (host only, same reason);
- `hc3dense` and `helium3` again with `MultiTryDisplace` (8 trials).

The helium box on the checkerboard holds too few cells for the worldline pass; there the step
is not tuned and the system is not in the table. The checkerboard does not record the acceptance
of its passes, so its columns are the target of the tuner, which holds the acceptance in the window.

Mobility relative to the best target of each row (centroid mean-square displacement per block):

| system | executor | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|---|---|---|---|
| hc3dil | host | 1.0 | 1.0 | 1.0 | 1.0 | 0.99 | 0.32 | 0.05 | 0.03 | 0.02 |
| hc3dil | cb | 1.0 | 1.0 | 1.0 | 1.0 | 0.99 | 0.88 | 0.64 | 0.41 | 0.26 |
| hc3dense | host | 0.89 | 0.99 | 1.0 | 0.93 | 0.93 | 0.78 | 0.6 | 0.48 | 0.35 |
| hc3dense | cb | 0.98 | 1.0 | 0.98 | 0.97 | 0.95 | 0.85 | 0.7 | 0.61 | 0.5 |
| contact2 | host |  |  | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.01 | 0.0 |
| contact2 | cb |  |  | 1.0 |  | 1.0 | 1.0 | 0.98 | 0.56 | 0.34 |
| helium3 | host | 0.89 | 1.0 | 0.99 | 0.96 | 0.92 | 0.78 | 0.65 | 0.48 | 0.35 |
| trap2 | host | 0.57 | 1.0 | 0.9 | 0.93 | 0.83 | 0.66 | 0.39 | 0.31 | 0.2 |
| lattice2 | host |  |  | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.99 | 0.59 |
| hc3dense | mt |  | 0.85 | 0.92 |  | 1.0 | 1.0 |  |  |  |
| helium3 | mt |  | 0.88 |  |  | 1.0 |  |  |  |  |

Reading the table:

- Mobility is largest at the lowest acceptance that the step range allows. Where the acceptance
  can be varied (`hc3dense`, `helium3`, `trap2`, and `hc3dil` on the checkerboard) it is flat to
  within 10 % from 0.15 to 0.3 and falls beyond: to 0.5 to 0.8 of the best at 0.4 and 0.3 to
  0.6 at 0.6.
- Where the acceptance hardly depends on the step (`contact2` and `lattice2` on the host: 0.54 and
  0.69 at every step up to `L / 2`; `hc3dil` on the host: 0.39), the best step is the largest, and
  the mobility at an acceptance above that floor is lower by a factor 100 (`contact2` host at 0.6
  against 0.5: 0.01).
- `MultiTryDisplace` has its best at 0.3 to 0.4 (`hc3dense`: 0.85 at 0.15, 0.92 at 0.2, 1.0 at 0.3 and 0.4; `helium3`: 0.88 at 0.15, 1.0 at 0.3).
- The autocorrelation time of the lowest density mode, `|ρ_k|²` at `k = 2π / L`, follows the
  mobility (for `hc3dil` host it grows from 2 blocks at 0.3 to 17 at 0.7), but its error of 30 %
  to 100 % at these run lengths does not resolve differences inside the plateau.

The acceptance at the best step is not a constant: it is 0.15 to 0.3 where it can be varied, and
whatever the floor is where it cannot. A window below the floor, however, reaches the best step in
both cases: the step grows while the acceptance lies above the window, and stops at the bound.
The old windows do not: the acceptance of `contact2` on the host is 0.54 at every step, inside
40 to 60 %, so the step of that rule never left its initial value and the mobility stayed at
0.01 of the best.

## Decision

`tuned_step` tunes to the window 20 % to 30 % (shrink by 10 % below 20 %, grow by 10 % above
30 %) for every step-tuned move on every executor. The window is the only constant. Against the
best of each row of the table, an acceptance in the window loses at most 17 % (`trap2` at 0.3)
and typically 5 %. At the acceptances of the old host window the rows where the acceptance can
be varied lose 22 % to 70 % (0.4 to 0.6), and the old checkerboard window (35 to 55 %) loses
12 % to 36 % on the checkerboard rows (0.4 to 0.5, whose step is still tuned); where the
acceptance cannot be varied the old window did not tune at all.

The cost of one window is on `MultiTryDisplace`, whose optimum lies above that of `Displace`:
inside 20 % to 30 % it sits at 0.92 to 1.0 of its best on `hc3dense` and at about 0.9 to 1.0 on
`helium3` (0.88 at 0.15, which it does not reach; the window keeps it between 0.2 and 0.3), so
it gives up at most 8 % there, against the 12 % to 15 % it would give up at the 0.15 of the
`Displace` optimum. A window of 25 % to 40 % for `MultiTryDisplace` alone would recover the
8 % and cost a second constant; it is not adopted for a gain inside the noise of the table.

An objective-tracking rule (maximise acceptance × step² from the acceptances of successive
windows) was not adopted: it needs state (the previous step and its value) in every move and in
the checkerboard accumulators, its estimate carries the noise of 100 attempts, and the table
shows that a fixed low window reaches the same optimum on every system measured.

The host window changes, so host chains with a tuned `Displace` change. The golden records are
re-recorded in their own commit for this reason.

## What the larger steps did to the tests

Larger steps change every tuned chain, and the full suite then failed in five fixed-seed
comparisons. Each was run over at least 8 seeds at both windows, and none shows a bias
or a pull that differs between the windows: the tonks gas has K = 0.9856 ± 0.0088 (40 to 60 %)
and 0.9949 ± 0.0105 (20 to 30 %) against 0.9869 over 24 chains each, the energy and exchange
pulls of the Takahashi-Imada chains of all six move sets are those of a unit normal at both
windows over ten seeds, the structure factor of a particle in a well has the scatter of its
shell without a Bragg peak smaller by 3 at the larger steps (the larger steps decorrelate
faster), and the sector weight of `OpenClose` settles at 250 to 3250 steps at both windows
with the same values. The failures were comparisons of power or calibration that the seed had
hidden: an absolute tolerance on cycle fractions that is 1.8 standard deviations of the
chain, a negative comparison of 6 chains whose expected separation is 7 standard errors against
a cut at 6, an error bar of a quadratic form at the origin, a heavy-tailed statistic of 20
rounds and a threshold on a rate at the 1 % tail of its distribution. Each test now states its
failure probability from the measured distribution.

## Alternatives not adopted

- **The old windows.** Measured above; they are not near the optimum of any system where the
  acceptance varies, and do not tune where it does not.
- **A window per executor.** The table shows the host and the checkerboard with the same
  optimum, so a second window would preserve an accident.
- **Tuning to the objective itself.** See above; reconsider if a move is found whose best
  acceptance lies far outside 15 % to 30 %.

## Consequences

- The tuned step sizes of the checkerboard and of the host move to the window, and the
  recorded chains change: the golden records of the workloads with a tuned `Displace`, and of
  the checkerboard, were re-recorded.
- `CB_TUNE_WINDOW`, the number of attempts the checkerboard sums before it tunes, stays an
  accumulator count.

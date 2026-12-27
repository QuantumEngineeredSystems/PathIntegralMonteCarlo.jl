# 0150: Tempering under MPIEx is the SerialEx chain

Status: accepted

## Context

The executor axis promises that an executor changes how a run is scheduled, not which chain is drawn. `ThreadedEx`, `DistributedEx` and `Replicas` under `MPIEx` keep it, so a short bit-identity test owns each of them and the statistical tests are owned once, by `SerialEx`. `Tempering` under `MPIEx` did not (#406). The chains parted in four places:

1. The swap uniform. `SerialEx` drew every decision from one `Xoshiro` of the ladder in pair order; the MPI ranks seeded a fresh `Xoshiro` per round and pair (`pair_swap_seed`).
2. The log ratio. `SerialEx` evaluated `log_weight_difference` on both replicas at once; the MPI ranks summed two halves grouped by evaluator (each rank evaluated the partner's configuration under its own Hamiltonian), a different floating-point expression.
3. The exchange. `SerialEx` swapped the caches that mean the same under both Hamiltonians (`swap_configurations!`); the MPI rank copied the partner's configuration and rebuilt every cache (`copy_configuration!`), which changes the slot order of the cell list and the force cache state, and with them the bits of later sums.
4. The statistics. The MPI ranks added the acceptance probabilities of a call to the stored sums at the end of the call, a different summation order, and kept the direction labels by an end-of-round rule of their own instead of `record_swap!`.

`MPIEx` also required one rank per rung.

## Decision

**One keyed draw.** The decision of pair (i, i + 1) is the Metropolis test on block n_i of Philox stream i under a key mixed from all 128 bits of the ladder seed, with n_i the attempts of the pair so far (`swap_accepted`, the stream `TemperingBatch` already used). Distinct pairs and successive attempts of one pair draw distinct blocks: two pairs of one parity that shared a uniform would make their decisions dependent, which detailed balance of each pair does not allow. The public `swap_uniform(t, i)` reads the next uniform of a pair, so that a test owns this property. The draw depends on nothing but the pair and its count, so every executor and every rank that sees the pair reaches the same decision without a coordinator. The counters are part of the ladder's state and are not reset when the points move.

**The log ratio by configuration.** Δ = R_{a→b}(X_a) + R_{b→a}(X_b) with R_{k→l}(X_k) = ln π_l(X_k) - ln π_k(X_k), evaluated from the caches of k and the parameters of l (`log_weight_ratio(s, moves, other, other_moves)`, docs/derivations.md §21). `log_weight_difference` is that sum, lower rung first, and the one implementation: the old in-memory form and the MPI halves are deleted. A rank computes the term of the configuration it holds, so the two ranks of a pair exchange one number before the decision and no configuration on a rejected swap. The `ScaledInteraction` fast path keeps reading the cached pair sum of the configuration's own rung. The one tuned parameter of a rung that enters π, the sector weight of its `OpenClose`, is sent to the partner rank before the ratio is evaluated.

**One list of what an exchange moves.** `moved_caches` decides which caches move (the same rule as before: potential under the same potential, action and τ; bounds when both prune; the cell list when its shape agrees; pair actions under the same interaction and τ; total forces under both), `foreach_moved_array` lists the arrays in one fixed order, and `settle_received!` finishes the receiving side with the scalars of the sender and rebuilds what did not move. The in-memory swap is `foreach_moved_array(swap_arrays!, ...)` and a settle of each side; an MPI rank receives the same arrays into its copy of the partner rung, copies them in, and settles its own rung. The cell slots of the copy follow the partner's before the shapes are compared.

**Blocks of rungs.** `MPIEx` takes any number of ranks up to K, each holding a contiguous block (`rank_replicas`, as for `Replicas`). Pairs inside a block swap as on one process (`swap_pair!`). The pairs across block boundaries run in two phases (boundaries after even ranks, then after odd ranks), so a rank takes part in at most one exchange at a time. At the end of each call the statistics and counters are summed over the ranks with every entry contributed by the rank that keeps it current: a pair by the rank of its lower rung, a rung's label by its own rank, the round trips (counted at pair 1) by the rank of rung 1.

**The whole ladder on every rank between calls.** At the end of each call every rank sends its block, rungs and moves, to all others in the encoding of a state file (`write_system`, `write_moves`, one `Allgatherv`), and reads the other blocks into its copies (`share_rungs!`). Between calls every rank therefore holds the ladder of `SerialEx`: `t[i]` reads a current rung on every rank, the rebuild of the interior rungs at adapted points (`carry_over!`) starts from current configurations, and a checkpoint written by any rank is the `SerialEx` checkpoint, so `run_checkpointed!` writes from rank 0 and a file written under one executor resumes under any other. The exchange costs one state file of the ladder per call, small next to the sweeps of a call.

**Failures do not hang.** Every rank checks every rung before a call, in the order of `SerialEx`, so that a refusal is an `ArgumentError` on all ranks alike. After the checks an exception on one rank calls `MPI.Abort`, since its partners would wait on it. The two ranks of a cross-block pair exchange their decisions and throw (and so abort) if they differ, instead of waiting for a configuration that will not come.

**Tests.** `test/system/mpi_ext.jl` compares `Tempering` under `MPIEx` with `SerialEx` to the bit (estimates, errors, sample counts, swap rates, rejection rates, attempts, rounds, per-walker round trips) on 4, 2 and 1 ranks in one launch (`MPI.Comm_split`), on grand-canonical Chin rungs with worms in a β ladder and in a μ ladder and on a μ ladder of a contact gas, which between them move or rebuild every cache, carry open worms and the partner's sector weight. The exact finite-M ladders of the swap are owned by `SerialEx` in `test/system/tempering.jl`. The four-rank exact ladders that the file ran before are removed: bit identity proves everything they proved about the MPI path. It also compares every rung on every rank (configuration, `check_invariants`, swap uniforms) and resumes checkpoints written under `MPIEx` and read under `MPIEx` or `SerialEx`, and the reverse, against the uninterrupted `SerialEx` chain. Mutants of the MPI path (the two log ratios not summed as the serial one, the worm state cleared on an accepted swap, the accepts gathered as the attempts, the statistics not summed) fail the comparison; a mutant that makes the two ranks of a pair disagree aborts the launch at the exchange of the decisions. The launch has a time limit of about twice its normal run time for a hang that nothing foresees.

What moved: the four-rank exact Chin ladder with a stiff pair interaction was the strongest statistical test of the force term in the swap ratio; the `SerialEx` Chin ladder in `test/system/tempering.jl` is milder. The force term is owned by `log_weight_ratio` against `log_weight` in the derivative matrix and by that `SerialEx` ladder.

## Not adopted

- **Replaying the serial `Xoshiro` on every rank.** Gathering the K - 1 log ratios of a round to all ranks and drawing in pair order would keep the old stream, but it puts a collective on every round and keeps the decision of one pair dependent on the others.
- **Halves grouped by evaluator.** Each rank evaluating the partner's configuration needs the configuration before every decision and loses the cached-sum fast path of scaled interactions; it reads only its own moves, which spares the sector-weight message, but that is one number.
- **Rebuilding every cache on both sides of a swap.** It would make the two paths agree without moving caches, at the cost of a full pair-cache rebuild per accepted swap on the μ ladders whose Hamiltonians agree.
- **Rebuilding the cell list instead of moving it.** It would spare the shape agreement of the copy, but changes the in-memory swap, the batch ladder and its recorded reference.

## Consequences

- The random-draw order of host `Tempering` changes: the swap decisions come from the keyed stream. No recorded reference covers host `Tempering`; `TemperingBatch` is unchanged.
- A checkpoint of a ladder holds the swap counters (#386).
- Each rank holds every rung (the constructor builds them on every rank); during a call only its own block is current, and between calls all are.

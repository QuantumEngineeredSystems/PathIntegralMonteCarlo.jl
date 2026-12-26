# 0142: The composition matrix is a test of the exported axes, in three levels

Status: accepted

## Context

A feature of the package works for every system or is refused with a reason that has an owner (issue #326, epic F). Before this decision the product of moves, actions, interactions, external potentials, ensembles, observables and executors was checked by four hand-listed files: a smoke matrix (`coverage_matrix.jl`, construction and invariants), a stationarity matrix (`coverage_stationarity_*`), an oracle matrix (`derivative_matrix.jl`) and the executor tests. Each held its own list of interactions, so a new exported type could be added with no cell and no failure, and a refusal that began to work, or a cell that began to be refused, passed silently.

## Decision

`test/helpers/matrix.jl` holds one registry of the axes and one table of declared outcomes; the matrix files read both.

- **Axes from the exports.** `system/matrix_axes.jl` enumerates the subtypes of the public abstract roots (moves, actions, interactions, external potentials, ensembles), the `observe!` methods (observables) and the enum types, and fails when an exported type is in no axis and in no `NOT_AXIS` list with a reason. The registry names variants of one type where they are distinct cells (a pair table, a hard core, an Ewald sum with and without a core).
- **Declared outcomes.** A row of `DECLARED_MOVES`, `DECLARED_OBSERVABLES`, `DECLARED_EXECUTORS` or `DECLARED_RUNLEVEL` states a cell pattern, the message of the `ArgumentError`, and `debt(issue, reason)` or `physical(reason)`. The first row that matches a cell is its declared outcome, in the order of the package's checks. A refusal that no row declares fails; a declared refusal that now works fails; a row that matches no cell fails.
- **Level (i), the full product.** Every cell builds, takes a step on a fresh system (the boundary checks of `thermalise!` are public as `check_thermalise`), or throws the declared refusal. Executors run on five systems and five move sets; the run-level drivers (`Tempering`, `TemperingBatch`, `anneal!`) on four.
- **Level (ii), no silent fall-back.** The public counters show the requested path ran: `attempts` of every move of the set, `sample_count` of every observable, `query_paths` and `cells_ready` for the cell list (`CellPath.Cells` pinned), `swap_rates` for tempering, `replica_moves` for the moves of a replica.
- **Level (iii), correctness on a sampled subset.** A deterministic greedy pairwise covering array (`pairwise_cover`) over interaction × potential × action × ensemble gives the cells of `derivative_matrix.jl`; the stationarity files keep their exact finite-M engine and assert that every registry interaction has a row or an owner. KernelEx on the KernelAbstractions CPU backend (1 and 4 lanes) is compared with `KernelEx(HostLoop)` on the same chain.
- **Compile cost.** Every cell that adds a system type or a (system, move) pair pays a compile. The files are split by interaction group so each stays under a minute on a cluster node; the measured floor is in the pull request.

The gate is a test, not a gate in the sense of AGENTS.md: it reads `names`, `subtypes` and `methods` of the package itself, and no maintained package performs this check.

## Considered and not adopted

- **A hand-written source walk for exported types.** Rejected by the rule that a gate needs a maintained package; reading `names` and `subtypes` through the language needs no parser.
- **The full product at level (iii).** The product is thousands of cells at about a second of compile each, so the correctness cells are a pairwise cover; `PIMC_FULL_MATRIX=1` runs the whole product of the oracle matrix.
- **Declared outcomes by a single global refusal list.** A refusal depends on the order in which the package checks, so the rows are ordered and the first match is compared.
- **Fixing the defects the matrix finds in the same change.** A cell is declared with the issue that owns the defect; the matrix then fails when the fix lands, which is the reminder to remove the row.
- **Running DistributedEx and MPIEx in the matrix.** They need processes and a launcher; they are named in `EXECUTORS_NOT_RUN` with #322.

# CI splits a long check over jobs (docs/architecture/decisions/0144-pocl-kernel-tests-without-forced-bounds-checks.md):
# `PIMC_SHARD = "k/n"` keeps every n-th entry of a list in a fixed order, from the k-th, so that
# the n jobs together check every entry exactly once. Unset or empty (a job of the matrix without
# a shard), a run keeps every entry.
const SHARD, SHARDS = parse.(Int, split(isempty(get(ENV, "PIMC_SHARD", "")) ? "1/1" : ENV["PIMC_SHARD"], '/'))
1 <= SHARD <= SHARDS || throw(ArgumentError("PIMC_SHARD is $SHARD/$SHARDS, not k/n with 1 <= k <= n"))

"""
    in_shard(i)

Whether the `i`-th entry of the list belongs to the shard `PIMC_SHARD` of this run.
"""
in_shard(i) = mod(i - 1, SHARDS) == SHARD - 1

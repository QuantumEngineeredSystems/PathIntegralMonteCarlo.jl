# The precompile workload (docs/architecture/decisions/0145-precompile-workload-and-compilation-boundaries.md).
# It builds the interaction tables and the Ewald sums, whose code does not depend on the system type,
# and runs two canonical systems from construction to the estimates. The code that every system of the
# same storage shares (the `Neighbourhood` queries and the cell upkeep, the driver, the accumulators
# and the estimates) is then in the package image for every system type, held in the workload or not.
using PrecompileTools: @compile_workload

@compile_workload include("precompile_workload.jl")

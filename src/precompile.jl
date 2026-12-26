# The precompile workload (docs/architecture/decisions/0145-precompile-workload-and-compilation-boundaries.md).
# It builds the interaction tables and the Ewald sums, whose code does not depend on the system type,
# and runs two canonical systems from construction to the estimates, which puts the code that does not
# depend on the system type (the accumulators, the estimates, the quadrature) into the package image.
using PrecompileTools: @compile_workload

@compile_workload include("precompile_workload.jl")

# The oracle matrix of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md), group `contact`: every estimator that is
# a derivative of the finite-M weight against a finite difference of `log_weight` on the cells of the pairwise design
# whose interaction is in this group (the engine and its limits are stated in helpers/derivative_matrix.jl).
const DERIVATIVE_GROUP = :contact
include(joinpath(@__DIR__, "..", "helpers", "derivative_matrix.jl"))

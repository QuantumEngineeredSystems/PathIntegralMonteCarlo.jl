# The split of a move's log acceptance ratio into the log ratio of the target weight and the log
# proposal ratio (docs/architecture/decisions/0134-move-protocol.md). The moves evaluate their
# ratio with the free-particle densities cancelled: a bridge or a walk is drawn from the
# density that is the kinetic weight of its links, and the weight does not carry it. This file
# evaluates the proposal side from the definitions, for a test of the weight side, and is not
# on the path of a chain.

# ln of the kinetic weight of one link on the torus, with its normalisation.
@inline link_log_kinetic(s::System, x::AbstractVector{Float64}, y::AbstractVector{Float64}) =
    -0.5 * s.dim * log(4π * s.λ * s.τ) + free_log_propagator(s, x, y, s.τ)

# ln of the kinetic weight of the `m` links of the staged chain in columns 1..m + 1 of `chain`.
function staged_log_kinetic(s::System, chain::AbstractMatrix{Float64}, m::Int)
    total = 0.0
    for i in 1:m
        total += link_log_kinetic(s, view(chain, :, i), view(chain, :, i + 1))
    end
    return total
end

# ln of the kinetic weight of the `m` stored links of the chain from slice `j0` of particle `p0`.
function stored_log_kinetic(s::System, p0::Int, j0::Int, m::Int)
    total = 0.0
    for i in 0:(m - 1)
        pa, ja = chain_bead(s, p0, j0 + i)
        pb, jb = chain_bead(s, p0, j0 + i + 1)
        total += link_log_kinetic(s, view(s.r, :, ja, pa), view(s.r, :, jb, pb))
    end
    return total
end

# ln of the density of the free bridge of `g` links between a head and a tail
log_bridge_end_density(s::System, head::AbstractVector{Float64}, tail::AbstractVector{Float64}, g::Int) =
    -0.5 * s.dim * log(4π * s.λ * g * s.τ) + free_log_propagator(s, head, tail, g * s.τ)

"""
The log proposal ratio of the proposal staged by `propose!`: ln q(reverse) - ln q(forward), the
selection probabilities and the densities of everything the move draws, as the definitions give
them. Together with the log ratio of the target weight it is the log acceptance ratio.
"""
function log_proposal_ratio end

# a rigid displacement is symmetric in its draw
log_proposal_ratio(::Displace, ::System, ::Plan{CycleData}) = 0.0

# Force-biased rigid displacement (docs/derivations.md §49): both drifts again, over all particles instead of
# those near the cycle.
function log_proposal_ratio(move::ForceBiasedDisplace, s::System, plan::Plan{ForceBiasedData})
    plan.logratio == -Inf && return 0.0
    (; ncycle, step) = plan.data
    ε = shift_rounding(s, largest_shift(s), ncycle)
    b = cycle_drift(s, ncycle, step, move.bias, false, 0.0, false)
    b′ = cycle_drift(s, ncycle, step, move.bias, true, ε, false)
    return log_shift_ratio(s, b, b′, step)
end

# Multiple-try Metropolis with symmetric box proposals. The chosen trial y has the weight w(y) of
# the target. It is selected among the K forward trials y_k with probability w(y)/Σ_k w(y_k), and
# the reverse move selects x among the K - 1 reference points x_m* and x itself, whose weight is 1
# in the units of the forward weights, with probability 1/Σ_m w(x_m*). The proposal ratio is the
# quotient of these two selection probabilities, ln Σ_k w(y_k) - ln w(y) - ln Σ_m w(x_m*), and
# with the target ln w(y) the sum is ln Σ_k w(y_k) - ln Σ_m w(x_m*), the ratio the move uses.
function log_proposal_ratio(::MultiTryDisplace, s::System, plan::Plan{MultiTryData})
    chosen = view(s.work.old_a, :, 1)
    lw = eval_multitry_displace_trial(s, plan.data.ncycle, chosen, false, chosen, 0.0, shift_rounding(s, plan.data.step, plan.data.ncycle))
    return plan.data.log_sum_y - lw - plan.data.log_sum_x
end

# A window regrown as a bridge between its ends: the bridge densities are the kinetic weights of
# the links over the common density of the ends.
function log_proposal_ratio(::Reshape, s::System, plan::Plan{WindowData})
    (; p0, j0, m) = plan.data
    return stored_log_kinetic(s, p0, j0, m) - staged_log_kinetic(s, s.work.bridge_a, m)
end

# An open-end segment regrown as a free random walk from its interior anchor: the walk density
# is the exact product of free-particle link propagators, cancelling the kinetic action.
function log_proposal_ratio(::EndReshape, s::System, plan::Plan{EndWindowData})
    (; p, j0, m) = plan.data
    return stored_log_kinetic(s, p, j0, m) - staged_log_kinetic(s, s.work.bridge_a, m)
end

function log_proposal_ratio(::Permute, s::System, plan::Plan{ExchangeData})
    (; n1, n2, j0, m, log_partners) = plan.data
    w = s.work
    return log_partners + stored_log_kinetic(s, n1, j0, m) + stored_log_kinetic(s, n2, j0, m) -
        staged_log_kinetic(s, w.bridge_a, m) - staged_log_kinetic(s, w.bridge_b, m)
end

# A collective winding shear is a volume-preserving involution with uniform (axis, direction) choice.
log_proposal_ratio(::Wind, ::System, ::Plan{WindData}) = 0.0

function log_proposal_ratio(::Swap, s::System, plan::Plan{SwapData})
    (; d, j, m, log_partners) = plan.data
    return log_partners + stored_log_kinetic(s, d, j, m) - staged_log_kinetic(s, s.work.bridge_a, m)
end

function log_proposal_ratio(::OpenClose, s::System, plan::Plan{OpenCloseData})
    (; update, p, j, g, mbar) = plan.data
    w = s.work
    if update == OpenCloseUpdate.Open
        # the open worm is chosen with probability 1/(N M m̄), the reverse close draws the bridge
        pt, jt = chain_bead(s, p, j + g)
        ends = log_bridge_end_density(s, view(s.r, :, j, p), view(s.r, :, jt, pt), g)
        return stored_log_kinetic(s, p, j, g) - ends + log(nparticles(s) * s.M * mbar)
    elseif update == OpenCloseUpdate.Close
        pt, jt = chain_bead(s, p, j + g)
        ends = log_bridge_end_density(s, view(s.r, :, j, p), view(s.r, :, jt, pt), g)
        return -log(nparticles(s) * s.M * mbar) - staged_log_kinetic(s, w.bridge_a, g) + ends
    elseif update == OpenCloseUpdate.Insert
        links = s.M - g
        q = tail_density(s.potential, s)
        return log(s.M * mbar) - log_tail_density(q, view(w.bridge_a, :, 1), s.cell) - staged_log_kinetic(s, w.bridge_a, links)
    else
        jt = mod1(j + g, s.M)
        q = tail_density(s.potential, s)
        return -log(s.M * mbar) + log_tail_density(q, view(s.r, :, jt, p), s.cell) + stored_log_kinetic(s, p, jt, s.M - g)
    end
end

function log_proposal_ratio(::AdvanceRecede, s::System, plan::Plan{WormStepData})
    (; update, p, j, p0, j0, k) = plan.data
    w = s.work
    if update == WormStep.AdvanceHead || update == WormStep.AdvanceTail
        return -staged_log_kinetic(s, w.bridge_a, k)
    elseif update == WormStep.RecedeHead
        return stored_log_kinetic(s, p, j, k)
    elseif update == WormStep.RecedeTail
        return stored_log_kinetic(s, p0, j0, k)
    elseif update == WormStep.AdvanceHeadWorldline || update == WormStep.AdvanceTailWorldline
        return -staged_log_kinetic(s, w.bridge_a, s.M)
    else
        head = update == WormStep.RecedeHeadWorldline
        pr, jr = chain_bead(s, p, head ? j - 1 : j)
        return stored_log_kinetic(s, pr, jr, s.M)
    end
end

"""
    log_ratios(move::AbstractMove, s::System, plan::Plan) -> (; target, proposal)

The two parts of the log acceptance ratio of the proposal that `propose!(move, s, ctx)` returned,
with `s` untouched since: `target` is the log ratio of the finite-`M` weight of the configuration
after the proposal to that before it, and `proposal` the log of the ratio of the probabilities
that the reverse and the forward proposals are drawn: the selection of the site, window,
partner or worm step, and the densities of the bridges and walks that the move draws, which the
move itself leaves out where they cancel the kinetic weight of the links. Their sum is
[`log_acceptance`](@ref). For a [`MultiTryDisplace`](@ref) `target` is the weight ratio of the
chosen trial and `proposal` the ratio of the selection probabilities of the forward and the
reverse move. Throws an `ArgumentError` for a plan that is not possible or not current, as
[`accept!`](@ref) does. Evaluated from the definitions, not on the path of a chain.
"""
function log_ratios(move::AbstractMove, s::System, plan::Plan)
    check_plan(s, plan)
    proposal = log_proposal_ratio(move, s, plan)
    return (target = plan.logratio - proposal, proposal)
end

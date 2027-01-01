# Diagonal-operator imaginary-time correlators, frequency moments, and exact finite-M
# quantum fidelity susceptibility (ADR 0169, docs/derivations.md §46).

# ---------------------------------------------------------------------------------------------
# Per-slice and per-link action parameter derivatives (exact at finite M)
#
# Decomposes `action_parameter_derivative(s, parameter)` into slice-local terms `d_slice[j]`
# (external potential, primitive pair potentials, self-energy, tail correction, coupled force terms, chemical
# potential) and link-local terms `d_link[j]` (exact pair propagators on link j -> j + 1),
# satisfying `sum(d_slice) + sum(d_link) == action_parameter_derivative(s, parameter)` to
# machine precision for every action (`Primitive`, `TakahashiImada`, `Chin`), potential,
# interaction (including `InteractionSum` and `ScaledInteraction`), and ensemble.

@inline single_term_bead_target(t::AbstractInteraction, factor::Float64, ::Val{true}) = (t, factor)
@inline single_term_bead_target(t::AbstractInteraction, ::Float64, ::Val{false}) = derivative_interaction(t)

@inline single_term_link_du(
    t::AbstractInteraction, rr::Float64, rr′::Float64, dd::Float64, τ::Float64, λ::Float64, factor::Float64, ::Val{true},
) = factor * pair_action(t, rr, rr′, dd, τ, λ)
@inline single_term_link_du(
    t::AbstractInteraction, rr::Float64, rr′::Float64, dd::Float64, τ::Float64, λ::Float64, ::Float64, ::Val{false},
) = pair_action_parameter_derivative(t, rr, rr′, dd, τ, λ)

# `single_term_link_du` at a link: an anisotropic exact propagator reads its separation vectors
@inline single_term_link_du_at(t::AbstractInteraction, link::Tuple, τ::Float64, λ::Float64, factor::Float64, scale::Val) =
    single_term_link_du(t, term_link(t, link)..., τ, λ, factor, scale)
@inline function single_term_link_du_at(
        t::AbstractInteraction, link::NTuple{11, Float64}, τ::Float64, λ::Float64, factor::Float64, scale::Val,
    )
    is_anisotropic(t) || return single_term_link_du(t, term_link(t, link)..., τ, λ, factor, scale)
    U0, f0 = single_term_bead_target(t, factor, scale)
    return f0 * pair_action_vec(U0, link[6], link[7], link[8], link[9], link[10], link[11], τ, λ)
end

@inline function single_term_isotropic_slice_du(
        t::AbstractInteraction, rr::Float64, τ::Float64, λ::Float64, factor::Float64, scale::Val{scale_action},
    ) where {scale_action}
    if has_bead_terms(t) && (scale_action || has_linear_parameter_derivative(t))
        U0, f0 = single_term_bead_target(t, factor, scale)
        g = bead_term(U0, rr)
        return f0 * bead_pair_action(U0, g, g, τ)
    end
    return single_term_link_du(t, rr, rr, 0.0, τ, λ, factor, scale)
end

# Single-slice (or link) action parameter derivative `d_slice[j] + d_link[j]` of a single
# (non-sum) interaction `t` for pair `(p, q)` on slice/link `j`.
Base.@propagate_inbounds @inline function single_term_pair_at_slice(
        s::System, t::AbstractInteraction, p::Int, q::Int, j::Int, factor::Float64, scale::Val{scale_action},
    ) where {scale_action}
    interacting(t) || return 0.0
    τ, λ = s.τ, s.λ
    if is_exact_propagator(t)
        j <= link_count(s) || return 0.0
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        link = link_geometry(
            t, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
        )
        return -single_term_link_du_at(t, link, τ, λ, factor, scale)
    end
    c, _ = action_slice_weights(s, j)
    if is_anisotropic(t)
        U0, f0 = single_term_bead_target(t, factor, scale)
        g = bead_term_at(U0, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
        return -f0 * c * bead_pair_action(U0, g, g, τ)
    end
    rr = squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
    return -c * single_term_isotropic_slice_du(t, rr, τ, λ, factor, scale)
end

# Add the slice-local or link-local action derivative of a single (non-sum) interaction `t`
# for pair `(p, q)` across all slices/links into `d_slice` or `d_link`. When `scale_action`
# is true, differentiates the common strength of a sum (so `factor * action_of(t)` is added);
# otherwise differentiates `t`'s own coupling parameter.
function add_single_term_pair_slices!(
        d_slice::AbstractVector{Float64}, d_link::AbstractVector{Float64},
        s::System, t::AbstractInteraction, p::Int, q::Int, factor::Float64, scale::Val{scale_action},
    ) where {scale_action}
    interacting(t) || return nothing
    M, τ, λ = s.M, s.τ, s.λ
    checkbounds(d_slice, 1:M)
    checkbounds(d_link, 1:M)
    checkbounds(s.r, :, 1:M, p)
    checkbounds(s.r, :, 1:M, q)
    checkbounds(s.next, p)
    checkbounds(s.next, q)
    if is_exact_propagator(t)
        # bounds: d_link, s.r[:, 1:M, p], s.r[:, 1:M, q], s.next[p], and s.next[q] checked above;
        # successor indices lie in 1:capacity × 1:M under the System shape invariant
        @inbounds for j in 1:M
            d_link[j] += single_term_pair_at_slice(s, t, p, q, j, factor, scale)
        end
        return nothing
    end
    # Primitive pair potential (slice-local, weighted by c_j under Chin)
    if is_anisotropic(t)
        # bounds: d_slice, s.r[:, 1:M, p], and s.r[:, 1:M, q] checked above
        @inbounds for j in 1:M
            d_slice[j] += single_term_pair_at_slice(s, t, p, q, j, factor, scale)
        end
        return nothing
    end
    rr_buf = s.work.pair_rr
    worldline_squared_distances!(rr_buf, s.r, p, s.r, q, s.cell, M)
    # bounds: d_slice checked above; rr_buf has length max(capacity, M) >= M under the System shape invariant
    @inbounds for j in 1:M
        c, _ = action_slice_weights(s, j)
        d_slice[j] -= c * single_term_isotropic_slice_du(t, rr_buf[j], τ, λ, factor, scale)
    end
    return nothing
end

# Add the slice/link derivative of interaction `D` (whole interaction or one term) for pair (p, q).
function add_interaction_pair_slices!(
        d_slice::AbstractVector{Float64}, d_link::AbstractVector{Float64},
        s::System, D::AbstractInteraction, p::Int, q::Int,
    )
    if summed(D)
        U0, factor = derivative_interaction(D)
        fold_terms(nothing, U0) do _, t
            add_single_term_pair_slices!(d_slice, d_link, s, t, p, q, factor, Val(true))
            nothing
        end
        return nothing
    end
    return add_single_term_pair_slices!(d_slice, d_link, s, D, p, q, 1.0, Val(false))
end

# Slice-local external-potential action derivative ∂_θ s_j on slice j across Primitive,
# coupled-force fourth-order, and uncoupled fourth-order actions.
Base.@propagate_inbounds @inline function potential_slice_action_derivative(s::System, j::Int)
    pot, force = potential_slice_derivative_parts(s, j)
    return s.τ * pot + s.τ^3 * s.λ * force
end

# ∂_θ of the part of the interaction energy of `n` particles that no configuration changes: the
# self-energy of each particle and the tail correction of each pair.
@inline homogeneous_energy_derivative(D::AbstractInteraction, n::Int) =
    Float64(n) * interaction_self_energy_parameter_derivative(D) + 0.5 * n * (n - 1) * interaction_tail_energy_parameter_derivative(D)

# Evaluate slice-local and link-local action parameter derivatives for all slices 1:M.
# Passing `d_link === d_slice` is valid and sums both parts into `d_slice` without extra storage.
function fill_action_derivative_slices!(
        d_slice::AbstractVector{Float64}, d_link::AbstractVector{Float64},
        s::System, parameter::Parameter.T,
    )
    M = s.M
    checkbounds(d_slice, 1:M)
    checkbounds(d_link, 1:M)
    # bounds: checked above
    @inbounds for j in 1:M
        d_slice[j] = 0.0
    end
    if d_link !== d_slice
        # bounds: checked above
        @inbounds for j in 1:M
            d_link[j] = 0.0
        end
    end
    n = nparticles(s)
    n == 0 && return nothing
    τ, λ = s.τ, s.λ
    if parameter.kind == Parameter.Kind.ChemicalPotential
        val = -τ * Float64(n)
        # bounds: checked above
        @inbounds for j in 1:M
            d_slice[j] = val
        end
        return nothing
    elseif parameter.kind == Parameter.Kind.Potential
        # bounds: d_slice checked above
        @inbounds for j in 1:M
            d_slice[j] = potential_slice_action_derivative(s, j)
        end
        return nothing
    end
    # Parameter.Interaction, of the whole interaction or of one term
    with_differentiated(s.interaction, parameter.term) do D
        foreach_interacting_pair(s) do p, q
            add_interaction_pair_slices!(d_slice, d_link, s, D, p, q)
        end
        self_slice = τ * homogeneous_energy_derivative(D, n)
        if self_slice != 0.0
            # bounds: d_slice checked above
            @inbounds for j in 1:M
                c, _ = action_slice_weights(s, j)
                d_slice[j] += c * self_slice
            end
        end
        if coupled_forces(s.action, D)
            # bounds: d_slice checked above; j in 1:M
            @inbounds for j in 1:M
                _, d = action_slice_weights(s, j)
                d != 0.0 && (d_slice[j] += τ^3 * λ * d * coupled_interaction_force_dot(s, D, j))
            end
        end
        nothing
    end
    return nothing
end

function slice_action_parameter_derivative(s::System, parameter::Parameter.T, j::Int)
    1 <= j <= s.M || throw(BoundsError(s.r, (:, j, :)))
    n = nparticles(s)
    n == 0 && return 0.0
    τ, λ = s.τ, s.λ
    if parameter.kind == Parameter.Kind.ChemicalPotential
        return -τ * Float64(n)
    elseif parameter.kind == Parameter.Kind.Potential
        return potential_slice_action_derivative(s, j)
    end
    return with_differentiated(s.interaction, parameter.term) do D
        total = fold_interacting_pairs(s, 0.0) do acc, p, q
            if summed(D)
                U0, factor = derivative_interaction(D)
                acc + sum_terms(t -> single_term_pair_at_slice(s, t, p, q, j, factor, Val(true)), U0)
            else
                acc + single_term_pair_at_slice(s, D, p, q, j, 1.0, Val(false))
            end
        end
        c_int, d_int = action_slice_weights(s, j)
        total += c_int * τ * homogeneous_energy_derivative(D, n)
        if coupled_forces(s.action, D)
            d_int != 0.0 && (total += τ^3 * λ * d_int * coupled_interaction_force_dot(s, D, j))
        end
        total
    end
end

# ---------------------------------------------------------------------------------------------
# ParameterOperator

"""
    ParameterOperator(parameter = Parameter.Interaction)

Diagonal time-slice operator conjugate to a model [`Parameter`](@ref), for use with
[`OperatorITCF`](@ref) or direct per-slice evaluation `op(s, j)`:

    O_j = (1 / τ) ∂_θ s_j(X; θ),

where `s_j` is the slice-local plus link-local contribution of time slice `j` to the discrete
path-integral action `S(X; θ)`. Its time-slice average `(1/M) Σ_j O_j = (1/β) ∂_θ S` equals the
sample of [`FreeEnergyDerivative`](@ref)`(s; parameter)` to machine precision for every action
([`Primitive`](@ref), [`TakahashiImada`](@ref), [`Chin`](@ref)), potential, interaction
(including [`InteractionSum`](@ref) and [`ScaledInteraction`](@ref)), and ensemble.

On [`OpenTime`](@ref) the end slices carry half their weight and slice `M` has no link. Away from the ends the mean of
`(O_j + O_{j+1}) / 2` is the derivative of the ground-state energy.

Direct evaluation `op(s, j)` is a zero-allocation hot-path call that skips
`check_parameter_support` (matching [`action_parameter_derivative`](@ref
PathIntegralMonteCarlo.action_parameter_derivative)); [`OperatorITCF`](@ref) validates parameter
support and finite second-order correlator variance at construction (refusing
[`HardRodInteraction`](@ref)'s rod-length derivative, while still allowing common-strength
scaling on an [`InteractionSum`](@ref)).

Under [`Chin`](@ref), slice-local terms embed the alternating Simpson weights `c_odd = 2/3` and
`c_even = 4/3`. For exact pair propagators, link-local terms `d_link[j]` live on link
`j -> j + 1` (centred at `(j + 1/2) τ`). See `docs/derivations.md` §46.
"""
struct ParameterOperator
    parameter::Parameter.T
end
ParameterOperator() = ParameterOperator(Parameter.Interaction)

(op::ParameterOperator)(s::System, j::Int) = slice_action_parameter_derivative(s, op.parameter, j) / s.τ

function check_correlator_parameter_support(f::SystemFacts, parameter::Parameter.T)
    check_parameter_support(f, parameter)
    if parameter.kind == Parameter.Kind.Interaction
        selected(f.correlator_variance_finite, parameter.term) || throw(
            ArgumentError(
                "$parameter of $(f.interaction_type) has infinite second-order correlator variance " *
                    "(link derivatives diverge as 1/g at rod contact, docs/derivations.md §46)",
            ),
        )
    end
    return nothing
end

check_slice_operator(::Any, ::SystemFacts) = nothing
check_slice_operator(op::ParameterOperator, f::SystemFacts) = check_correlator_parameter_support(f, op.parameter)

# Whether `op` carries slice-local terms (at j τ) and/or link-local exact-propagator terms
# (at (j + 1/2) τ), and whether it embeds Chin's alternating slice weights c_odd = 2/3, c_even = 4/3.
operator_centering(::Any, ::SystemFacts) = (true, false)
function operator_centering(op::ParameterOperator, f::SystemFacts)
    if op.parameter.kind == Parameter.Kind.Interaction
        k = op.parameter.term
        return (selected(f.interaction_potential_terms, k), selected(f.interaction_exact_propagator_terms, k))
    end
    return (true, false)
end

operator_chin_weighted(::Any, ::SystemFacts) = false
function operator_chin_weighted(op::ParameterOperator, f::SystemFacts)
    f.action_type === Chin || return false
    op.parameter.kind == Parameter.Kind.Potential && return true
    op.parameter.kind == Parameter.Kind.Interaction && return selected(f.interaction_potential_terms, op.parameter.term)
    return false
end

parameter_is_mixed_slice_link(f::SystemFacts, parameter::Parameter.T) =
    all(operator_centering(ParameterOperator(parameter), f))

# ---------------------------------------------------------------------------------------------
# OperatorITCF

# Zero-byte sentinel for the second operator of an auto-correlator `OperatorITCF(s, op)`.
struct SameOperator end

is_auto_correlator(::SameOperator) = true
is_auto_correlator(::Any) = false

function correlator_flags(op_a, op_b, f::SystemFacts)
    sa, la = operator_centering(op_a, f)
    if is_auto_correlator(op_b)
        return operator_chin_weighted(op_a, f), sa && la
    end
    sb, lb = operator_centering(op_b, f)
    return operator_chin_weighted(op_a, f) && operator_chin_weighted(op_b, f), (sa && lb) || (la && sb)
end

# Fill `buf[1:s.M]` with slice values of `op`. `ParameterOperator` uses the single-pass bulk
# evaluator; any user callable `op(s, j)` is called on each slice `j = 1:s.M`.
function fill_slice_operator!(buf::AbstractVector{Float64}, op::ParameterOperator, s::System)
    fill_action_derivative_slices!(buf, buf, s, op.parameter)
    invτ = inv(s.τ)
    # bounds: fill_action_derivative_slices! checked buf[1:s.M]
    @inbounds for j in 1:s.M
        buf[j] *= invτ
    end
    return buf
end

function fill_slice_operator!(buf::AbstractVector{Float64}, op, s::System)
    checkbounds(buf, 1:s.M)
    # bounds: checked above
    @inbounds for j in 1:s.M
        buf[j] = Float64(op(s, j))
    end
    return buf
end

# Number of histogram channels for an `OperatorITCF` with `lags` time lags, auto/cross flag, and
# `even_odd` parity split (under `Chin`, odd and even slices can have distinct expectations).
operator_itcf_channels(lags::Int, auto::Bool, even_odd::Bool) = lags + (auto ? 1 : 2) * (even_odd ? 2 : 1)

"""
    OperatorITCF(s, op)
    OperatorITCF(s, op_a, op_b)

Imaginary-time correlation function (ITCF) of one or two diagonal time-slice operators
`A(R_j)` and `B(R_j)` across all folded imaginary-time lags `t_k = k τ` for `k = 0, 1, …, ⌊M/2⌋`
in the closed (`Z`) sector (docs/derivations.md §46):

    C_AB(kτ) = (1 / 2M) Σ_{j=1}^M ⟨A(R_{j+k}) B(R_j) + A(R_j) B(R_{j+k})⟩,

which exploits both imaginary-time translation invariance and time-reversal invariance
`C_AB(τ) = C_AB(β - τ)` sample by sample (reducing to `(1/M) Σ_j ⟨A(R_{j+k}) A(R_j)⟩` for a
single operator `op`).

An operator is either a built-in [`ParameterOperator`](@ref)`(parameter)` or any user-supplied
callable `op(s::System, j::Int) -> Real` (prefer a zero-size callable struct or plain function
for zero allocations and static dispatch).

Read-outs (all via delete-one-block jackknife with autocorrelation-corrected errors and
`O(1/k)` bias removal):
- [`distribution`](@ref)`(o)` returns `(; axis, mean, error, slow_excess, chains, plateau,
  connected, connected_error)` for both the raw correlator `C_AB(kτ)` and the connected
  correlator `C_AB^conn(kτ) = C_AB(kτ) - ⟨A⟩⟨B⟩` (with exact odd/even parity subtraction under
  [`Chin`](@ref); note that for Chin-weighted [`ParameterOperator`](@ref) correlators, the
  alternating Simpson slice weights `c_odd = 2/3, c_even = 4/3` scale even lags by `10/9` and
  odd lags by `8/9` in the continuum limit, which cancels identically in `estimate(o)`).
- [`estimate`](@ref)`(o)` returns the static susceptibility `χ_AB = τ Σ_{k=0}^{M-1} C_AB^conn(kτ)
  = β Cov(Ā, B̄)` (exact at every finite `M`, including under [`Chin`](@ref)).
- [`frequency_moments`](@ref)`(o)` returns `χ_AB`, the discrete fidelity integral
  `∫_0^{β/2} τ C_AB^conn(τ) dτ`, the zeroth and first spectral moments `m0 = C_AB^conn(0)` and
  `m1` (forward chord `-(C_AB^conn(τ) - C_AB^conn(0)) / τ`, or `-(C_AB^conn(2τ) - C_AB^conn(τ)) / τ`
  for half-step-offset link-vs-slice correlators), and the discrete Matsubara transform
  `C̃_AB(iω_m) = τ Σ_{k=0}^{M-1} cos(2πmk/M) C_AB^conn(kτ)` at `ω_m = 2πm/β` for `m = 0..⌊M/2⌋`.
  Refused with an `ArgumentError` for Chin-weighted [`ParameterOperator`](@ref) correlators.
  Refused on [`OpenTime`](@ref).
- [`covariance`](@ref)`(o; points)` returns the batch-means covariance matrix of the selected
  raw lag points `1:(⌊M/2⌋ + 1)`.

On [`OpenTime`](@ref) (at least 5 beads) lag `k` reads the pair of slices nearest the middle of the path, or the two
mirrored ones, so that each side projects for `(β - kτ)/2` (at least about `β/4`), and the subtracted means are those of
the middle slice, and of its neighbours for the other parity under [`Chin`](@ref) (docs/derivations.md §54.5).
"""
struct OperatorITCF{OA, OB, V <: AbstractArray{Float64}, H <: HistogramAccumulator}
    op_a::OA
    op_b::OB
    M::Int
    τ::Float64
    even_odd::Bool
    chin_weighted::Bool
    half_step_offset::Bool
    open_time::Bool
    buf_a::V
    buf_b::V
    profile::H
end
derived_fields(::Type{<:OperatorITCF}) = (:buf_a, :buf_b)
setup_fields(::Type{<:OperatorITCF}) = (:op_a, :op_b)

OperatorITCF(s::System, op) = OperatorITCF(SystemFacts(s), op, SameOperator())
OperatorITCF(s::System, op_a, op_b) = OperatorITCF(SystemFacts(s), op_a, op_b)
OperatorITCF(f::SystemFacts, op) = OperatorITCF(f, op, SameOperator())

@noinline function OperatorITCF(f::SystemFacts, op_a, op_b)
    auto = is_auto_correlator(op_b)
    lags = f.M ÷ 2 + 1
    even_odd = f.action_type === Chin
    chin_weighted, half_step_offset = correlator_flags(op_a, op_b, f)
    channels = operator_itcf_channels(lags, auto, even_odd)
    o = OperatorITCF(
        op_a, op_b, f.M, f.τ, even_odd, chin_weighted, half_step_offset, f.open_time,
        zeros(f.M), zeros(auto ? 0 : f.M), HistogramAccumulator(channels),
    )
    check_observable(o, f)
    return o
end

function check_observable(o::OperatorITCF, f::SystemFacts)
    f.open_time && f.M < 5 &&
        throw(ArgumentError("OperatorITCF on OpenTime reads pairs of slices inside the path and needs at least 5 beads, got M = $(f.M)"))
    auto = is_auto_correlator(o.op_b)
    lags = f.M ÷ 2 + 1
    expected = operator_itcf_channels(lags, auto, f.action_type === Chin)
    chin_weighted, half_step_offset = correlator_flags(o.op_a, o.op_b, f)
    o.M == f.M && o.τ == f.τ && o.even_odd == (f.action_type === Chin) &&
        o.chin_weighted == chin_weighted && o.half_step_offset == half_step_offset && o.open_time == f.open_time &&
        length(o.buf_a) == f.M && (auto || length(o.buf_b) == f.M) && npoints(o.profile) == expected ||
        throw(ArgumentError("OperatorITCF was built for a different bead count, time step or action"))
    check_slice_operator(o.op_a, f)
    check_slice_operator(o.op_b, f)
    return nothing
end

# The slices of a parity whose mean is subtracted from a correlator: all of a ring, and those nearest the middle of an
# open path.
@inline function parity_slices(open_time::Bool, M::Int, parity::Int)
    open_time || return (2 - parity):2:M
    m = middle_slice(M)
    reach = m % 2 == parity ? 0 : 1
    return (m - reach):2:(m + reach)
end

@inline function slice_mean(buf::AbstractVector{Float64}, slices::AbstractRange{Int})
    checkbounds(buf, slices)
    acc = 0.0
    @inbounds for j in slices # bounds: checked above
        acc += buf[j]
    end
    return acc * inv(Float64(length(slices)))
end

@inline function add_slice_means!(profile::HistogramAccumulator, buf::AbstractVector{Float64}, offset::Int, o::OperatorITCF)
    if o.even_odd
        add_numerator!(profile, offset, slice_mean(buf, parity_slices(o.open_time, o.M, 1)))
        add_numerator!(profile, offset + 1, slice_mean(buf, parity_slices(o.open_time, o.M, 0)))
    else
        add_numerator!(profile, offset, slice_mean(buf, lag_starts(o.open_time, o.M, 0)))
    end
    return nothing
end

function observe!(o::OperatorITCF, s::System)
    M = o.M
    s.M == M && s.τ == o.τ && (s.action isa Chin) == o.even_odd && is_open_time(s) == o.open_time ||
        throw(ArgumentError("OperatorITCF was built for a different bead count, time step, action or time boundary"))
    lags = M ÷ 2 + 1
    a = o.buf_a
    fill_slice_operator!(a, o.op_a, s)
    if is_auto_correlator(o.op_b)
        # bounds: a has length M by construction; lag_starts(.., k) gives j, j2 in 1:M
        @inbounds for k in 0:(lags - 1)
            starts = lag_starts(o.open_time, M, k)
            acc = 0.0
            for j in starts
                acc += a[j] * a[j + k <= M ? j + k : j + k - M]
            end
            add_numerator!(o.profile, k + 1, acc * inv(Float64(length(starts))))
        end
    else
        b = o.buf_b
        fill_slice_operator!(b, o.op_b, s)
        # bounds: a, b have length M by construction; lag_starts(.., k) gives j, j2 in 1:M
        @inbounds for k in 0:(lags - 1)
            starts = lag_starts(o.open_time, M, k)
            acc = 0.0
            for j in starts
                j2 = j + k <= M ? j + k : j + k - M
                acc += a[j2] * b[j] + a[j] * b[j2]
            end
            add_numerator!(o.profile, k + 1, acc * (0.5 * inv(Float64(length(starts)))))
        end
        add_slice_means!(o.profile, b, lags + (o.even_odd ? 3 : 2), o)
    end
    add_slice_means!(o.profile, a, lags + 1, o)
    add_denominator!(o.profile, 1, 1.0)
    end_sample!(o.profile)
    return nothing
end

# The product of the means that lag `k` subtracts, from the jackknife ratio vector `R`. Under `Chin` a lag of a ring
# averages over the starting slices of both parities, and that of an open path starts on slices of one parity or reads
# one of each.
@inline function operator_itcf_disconnected(o::OperatorITCF, R::Vector{Float64}, k::Int)
    a = o.M ÷ 2 + 2
    b = is_auto_correlator(o.op_b) ? a : a + (o.even_odd ? 2 : 1)
    o.even_odd || return R[a] * R[b]
    isodd(k) && return 0.5 * (R[a] * R[b + 1] + R[a + 1] * R[b])
    odd, even = R[a] * R[b], R[a + 1] * R[b + 1]
    o.open_time || return 0.5 * (odd + even)
    return isodd(first(lag_starts(true, o.M, k))) ? odd : even
end

# Folding multiplicity w_k for lag k in 0..⌊M/2⌋: sum_{k=0}^{⌊M/2⌋} w_k = M on a ring, and the trapezoidal rule of the
# lags of both signs on an open path.
@inline function lag_multiplicity(k::Int, M::Int, open_time::Bool)
    k == 0 && return 1.0
    (2 * k == M || (open_time && k == M ÷ 2)) && return 1.0
    return 2.0
end

# Static susceptibility χ_AB = τ Σ_k w_k C_AB^conn(kτ).
function operator_itcf_susceptibility(o::OperatorITCF, R::Vector{Float64})
    M = o.M
    lags = M ÷ 2 + 1
    acc = 0.0
    for k in 0:(lags - 1)
        c = R[k + 1] - operator_itcf_disconnected(o, R, k)
        acc += lag_multiplicity(k, M, o.open_time) * c
    end
    return o.τ * acc
end

# Discrete fidelity integral ∫_0^{β/2} τ C^conn(τ) dτ via exact trapezoidal quadrature on
# even M (half-weight at k = M/2) and midpoint-corrected quadrature on odd M.
function operator_itcf_fidelity_integral(conn::Vector{Float64}, M::Int, τ::Float64)
    H = M ÷ 2
    if iseven(M)
        acc = 0.0
        for k in 1:(H - 1)
            acc += Float64(k) * conn[k + 1]
        end
        acc += 0.5 * Float64(H) * conn[H + 1]
        return τ^2 * acc
    end
    acc = 0.125 * conn[1]
    for k in 1:H
        acc += Float64(k) * conn[k + 1]
    end
    return τ^2 * acc
end

"""
    distribution(o::OperatorITCF) -> (; axis, mean, error, slow_excess, chains, plateau, connected, connected_error)

Imaginary-time lag axis `t = k τ` (`k = 0..⌊M/2⌋`), raw correlator `C_AB(kτ)` (`mean`, `error`),
and connected correlator `C_AB^conn(kτ)` (`connected`, `connected_error`) via delete-one-block
jackknife (`PathIntegralMonteCarlo.jackknife`). Throws an `ArgumentError` before two complete
blocks of samples.
"""
function distribution(o::OperatorITCF)
    lags = o.M ÷ 2 + 1
    r = jackknife(o.profile) do R
        out = Vector{Float64}(undef, 2 * lags)
        for k in 0:(lags - 1)
            raw = R[k + 1]
            out[k + 1] = raw
            out[lags + k + 1] = raw - operator_itcf_disconnected(o, R, k)
        end
        return out
    end
    t = range(0.0; step = o.τ, length = lags)
    return (;
        axis = t,
        mean = r.mean[1:lags],
        error = r.error[1:lags],
        r.slow_excess,
        r.chains,
        r.plateau,
        connected = r.mean[(lags + 1):(2 * lags)],
        connected_error = r.error[(lags + 1):(2 * lags)],
    )
end

"""
    estimate(o::OperatorITCF) -> (; mean, error, slow_excess, chains, plateau)

Static susceptibility `χ_AB = τ Σ_{k=0}^{M-1} C_AB^conn(kτ) = β Cov(Ā, B̄)` of an
[`OperatorITCF`](@ref), computed via delete-one-block jackknife. Throws an `ArgumentError`
before two complete blocks of samples. On [`OpenTime`](@ref) it is the ground-state value
`2 ∫₀^{β/2} C_AB^conn(t) dt` by the trapezoidal rule.
"""
estimate(o::OperatorITCF) = jackknife(R -> operator_itcf_susceptibility(o, R), o.profile)

"""
    frequency_moments(o::OperatorITCF) -> (; susceptibility, susceptibility_error, fidelity_integral, fidelity_integral_error, m0, m0_error, m1, m1_error, frequencies, matsubara, matsubara_error, slow_excess, chains, plateau)

Finite-`M` spectral and Matsubara moments of an [`OperatorITCF`](@ref), computed jointly via
delete-one-block jackknife with autocorrelation-corrected errors (docs/derivations.md §46):

- `susceptibility`: static susceptibility `χ_AB = τ Σ_{k=0}^{M-1} C_AB^conn(kτ)` (equal to
  `matsubara[1]` at `ω_0 = 0`, inverse frequency moment `m_{-1}`);
- `fidelity_integral`: discrete imaginary-time moment `∫_0^{β/2} τ C_AB^conn(τ) dτ` using
  `Primitive`/`TakahashiImada` quadrature weights (trapezoidal on even `M` with half-weight at
  `k = M/2`; midpoint-corrected on odd `M`; inverse-square moment `m_{-2}`);
- `m0`: zeroth connected frequency moment `⟨ω^0⟩ = C_AB^conn(0)`;
- `m1`: first frequency moment `⟨ω^1⟩`: forward chord `-(C_AB^conn(τ) - C_AB^conn(0)) / τ` for
  same-centre operators (`M ≥ 2`, `0.0` for `M = 1`), and `-(C_AB^conn(2τ) - C_AB^conn(τ)) / τ`
  for half-step-offset link-vs-slice or mixed-sum [`ParameterOperator`](@ref) correlators
  (`M ≥ 4`, `0.0` for `M < 4`) so the continuum limit is unbiased;
- `frequencies`: bosonic Matsubara frequencies `ω_m = 2πm / β` for `m = 0..⌊M/2⌋`;
- `matsubara`: discrete Matsubara components `C̃_AB(iω_m) = τ Σ_{k=0}^{M-1} cos(2πmk/M) C_AB^conn(kτ)`.

Throws an `ArgumentError` before two complete blocks of samples, or when called on a
Chin-weighted [`ParameterOperator`](@ref) correlator (whose alternating Simpson slice weights
`c_odd = 2/3, c_even = 4/3` scale even lags by `10/9` and odd lags by `8/9`; use
[`estimate`](@ref)`(o)` for the exact finite-`M` static susceptibility,
[`FidelitySusceptibility`](@ref) for the fourth-order fidelity susceptibility, or an unweighted
slice operator / [`Primitive`](@ref) or [`TakahashiImada`](@ref) for spectral moments).
"""
function frequency_moments(o::OperatorITCF)
    o.open_time && throw(
        ArgumentError(
            "frequency_moments is not supported on OpenTime systems: its Matsubara frequencies are those of a ring of length β; " *
                "use distribution(o) or estimate(o)",
        ),
    )
    o.chin_weighted && throw(
        ArgumentError(
            "frequency_moments is not defined for Chin-weighted ParameterOperator correlators: " *
                "the alternating Simpson slice weights c_odd = 2/3, c_even = 4/3 scale even lags by 10/9 " *
                "and odd lags by 8/9 (docs/derivations.md §46); use estimate(o) for the exact finite-M " *
                "static susceptibility, FidelitySusceptibility for the fourth-order fidelity susceptibility, " *
                "or Primitive/TakahashiImada (or an unweighted slice operator) for spectral moments",
        ),
    )
    M, τ = o.M, o.τ
    lags = M ÷ 2 + 1
    half_step = o.half_step_offset
    cos_tab = Vector{Float64}(undef, M)
    for r in 0:(lags - 1)
        v = cospi(2.0 * Float64(r) / Float64(M))
        cos_tab[r + 1] = v
        r > 0 && (cos_tab[M - r + 1] = v)
    end
    conn = Vector{Float64}(undef, lags)
    r = jackknife(o.profile) do R
        for k in 0:(lags - 1)
            conn[k + 1] = R[k + 1] - operator_itcf_disconnected(o, R, k)
        end
        out = Vector{Float64}(undef, 3 + lags)
        out[1] = operator_itcf_fidelity_integral(conn, M, τ)
        out[2] = conn[1]
        out[3] = if half_step
            M >= 4 ? -(conn[3] - conn[2]) / τ : 0.0
        else
            M >= 2 ? -(conn[2] - conn[1]) / τ : 0.0
        end
        for k in 0:(lags - 1)
            conn[k + 1] *= τ * lag_multiplicity(k, M, false)
        end
        for m in 0:(lags - 1)
            acc = 0.0
            for k in 0:(lags - 1)
                acc += cos_tab[(m * k) % M + 1] * conn[k + 1]
            end
            out[4 + m] = acc
        end
        return out
    end
    ω = range(0.0; step = 2π / (M * τ), length = lags)
    return (;
        susceptibility = r.mean[4],
        susceptibility_error = r.error[4],
        fidelity_integral = r.mean[1],
        fidelity_integral_error = r.error[1],
        m0 = r.mean[2],
        m0_error = r.error[2],
        m1 = r.mean[3],
        m1_error = r.error[3],
        frequencies = ω,
        matsubara = r.mean[4:(3 + lags)],
        matsubara_error = r.error[4:(3 + lags)],
        r.slow_excess,
        r.chains,
        r.plateau,
    )
end

sample_count(o::OperatorITCF) = length(o.profile)

function covariance(o::OperatorITCF; points)
    lags = o.M ÷ 2 + 1
    all(p -> 1 <= p <= lags, points) ||
        throw(ArgumentError("OperatorITCF covariance points must lie in 1:$lags"))
    return covariance(o.profile; points)
end

# ---------------------------------------------------------------------------------------------
# FidelitySusceptibility

# Exact Rao-Blackwellized half-ring overlap product mean_{j0} S_1(j0) S_2(j0) and total action
# derivative D_tot in O(M) time using a sliding window (docs/derivations.md §46).
# Split-boundary version (even M = 2H): slice terms are split 1/2 at both cut boundaries j0 and
# j0 + H while exact-propagator link terms stay unsplit across the H links between j0 and j0 + H.
# - Chin with M = 4L (H even): odd cuts j0 = 1, 3, ..., H - 1 preserve the O(τ^4) product
#   G(θ)^L G(θ')^L; Chin with M = 4L + 2 (H odd): all cuts j0 = 1..H give G_half(θ)† G_half(θ').
# - Primitive/TakahashiImada with mixed slice+link InteractionSum: all cuts j0 = 1..H give
#   the Hermitian positive-definite Strang product Tr(T_Strang(θ)^H T_Strang(θ')^H).
function fidelity_half_ring_sample(
        d_slice::AbstractVector{Float64}, d_link::AbstractVector{Float64}, M::Int, chin::Bool,
    )
    checkbounds(d_slice, 1:M)
    checkbounds(d_link, 1:M)
    H = M ÷ 2
    D_tot = 0.0
    # bounds: d_slice and d_link checked above
    @inbounds for j in 1:M
        D_tot += d_slice[j] + d_link[j]
    end
    w_slice, w_link = 0.0, 0.0
    # bounds: H <= M and arrays checked above
    @inbounds for j in 1:H
        w_slice += d_slice[j]
        w_link += d_link[j]
    end
    odd_cuts_only = chin && iseven(H)
    acc = 0.0
    cuts = 0
    # bounds: j0 in 1:H gives j0 + H in (H + 1):M, checked above
    @inbounds for j0 in 1:H
        if !odd_cuts_only || isodd(j0)
            s1 = w_slice - 0.5 * d_slice[j0] + 0.5 * d_slice[j0 + H] + w_link
            acc += s1 * (D_tot - s1)
            cuts += 1
        end
        if j0 < H
            w_slice += d_slice[j0 + H] - d_slice[j0]
            w_link += d_link[j0 + H] - d_link[j0]
        end
    end
    return acc / Float64(cuts), D_tot
end

# Non-split single-vector version (Primitive / TakahashiImada when slice and link terms are not
# split at the boundary): both contributions are already summed into `d[1:M]`.
function fidelity_half_ring_sample(d::AbstractVector{Float64}, M::Int)
    checkbounds(d, 1:M)
    H = M ÷ 2
    D_tot = 0.0
    # bounds: d checked above
    @inbounds for j in 1:M
        D_tot += d[j]
    end
    if iseven(M)
        # Even M = 2H: half-ring cut S_1(j0) = Σ_{m=0}^{H-1} D_{j0+m} matches Tr(T(θ)^H T(θ')^H)
        # and trapezoidal quadrature τ² Σ_{k=1}^{H} w̃_k k C^conn(kτ).
        s1 = 0.0
        # bounds: H <= M and d checked above
        @inbounds for j in 1:H
            s1 += d[j]
        end
        acc = 0.0
        # bounds: j0 in 1:H gives j0 + H in (H + 1):M, checked above
        @inbounds for j0 in 1:H
            acc += s1 * (D_tot - s1)
            if j0 < H
                s1 += d[j0 + H] - d[j0]
            end
        end
        return acc / Float64(H), D_tot
    end
    # Odd M = 2H + 1: midpoint slice/link j0 + H is split half-and-half.
    w = 0.0
    # bounds: H < M and d checked above
    @inbounds for j in 1:H
        w += d[j]
    end
    acc = 0.0
    # bounds: j0 in 1:M and mid in 1:M, checked above
    @inbounds for j0 in 1:M
        mid = j0 + H <= M ? j0 + H : j0 + H - M
        d_mid = d[mid]
        s1 = w + 0.5 * d_mid
        acc += s1 * (D_tot - s1)
        if H > 0
            w += d_mid - d[j0]
        end
    end
    return acc / Float64(M), D_tot
end

# `S_L S_R` of the halves of an open path that the middle slice cuts, half of whose terms belong to each, and the total
# action derivative (docs/derivations.md §54.6).
function fidelity_cut_sample(d_slice::AbstractVector{Float64}, d_link::AbstractVector{Float64}, M::Int)
    checkbounds(d_slice, 1:M)
    checkbounds(d_link, 1:M)
    m = middle_slice(M)
    left = right = 0.0
    # bounds: checked above, with 1 <= j < m and m <= M - j < M for odd M
    @inbounds for j in 1:(m - 1)
        left += d_slice[j] + d_link[j]
        right += d_slice[M + 1 - j] + d_link[M - j]
    end
    half = 0.5 * @inbounds d_slice[m]
    left += half
    right += half
    return left * right, left + right
end

"""
    FidelitySusceptibility(s; parameter = Parameter.Interaction)

Exact finite-`M` quantum fidelity susceptibility `χ_F(θ)` with respect to `parameter`
([`Parameter`](@ref)), defined from the thermal fidelity
`F_M(θ, θ + δ) = √(Z_M(θ, θ + δ) / √(Z_M(θ) Z_M(θ + δ)))` via
`ln F_M(θ, θ + δ) = -(1/2) χ_F(θ) δ² + O(δ³)` (Wang et al., PRL 114, 177202 (2015);
docs/derivations.md §46):

    χ_F(θ) = (1 / 2) Cov(S_1, S_2) = (1 / 2) (⟨S_1 S_2⟩ - (1 / 4) ⟨∂_θ S⟩²),

where `S_1` and `S_2` are the exact half-ring action derivatives (`S_1 + S_2 = ∂_θ S`), averaged
over all symmetry-preserving half-ring cuts in `O(M)` time per sample without allocations:

- Under [`Primitive`](@ref) and [`TakahashiImada`](@ref) for even `M = 2H`, pure slice-local
  or pure link-local derivatives use `χ_F = Σ_{k=1}^{H-1} k C_D^conn(k) + (H/2) C_D^conn(H)`,
  matching both `Tr(T(θ)^H T(θ')^H)` and the trapezoidal quadrature of
  `∫_0^{β/2} τ C_{OO}^conn(τ) dτ` (with half-weight at `τ = β/2`); when both slice-local and
  link-local derivatives vary with `θ` (`Parameter.Interaction` on a mixed [`InteractionSum`](@ref)),
  boundary slices are split half-and-half to match the Hermitian positive-definite Strang
  transfer operator `Tr(T_Strang(θ)^H T_Strang(θ')^H)` so `χ_F ≥ 0` strictly. For odd
  `M = 2H + 1`, the midpoint slice is split half-and-half
  (`(1/8) C_D^conn(0) + Σ_{k=1}^H k C_D^conn(k)`).
- Under [`Chin`](@ref), slice-local terms are split half-and-half at the two cut boundaries
  while link-local exact-propagator terms stay unsplit, matching the exact fourth-order
  operator product `Tr(G(θ)^{M/4} G(θ')^{M/4})` for `M` divisible by 4 (and the exact half-step
  product `Tr(G_half(θ)† G_half(θ'))` for `M ≡ 2 (mod 4)`).
- For `Parameter.ChemicalPotential` in [`GrandCanonical`](@ref), `χ_F(μ) = (β² / 8) Var(N)`.

Physical caveats (docs/derivations.md §46.3):
- [`HardRodInteraction`](@ref)'s rod-length derivative (`Parameter.Interaction` directly or via
  `Parameter.InteractionTerm(k)`) is refused because adjacent link derivatives diverge as `1/g`
  at rod contact, giving infinite variance for `S_1 S_2` (common-strength scaling of an
  [`InteractionSum`](@ref) containing a hard rod remains valid and has finite variance).
- For [`ContactInteraction`](@ref) (`Parameter.Interaction` with respect to `ln a`), the moving
  hard core introduces a boundary cusp `ln F_M(θ, θ + δ) = -(c_surf / 4 Z_M) |δ| - (1/2) χ_F^bulk δ² + O(δ³)`
  at the two cut-boundary slices, so the literal finite-`M` second derivative has a Dirac-delta
  boundary spike at `δ = 0`; `FidelitySusceptibility` computes the interior bulk covariance
  `χ_F^bulk` (refused where `a / √(2λτ) > 0.02`, matching [`FreeEnergyDerivative`](@ref)).

On [`OpenTime`](@ref) the fidelity is the overlap of the two projected states,
`F(θ, θ′) = Z(θ, θ′) / √(Z(θ) Z(θ′))` with `Z(θ, θ′) = ⟨ψ_T|G(θ)^P G(θ′)^P|ψ_T⟩`, so `χ_F = Cov(S_L, S_R)` without the
factor 1/2 of the ring, for the halves on the two sides of the middle slice, each with half of its slice terms
(docs/derivations.md §54.6). It needs `M = 2P + 1` beads, and `M = 4k + 1` under [`Chin`](@ref), so that a half is a product of
whole steps.

`estimate(f)` returns `(; mean, error, slow_excess, chains, plateau)` via delete-one-block
jackknife with `O(1/k)` bias removal and autocorrelation-corrected errors. Throws an
`ArgumentError` at construction if `s` does not support `parameter`.
"""
struct FidelitySusceptibility{V <: AbstractArray{Float64}, H <: HistogramAccumulator}
    parameter::Parameter.T
    M::Int
    chin::Bool
    split_boundary::Bool
    open_time::Bool
    d_slice::V
    d_link::V
    moments::H
end
derived_fields(::Type{<:FidelitySusceptibility}) = (:d_slice, :d_link)

FidelitySusceptibility(s::System; kwargs...) = FidelitySusceptibility(SystemFacts(s); kwargs...)
@noinline function FidelitySusceptibility(f::SystemFacts; parameter::Parameter.T = Parameter.Interaction)
    chin = f.action_type === Chin
    split_boundary = splits_boundary(f, parameter)
    o = FidelitySusceptibility(
        parameter, f.M, chin, split_boundary, f.open_time, zeros(f.M), zeros(split_boundary ? f.M : 0), HistogramAccumulator(2),
    )
    check_observable(o, f)
    return o
end

# Whether the terms of the slices that a cut passes through are split between its sides, which takes the links apart.
splits_boundary(f::SystemFacts, parameter::Parameter.T) =
    f.open_time || f.action_type === Chin || (iseven(f.M) && parameter_is_mixed_slice_link(f, parameter))

function check_observable(o::FidelitySusceptibility, f::SystemFacts)
    f.open_time && (iseven(f.M) || (f.action_type === Chin && f.M % 4 != 1)) &&
        throw(ArgumentError("FidelitySusceptibility on OpenTime cuts the path at its middle slice into halves of whole steps: it needs an odd bead count M, and M = 4k + 1 under Chin, got M = $(f.M)"))
    check_correlator_parameter_support(f, o.parameter)
    chin = f.action_type === Chin
    split_boundary = splits_boundary(f, o.parameter)
    o.M == f.M && o.chin == chin && o.split_boundary == split_boundary && o.open_time == f.open_time &&
        length(o.d_slice) == f.M && (!split_boundary || length(o.d_link) == f.M) ||
        throw(ArgumentError("FidelitySusceptibility was built for a different bead count or action"))
    return nothing
end

function observe!(o::FidelitySusceptibility, s::System)
    s.M == o.M && (s.action isa Chin) == o.chin && is_open_time(s) == o.open_time ||
        throw(ArgumentError("FidelitySusceptibility was built for a different bead count, action or time boundary"))
    mean_s1_s2, d_tot = if o.parameter.kind == Parameter.Kind.ChemicalPotential
        d_tot = -s.β * Float64(nparticles(s))
        (0.25 * d_tot * d_tot, d_tot)
    elseif o.split_boundary
        fill_action_derivative_slices!(o.d_slice, o.d_link, s, o.parameter)
        o.open_time ? fidelity_cut_sample(o.d_slice, o.d_link, o.M) : fidelity_half_ring_sample(o.d_slice, o.d_link, o.M, o.chin)
    else
        fill_action_derivative_slices!(o.d_slice, o.d_slice, s, o.parameter)
        fidelity_half_ring_sample(o.d_slice, o.M)
    end
    add_numerator!(o.moments, 1, mean_s1_s2)
    add_numerator!(o.moments, 2, d_tot)
    add_denominator!(o.moments, 1, 1.0)
    end_sample!(o.moments)
    return nothing
end

function estimate(o::FidelitySusceptibility)
    scale = o.open_time ? 1.0 : 0.5
    return jackknife(o.moments) do R
        return scale * (R[1] - 0.25 * R[2]^2)
    end
end

sample_count(o::FidelitySusceptibility) = length(o.moments)

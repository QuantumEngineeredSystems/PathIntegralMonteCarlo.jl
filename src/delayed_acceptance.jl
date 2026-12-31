# Two-stage delayed acceptance (`DelayedAcceptance`, docs/derivations.md §57, ADR 0183):
# screens proposals from `Displace`, `Reshape`, `Permute`, or `Swap` with a cheap surrogate
# action in stage 1 and evaluates the full exact action (and fourth-order coupled forces) in
# stage 2 only when stage 1 accepts.
#
# Exact detailed balance (Christen & Fox 2005; docs/derivations.md §57):
# Let Δ_full(x → x′) = ln[π(x′) q(x′ → x) / (π(x) q(x → x′))] be the exact log acceptance ratio
# of the base move and let Δ_1(x → x′) = ln[π̃(x′) q(x′ → x) / (π̃(x) q(x → x′))] be the stage-1
# log acceptance ratio for a configuration-dependent screening density π̃ satisfying the support
# condition π(x) > 0 ⟹ π̃(x) > 0. Because Δ_1(x′ → x) = -Δ_1(x → x′) identically, stage 1
# accepts with α_1(x → x′) = min(1, exp(Δ_1)) and stage 2 accepts with
#
#     α_2(x → x′) = min(1, exp(Δ_full) · α_1(x′ → x) / α_1(x → x′))
#                 = min(1, exp(Δ_full - Δ_1)),
#
# using the exact identity min(1, exp(-a)) / min(1, exp(a)) = exp(-a) for all finite a.
# Therefore π(x) q(x → x′) α_1(x → x′) α_2(x → x′) = π(x′) q(x′ → x) α_1(x′ → x) α_2(x′ → x).

"""
    AbstractScreen

Screening policy for [`DelayedAcceptance`](@ref): defines the cheap stage-1 surrogate action
used to reject unfavourable proposals before evaluating the full exact action in stage 2.
Concrete policies are [`ShortRangeScreen`](@ref), [`CoarseSliceScreen`](@ref), and
[`CoarseInteractionScreen`](@ref).
"""
abstract type AbstractScreen end

# Screening policies hold immutable setup products, so independent replicas share them.
duplicate(x::AbstractScreen) = x

"""
    ShortRangeScreen()
    ShortRangeScreen(rcut)

Stage-1 screening policy for [`DelayedAcceptance`](@ref) that evaluates only the cheap
short-range part of the pair interaction (plus the external potential and proposal ratio),
skipping reciprocal-space Ewald sums, periodic lattice images, infinite-range terms of an
[`InteractionSum`](@ref), and coupled fourth-order forces until stage 2:

- For [`EwaldCoulomb`](@ref PathIntegralMonteCarlo.EwaldCoulomb) and
  [`EwaldDipolar`](@ref PathIntegralMonteCarlo.EwaldDipolar) (alone or inside an
  [`InteractionSum`](@ref) or [`ScaledInteraction`](@ref)), stage 1 evaluates only the
  minimum-image (`n = 0`) real-space screened pair potential (retaining the exact hard-core
  exclusion `|r| < rcore`). When a finite `rcut` is supplied, each link endpoint `g` and
  `g′` is cut off independently at `r <= min(U.rcut, rcut)`.
- For an [`InteractionSum`](@ref), finite-range terms contribute their exact link action
  while non-Ewald infinite-range terms are deferred to stage 2 unless a finite `rcut` is
  supplied; with finite `rcut > 0`, non-Ewald pair links are evaluated in stage 1 whenever
  at least one endpoint separation satisfies `min(r, r′) <= rcut`.
- For a single non-Ewald interaction (not inside an [`InteractionSum`](@ref)), the default
  `ShortRangeScreen()` (`rcut = Inf`) skips all pair terms (including finite-cutoff ones
  such as [`PrimitivePairInteraction`](@ref)) and screens on the external potential and
  proposal ratio alone; pass a finite `rcut > 0` to include pair links with
  `min(r, r′) <= rcut` in stage 1.
"""
struct ShortRangeScreen <: AbstractScreen
    rcut::Float64
    function ShortRangeScreen(rcut::Real)
        rf = Float64(rcut)
        (!isnan(rf) && rf > 0.0) || throw(ArgumentError("ShortRangeScreen rcut must be positive (or Inf), got $rcut"))
        return new(rf)
    end
end
ShortRangeScreen() = ShortRangeScreen(Inf)

# Squared cutoff for `ShortRangeScreen`, capping overflow when `rcut > sqrt(floatmax(Float64))`
# so finite `rcut` never silently degrades to `Inf`.
@inline screen_rcut2(rcut::Float64) = isfinite(rcut) ? min(rcut * rcut, floatmax(Float64)) : Inf

"""
    CoarseSliceScreen(stride)

Stage-1 screening policy for [`DelayedAcceptance`](@ref) that evaluates the exact pair action
only on every `stride`-th time slice `j ∈ 1:stride:M` (`stride >= 2`), weighted by the number
of fine slices covered by each coarse slice block so the total weight equals `M`, and defers
all remaining fine slices and coupled fourth-order forces to stage 2. When stage 1 accepts,
stage 2 evaluates only the remaining fine slices and reuses the coarse-slice results, so
accepted moves perform no redundant fine-link pair evaluations.
"""
struct CoarseSliceScreen <: AbstractScreen
    stride::Int
    function CoarseSliceScreen(stride::Integer)
        stride >= 2 || throw(ArgumentError("CoarseSliceScreen stride must be at least 2, got $stride"))
        return new(Int(stride))
    end
end

# Whether `U` is an unprepared specification that must pass through `prepare_interaction`
# before its pair action can be evaluated.
is_unprepared_interaction(::AbstractInteraction) = false
is_unprepared_interaction(::ContactInteraction) = true
is_unprepared_interaction(::PairPotentialInteraction) = true
is_unprepared_interaction(::InverseSquareInteraction) = true
is_unprepared_interaction(::AnisotropicPairInteraction) = true
is_unprepared_interaction(::EwaldCoulombInteraction) = true
is_unprepared_interaction(::EwaldDipolarInteraction) = true
is_unprepared_interaction(S::ScaledInteraction) = is_unprepared_interaction(S.interaction)
is_unprepared_interaction(S::InteractionSum) = term_any(is_unprepared_interaction, S.terms)

# Floor on individual coarse pair-link actions in `CoarseInteractionScreen`. Clamping each
# coarse pair link at `-COARSE_ACTION_FLOOR` guarantees a strictly positive surrogate density
# π̃(x) > 0 everywhere on configuration space, avoiding the coarse-chord hard-core support
# violation documented in ADR 0033 while rejecting coarse overlaps with probability > 1 - 10⁻¹³.
const COARSE_ACTION_FLOOR = 30.0
@inline coarse_clamp(u::Float64) = ifelse(u < -COARSE_ACTION_FLOOR, -COARSE_ACTION_FLOOR, u)

"""
    CoarseInteractionScreen(U_coarse; stride = 1)
    CoarseInteractionScreen(s::System, U_coarse; stride = 1)

Stage-1 screening policy for [`DelayedAcceptance`](@ref) that evaluates a cheaper prepared
surrogate interaction `U_coarse` (for example a loose-tolerance [`EwaldCoulomb`](@ref PathIntegralMonteCarlo.EwaldCoulomb),
a shorter-range pair potential, or an exact pair propagator prepared at coarse time step
`stride * τ` for `stride = 2^k`).

When constructed with a [`System`](@ref) `s`, `U_coarse` is prepared automatically at
`(s.dim, stride * timestep(s), s.λ, cell(s))`. With `stride == 1`, `U_coarse` is
evaluated on fine links; with `stride >= 2` (requiring `M % stride == 0`), `U_coarse` is
evaluated on the global coarse grid of links `j → j + stride` (`j ∈ 1:stride:M`) at time step
`stride * τ`. Each coarse pair-link action is floored at `-30` so that the screening density
is strictly positive everywhere and exact detailed balance holds even if a coarse chord
crosses a hard core that the fine path avoids (docs/derivations.md §57, ADR 0033, ADR 0183).
"""
struct CoarseInteractionScreen{U <: AbstractInteraction} <: AbstractScreen
    interaction::U
    stride::Int
    function CoarseInteractionScreen(interaction::AbstractInteraction; stride::Integer = 1)
        stride >= 1 || throw(ArgumentError("CoarseInteractionScreen stride must be at least 1, got $stride"))
        is_unprepared_interaction(interaction) && throw(
            ArgumentError("CoarseInteractionScreen requires a prepared interaction: call CoarseInteractionScreen(s, U; stride) or prepare_interaction first"),
        )
        return new{typeof(interaction)}(interaction, Int(stride))
    end
end

function CoarseInteractionScreen(s::System, interaction::AbstractInteraction; stride::Integer = 1)
    st = Int(stride)
    st >= 1 || throw(ArgumentError("CoarseInteractionScreen stride must be at least 1, got $stride"))
    (st == 1 || s.M % st == 0) || throw(
        ArgumentError("CoarseInteractionScreen stride = $st must divide the bead count M = $(s.M)"),
    )
    U_prep = prepare_interaction(interaction, s.dim, st * s.τ, s.λ, s.cell)
    check_bead_terms(U_prep, s.dim)
    return CoarseInteractionScreen(U_prep; stride = st)
end

supports_delayed_acceptance(::AbstractMove) = false
supports_delayed_acceptance(::Displace) = true
supports_delayed_acceptance(::Reshape) = true
supports_delayed_acceptance(::Permute) = true
supports_delayed_acceptance(::Swap) = true

"""
    DelayedAcceptance(move, screen; weight = move.weight)

Two-stage delayed-acceptance wrapper (Christen & Fox 2005; docs/derivations.md §57, ADR 0183)
around `move` (`Displace`, `Reshape`, `Permute`, or `Swap`) using screening policy `screen`
([`ShortRangeScreen`](@ref), [`CoarseSliceScreen`](@ref), or [`CoarseInteractionScreen`](@ref)).

Each attempt draws the proposal of `move`, evaluates the cheap stage-1 log acceptance ratio
`Δ_1` (including the exact proposal ratio of `move` so `Δ_1(x′ → x) = -Δ_1(x → x′)`), and
accepts stage 1 with `α_1 = min(1, exp(Δ_1))`. Only if stage 1 accepts does stage 2 evaluate
the exact full log ratio `Δ_full` (including remaining slices, long-range terms, and coupled
fourth-order forces) and accept with `α_2 = min(1, exp(Δ_full - Δ_1))`.

During [`thermalise!`](@ref), tunable inner moves (`Displace`, `Reshape`) tune their size from
the overall acceptance rate of the two-stage move. Inspect stage-1 and stage-2 diagnostics with
[`stage1_acceptance_rate`](@ref), [`stage2_acceptance_rate`](@ref), and
[`stage2_attempts`](@ref). Refused on [`OpenTime`](@ref) systems.
"""
struct DelayedAcceptance{M <: AbstractMove, C <: AbstractScreen, S <: MoveStats} <: AbstractMove
    move::M
    screen::C
    weight::Float64
    stats::S
    stage1_stats::S
    stage2_stats::S
end

function DelayedAcceptance(move::AbstractMove, screen::AbstractScreen; weight::Real = move.weight)
    supports_delayed_acceptance(move) || throw(
        ArgumentError("DelayedAcceptance supports Displace, Reshape, Permute, and Swap; got $(nameof(typeof(move)))"),
    )
    return DelayedAcceptance(move, screen, selection_weight(weight), MoveStats(), MoveStats(), MoveStats())
end

move_size(m::DelayedAcceptance) = move_size(m.move)
is_applicable(m::DelayedAcceptance, sector::Sector.T) = is_applicable(m.move, sector)
settle!(m::DelayedAcceptance) = settle!(m.move)
resume!(m::DelayedAcceptance) = resume!(m.move)
check_tuned(m::DelayedAcceptance) = check_tuned(m.move)
tune!(m::DelayedAcceptance, s::System) = tune_with_stats!(m.move, m.stats, s)

"""
    stage1_acceptance_rate(m::DelayedAcceptance) -> Float64

Fraction of attempts of `m` that passed stage-1 screening and entered stage 2.
"""
function stage1_acceptance_rate(m::DelayedAcceptance)
    c = m.stage1_stats.counts
    return c[ATTEMPTED] == 0 ? 0.0 : c[ACCEPTED] / c[ATTEMPTED]
end

"""
    stage2_acceptance_rate(m::DelayedAcceptance) -> Float64

Fraction of stage-2 evaluations of `m` (proposals that passed stage 1) that were accepted.
"""
function stage2_acceptance_rate(m::DelayedAcceptance)
    c = m.stage2_stats.counts
    return c[ATTEMPTED] == 0 ? 0.0 : c[ACCEPTED] / c[ATTEMPTED]
end

"""
    stage2_attempts(m::DelayedAcceptance) -> Int

Number of times stage 2 (full exact action evaluation) was entered since construction.
"""
stage2_attempts(m::DelayedAcceptance) = m.stage2_stats.counts[ATTEMPTED]

# Boundary validation against `SystemFacts`.
function check_move(da::DelayedAcceptance, f::SystemFacts)
    # the stage-1 screens and stage 2 sum the pair links of closed paths, without the end weights
    # and the trial wavefunction of open ones
    f.open_time && throw(ArgumentError("DelayedAcceptance is not supported on OpenTime systems: its screens evaluate closed imaginary-time paths"))
    check_move(da.move, f)
    check_screen(da.screen, f)
    return nothing
end

check_screen(::ShortRangeScreen, ::SystemFacts) = nothing

function check_screen(sc::CoarseSliceScreen, f::SystemFacts)
    sc.stride <= f.M || throw(
        ArgumentError("CoarseSliceScreen stride = $(sc.stride) exceeds the bead count M = $(f.M)"),
    )
    return nothing
end

function check_screen(sc::CoarseInteractionScreen, f::SystemFacts)
    if sc.stride > 1
        f.M % sc.stride == 0 || throw(
            ArgumentError("CoarseInteractionScreen stride = $(sc.stride) must divide the bead count M = $(f.M)"),
        )
    end
    # Validate dimension, bead-term invariants, and box compatibility of the coarse interaction.
    prepare_interaction(sc.interaction, f.dim, sc.stride * f.τ, f.λ, f.cell)
    check_bead_terms(sc.interaction, f.dim)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Screen-specific pair-action evaluators (allocation-free, GPU-safe, zero Union types)

# Evaluate any prepared interaction `U` on link `(a → a′)` against `(b → b′)` at time step `τ`
# leaving slice `j`.
@inline function pair_link_of(
        s::System, U::AbstractInteraction,
        a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        b::AbstractVector{Float64}, b′::AbstractVector{Float64},
        j::Int, τ::Float64,
    )
    interacting(U) || return 0.0
    if is_anisotropic(U) && has_bead_terms(U)
        g = bead_term_at(U, a, b, s.cell)
        g′ = bead_term_at(U, a′, b′, s.cell)
        return slice_bead_pair_action_at(s, U, g, g′, τ, j)
    end
    return slice_pair_action_at(s, U, link_geometry(U, a, a′, b, b′, NoShift(), s.cell), τ, j)
end

# Minimum-image (n = 0) real-space part of the Ewald Coulomb potential (one erfcx call for the Gaussian splitting).
@inline function short_range_bead_term_vec(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64, rcut2::Float64)
    r2 = (dx * dx + dy * dy) + dz * dz
    r2 == 0.0 && return Inf
    r2 <= min(U.rcut2, rcut2) || return 0.0
    R = sqrt(r2)
    e, q = ewald_exp_erfcx(U.α * R)
    return U.g * INV_SQRT_PI * e * q / R
end

# Minimum-image (n = 0) real-space screened Ewald dipolar potential (retains exact r < rcore exclusion).
@inline function short_range_bead_term_vec(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64, rcut2::Float64)
    r2 = (dx * dx + dy * dy) + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return Inf
    r2 <= min(U.rcut2, rcut2) || return 0.0
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    R = sqrt(r2)
    invR = 1.0 / R
    invR2 = invR * invR
    e, q = ewald_exp_erfcx(U.α * R)
    c = INV_SQRT_PI * e * invR2
    B = c * (q * invR + 2.0 * U.α)
    C = c * (3.0 * q * invR * invR2 + 6.0 * U.α * invR2 + 4.0 * U.α * U.α * U.α)
    rn = dx * U.nx + dy * U.ny + dz * U.nz
    return U.D * (B - rn * rn * C)
end

# The short-range part of an optimised breakup is its polynomial form; the reciprocal-only sum of `optimised_breakup`
# (rcut = 0) has none.
@inline function short_range_bead_term_vec(U::EwaldCoulomb{<:AbstractVector{Float64}, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64, rcut2::Float64)
    r2 = (dx * dx + dy * dy) + dz * dz
    r2 < U.rcut2 && r2 <= rcut2 || return 0.0
    r2 == 0.0 && return Inf
    inv_rc = inv(U.rcut)
    return U.g * (inv(sqrt(r2)) - horner_val(U.poly, 1.0 - r2 * inv_rc * inv_rc) * inv_rc)
end

@inline function short_range_bead_term_vec(U::EwaldDipolar{<:AbstractVector{Float64}, OptimisedBreakup}, dx::Float64, dy::Float64, dz::Float64, rcut2::Float64)
    r2 = (dx * dx + dy * dy) + dz * dz
    (r2 == 0.0 || r2 < U.rcore2) && return Inf
    r2 < U.rcut2 && r2 <= rcut2 || return 0.0
    dx, dy, dz, _ = canonical_halfspace(dx, dy, dz)
    inv_rc = inv(U.rcut)
    inv_rc2 = inv_rc * inv_rc
    inv_rc3 = inv_rc2 * inv_rc
    B, C = optimised_dipolar_bc(U.poly, r2, inv_rc2, 2.0 * inv_rc3, 4.0 * inv_rc3 * inv_rc2)
    rn = dx * U.nx + dy * U.ny + dz * U.nz
    return U.D * (B - rn * rn * C)
end

@inline is_short_range_ewald(::AbstractInteraction) = false
@inline is_short_range_ewald(::EwaldCoulomb) = true
@inline is_short_range_ewald(::EwaldDipolar) = true
@inline is_short_range_ewald(S::ScaledInteraction) = is_short_range_ewald(S.interaction)

@inline function short_range_ewald_bead_at(
        U::AbstractInteraction, a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box, rcut2::Float64,
    )
    return short_range_bead_term_vec(
        U, min_image(a[1] - b[1], cell, 1), min_image(a[2] - b[2], cell, 2), min_image(a[3] - b[3], cell, 3), rcut2,
    )
end
@inline short_range_ewald_bead_at(
    S::ScaledInteraction, a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box, rcut2::Float64,
) = short_range_ewald_bead_at(S.interaction, a, b, cell, rcut2)

@inline short_range_ewald_bead_action(s::System, U::AbstractInteraction, g::Float64, g′::Float64, j::Int) =
    slice_bead_pair_action_at(s, U, g, g′, s.τ, j)
@inline function short_range_ewald_bead_action(s::System, S::ScaledInteraction, g::Float64, g′::Float64, j::Int)
    S.scale == 0.0 && return 0.0
    u = short_range_ewald_bead_action(s, S.interaction, g, g′, j)
    return u == -Inf ? -Inf : S.scale * u
end

@inline function short_range_ewald_link(
        s::System, U::AbstractInteraction,
        a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        b::AbstractVector{Float64}, b′::AbstractVector{Float64},
        j::Int, rcut2::Float64,
    )
    cell = s.cell
    g = short_range_ewald_bead_at(U, a, b, cell, rcut2)
    g′ = short_range_ewald_bead_at(U, a′, b′, cell, rcut2)
    return slice_bead_pair_action_at(s, U, g, g′, s.τ, j)
end

@inline short_range_sum_terms(::System, ::Tuple{}, a, a′, b, b′, ::Int, ::Float64) = 0.0
@inline function short_range_sum_terms(s::System, terms::Tuple, a, a′, b, b′, j::Int, rcut2::Float64)
    u = short_range_pair_link(s, first(terms), a, a′, b, b′, j, rcut2, true)
    u == -Inf && return -Inf
    rest = short_range_sum_terms(s, Base.tail(terms), a, a′, b, b′, j, rcut2)
    return rest == -Inf ? -Inf : u + rest
end

# Short-range screening pair link for `U` (top-level `in_sum = false`, or inside an
# `InteractionSum` with `in_sum = true`):
# - `EwaldCoulomb` / `EwaldDipolar`: minimum-image real-space screened potential
# - `InteractionSum`: finite-range terms + Ewald real-space terms (and rcut-bounded terms)
# - `ScaledInteraction`: delegates recursively
# - non-Ewald interaction: evaluated inside a sum if `isfinite(pair_cutoff(U))`, or when
#   `isfinite(rcut2)` and `min(r, r′) <= rcut`; `0.0` otherwise.
@inline short_range_pair_link(s::System, U::EwaldCoulomb, a, a′, b, b′, j::Int, rcut2::Float64, ::Bool = false) =
    short_range_ewald_link(s, U, a, a′, b, b′, j, rcut2)
@inline short_range_pair_link(s::System, U::EwaldDipolar, a, a′, b, b′, j::Int, rcut2::Float64, ::Bool = false) =
    short_range_ewald_link(s, U, a, a′, b, b′, j, rcut2)
@inline short_range_pair_link(s::System, S::InteractionSum, a, a′, b, b′, j::Int, rcut2::Float64, ::Bool = false) =
    short_range_sum_terms(s, S.terms, a, a′, b, b′, j, rcut2)
@inline function short_range_pair_link(s::System, S::ScaledInteraction, a, a′, b, b′, j::Int, rcut2::Float64, in_sum::Bool = false)
    S.scale == 0.0 && return 0.0
    u = short_range_pair_link(s, S.interaction, a, a′, b, b′, j, rcut2, in_sum)
    return u == -Inf ? -Inf : S.scale * u
end
@inline function short_range_pair_link(s::System, U::AbstractInteraction, a, a′, b, b′, j::Int, rcut2::Float64, in_sum::Bool = false)
    interacting(U) || return 0.0
    ((in_sum && isfinite(pair_cutoff(U))) || isfinite(rcut2)) || return 0.0
    if isfinite(rcut2)
        rr = squared_distance(a, b, s.cell)
        rr′ = squared_distance(a′, b′, s.cell)
        min(rr, rr′) <= rcut2 || return 0.0
    end
    return pair_link_of(s, U, a, a′, b, b′, j, s.τ)
end

# Whether `ShortRangeScreen` actually evaluates any pair interaction terms for `U` (allows
# skipping the entire pair loop in stage 1 when `U` is a single non-Ewald interaction and `rcut == Inf`).
@inline short_range_active(::NoInteraction, ::Float64) = false
@inline short_range_active(::EwaldCoulomb, ::Float64) = true
@inline short_range_active(::EwaldDipolar, ::Float64) = true
@inline short_range_active(::InteractionSum, ::Float64) = true
@inline short_range_active(S::ScaledInteraction, rcut2::Float64) = S.scale != 0.0 && short_range_active(S.interaction, rcut2)
@inline short_range_active(U::AbstractInteraction, rcut2::Float64) = interacting(U) && isfinite(rcut2)

# Fine-link stage-1 screening policy helpers shared by `ShortRangeScreen` and `CoarseInteractionScreen(stride = 1)`.
@inline fine_screen_active(s::System, screen::ShortRangeScreen) =
    short_range_active(s.interaction, screen_rcut2(screen.rcut))
@inline fine_screen_active(::System, screen::CoarseInteractionScreen) =
    interacting(screen.interaction)

@inline fine_screen_link(s::System, screen::ShortRangeScreen, a, a′, b, b′, j::Int) =
    short_range_pair_link(s, s.interaction, a, a′, b, b′, j, screen_rcut2(screen.rcut))
@inline fine_screen_link(s::System, screen::CoarseInteractionScreen, a, a′, b, b′, j::Int) =
    coarse_clamp(pair_link_of(s, screen.interaction, a, a′, b, b′, j, s.τ))

# Coarse-slice helpers (`CoarseSliceScreen`).
@inline is_coarse_slice(j::Int, stride::Int) = mod(j - 1, stride) == 0
@inline coarse_slice_weight(j::Int, M::Int, stride::Int) = Float64(min(M, j + stride - 1) - j + 1)

# Coarse-grid link presence in Sector.G: present iff all `stride` constituent fine links exist.
@inline function coarse_link_present(s::System, p::Int, j_c::Int, stride::Int)
    worm_open(s) || return true
    for k in 0:(stride - 1)
        pk, jk = chain_bead(s, p, j_c + k)
        link_present(s, pk, jk) || return false
    end
    return true
end

# Copy coordinates of a bead into a concrete column of `s.work.moved_cycle` (avoids Union views
# between 3D `s.r` and 2D `w.bridge_a` / `w.bridge_b`).
@inline function copy_bead_to_slot!(
        dst::AbstractArray{Float64, 3}, j_slot::Int, p_slot::Int,
        src::AbstractArray{Float64, 3}, j::Int, p::Int, dim::Int,
    )
    for d in 1:dim
        dst[d, j_slot, p_slot] = src[d, j, p]
    end
    return nothing
end
@inline function copy_bead_to_slot!(
        dst::AbstractArray{Float64, 3}, j_slot::Int, p_slot::Int,
        src::AbstractMatrix{Float64}, col::Int, dim::Int,
    )
    for d in 1:dim
        dst[d, j_slot, p_slot] = src[d, col]
    end
    return nothing
end

# Copy either interior bridge column `col` (from `w.bridge_a`) or bead `(p, j)` (from `s.r`)
# into `w.moved_cycle[:, j_slot, p_slot]`.
@inline function copy_bridge_or_bead!(s::System, col::Int, j::Int, p::Int, j_slot::Int, p_slot::Int)
    w = s.work
    if col != 0
        copy_bead_to_slot!(w.moved_cycle, j_slot, p_slot, w.bridge_a, col, s.dim)
    else
        copy_bead_to_slot!(w.moved_cycle, j_slot, p_slot, s.r, j, p, s.dim)
    end
    return nothing
end

# Small zero-allocation ascending sort + deduplication (0 marks duplicates) for coarse-grid
# changed-particle candidate sets of size 2, 3, or 4.
@inline function sorted_unique2(a::Int, b::Int)
    a == b && return (a, 0)
    return a < b ? (a, b) : (b, a)
end
@inline function sorted_unique3(a::Int, b::Int, c::Int)
    a > b && ((a, b) = (b, a))
    b > c && ((b, c) = (c, b))
    a > b && ((a, b) = (b, a))
    c == b && (c = 0)
    b == a && (b = 0)
    return (a, b, c)
end
@inline function sorted_unique4(a::Int, b::Int, c::Int, d::Int)
    a > b && ((a, b) = (b, a))
    c > d && ((c, d) = (d, c))
    a > c && ((a, c) = (c, a))
    b > d && ((b, d) = (d, b))
    b > c && ((b, c) = (c, b))
    d == c && (d = 0)
    c == b && (c = 0)
    b == a && (b = 0)
    return (a, b, c, d)
end

# ---------------------------------------------------------------------------------------------
# Plan data and Move Protocol (`propose!`, `commit!`, `release!`, `attempt!`, `log_proposal_ratio`)

struct DelayedData{D}
    base::D
    logratio1::Float64
end

# ---------------------------------------------------------------------------------------------
# Displace with DelayedAcceptance

# Clear trial pair-cache entries for an absent link in `Sector.G`.
Base.@propagate_inbounds function clear_absent_pair_trial!(
        s::System, c::Int, e::Int, p::Int, q::Int, j::Int, cached::Bool,
    )
    if cached
        w = s.work
        w.pair_trial[q, j, c] = 0.0
        e > 0 && (w.pair_trial[p, j, e] = 0.0)
    end
    return nothing
end

# Record an accepted-link stage-2 pair contribution into `w.pair_trial` (when cached) and `Δrest`.
Base.@propagate_inbounds function record_displace_stage2_link!(
        s::System, c::Int, e::Int, p::Int, q::Int, j::Int,
        u::Float64, u_old::Float64, cached::Bool, Δrest::Float64,
    )
    u == -Inf && return -Inf
    if cached
        w = s.work
        w.pair_trial[q, j, c] = u
        e > 0 && (w.pair_trial[p, j, e] = u)
        return Δrest + (u - s.pairs[q, p, j])
    end
    return Δrest + (u - u_old)
end

# Evaluate the coarse links `1:stride:M` of pair `(c, p)` against partner `(b, cb, q)` for
# `CoarseSliceScreen(stride)` stage 1. When `cache_beads` is true (`has_bead_terms(U) && !open
# && e == 0 && ncycle <= 2`), caches each endpoint bead term into `w.bead_terms[q, j, c]` so
# stage 2 reuses block endpoints without re-evaluating them.
function displace_coarse_slice_pair_stage1!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, e::Int, open::Bool, cached::Bool, cache_beads::Bool,
        stride::Int, Δ1::Float64, Δraw::Float64,
    )
    w, M, U = s.work, s.M, s.interaction
    checkbounds(w.moved_cycle, 1:s.dim, 1:M, c)
    checkbounds(w.moved_cycle, 1:s.dim, 1:M, c′)
    checkbounds(b, 1:s.dim, 1:M, cb)
    checkbounds(b, 1:s.dim, 1:M, cb′)
    checkbounds(s.r, 1:s.dim, 1:M, p)
    checkbounds(s.r, 1:s.dim, 1:M, q)
    e > 0 && checkbounds(w.cycle, e)
    cache_beads && checkbounds(w.bead_terms, q, 1:M, c)
    # bounds: all particle/column/slice indices checked above; `pair_trial` and `s.pairs` follow the `System` shape invariant
    @inbounds for j in 1:stride:M
        present = !open || (link_present(s, p, j) && link_present(s, q, j))
        if !present
            clear_absent_pair_trial!(s, c, e, p, q, j, cached)
            continue
        end
        j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
        if has_bead_terms(U)
            g = bead_term_at(U, view(w.moved_cycle, :, j, c), view(b, :, j, cb), s.cell)
            g′ = bead_term_at(U, view(w.moved_cycle, :, j′, cj′), view(b, :, j′, cbj′), s.cell)
            if cache_beads
                w.bead_terms[q, j, c] = g
                j < M && (w.bead_terms[q, j + 1, c] = g′)
            end
            u = slice_bead_pair_action(s, g, g′, j)
        else
            u = pair_link(
                s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                view(b, :, j, cb), view(b, :, j′, cbj′), j,
            )
        end
        u == -Inf && return (-Inf, -Inf)
        if cached
            w.pair_trial[q, j, c] = u
            e > 0 && (w.pair_trial[p, j, e] = u)
            u_old = s.pairs[q, p, j]
        else
            u_old = link_action(s, p, q, j)
        end
        du = u - u_old
        Δ1 += coarse_slice_weight(j, M, stride) * du
        Δraw += du
    end
    return (Δ1, Δraw)
end

# Stage-1 + Stage-2 for `Displace` under `CoarseSliceScreen`: evaluates coarse links in stage 1
# (populating `w.partners` and `w.pair_trial` on coarse slices when cached), and if stage 1
# passes, evaluates only the remaining fine slices and coupled forces in stage 2.
function displace_coarse_slice_stage1!(s::System, ncycle::Int, δ::Float64, step::Float64, stride::Int)
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    cached = pair_cached(s)
    cells_on = cells_active(s)
    jc = centre_slice(s)
    open = worm_open(s)
    ph = worm_head_predecessor(s)
    ε = shift_rounding(s, step, ncycle)
    cache_beads = has_bead_terms(s.interaction) && !open && ncycle <= 2
    Δ1 = 0.0
    Δraw = 0.0
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `w.cycle[1:ncycle]` holds distinct
    # particles of `1:N`, and `partners` (`capacity × capacity`) follows the `System` shape invariant
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        c′ = c == ncycle ? 1 : c + 1
        cached && (w.npartners[c] = 0)
        use_cells = cells_on && p != ph
        moved_centre = view(w.moved_cycle, :, jc, c)
        if use_cells
            mark_displaced!(s, p, moved_centre, δ, ε)
            n_cand = w.nnear[]
        else
            n_cand = nparticles(s)
        end
        for k in 1:n_cand
            q = use_cells ? w.near[k] : k
            (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
            q′ = s.next[q]
            if cached
                w.npartners[c] += 1
                w.partners[w.npartners[c], c] = q
            end
            Δ1, Δraw = displace_coarse_slice_pair_stage1!(
                s, s.r, c, c′, q, q′, p, q, 0, open, cached, cache_beads, stride, Δ1, Δraw,
            )
            Δ1 == -Inf && return (-Inf, -Inf)
        end
    end
    # bounds: c < e ∈ 1:ncycle ≤ N
    @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
        p, q = w.cycle[c], w.cycle[e]
        apart(s, p, q, ε) && continue
        c′, e′ = c + 1, e == ncycle ? 1 : e + 1
        if cached
            w.npartners[c] += 1
            w.partners[w.npartners[c], c] = q
            w.npartners[e] += 1
            w.partners[w.npartners[e], e] = p
        end
        Δ1, Δraw = displace_coarse_slice_pair_stage1!(
            s, w.moved_cycle, c, c′, e, e′, p, q, e, open, cached, false, stride, Δ1, Δraw,
        )
        Δ1 == -Inf && return (-Inf, -Inf)
    end
    return (Δ1, Δraw)
end

# Evaluate the non-coarse links of pair `(c, p)` against partner `(b, cb, q)` (with slice-1
# successors `c′` and `cb′`) for `CoarseSliceScreen(stride)`, sliding `g = g′` (and `g_old`
# when uncached) across each contiguous non-coarse block `j_c + 1 : min(M, j_c + stride - 1)`
# and reusing stage-1 block endpoints from `w.bead_terms` when `reuse_beads` is true.
function displace_coarse_slice_pair_stage2!(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, q::Int, e::Int, open::Bool, cached::Bool, reuse_beads::Bool,
        stride::Int, Δrest::Float64,
    )
    w, M = s.work, s.M
    U = s.interaction
    checkbounds(w.moved_cycle, 1:s.dim, 1:M, c)
    checkbounds(w.moved_cycle, 1:s.dim, 1:M, c′)
    checkbounds(b, 1:s.dim, 1:M, cb)
    checkbounds(b, 1:s.dim, 1:M, cb′)
    checkbounds(s.r, 1:s.dim, 1:M, p)
    checkbounds(s.r, 1:s.dim, 1:M, q)
    e > 0 && checkbounds(w.cycle, e)
    reuse_beads && checkbounds(w.bead_terms, q, 1:M, c)
    # bounds: all particle/column/slice indices checked above; `pair_trial` and `s.pairs` follow the `System` shape invariant
    @inbounds if has_bead_terms(U)
        p′, q′ = s.next[p], s.next[q]
        for j_c in 1:stride:M
            b_start = j_c + 1
            b_end = min(M, j_c + stride - 1)
            b_start <= b_end || continue
            g = reuse_beads ? w.bead_terms[q, b_start, c] :
                bead_term_at(U, view(w.moved_cycle, :, b_start, c), view(b, :, b_start, cb), s.cell)
            g_old = cached ? 0.0 :
                bead_term_at(U, view(s.r, :, b_start, p), view(s.r, :, b_start, q), s.cell)
            for j in b_start:b_end
                j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
                g′ = if reuse_beads && j == b_end && (j < M || (c′ == c && cb′ == cb))
                    w.bead_terms[q, j′, c]
                else
                    bead_term_at(U, view(w.moved_cycle, :, j′, cj′), view(b, :, j′, cbj′), s.cell)
                end
                u = slice_bead_pair_action(s, g, g′, j)
                g = g′
                u_old = 0.0
                if !cached
                    pj′, qj′ = j < M ? (p, q) : (p′, q′)
                    g_old′ = bead_term_at(U, view(s.r, :, j′, pj′), view(s.r, :, j′, qj′), s.cell)
                    u_old = slice_bead_pair_action(s, g_old, g_old′, j)
                    g_old = g_old′
                end
                present = !open || (link_present(s, p, j) && link_present(s, q, j))
                if !present
                    clear_absent_pair_trial!(s, c, e, p, q, j, cached)
                    continue
                end
                Δrest = record_displace_stage2_link!(s, c, e, p, q, j, u, u_old, cached, Δrest)
                Δrest == -Inf && return -Inf
            end
        end
    else
        for j in 1:M
            is_coarse_slice(j, stride) && continue
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            if !present
                clear_absent_pair_trial!(s, c, e, p, q, j, cached)
                continue
            end
            j′, cj′, cbj′ = j < M ? (j + 1, c, cb) : (1, c′, cb′)
            u = pair_link(
                s, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                view(b, :, j, cb), view(b, :, j′, cbj′), j,
            )
            u_old = cached ? 0.0 : link_action(s, p, q, j)
            Δrest = record_displace_stage2_link!(s, c, e, p, q, j, u, u_old, cached, Δrest)
            Δrest == -Inf && return -Inf
        end
    end
    return Δrest
end

function displace_coarse_slice_stage2!(s::System, ncycle::Int, δ::Float64, step::Float64, stride::Int)
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    cached = pair_cached(s)
    cells_on = cells_active(s)
    jc = centre_slice(s)
    open = worm_open(s)
    ph = worm_head_predecessor(s)
    ε = shift_rounding(s, step, ncycle)
    reuse_beads = has_bead_terms(s.interaction) && !open && ncycle <= 2
    Δrest = 0.0
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `w.partners` holds the partners recorded in stage 1 when cached
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        c′ = c == ncycle ? 1 : c + 1
        if cached
            np = w.npartners[c]
            for k in 1:np
                q = w.partners[k, c]
                w.incycle[q] && continue
                q′ = s.next[q]
                Δrest = displace_coarse_slice_pair_stage2!(
                    s, s.r, c, c′, q, q′, p, q, 0, open, true, reuse_beads, stride, Δrest,
                )
                Δrest == -Inf && return -Inf
            end
        else
            use_cells = cells_on && p != ph
            moved_centre = view(w.moved_cycle, :, jc, c)
            if use_cells
                mark_displaced!(s, p, moved_centre, δ, ε)
                n_cand = w.nnear[]
            else
                n_cand = nparticles(s)
            end
            for k in 1:n_cand
                q = use_cells ? w.near[k] : k
                (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
                q′ = s.next[q]
                Δrest = displace_coarse_slice_pair_stage2!(
                    s, s.r, c, c′, q, q′, p, q, 0, open, false, reuse_beads, stride, Δrest,
                )
                Δrest == -Inf && return -Inf
            end
        end
    end
    # bounds: c < e ∈ 1:ncycle ≤ N
    @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
        p, q = w.cycle[c], w.cycle[e]
        apart(s, p, q, ε) && continue
        c′, e′ = c + 1, e == ncycle ? 1 : e + 1
        Δrest = displace_coarse_slice_pair_stage2!(
            s, w.moved_cycle, c, c′, e, e′, p, q, e, open, cached, false, stride, Δrest,
        )
        Δrest == -Inf && return -Inf
    end
    return Δrest
end

# Pair inner loop for `Displace` under `ShortRangeScreen`: slides `g_new`/`g_old` across
# consecutive slices for Ewald interactions so each interior bead is evaluated once.
@inline function displace_short_range_pair_stage1(
        s::System, b::AbstractArray{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int,
        p::Int, p′::Int, q::Int, q′::Int, open::Bool, rcut2::Float64, Δ1::Float64,
    )
    w, M, U = s.work, s.M, s.interaction
    if is_short_range_ewald(U)
        cell = s.cell
        g_new = short_range_ewald_bead_at(U, view(w.moved_cycle, :, 1, c), view(b, :, 1, cb), cell, rcut2)
        g_old = short_range_ewald_bead_at(U, view(s.r, :, 1, p), view(s.r, :, 1, q), cell, rcut2)
        for j in 1:M
            j′, cj′, cbj′, pj′, qj′ = j < M ? (j + 1, c, cb, p, q) : (1, c′, cb′, p′, q′)
            g_new′ = short_range_ewald_bead_at(U, view(w.moved_cycle, :, j′, cj′), view(b, :, j′, cbj′), cell, rcut2)
            g_old′ = short_range_ewald_bead_at(U, view(s.r, :, j′, pj′), view(s.r, :, j′, qj′), cell, rcut2)
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            if present
                u_new = short_range_ewald_bead_action(s, U, g_new, g_new′, j)
                u_new == -Inf && return -Inf
                u_old = short_range_ewald_bead_action(s, U, g_old, g_old′, j)
                Δ1 += u_new - u_old
            end
            g_new = g_new′
            g_old = g_old′
        end
    else
        for j in 1:M
            present = !open || (link_present(s, p, j) && link_present(s, q, j))
            present || continue
            j′, cj′, cbj′, pj′, qj′ = j < M ? (j + 1, c, cb, p, q) : (1, c′, cb′, p′, q′)
            u_new = short_range_pair_link(
                s, U, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j′, cj′),
                view(b, :, j, cb), view(b, :, j′, cbj′), j, rcut2,
            )
            u_new == -Inf && return -Inf
            u_old = short_range_pair_link(
                s, U, view(s.r, :, j, p), view(s.r, :, j′, pj′),
                view(s.r, :, j, q), view(s.r, :, j′, qj′), j, rcut2,
            )
            Δ1 += u_new - u_old
        end
    end
    return Δ1
end

# Stage-1 pair change for `Displace` under `ShortRangeScreen`.
function displace_short_range_stage1(s::System, ncycle::Int, δ::Float64, step::Float64, rcut::Float64)
    rcut2 = screen_rcut2(rcut)
    short_range_active(s.interaction, rcut2) || return 0.0
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    cells_on = cells_active(s)
    jc = centre_slice(s)
    open = worm_open(s)
    ph = worm_head_predecessor(s)
    ε = shift_rounding(s, step, ncycle)
    Δ1 = 0.0
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `w.near[1:n_cand]` and `1:N` lie in `1:capacity` under `System` shape invariant
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        c′ = c == ncycle ? 1 : c + 1
        p′ = s.next[p]
        use_cells = cells_on && p != ph
        moved_centre = view(w.moved_cycle, :, jc, c)
        if use_cells
            mark_displaced!(s, p, moved_centre, δ, ε)
            n_cand = w.nnear[]
        else
            n_cand = nparticles(s)
        end
        for k in 1:n_cand
            q = use_cells ? w.near[k] : k
            (w.incycle[q] || apart_displaced(s, p, moved_centre, q, ε)) && continue
            q′ = s.next[q]
            Δ1 = displace_short_range_pair_stage1(
                s, s.r, c, c′, q, q′, p, p′, q, q′, open, rcut2, Δ1,
            )
            Δ1 == -Inf && return -Inf
        end
    end
    # bounds: c < e ∈ 1:ncycle ≤ n under System shape invariant
    @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
        p, q = w.cycle[c], w.cycle[e]
        apart(s, p, q, ε) && continue
        c′, e′ = c + 1, e == ncycle ? 1 : e + 1
        p′, q′ = s.next[p], s.next[q]
        Δ1 = displace_short_range_pair_stage1(
            s, w.moved_cycle, c, c′, e, e′, p, p′, q, q′, open, rcut2, Δ1,
        )
        Δ1 == -Inf && return -Inf
    end
    return Δ1
end

# Pair inner loop for `Displace` under `CoarseInteractionScreen`.
@inline function displace_coarse_interaction_pair_stage1(
        s::System, U::AbstractInteraction, b::AbstractArray{Float64, 3},
        c::Int, c′::Int, cb::Int, cb′::Int, p::Int, p′::Int, q::Int, q′::Int,
        stride::Int, τ_c::Float64, Δ1::Float64,
    )
    w, M = s.work, s.M
    for j in 1:stride:M
        (coarse_link_present(s, p, j, stride) && coarse_link_present(s, q, j, stride)) || continue
        j_end = j + stride <= M ? j + stride : j + stride - M
        cj′, cbj′, pj′, qj′ = j + stride <= M ? (c, cb, p, q) : (c′, cb′, p′, q′)
        u_new = coarse_clamp(
            pair_link_of(
                s, U, view(w.moved_cycle, :, j, c), view(w.moved_cycle, :, j_end, cj′),
                view(b, :, j, cb), view(b, :, j_end, cbj′), j, τ_c,
            ),
        )
        u_old = coarse_clamp(
            pair_link_of(
                s, U, view(s.r, :, j, p), view(s.r, :, j_end, pj′),
                view(s.r, :, j, q), view(s.r, :, j_end, qj′), j, τ_c,
            ),
        )
        Δ1 += u_new - u_old
    end
    return Δ1
end

# Stage-1 pair change for `Displace` under `CoarseInteractionScreen`.
function displace_coarse_interaction_stage1(s::System, ncycle::Int, U::AbstractInteraction, stride::Int)
    interacting(U) || return 0.0
    w = s.work
    checkbounds(w.cycle, 1:ncycle)
    n = nparticles(s)
    τ_c = stride * s.τ
    Δ1 = 0.0
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `q ∈ 1:n ≤ capacity` under `System` shape invariant
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        c′ = c == ncycle ? 1 : c + 1
        p′ = s.next[p]
        for q in 1:n
            w.incycle[q] && continue
            q′ = s.next[q]
            Δ1 = displace_coarse_interaction_pair_stage1(
                s, U, s.r, c, c′, q, q′, p, p′, q, q′, stride, τ_c, Δ1,
            )
        end
    end
    # bounds: `checkbounds(w.cycle, 1:ncycle)` above; `c < e ∈ 1:ncycle` under `System` shape invariant
    @inbounds for c in 1:(ncycle - 1), e in (c + 1):ncycle
        p, q = w.cycle[c], w.cycle[e]
        c′, e′ = c + 1, e == ncycle ? 1 : e + 1
        p′, q′ = s.next[p], s.next[q]
        Δ1 = displace_coarse_interaction_pair_stage1(
            s, U, w.moved_cycle, c, c′, e, e′, p, p′, q, q′, stride, τ_c, Δ1,
        )
    end
    return Δ1
end

@inline displace_stage1!(s::System, ncycle::Int, δ::Float64, step::Float64, screen::CoarseSliceScreen) =
    interacting(s.interaction) ? displace_coarse_slice_stage1!(s, ncycle, δ, step, screen.stride) : (0.0, 0.0)
@inline displace_stage1!(s::System, ncycle::Int, δ::Float64, step::Float64, screen::ShortRangeScreen) =
    (displace_short_range_stage1(s, ncycle, δ, step, screen.rcut), 0.0)
@inline displace_stage1!(s::System, ncycle::Int, ::Float64, ::Float64, screen::CoarseInteractionScreen) =
    (displace_coarse_interaction_stage1(s, ncycle, screen.interaction, screen.stride), 0.0)

@inline displace_stage2!(s::System, ncycle::Int, δ::Float64, step::Float64, screen::CoarseSliceScreen) =
    interacting(s.interaction) ? displace_coarse_slice_stage2!(s, ncycle, δ, step, screen.stride) : 0.0
@inline displace_stage2!(s::System, ncycle::Int, δ::Float64, step::Float64, ::AbstractScreen) =
    displace_full_pairs!(s, ncycle, δ, step)

function propose!(da::DelayedAcceptance{D, C}, s::System, ctx::Solo) where {D <: Displace, C <: AbstractScreen}
    nparticles(s) >= 1 || return refused(ctx, s, DelayedData(CycleData(0), 0.0))
    step = da.move.step[]
    ncycle, Δ_ext = propose_displace_shift!(s, step)
    δ = sqrt(sum_abs2(s.work.shift))
    Δ_pair1, Δ_pair_raw = displace_stage1!(s, ncycle, δ, step, da.screen)
    Δ1 = Δ_ext + Δ_pair1
    if !metropolis(s.rng, Δ1)
        clear_cycle!(s.work, ncycle)
        return refused(ctx, s, DelayedData(CycleData(ncycle), Δ1))
    end
    Δ_force = force_change_shifted(s, ncycle)
    Δ_pair2 = displace_stage2!(s, ncycle, δ, step, da.screen)
    Δ_full = (Δ_pair_raw == -Inf || Δ_pair2 == -Inf) ? -Inf : (Δ_ext + Δ_force + Δ_pair_raw + Δ_pair2)
    return Plan(ctx, s, DelayedData(CycleData(ncycle), Δ1), Δ_full - Δ1)
end

# ---------------------------------------------------------------------------------------------
# Window-based moves (`Reshape`, `Permute`, `Swap`) with DelayedAcceptance

# Column index `2:m` in `bridge` if bead `(p, j)` is an interior bead of window `(p0, j0, m)`, else `0`.
# Because `1 <= m <= M - 1`, the slice offset uniquely identifies the candidate column in O(1).
@inline function window_interior_col(s::System, p0::Int, j0::Int, m::Int, p::Int, j::Int)
    off = j >= j0 ? j - j0 : j + s.M - j0
    (1 <= off <= m - 1) || return 0
    return p == (j >= j0 ? p0 : s.next[p0]) ? off + 1 : 0
end

# Whether fine link leaving `(p, j)` belongs to window `(p0, j0, m)` (O(1) membership).
@inline function window_link_contains(s::System, p0::Int, j0::Int, m::Int, p::Int, j::Int)
    off = j >= j0 ? j - j0 : j + s.M - j0
    return off < m && p == (j >= j0 ? p0 : s.next[p0])
end

# Stage-1 coarse-link delta for `Reshape(p0, j0, m)` under `CoarseInteractionScreen(U; stride >= 2)`.
function reshape_coarse_grid_stage1(s::System, p0::Int, j0::Int, m::Int, U::AbstractInteraction, stride::Int)
    n = nparticles(s)
    (interacting(U) && n >= 2) || return 0.0
    w, M = s.work, s.M
    τ_c = stride * s.τ
    # Since `stride` divides `M`, every untouched coarse link stays on one particle across its
    # first `stride - 1` steps, so only `{p0, s.next[p0]}` can touch an interior window bead.
    cands = sorted_unique2(p0, s.next[p0])
    Δ1 = 0.0
    for j_c in 1:stride:M
        nchg = 0
        for p in cands
            p == 0 && continue
            p_end, j_end = chain_bead(s, p, j_c + stride)
            if window_interior_col(s, p0, j0, m, p, j_c) != 0 ||
                    window_interior_col(s, p0, j0, m, p_end, j_end) != 0
                nchg += 1
                # bounds: nchg ≤ 2 ≤ n ≤ capacity, p ∈ 1:n ≤ capacity
                @inbounds begin
                    w.cycle[nchg] = p
                    w.incycle[p] = true
                end
            end
        end
        nchg == 0 && continue
        for a_idx in 1:nchg
            p = @inbounds w.cycle[a_idx] # bounds: a_idx ∈ 1:nchg ≤ n
            coarse_link_present(s, p, j_c, stride) || continue
            p_end, j_end = chain_bead(s, p, j_c + stride)
            cs = window_interior_col(s, p0, j0, m, p, j_c)
            ce = window_interior_col(s, p0, j0, m, p_end, j_end)
            copy_bridge_or_bead!(s, cs, j_c, p, 1, 1)
            copy_bridge_or_bead!(s, ce, j_end, p_end, 2, 1)
            a_new = view(w.moved_cycle, :, 1, 1)
            a′_new = view(w.moved_cycle, :, 2, 1)
            a_old = view(s.r, :, j_c, p)
            a′_old = view(s.r, :, j_end, p_end)
            for q in 1:n
                q == p && continue
                q_chg = @inbounds w.incycle[q] # bounds: q ∈ 1:n ≤ capacity
                (q_chg && q < p) && continue
                coarse_link_present(s, q, j_c, stride) || continue
                q_end, _ = chain_bead(s, q, j_c + stride)
                b_old = view(s.r, :, j_c, q)
                b′_old = view(s.r, :, j_end, q_end)
                if q_chg
                    qcs = window_interior_col(s, p0, j0, m, q, j_c)
                    qce = window_interior_col(s, p0, j0, m, q_end, j_end)
                    copy_bridge_or_bead!(s, qcs, j_c, q, 1, 2)
                    copy_bridge_or_bead!(s, qce, j_end, q_end, 2, 2)
                    b_new = view(w.moved_cycle, :, 1, 2)
                    b′_new = view(w.moved_cycle, :, 2, 2)
                    u_new = coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_new, b′_new, j_c, τ_c))
                else
                    u_new = coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_old, b′_old, j_c, τ_c))
                end
                u_old = coarse_clamp(pair_link_of(s, U, a_old, a′_old, b_old, b′_old, j_c, τ_c))
                Δ1 += u_new - u_old
            end
        end
        clear_cycle!(w, nchg)
    end
    return Δ1
end

# Shared single-window pair helpers (used by both `Reshape` and `Swap`).
@inline function fill_window_bead_terms!(
        s::System, window::AbstractMatrix{Float64}, j0::Int, m::Int, stride::Int, slot::Int, stage1::Bool,
    )
    has_bead_terms(s.interaction) || return nothing
    for col in 1:(m + 1)
        window_col_needed_stage1(j0, m, s.M, stride, col) == stage1 && bead_terms_col!(s, window, j0, col, slot)
    end
    return nothing
end

# Helper to check whether bead column `col` (1:(m + 1)) of a window starting at `j0` was filled
# in stage 1 of `CoarseSliceScreen(stride)`.
@inline function window_col_needed_stage1(j0::Int, m::Int, M::Int, stride::Int, col::Int)
    (col <= m && is_coarse_slice(mod1(j0 + col - 1, M), stride)) && return true
    (col >= 2 && is_coarse_slice(mod1(j0 + col - 2, M), stride)) && return true
    return false
end

# Fine-link stage-1 pair delta for a single window (`ShortRangeScreen` or `CoarseInteractionScreen(stride = 1)`).
# For `ShortRangeScreen`, populates `s.work.near` via `mark_near!` so stage 2 can reuse it.
function single_window_fine_screen_stage1!(
        s::System, p0::Int, j0::Int, m::Int,
        old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::AbstractScreen,
    )
    fine_screen_active(s, screen) || return 0.0
    w = s.work
    use_near = screen isa ShortRangeScreen
    if use_near
        mark_near!(s, view(old, :, 1), m, new, old)
        n_cand = w.nnear[]
    else
        n_cand = nparticles(s)
    end
    use_near && checkbounds(w.near, 1:n_cand)
    open = worm_open(s)
    Δ1 = 0.0
    for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        a_new, a′_new = view(new, :, i), view(new, :, i + 1)
        a_old, a′_old = view(old, :, i), view(old, :, i + 1)
        for k in 1:n_cand
            q = use_near ? (@inbounds w.near[k]) : k # bounds: checkbounds(w.near, 1:n_cand) above
            (q == p || (open && !link_present(s, q, j))) && continue
            q′, j′ = successor(s, q, j)
            b, b′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
            u_new = fine_screen_link(s, screen, a_new, a′_new, b, b′, j)
            u_new == -Inf && return -Inf
            u_old = fine_screen_link(s, screen, a_old, a′_old, b, b′, j)
            Δ1 += u_new - u_old
        end
    end
    return Δ1
end

function single_window_coarse_slice_stage1!(
        s::System, p0::Int, j0::Int, m::Int,
        old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, stride::Int,
    )
    interacting(s.interaction) || return (0.0, 0.0)
    mark_near!(s, view(old, :, 1), m, new, old)
    fill_window_bead_terms!(s, new, j0, m, stride, 1, true)
    Δ_pair1 = 0.0
    Δ_pair_raw = 0.0
    for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        is_coarse_slice(j, stride) || continue
        u_new_sum = pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1)
        u_new_sum == -Inf && return (-Inf, -Inf)
        du = u_new_sum - cached_pair_sum(s, p, j, 0)
        Δ_pair1 += coarse_slice_weight(j, s.M, stride) * du
        Δ_pair_raw += du
    end
    return (Δ_pair1, Δ_pair_raw)
end

function single_window_coarse_slice_stage2!(
        s::System, p0::Int, j0::Int, m::Int, new::AbstractMatrix{Float64}, stride::Int,
    )
    interacting(s.interaction) || return 0.0
    fill_window_bead_terms!(s, new, j0, m, stride, 1, false)
    Δ_pair_rest = 0.0
    for i in 1:m
        p, j = chain_bead(s, p0, j0 + i - 1)
        is_coarse_slice(j, stride) && continue
        u_new_sum = pair_sum_trial!(s, view(new, :, i), view(new, :, i + 1), j, p, 0, i, 1)
        u_new_sum == -Inf && return -Inf
        Δ_pair_rest += u_new_sum - cached_pair_sum(s, p, j, 0)
    end
    return Δ_pair_rest
end

@inline reshape_stage1!(
    s::System, p0::Int, j0::Int, m::Int,
    old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::CoarseSliceScreen,
) = single_window_coarse_slice_stage1!(s, p0, j0, m, old, new, screen.stride)

@inline reshape_stage1!(
    s::System, p0::Int, j0::Int, m::Int,
    old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::ShortRangeScreen,
) = (single_window_fine_screen_stage1!(s, p0, j0, m, old, new, screen), 0.0)

@inline function reshape_stage1!(
        s::System, p0::Int, j0::Int, m::Int,
        old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::CoarseInteractionScreen,
    )
    if screen.stride > 1
        return (reshape_coarse_grid_stage1(s, p0, j0, m, screen.interaction, screen.stride), 0.0)
    end
    return (single_window_fine_screen_stage1!(s, p0, j0, m, old, new, screen), 0.0)
end

@inline single_window_stage2!(
    s::System, p0::Int, j0::Int, m::Int, screen::CoarseSliceScreen,
) = single_window_coarse_slice_stage2!(s, p0, j0, m, s.work.bridge_a, screen.stride)

@inline single_window_stage2!(
    s::System, p0::Int, j0::Int, m::Int, screen::ShortRangeScreen,
) = single_window_full_pairs!(s, p0, j0, m, !fine_screen_active(s, screen))

@inline single_window_stage2!(
    s::System, p0::Int, j0::Int, m::Int, ::CoarseInteractionScreen,
) = single_window_full_pairs!(s, p0, j0, m)

function propose!(da::DelayedAcceptance{R, C}, s::System, ctx::Solo) where {R <: Reshape, C <: AbstractScreen}
    ok, data, Δ_ext = propose_reshape_setup!(da.move, s)
    ok || return refused(ctx, s, DelayedData(data, 0.0))
    (; p0, j0, m) = data
    w, screen = s.work, da.screen
    Δ_pair1, Δ_pair_raw = reshape_stage1!(s, p0, j0, m, w.old_a, w.bridge_a, screen)
    Δ1 = Δ_ext + Δ_pair1
    metropolis(s.rng, Δ1) || return refused(ctx, s, DelayedData(data, Δ1))
    Δ_force = force_change_placed(s, w.bridge_a, p0, j0, 2:m)
    Δ_pair2 = single_window_stage2!(s, p0, j0, m, screen)
    Δ_full = (Δ_pair_raw == -Inf || Δ_pair2 == -Inf) ? -Inf : (Δ_ext + Δ_force + Δ_pair_raw + Δ_pair2)
    return Plan(ctx, s, DelayedData(data, Δ1), Δ_full - Δ1)
end

# ---------------------------------------------------------------------------------------------
# Permute with DelayedAcceptance

# Trace one fine link in the post-Permute worldline topology: returns `(next_p, next_j, touched)`.
@inline function permute_step_link(s::System, n1::Int, n2::Int, j0::Int, m::Int, p::Int, j::Int)
    off = j >= j0 ? j - j0 : j + s.M - j0
    if off < m
        i = off + 1
        pa = j >= j0 ? n1 : s.next[n1]
        if p == pa
            np, nj = i < m ? chain_bead(s, n1, j0 + i) : chain_bead(s, n2, j0 + m)
            return (np, nj, true)
        end
        pb = j >= j0 ? n2 : s.next[n2]
        if p == pb
            np, nj = i < m ? chain_bead(s, n2, j0 + i) : chain_bead(s, n1, j0 + m)
            return (np, nj, true)
        end
    end
    np, nj = successor(s, p, j)
    return (np, nj, false)
end

# Copy post-Permute position of bead `(p, j)` into `w.moved_cycle[:, j_slot, p_slot]`.
@inline function copy_permute_bead!(s::System, n1::Int, n2::Int, j0::Int, m::Int, p::Int, j::Int, j_slot::Int, p_slot::Int)
    w = s.work
    ca = window_interior_col(s, n1, j0, m, p, j)
    if ca != 0
        copy_bead_to_slot!(w.moved_cycle, j_slot, p_slot, w.bridge_a, ca, s.dim)
        return nothing
    end
    cb = window_interior_col(s, n2, j0, m, p, j)
    if cb != 0
        copy_bead_to_slot!(w.moved_cycle, j_slot, p_slot, w.bridge_b, cb, s.dim)
        return nothing
    end
    copy_bead_to_slot!(w.moved_cycle, j_slot, p_slot, s.r, j, p, s.dim)
    return nothing
end

# Trace `stride` steps from `(p, j_c)` in the post-Permute topology: returns `(p_end, j_end, changed)`.
@inline function trace_permute_coarse(s::System, n1::Int, n2::Int, j0::Int, m::Int, p::Int, j_c::Int, stride::Int)
    cp, cj = p, j_c
    changed = false
    for _ in 1:stride
        cp, cj, touched = permute_step_link(s, n1, n2, j0, m, cp, cj)
        changed |= touched
    end
    return (cp, cj, changed)
end

function permute_coarse_grid_stage1(s::System, n1::Int, n2::Int, j0::Int, m::Int, U::AbstractInteraction, stride::Int)
    n = nparticles(s)
    (interacting(U) && n >= 2) || return 0.0
    w, M = s.work, s.M
    τ_c = stride * s.τ
    # Only `{n1, s.next[n1], n2, s.next[n2]}` can enter either window during `stride` steps from `j_c`.
    cands = sorted_unique4(n1, s.next[n1], n2, s.next[n2])
    Δ1 = 0.0
    for j_c in 1:stride:M
        nchg = 0
        for p in cands
            p == 0 && continue
            _, _, changed = trace_permute_coarse(s, n1, n2, j0, m, p, j_c, stride)
            if changed
                nchg += 1
                # bounds: nchg ≤ 4 ≤ n ≤ capacity (unique particles in 1:n), p ∈ 1:n ≤ capacity
                @inbounds begin
                    w.cycle[nchg] = p
                    w.incycle[p] = true
                end
            end
        end
        nchg == 0 && continue
        for a_idx in 1:nchg
            p = @inbounds w.cycle[a_idx] # bounds: a_idx ∈ 1:nchg ≤ n
            p_end_old, j_end = chain_bead(s, p, j_c + stride)
            p_end_new, j_end_new, _ = trace_permute_coarse(s, n1, n2, j0, m, p, j_c, stride)
            copy_permute_bead!(s, n1, n2, j0, m, p, j_c, 1, 1)
            copy_permute_bead!(s, n1, n2, j0, m, p_end_new, j_end_new, 2, 1)
            a_new = view(w.moved_cycle, :, 1, 1)
            a′_new = view(w.moved_cycle, :, 2, 1)
            a_old = view(s.r, :, j_c, p)
            a′_old = view(s.r, :, j_end, p_end_old)
            for q in 1:n
                q == p && continue
                q_chg = @inbounds w.incycle[q] # bounds: q ∈ 1:n ≤ capacity
                (q_chg && q < p) && continue
                q_end_old, _ = chain_bead(s, q, j_c + stride)
                b_old = view(s.r, :, j_c, q)
                b′_old = view(s.r, :, j_end, q_end_old)
                if q_chg
                    q_end_new, qj_end_new, _ = trace_permute_coarse(s, n1, n2, j0, m, q, j_c, stride)
                    copy_permute_bead!(s, n1, n2, j0, m, q, j_c, 1, 2)
                    copy_permute_bead!(s, n1, n2, j0, m, q_end_new, qj_end_new, 2, 2)
                    b_new = view(w.moved_cycle, :, 1, 2)
                    b′_new = view(w.moved_cycle, :, 2, 2)
                    u_new = coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_new, b′_new, j_c, τ_c))
                else
                    u_new = coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_old, b′_old, j_c, τ_c))
                end
                u_old = coarse_clamp(pair_link_of(s, U, a_old, a′_old, b_old, b′_old, j_c, τ_c))
                Δ1 += u_new - u_old
            end
        end
        clear_cycle!(w, nchg)
    end
    return Δ1
end

# Fine-link stage-1 pair delta for `Permute` (`ShortRangeScreen` or `CoarseInteractionScreen(stride = 1)`).
# For `ShortRangeScreen`, populates `s.work.near` via `mark_near!` so stage 2 can reuse it.
function permute_fine_screen_stage1!(
        s::System, n1::Int, n2::Int, j0::Int, m::Int,
        oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
        oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64},
        screen::AbstractScreen,
    )
    fine_screen_active(s, screen) || return 0.0
    w = s.work
    use_near = screen isa ShortRangeScreen
    if use_near
        mark_near!(s, view(oldA, :, 1), m, newA, oldA, newB, oldB)
        n_cand = w.nnear[]
    else
        n_cand = nparticles(s)
    end
    use_near && checkbounds(w.near, 1:n_cand)
    Δ1 = 0.0
    for i in 1:m
        pa, j = chain_bead(s, n1, j0 + i - 1)
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        a_new, a′_new = view(newA, :, i), view(newA, :, i + 1)
        b_new, b′_new = view(newB, :, i), view(newB, :, i + 1)
        a_old, a′_old = view(oldA, :, i), view(oldA, :, i + 1)
        b_old, b′_old = view(oldB, :, i), view(oldB, :, i + 1)
        um_new = fine_screen_link(s, screen, a_new, a′_new, b_new, b′_new, j)
        um_new == -Inf && return -Inf
        um_old = fine_screen_link(s, screen, a_old, a′_old, b_old, b′_old, j)
        Δ1 += um_new - um_old
        for k in 1:n_cand
            q = use_near ? (@inbounds w.near[k]) : k # bounds: checkbounds(w.near, 1:n_cand) above
            (q == pa || q == pb) && continue
            q′, j′ = successor(s, q, j)
            c, c′ = view(s.r, :, j, q), view(s.r, :, j′, q′)
            ua_new = fine_screen_link(s, screen, a_new, a′_new, c, c′, j)
            ua_new == -Inf && return -Inf
            ub_new = fine_screen_link(s, screen, b_new, b′_new, c, c′, j)
            ub_new == -Inf && return -Inf
            ua_old = fine_screen_link(s, screen, a_old, a′_old, c, c′, j)
            ub_old = fine_screen_link(s, screen, b_old, b′_old, c, c′, j)
            Δ1 += (ua_new - ua_old) + (ub_new - ub_old)
        end
    end
    return Δ1
end

function permute_coarse_slice_stage1!(
        s::System, n1::Int, n2::Int, j0::Int, m::Int,
        oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
        oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, stride::Int,
    )
    interacting(s.interaction) || return (0.0, 0.0)
    mark_near!(s, view(oldA, :, 1), m, newA, oldA, newB, oldB)
    fill_window_bead_terms!(s, newA, j0, m, stride, 1, true)
    fill_window_bead_terms!(s, newB, j0, m, stride, 2, true)
    Δ_pair1 = 0.0
    Δ_pair_raw = 0.0
    for i in 1:m
        pa, j = chain_bead(s, n1, j0 + i - 1)
        is_coarse_slice(j, stride) || continue
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        du = permute_link_pair_delta!(s, newA, newB, pa, pb, j, i)
        du == -Inf && return (-Inf, -Inf)
        Δ_pair1 += coarse_slice_weight(j, s.M, stride) * du
        Δ_pair_raw += du
    end
    return (Δ_pair1, Δ_pair_raw)
end

function permute_coarse_slice_stage2!(
        s::System, n1::Int, n2::Int, j0::Int, m::Int,
        newA::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, stride::Int,
    )
    interacting(s.interaction) || return 0.0
    fill_window_bead_terms!(s, newA, j0, m, stride, 1, false)
    fill_window_bead_terms!(s, newB, j0, m, stride, 2, false)
    Δ_pair_rest = 0.0
    for i in 1:m
        pa, j = chain_bead(s, n1, j0 + i - 1)
        is_coarse_slice(j, stride) && continue
        pb, _ = chain_bead(s, n2, j0 + i - 1)
        du = permute_link_pair_delta!(s, newA, newB, pa, pb, j, i)
        du == -Inf && return -Inf
        Δ_pair_rest += du
    end
    return Δ_pair_rest
end

@inline permute_stage1!(
    s::System, n1::Int, n2::Int, j0::Int, m::Int,
    oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
    oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, screen::CoarseSliceScreen,
) = permute_coarse_slice_stage1!(s, n1, n2, j0, m, oldA, newA, oldB, newB, screen.stride)

@inline permute_stage1!(
    s::System, n1::Int, n2::Int, j0::Int, m::Int,
    oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
    oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, screen::ShortRangeScreen,
) = (permute_fine_screen_stage1!(s, n1, n2, j0, m, oldA, newA, oldB, newB, screen), 0.0)

@inline function permute_stage1!(
        s::System, n1::Int, n2::Int, j0::Int, m::Int,
        oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
        oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, screen::CoarseInteractionScreen,
    )
    if screen.stride > 1
        return (permute_coarse_grid_stage1(s, n1, n2, j0, m, screen.interaction, screen.stride), 0.0)
    end
    return (permute_fine_screen_stage1!(s, n1, n2, j0, m, oldA, newA, oldB, newB, screen), 0.0)
end

@inline permute_stage2!(
    s::System, n1::Int, n2::Int, j0::Int, m::Int,
    ::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
    ::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, screen::CoarseSliceScreen,
) = permute_coarse_slice_stage2!(s, n1, n2, j0, m, newA, newB, screen.stride)

@inline permute_stage2!(
    s::System, n1::Int, n2::Int, j0::Int, m::Int,
    oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
    oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, screen::ShortRangeScreen,
) = permute_full_pairs!(s, n1, n2, j0, m, oldA, newA, oldB, newB, 0.0, !fine_screen_active(s, screen))

@inline permute_stage2!(
    s::System, n1::Int, n2::Int, j0::Int, m::Int,
    oldA::AbstractMatrix{Float64}, newA::AbstractMatrix{Float64},
    oldB::AbstractMatrix{Float64}, newB::AbstractMatrix{Float64}, ::CoarseInteractionScreen,
) = permute_full_pairs!(s, n1, n2, j0, m, oldA, newA, oldB, newB)

function propose!(da::DelayedAcceptance{P, C}, s::System, ctx::Solo) where {P <: Permute, C <: AbstractScreen}
    ok, data, Δ_base = propose_permute_setup!(da.move, s)
    ok || return refused(ctx, s, DelayedData(data, 0.0))
    (; n1, n2, j0, m) = data
    w, screen = s.work, da.screen
    Δ_pair1, Δ_pair_raw = permute_stage1!(s, n1, n2, j0, m, w.old_a, w.bridge_a, w.old_b, w.bridge_b, screen)
    Δ1 = Δ_base + Δ_pair1
    metropolis(s.rng, Δ1) || return refused(ctx, s, DelayedData(data, Δ1))
    Δ_force = force_change_placed(s, w.bridge_a, n1, w.bridge_b, n2, j0, 2:m)
    Δ_pair2 = permute_stage2!(s, n1, n2, j0, m, w.old_a, w.bridge_a, w.old_b, w.bridge_b, screen)
    Δ_full = (Δ_pair_raw == -Inf || Δ_pair2 == -Inf) ? -Inf : (Δ_base + Δ_force + Δ_pair_raw + Δ_pair2)
    return Plan(ctx, s, DelayedData(data, Δ1), Δ_full - Δ1)
end

# ---------------------------------------------------------------------------------------------
# Swap with DelayedAcceptance

# In `Swap(p_head, d_partner, j_head, m)`, physically the only change to the set of present
# links is removing the `m` fine links of `d_partner` from `j_head` to `j_head + m` and adding
# the `m` bridge links `bridge_a` from `(p_head, j_head)` to `chain_bead(s, d_partner, j_head + m)`.
# Trace `stride` steps along the post-Swap present worldlines starting from `(p, j_c)`:
# returns `(present::Bool, touched::Bool, p_end::Int, j_end::Int, col_start::Int, col_end::Int)`
# where `col_start`/`col_end` ∈ 2:m if the start/end bead sits on an interior bead of `bridge_a`, else 0.
function trace_swap_new_coarse(s::System, p_head::Int, d_partner::Int, j_head::Int, m::Int, p::Int, j_c::Int, stride::Int)
    # Check if `(p, j_c)` is an interior bead of the new bridge (replacing `d_partner`'s window).
    col_start = window_interior_col(s, d_partner, j_head, m, p, j_c)
    # State is either on the new bridge (`bridge_i ∈ 1:m`, meaning `bridge_a[:, bridge_i]`)
    # or on an existing stored bead `(cp, cj)` (`bridge_i == 0`).
    bridge_i = col_start
    cp, cj = p, j_c
    touched = col_start != 0
    for _ in 1:stride
        if bridge_i != 0
            # Step forward along `bridge_a`.
            if bridge_i < m
                bridge_i += 1
            else
                cp, cj = chain_bead(s, d_partner, j_head + m)
                bridge_i = 0
            end
        elseif cp == p_head && cj == j_head
            # Enter the new bridge from the old head.
            touched = true
            if m == 1
                cp, cj = chain_bead(s, d_partner, j_head + m)
            else
                bridge_i = 2
            end
        elseif cp == d_partner && cj == j_head
            # New worm head: link is absent.
            return (false, true, 0, 0, 0, 0)
        else
            link_present(s, cp, cj) || return (false, touched, 0, 0, 0, 0)
            cp, cj = successor(s, cp, cj)
        end
    end
    return (true, touched, cp, cj, col_start, bridge_i)
end

# Check whether an old coarse link starting at `(p, j_c)` touches `d_partner`'s window `[j_head, j_head + m - 1]`.
@inline function old_coarse_touches_window(s::System, d_partner::Int, j_head::Int, m::Int, p::Int, j_c::Int, stride::Int)
    cp, cj = p, j_c
    for _ in 1:stride
        window_link_contains(s, d_partner, j_head, m, cp, cj) && return true
        link_present(s, cp, cj) || return false
        cp, cj = successor(s, cp, cj)
    end
    return false
end

function swap_coarse_grid_stage1(s::System, p_head::Int, d_partner::Int, j_head::Int, m::Int, U::AbstractInteraction, stride::Int)
    n = nparticles(s)
    (interacting(U) && n >= 2) || return 0.0
    w, M = s.work, s.M
    τ_c = stride * s.τ
    # Only `{p_head, d_partner, s.next[d_partner]}` can touch `d_partner`'s window or enter `bridge_a`.
    cands = sorted_unique3(p_head, d_partner, s.next[d_partner])
    Δ1 = 0.0
    for j_c in 1:stride:M
        nchg = 0
        for p in cands
            p == 0 && continue
            old_t = old_coarse_touches_window(s, d_partner, j_head, m, p, j_c, stride)
            _, new_t, _, _, _, _ = trace_swap_new_coarse(s, p_head, d_partner, j_head, m, p, j_c, stride)
            if old_t || new_t
                nchg += 1
                # bounds: nchg ≤ 3 ≤ n ≤ capacity (unique particles in 1:n), p ∈ 1:n ≤ capacity
                @inbounds begin
                    w.cycle[nchg] = p
                    w.incycle[p] = true
                end
            end
        end
        nchg == 0 && continue
        for a_idx in 1:nchg
            p = @inbounds w.cycle[a_idx] # bounds: a_idx ∈ 1:nchg ≤ n
            old_pres_p = coarse_link_present(s, p, j_c, stride)
            new_pres_p, _, p_end_new, j_end_new, cs_p, ce_p =
                trace_swap_new_coarse(s, p_head, d_partner, j_head, m, p, j_c, stride)
            p_end_old, j_end_old = chain_bead(s, p, j_c + stride)
            a_old = view(s.r, :, j_c, p)
            a′_old = view(s.r, :, j_end_old, p_end_old)
            if new_pres_p
                copy_bridge_or_bead!(s, cs_p, j_c, p, 1, 1)
                copy_bridge_or_bead!(s, ce_p, j_end_new, p_end_new, 2, 1)
            end
            a_new = view(w.moved_cycle, :, 1, 1)
            a′_new = view(w.moved_cycle, :, 2, 1)
            for q in 1:n
                q == p && continue
                q_chg = @inbounds w.incycle[q] # bounds: q ∈ 1:n ≤ capacity
                (q_chg && q < p) && continue
                old_pres_q = coarse_link_present(s, q, j_c, stride)
                q_end_old, _ = chain_bead(s, q, j_c + stride)
                b_old = view(s.r, :, j_c, q)
                b′_old = view(s.r, :, j_end_old, q_end_old)
                if q_chg
                    new_pres_q, _, q_end_new, qj_end_new, cs_q, ce_q =
                        trace_swap_new_coarse(s, p_head, d_partner, j_head, m, q, j_c, stride)
                    if new_pres_p && new_pres_q
                        copy_bridge_or_bead!(s, cs_q, j_c, q, 1, 2)
                        copy_bridge_or_bead!(s, ce_q, qj_end_new, q_end_new, 2, 2)
                        b_new = view(w.moved_cycle, :, 1, 2)
                        b′_new = view(w.moved_cycle, :, 2, 2)
                        Δ1 += coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_new, b′_new, j_c, τ_c))
                    end
                    if old_pres_p && old_pres_q
                        Δ1 -= coarse_clamp(pair_link_of(s, U, a_old, a′_old, b_old, b′_old, j_c, τ_c))
                    end
                else
                    old_pres_q || continue
                    if new_pres_p
                        Δ1 += coarse_clamp(pair_link_of(s, U, a_new, a′_new, b_old, b′_old, j_c, τ_c))
                    end
                    if old_pres_p
                        Δ1 -= coarse_clamp(pair_link_of(s, U, a_old, a′_old, b_old, b′_old, j_c, τ_c))
                    end
                end
            end
        end
        clear_cycle!(w, nchg)
    end
    return Δ1
end

@inline swap_stage1!(
    s::System, ::Int, d::Int, j::Int, m::Int,
    old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::CoarseSliceScreen,
) = single_window_coarse_slice_stage1!(s, d, j, m, old, new, screen.stride)

@inline swap_stage1!(
    s::System, ::Int, d::Int, j::Int, m::Int,
    old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::ShortRangeScreen,
) = (single_window_fine_screen_stage1!(s, d, j, m, old, new, screen), 0.0)

@inline function swap_stage1!(
        s::System, p::Int, d::Int, j::Int, m::Int,
        old::AbstractMatrix{Float64}, new::AbstractMatrix{Float64}, screen::CoarseInteractionScreen,
    )
    if screen.stride > 1
        return (swap_coarse_grid_stage1(s, p, d, j, m, screen.interaction, screen.stride), 0.0)
    end
    return (single_window_fine_screen_stage1!(s, d, j, m, old, new, screen), 0.0)
end

function propose!(da::DelayedAcceptance{SW, C}, s::System, ctx::Solo) where {SW <: Swap, C <: AbstractScreen}
    ok, data, Δ_base = propose_swap_setup!(da.move, s)
    ok || return refused(ctx, s, DelayedData(data, 0.0))
    (; p, d, j, m) = data
    w, screen = s.work, da.screen
    Δ_pair1, Δ_pair_raw = swap_stage1!(s, p, d, j, m, w.old_a, w.bridge_a, screen)
    Δ1 = Δ_base + Δ_pair1
    metropolis(s.rng, Δ1) || return refused(ctx, s, DelayedData(data, Δ1))
    Δ_force = force_change_placed(s, w.bridge_a, d, j, 2:m)
    Δ_pair2 = single_window_stage2!(s, d, j, m, screen)
    Δ_full = (Δ_pair_raw == -Inf || Δ_pair2 == -Inf) ? -Inf : (Δ_base + Δ_force + Δ_pair_raw + Δ_pair2)
    return Plan(ctx, s, DelayedData(data, Δ1), Δ_full - Δ1)
end

# ---------------------------------------------------------------------------------------------
# Move protocol wiring: `commit!`, `release!`, `attempt!`, `log_proposal_ratio`

@inline function commit!(da::DelayedAcceptance, s::System, plan::Plan{DelayedData{D}}) where {D}
    return commit!(da.move, s, Plan(true, plan.logratio, plan.data.base, plan.stamp))
end

@inline function release!(da::DelayedAcceptance, s::System, plan::Plan{DelayedData{D}}) where {D}
    return release!(da.move, s, Plan(true, plan.logratio, plan.data.base, plan.stamp))
end

@inline function attempt!(da::DelayedAcceptance, s::System, ctx::Solo)
    plan = propose!(da, s, ctx)
    record!(da.stage1_stats, plan.possible)
    plan.possible || return false
    accepted = metropolis(s.rng, plan.logratio)
    record!(da.stage2_stats, accepted)
    accepted ? accept_staged!(da, s, plan) : reject_staged!(da, s, plan)
    return accepted
end

# Effective stage-2 log proposal ratio:
# ln[q*(x′ → x) / q*(x → x′)] = ln[q(x′ → x) / q(x → x′)] + ln[α_1(x′ → x) / α_1(x → x′)]
#                             = log_proposal_ratio(move) - Δ_1(x → x′).
function log_proposal_ratio(da::DelayedAcceptance, s::System, plan::Plan{DelayedData{D}}) where {D}
    base_plan = Plan(true, plan.logratio + plan.data.logratio1, plan.data.base, plan.stamp)
    return log_proposal_ratio(da.move, s, base_plan) - plan.data.logratio1
end

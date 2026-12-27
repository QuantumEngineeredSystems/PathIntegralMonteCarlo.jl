# Rejection-free lifted Event-Chain Monte Carlo worldline move (Michel, Kapfer & Krauth,
# J. Chem. Phys. 140, 054116 (2014); Krauth, Front. Phys. 9, 663457 (2021); ADR 0108;
# docs/derivations.md §27).

"""
    EventChainDisplace(chain_length; weight = 1)

Rejection-free lifted event-chain displacement of closed permutation cycles in a
translation-invariant bulk fluid (`NoPotential()`, `Primitive()` action, `Sector.Z`).
In [`GrandCanonical`](@ref) or worm-algorithm runs it acts whenever the system is in
`Sector.Z` and is skipped in `Sector.G`, composing cleanly with [`OpenClose`](@ref),
[`AdvanceRecede`](@ref) and [`Swap`](@ref) while preserving exact stationarity.

At each step a permutation cycle C is chosen uniformly among the N_c cycles of the current
permutation (so the lifted stationary distribution is uniform over cycles, π(R, P)/N_c),
together with a uniformly random axis α ∈ {1, …, dim} and direction σ ∈ {-1, +1}. The
active cycle moves rigidly along σ e_α so that all kinetic spring terms and intra-cycle
pair separations stay invariant. Every inter-cycle pair factor (p ∈ C, q ∉ C) proposes an
independent factorised Metropolis event distance from rate λ(s) = max(0, ∂_s E_{pq}(s)).
The active cycle advances to the earliest event s* ≤ ℓ_rem; if an event occurs before the
remaining chain length ℓ_rem is exhausted, lifting transfers to the cycle containing the
colliding partner q, and the chain continues along the same direction σ e_α until the total
displacement reaches `chain_length`.

Global balance holds identically without discretization error (`docs/derivations.md` §27):
analytically monotone / quadratic pair potentials use exact inversion, and tabulated pair
propagators use exact hard-core collision bounds, exact boundary-jump accounting, and
Lewis-Shedler thinning with rigorous local derivative bounds. When `CellList` is active,
partner search traverses cell slabs along σ e_α with early termination. The budgets of a pair
are keyed by the pair (ADR 0153), so the chain is the same whichever path the partner search
takes (cells or scan), bit for bit. The lanes of a kernel draw the same budgets and find the same
partner, but evaluate `exp` and `log` with the library of the device, so a kernel chain follows
the host chain to rounding and parts from it over tens of steps.
"""
struct EventChainDisplace{S <: MoveStats} <: AbstractMove
    chain_length::Float64
    weight::Float64
    stats::S
end

function EventChainDisplace(chain_length::Real; weight::Real = 1.0)
    0 < chain_length < Inf || throw(ArgumentError("chain_length must be positive and finite, got $chain_length"))
    return EventChainDisplace(Float64(chain_length), selection_weight(weight), MoveStats())
end

move_size(m::EventChainDisplace) = m.chain_length
is_applicable(::EventChainDisplace, sector::Sector.T) = sector == Sector.Z
tune!(::EventChainDisplace, ::System) = nothing

# Per-move context of `pair_event_distance`, `(rmin, v_cut)`: the radial minimum and the cutoff value of the primitive
# action of `AzizPotential` (also behind a `ScaledInteraction`), `(0.0, 0.0)` for every other interaction.
@inline ec_context(::AbstractInteraction) = (0.0, 0.0)
@inline function ec_context(U::PrimitivePairInteraction{AzizPotential})
    rmin = aziz_rmin(U)
    v_cut = U.cutoff == CutoffMode.Hard ? pair_potential(U.potential, U.rmax) : 0.0
    return (rmin, v_cut)
end
@inline ec_context(U::ScaledInteraction) = ec_context(U.interaction)
@inline ec_context(S::InteractionSum) = map(ec_context, S.terms)

# Interactions with exact event-rate implementations for EventChainDisplace.
event_chain_supported(::AbstractInteraction) = false
event_chain_supported(::NoInteraction) = true
event_chain_supported(::HarmonicInteraction) = true
event_chain_supported(::HardRodInteraction) = true
event_chain_supported(::PrimitivePairInteraction{AzizPotential}) = true
event_chain_supported(::PairPotentialPropagator) = true
event_chain_supported(::ContactPropagator) = true
event_chain_supported(U::ScaledInteraction) = event_chain_supported(U.interaction)
event_chain_supported(S::InteractionSum) = term_all(event_chain_supported, S.terms)

function check_move(::EventChainDisplace, f::SystemFacts)
    f.no_potential || throw(
        ArgumentError("EventChainDisplace requires NoPotential (translation-invariant bulk system), got $(f.potential_type)"),
    )
    f.primitive || throw(
        ArgumentError("EventChainDisplace requires Primitive() action, got $(f.action_type)"),
    )
    f.event_chain || throw(
        ArgumentError("EventChainDisplace does not support interaction $(f.interaction_type)"),
    )
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Helper primitives (zero allocations, no @fastmath)

# An Exp(1) budget from the next word of the stream `st`, and the stream after it.
@inline function exp_budget(st::SplitMixStream)
    w, st = draw_word(st)
    return keyed_exponential(w), st
end

# The budgets of the event chain are keyed by candidate (docs/derivations.md §27, ADR 0153). Every event segment
# draws one 64-bit key from the generator of the system. Each level below takes draw i of the SplitMix64 stream of
# the seed above it, mix64(seed + γ i), as a seed of its own, so every index is a small consecutive integer and
# no two streams differ by a structured offset: term t of a sum takes draw t of the key, the pair (p, q) draw q of
# draw p of that, a link j whose event is an exact inversion takes draw j of the pair as its single budget, and
# the draws of link j and periodic image `image` (0 or 1) of a table are the stream of the seed at draw
# 2(j - 1) + image + 1 of the pair. The event of a pair is then a function of the key and the pair alone, not of
# the candidates visited before it, so the slab walk with its shrinking horizon and the scan find the same first
# event (the lanes of a kernel too, to the rounding of the device's `exp` and `log`); the draws are taken only
# where a link can have an event.
struct EventKey
    key::UInt64
end

# Draw i ≥ 1 of the SplitMix64 stream of `seed`, a seed in its own right.
@inline splitmix_draw(seed::UInt64, i::Integer) = mix64(seed + SPLITMIX_GAMMA * UInt64(i))

# The key of term `t` of a sum.
@inline term_key(k::EventKey, t::Int) = EventKey(splitmix_draw(k.key, t))

# The seed of the draws of the pair (p, q).
@inline pair_seed(k::EventKey, p::Int, q::Int) = splitmix_draw(splitmix_draw(k.key, p), q)

# The stream of the draws on link `j` and periodic image `image` of the pair of seed `seed`.
@inline link_stream(seed::UInt64, j::Int, image::Int) = SplitMixStream(splitmix_draw(seed, 2 * (j - 1) + image + 1), UInt64(0))

# The single budget of link `j` of the pair of seed `seed`, for a link whose event is an exact inversion.
@inline link_budget(seed::UInt64, j::Int) = keyed_exponential(splitmix_draw(seed, j))

# Random integer in 1:n drawn from `uniform(rng)` (trim-safe and GPU-compatible).
@inline function ec_rand_int(rng, n::Int)
    k = floor(Int, uniform(rng) * n) + 1
    return ifelse(k > n, n, k)
end

# Squared transverse separation between two beads (all axes except α) and signed longitudinal
# separation x0 = dir * min_image(a[α] - b[α], L) so that moving `a` by `dir * s` increases
# x(s) = wrap(x0 + s, L) linearly with +s.
@inline function ray_coords(
        r::AbstractArray{Float64, 3}, j::Int, p::Int, q::Int, α::Int, dir::Float64, L::Float64, invL::Float64, dim::Int,
    )
    rperp2 = 0.0
    x0 = 0.0
    @inbounds for d in 1:dim # bounds: dim == size(r, 1), j ∈ 1:M, p, q ∈ 1:N
        dx = min_image_inv(r[d, j, p] - r[d, j, q], L, invL)
        if d == α
            x0 = dir * dx
        else
            rperp2 += dx * dx
        end
    end
    return x0, rperp2
end

# Transverse distance between the centre beads of worldlines p and q (all axes except α).
@inline function centre_transverse_distance(s::System, p::Int, q::Int, α::Int, jc::Int, invL::Float64)
    L = s.L
    rperp2 = 0.0
    @inbounds for d in 1:s.dim # bounds: s.dim == size(s.r, 1), jc ∈ 1:M, p, q ∈ 1:N
        d == α && continue
        dx = min_image_inv(s.r[d, jc, p] - s.r[d, jc, q], L, invL)
        rperp2 += dx * dx
    end
    return sqrt(rperp2)
end

# Whether a link (or bead) of particle p and particle q can never come within `interaction_range`
# along the ray e_α. Only called when `pruned(s)` is true.
@inline function transverse_apart(s::System, p::Int, q::Int, α::Int, jc::Int, invL::Float64)
    gap = centre_transverse_distance(s, p, q, α, jc, invL) - s.radius[p] - s.radius[q]
    return beyond_range(s, gap)
end

# ---------------------------------------------------------------------------------------------
# Exact event solvers by interaction type

"""
    pair_event_distance(U, sys, p, q, α, dir, s_max, key::UInt64, scale) -> Float64

Displacement `d` along the axis `α` in direction `dir` (`±1.0`) at which the first event between the
worldlines of `p` and `q` occurs when `p` is moved rigidly and `q` is held. The result is `d < s_max` when an
event occurs before `s_max`, and a value `≥ s_max` (`s_max` or `Inf`) when none does. With `E_j(d) = -pair_action`
of link `j` at displacement `d` and `scale` multiplying every energy, the survival `P(distance > d)` is
`exp(-scale Σ_j V_j(d))` with `V_j` the positive variation of `E_j` on `[0, d]`, jumps included: a jump of `E_j`
by `ΔE` is an event with probability `1 - exp(-max(0, ΔE))`. The budgets are a function of `key`, `p`, `q` and
the link alone, so for two horizons `s_max′ < s_max` the event found under `s_max′` is the one found under
`s_max` whenever it lies before `s_max′`: the result does not depend on the order in which the event chain
visits the candidates. Independent keys give independent distances.
"""
function pair_event_distance(U::AbstractInteraction, sys::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, key::UInt64, scale::Float64)
    return pair_event_distance(U, sys, p, q, α, dir, s_max, EventKey(key), scale, ec_context(U))
end

pair_event_distance(::NoInteraction, ::System, ::Int, ::Int, ::Int, ::Float64, ::Float64, ::EventKey, ::Float64, ::Tuple{Float64, Float64}) = Inf

# ScaledInteraction: scales all energies and event rates by `U.scale`.
@inline function pair_event_distance(
        U::ScaledInteraction, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx,
    )
    eff_scale = scale * U.scale
    eff_scale == 0.0 && return s_max
    return pair_event_distance(U.interaction, s, p, q, α, dir, s_max, k, eff_scale, ctx)
end

# InteractionSum: the weight of a sum is the product of the factors of its terms, so the events are those of the
# factors of every term, each with its own budget, and the first of all of them is the event of the sum (the
# minimum of independent exponential budgets is the first event of the product). Each term gets the distance
# found so far as its upper limit, which only shortens the search, and budgets of its own (`term_key`).
function pair_event_distance(
        S::InteractionSum, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::Tuple,
    )
    return first_term_event(S.terms, ctx, s, p, q, α, dir, s_max, k, 1, scale)
end

@inline first_term_event(::Tuple{}, ::Tuple{}, ::System, ::Int, ::Int, ::Int, ::Float64, s_best::Float64, ::EventKey, ::Int, ::Float64) = s_best
@inline function first_term_event(
        terms::Tuple, ctx::Tuple, s::System, p::Int, q::Int, α::Int, dir::Float64, s_best::Float64, k::EventKey, t::Int, scale::Float64,
    )
    d = pair_event_distance(first(terms), s, p, q, α, dir, s_best, term_key(k, t), scale, first(ctx))
    return first_term_event(Base.tail(terms), Base.tail(ctx), s, p, q, α, dir, ifelse(d < s_best, d, s_best), k, t + 1, scale)
end

# ---------------------------------------------------------------------------------------------
# 1. HarmonicInteraction: exact closed-form inversion per bead
#
# In Sector.Z, summing -τ/2 * (κ/2) (r_j² + r_{j+1}²) over j = 1:M gives
# E_{pq}(s) = Σ_{j=1}^M (τ κ / 2) (r_{⊥,j}² + x_j(s)²).

function pair_event_distance(
        U::HarmonicInteraction, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    c = 0.5 * s.τ * U.κ * scale
    c == 0.0 && return Inf
    L, halfL, invL = s.L, 0.5 * s.L, inv(s.L)
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        x0, _ = ray_coords(s.r, j, p, q, α, dir, L, invL, s.dim)
        # Split [0, s_best] at the single periodic wrap x = +L/2 (if any, since s_best ≤ L/2). The budget is drawn
        # only for a link whose energy rises somewhere on the ray: E = c x² rises on x > 0 for c > 0 (x < 0 for c < 0).
        s_wrap = halfL - x0
        (s_wrap >= s_best && (c > 0.0 ? x0 + s_best <= 0.0 : x0 >= 0.0)) && continue
        seeded || (seed = pair_seed(k, p, q); seeded = true)
        ΔE = link_budget(seed, j)
        if s_wrap < s_best
            # Segment 1: s ∈ [0, s_wrap], x ∈ [x0, halfL]
            s_ev, ΔE = harmonic_segment_event(c, 0.0, x0, halfL, ΔE)
            if s_ev < s_best
                s_best = s_ev
                continue
            end
            # Segment 2: s ∈ [s_wrap, s_best], x ∈ [-halfL, -halfL + (s_best - s_wrap)]
            x_end = -halfL + (s_best - s_wrap)
            s_ev, _ = harmonic_segment_event(c, s_wrap, -halfL, x_end, ΔE)
            s_ev < s_best && (s_best = s_ev)
        else
            s_ev, _ = harmonic_segment_event(c, 0.0, x0, x0 + s_best, ΔE)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

@inline function harmonic_segment_event(c::Float64, s_a::Float64, x_a::Float64, x_b::Float64, ΔE::Float64)
    if c > 0.0
        # E(x) = c x² is increasing on [0, ∞)
        x_lo = max(0.0, x_a)
        x_hi = max(0.0, x_b)
        x_hi <= x_lo && return Inf, ΔE
        dE_seg = c * (x_hi * x_hi - x_lo * x_lo)
        if ΔE <= dE_seg
            x_star = sqrt(x_lo * x_lo + ΔE / c)
            return s_a + (x_star - x_a), 0.0
        end
        return Inf, ΔE - dE_seg
    else
        # c < 0: E(x) = c x² is increasing on (-∞, 0]
        ac = -c
        x_lo = min(0.0, x_a)
        x_hi = min(0.0, x_b)
        x_hi <= x_lo && return Inf, ΔE
        dE_seg = ac * (x_lo * x_lo - x_hi * x_hi)
        if ΔE <= dE_seg
            x_star = -sqrt(max(0.0, x_lo * x_lo - ΔE / ac))
            return s_a + (x_star - x_a), 0.0
        end
        return Inf, ΔE - dE_seg
    end
end

# ---------------------------------------------------------------------------------------------
# 2. HardRodInteraction (1D): exact closed-form quadratic inversion per link
#
# For a link with endpoints x_j(s), x_{j+1}(s) on the same side of contact and |x| > a,
# E_{pq,j}(s) = -ln(1 - exp(-w(s))),  w(s) = (|x_j(s)| - a)(|x_{j+1}(s)| - a) / σ.

function pair_event_distance(
        U::HardRodInteraction, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    a = U.a
    σ = 2 * s.λ * s.τ
    L, invL = s.L, inv(s.L)
    s_best = s_max
    seed = pair_seed(k, p, q)
    for j in 1:s.M
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        @inbounds begin # bounds: s.dim == 1, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N
            dx0 = dir * min_image_inv(s.r[1, j, p] - s.r[1, j, q], L, invL)
            # Link relative displacement D = Δa - Δb is invariant under rigid shift of cycle.
            da = dir * min_image_inv(s.r[1, j′, p′] - s.r[1, j, p], L, invL)
            db = dir * min_image_inv(s.r[1, j′, q′] - s.r[1, j, q], L, invL)
        end
        D = da - db
        # Read the link against the contact image nearest to it, matching `link_geometry`.
        dx1_min = dir * min_image_inv(s.r[1, j′, p′] - s.r[1, j′, q′], L, invL)
        if abs(dx0) <= abs(dx1_min)
            x0 = dx0
            x1 = dx0 + D
        else
            x1 = dx1_min
            x0 = dx1_min - D
        end
        # In 1D, moving in +s approaches the hard core at x = -a from below (x < -a) or wraps
        # around the ring to approach x = L - a from below (x > a).
        s_ev = hard_rod_link_event(x0, x1, a, σ, L, s_best, scale, link_budget(seed, j))
        s_ev < s_best && (s_best = s_ev)
    end
    return s_best
end

# Exact event distance for one 1D hard-rod link starting at (x0, x1) with x(s) = x0 + s, x'(s) = x1 + s, for the
# Exp(1) budget `budget`.
function hard_rod_link_event(
        x0::Float64, x1::Float64, a::Float64, σ::Float64, L::Float64, s_max::Float64, scale::Float64, budget::Float64,
    )
    # Two rods on a ring of length L cannot cross: as x increases, the nearest core ahead is
    # at -a (when x0, x1 < -a) or at L - a (when x0, x1 > a).
    # Express distance to the wall ahead: u0 = wall - x0 > 0, u1 = wall - x1 > 0.
    # For the wall behind (at +a when x0, x1 > a), u grows with s so E decreases (rate = 0).
    # For the wall ahead, u(s) = u0 - s, u'(s) = u1 - s both decrease with s, so E increases
    # monotonically to +∞ at s_wall = min(u0, u1)!
    if x0 < -a && x1 < -a
        u0 = -a - x0
        u1 = -a - x1
    else
        # x0, x1 > a: wall ahead is the periodic image at L - a
        u0 = (L - a) - x0
        u1 = (L - a) - x1
    end
    s_wall = min(u0, u1)
    s_wall <= 0.0 && return 0.0
    # E_ahead(s) = -scale * ln(1 - exp(-u(s) u'(s) / σ)) is strictly increasing on [0, s_wall).
    # Note: the system's link_geometry switches which contact image is nearest at the midpoint
    # (|x| = L/2), where exp(-(L/2 - a)^2 / σ) < e^-16 (L - 2a ≥ 8√σ); using the exact wall
    # ahead gives exact inversion on the active approaching branch.
    w0 = u0 * u1 / σ
    ΔE = budget / scale
    # Solve -ln(1 - exp(-w*)) = -ln(1 - exp(-w0)) + ΔE
    # => 1 - exp(-w*) = (1 - exp(-w0)) * exp(-ΔE)
    # => exp(-w*) = 1 - (1 - exp(-w0)) * exp(-ΔE) = exp(-w0) * exp(-ΔE) + (1 - exp(-ΔE))
    # => w* = -log(exp(-w0 - ΔE) - expm1(-ΔE))
    exp_neg_wstar = exp(-w0 - ΔE) - expm1(-ΔE)
    exp_neg_wstar >= 1.0 && return min(s_wall, s_max)
    w_star = -log(exp_neg_wstar)
    # Solve (u0 - s)(u1 - s) = σ * w_star  =>  s² - (u0 + u1) s + (u0 u1 - σ w_star) = 0
    # Root in [0, min(u0, u1)]: s = 0.5 * ((u0 + u1) - sqrt((u0 - u1)^2 + 4 σ w_star))
    s_star = 0.5 * ((u0 + u1) - sqrt((u0 - u1)^2 + 4 * σ * w_star))
    return clamp(s_star, 0.0, s_wall)
end

# ---------------------------------------------------------------------------------------------
# 3. PrimitivePairInteraction{AzizPotential}: exact piecewise-monotone inversion
#
# In Sector.Z, E_{pq}(s) = Σ_{j=1}^M τ * U_prim(r_j(s)).
# AzizPotential has a unique radial minimum r_min: U_prim(r) is strictly decreasing on (0, r_min)
# and strictly increasing on (r_min, rmax), with U_prim(r) = 0 for r ≥ rmax.

# Exact minimum of U_prim(r) for AzizPotential (unique root of V′(r) = dv_rmax on (0, rmax)).
function aziz_rmin(U::PrimitivePairInteraction{AzizPotential})
    rmax = U.rmax
    # Hard: the primitive action is V itself on r < rmax, so its minimum is the root of V′ = 0 (V′ < 0 below it).
    # ShiftedForce: V_sf′(r) = V′(r) - V′(rmax), root of V′ = V′(rmax), and rmin = rmax when V′(rmax) ≤ 0.
    dv_cut = U.cutoff == CutoffMode.Hard ? 0.0 : U.dv_rmax
    (U.cutoff == CutoffMode.Hard ? pair_potential_derivative(U.potential, rmax) : dv_cut) <= 0.0 && return rmax
    lo = 2.0
    hi = min(rmax, 3.5)
    # Ensure bracket: V'(lo) < dv_cut and V'(hi) >= dv_cut
    while pair_potential_derivative(U.potential, lo) >= dv_cut && lo > 0.1
        lo *= 0.5
    end
    while pair_potential_derivative(U.potential, hi) < dv_cut && hi < rmax
        hi = min(rmax, hi + 0.5)
    end
    pair_potential_derivative(U.potential, hi) < dv_cut && return rmax
    for _ in 1:52
        mid = 0.5 * (lo + hi)
        if pair_potential_derivative(U.potential, mid) < dv_cut
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

@inline function prim_energy(U::PrimitivePairInteraction, r2::Float64, τ_scale::Float64)
    return τ_scale * bead_term(U, r2)
end

# Energy at an end of a monotone piece, the limit from inside the support r ≤ rmax. With CutoffMode.Hard the
# energy jumps from τ V(rmax) to 0 at rmax, and an end of a piece at x = ±h_max lies at r = rmax up to rounding;
# read at the point itself, `bead_term` returns 0 there when rounding puts r² beyond rmax². The squared
# radius is clipped to rmax², so the jump is counted once, by the step jump of `prim_aziz_segment_event`.
@inline prim_edge_energy(U::PrimitivePairInteraction, r2::Float64, τ_scale::Float64) =
    prim_energy(U, min(r2, U.rmax * U.rmax), τ_scale)

# Solve E(x) = E_target on [x_lo, x_hi] where E(x) = τ_scale * bead_term(U, rperp2 + x^2) is
# strictly monotone increasing on [x_lo, x_hi]. Uses safeguarded Newton-bisection.
@inline function invert_monotone_prim(
        U::PrimitivePairInteraction{AzizPotential}, rperp2::Float64, x_lo::Float64, x_hi::Float64,
        E_target::Float64, τ_scale::Float64,
    )
    a, b = x_lo, x_hi
    x = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + abs(x)) && return x
        r = sqrt(rperp2 + x * x)
        if r < U.rmax
            v_raw, dv_raw = pair_potential_and_derivative(U.potential, r)
            if U.cutoff == CutoffMode.ShiftedForce
                v = v_raw - U.v_rmax - (r - U.rmax) * U.dv_rmax
                dv = dv_raw - U.dv_rmax
            else
                v = v_raw
                dv = dv_raw
            end
            f = τ_scale * v - E_target
            df = r > 0.0 ? τ_scale * dv * (x / r) : 0.0
        else
            f = -E_target
            df = 0.0
        end
        if f < 0.0
            a = x
        else
            b = x
        end
        if df > 0.0
            x_new = x - f / df
            x = (x_new > a && x_new < b) ? x_new : 0.5 * (a + b)
        else
            x = 0.5 * (a + b)
        end
    end
    return 0.5 * (a + b)
end

# Process one strictly increasing interval [i_lo, i_hi] clipped to [x_a, x_b] along a linear segment. The root
# is bracketed on [lo, i_hi], not on the clipped [lo, hi]: x_b is the horizon of the search, and the event
# found must not depend on it when it lies before it (the root is unique on the monotone interval).
@inline function prim_increasing_interval(
        U::PrimitivePairInteraction, rperp2::Float64, s_a::Float64, x_a::Float64, x_b::Float64,
        i_lo::Float64, i_hi::Float64, ΔE::Float64, τ_scale::Float64,
    )
    lo = max(x_a, i_lo)
    hi = min(x_b, i_hi)
    hi <= lo && return Inf, ΔE
    E_lo = prim_edge_energy(U, rperp2 + lo * lo, τ_scale)
    E_hi = prim_edge_energy(U, rperp2 + hi * hi, τ_scale)
    dE_seg = E_hi - E_lo
    dE_seg <= 0.0 && return Inf, ΔE
    if ΔE <= dE_seg
        x_star = invert_monotone_prim(U, rperp2, lo, i_hi, E_lo + ΔE, τ_scale)
        return s_a + (x_star - x_a), 0.0
    end
    return Inf, ΔE - dE_seg
end

# Exact event distance for one linear non-wrapping segment s ∈ [s_a, s_a + (x_b - x_a)], x ∈ [x_a, x_b].
@inline function prim_aziz_segment_event(
        U::PrimitivePairInteraction{AzizPotential}, rperp2::Float64, rmin::Float64,
        s_a::Float64, x_a::Float64, x_b::Float64, ΔE::Float64, τ_scale::Float64,
        v_cut::Float64,
    )
    rmax2 = U.rmax * U.rmax
    h_max = sqrt(rmax2 - rperp2)
    # Entire segment outside [-h_max, h_max]: zero interaction.
    (x_b <= -h_max || x_a >= h_max) && return Inf, ΔE

    # 1. Entry step jump at x = -h_max (only for CutoffMode.Hard when v_cut > 0)
    if v_cut > 0.0 && x_a < -h_max && -h_max <= x_b
        jump = τ_scale * v_cut
        if ΔE <= jump
            return s_a + (-h_max - x_a), 0.0
        end
        ΔE -= jump
    end

    # 2. Repulsive wall: x ∈ [-h_min, 0] where r decreases from rmin to rperp (E increases!)
    rmin2 = rmin * rmin
    h_min = rperp2 < rmin2 ? sqrt(rmin2 - rperp2) : 0.0
    if h_min > 0.0
        s_ev, ΔE = prim_increasing_interval(U, rperp2, s_a, x_a, x_b, -h_min, 0.0, ΔE, τ_scale)
        isfinite(s_ev) && return s_ev, 0.0
    end

    # 3. Attractive tail: x ∈ [+h_min, +h_max] where r increases from max(rperp, rmin) to rmax (E increases!)
    if h_max > h_min
        s_ev, ΔE = prim_increasing_interval(U, rperp2, s_a, x_a, x_b, h_min, h_max, ΔE, τ_scale)
        isfinite(s_ev) && return s_ev, 0.0
    end

    # 4. Exit step jump at x = +h_max (only for CutoffMode.Hard when v_cut < 0)
    if v_cut < 0.0 && x_a <= h_max && h_max < x_b
        jump = -τ_scale * v_cut
        if ΔE <= jump
            return s_a + (h_max - x_a), 0.0
        end
        ΔE -= jump
    end

    return Inf, ΔE
end

# Whether the energy E(x) = τ V(√(r⊥² + x²)) of a primitive Aziz bead can rise on [x_a, x_b], as
# `prim_aziz_segment_event` reads it: it rises on the wall x ∈ [-h_min, 0] and on the tail [h_min, h_max], at the
# entry jump at -h_max for v_cut > 0 and at the exit jump at h_max for v_cut < 0, and only falls on [-h_max, -h_min]
# and [0, h_min] (h_min ≤ h_max, since rmin ≤ rmax).
@inline function prim_rises(x_a::Float64, x_b::Float64, h_min::Float64, h_max::Float64, v_cut::Float64)
    (x_b <= -h_max || x_a >= h_max) && return false
    x_b <= -h_min && return v_cut > 0.0 && x_a < -h_max
    return !(x_a >= 0.0 && x_b <= h_min)
end

function pair_event_distance(
        U::PrimitivePairInteraction{AzizPotential}, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::Tuple{Float64, Float64},
    )
    τ_scale = s.τ * scale
    τ_scale == 0.0 && return Inf
    rmax2 = U.rmax * U.rmax
    rmin, v_cut = ctx
    rmin2 = rmin * rmin
    L, halfL, invL = s.L, 0.5 * s.L, inv(s.L)
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        x0, rperp2 = ray_coords(s.r, j, p, q, α, dir, L, invL, s.dim)
        rperp2 >= rmax2 && continue
        h_max = sqrt(rmax2 - rperp2)
        h_min = rperp2 < rmin2 ? sqrt(rmin2 - rperp2) : 0.0
        s_wrap = halfL - x0
        # A link whose segment of the ray only falls has no event before s_best; its budget, keyed by the link, is
        # drawn only for a segment on which the energy can rise, so the event does not depend on s_best.
        if s_wrap >= s_best
            prim_rises(x0, x0 + s_best, h_min, h_max, v_cut) || continue
            seeded || (seed = pair_seed(k, p, q); seeded = true)
            s_ev, _ = prim_aziz_segment_event(U, rperp2, rmin, 0.0, x0, x0 + s_best, link_budget(seed, j), τ_scale, v_cut)
            s_ev < s_best && (s_best = s_ev)
        else
            x_end = -halfL + (s_best - s_wrap)
            (prim_rises(x0, halfL, h_min, h_max, v_cut) || prim_rises(-halfL, x_end, h_min, h_max, v_cut)) || continue
            seeded || (seed = pair_seed(k, p, q); seeded = true)
            ΔE = link_budget(seed, j)
            s_ev, ΔE = prim_aziz_segment_event(U, rperp2, rmin, 0.0, x0, halfL, ΔE, τ_scale, v_cut)
            if s_ev < s_best
                s_best = s_ev
                continue
            end
            s_ev, _ = prim_aziz_segment_event(U, rperp2, rmin, s_wrap, -halfL, x_end, ΔE, τ_scale, v_cut)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# 4. PairPotentialPropagator (HardCorePotential, AzizPotential, etc.):
#    Exact hard-core bound + exact boundary jumps + exact Lewis-Shedler thinning with rigorous
#    local derivative bounds on the cubic Lagrange table and wall_log_weight.

# Four-point cubic Lagrange stencil weights AND their exact derivatives w.r.t. grid coordinate y.
@inline function cubic_stencil_and_deriv(x::Float64, n::Int)
    xc = clamp(x, 0.0, Float64(n - 1))
    s = clamp(floor(Int, xc) - 1, 0, n - 4)
    y = xc - s
    w = (
        -(y - 1) * (y - 2) * (y - 3) / 6,
        y * (y - 2) * (y - 3) / 2,
        -y * (y - 1) * (y - 3) / 2,
        y * (y - 1) * (y - 2) / 6,
    )
    dw = (
        -(3 * y * y - 12 * y + 11) / 6,
        (3 * y * y - 10 * y + 6) / 2,
        -(3 * y * y - 8 * y + 3) / 2,
        (3 * y * y - 6 * y + 2) / 6,
    )
    return s + 1, w, dw
end

# Exact value and ray derivative dE/ds = -du/ds for PairPotentialPropagator at (x0 + s, x1 + s).
@inline function propagator_energy_and_deriv(
        U::PairPotentialPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    return propagator_energy_at(U, rperp0_2 + x * x, rperp1_2 + x′ * x′, x, x′, dd, scale)
end

# Energy E at a jump of the table, E(s_in⁺) at the entry and E(s_out⁻) at the exit of the active interval, the
# limit from inside the table. There an end lies at r = rmax up to rounding, and the squared radii are clipped
# to rmax² so that rounding cannot put the point beyond the table, where E = 0 and the jump would be lost.
@inline function propagator_edge_energy(
        U::PairPotentialPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    rmax2 = U.grid.rmax2
    E, _ = propagator_energy_at(U, min(rperp0_2 + x * x, rmax2), min(rperp1_2 + x′ * x′, rmax2), x, x′, dd, scale)
    return E
end

# E and dE/ds at squared end radii rr, rr′ with the ray coordinates x, x′ of the ends.
@noinline function propagator_energy_at(
        U::PairPotentialPropagator, rr::Float64, rr′::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    g = U.grid
    (inside_core(g, rr, rr′) || (U.dim == 1 && g.a > 0 && rr + rr′ < dd)) && return Inf, Inf
    beyond_table(g, rr, rr′) && return 0.0, 0.0

    r = sqrt(rr)
    r′ = sqrt(rr′)
    rs = r > 0.0 ? x / r : 0.0
    r′s = r′ > 0.0 ? x′ / r′ : 0.0

    # Cubic Lagrange interpolation and partial derivatives of v(η, r, r′)
    table = U.action
    nr = size(table, 2)
    inv_dr = inv(g.Δr)
    i, wi, dwi = cubic_stencil_and_deriv((r - g.a) * inv_dr, nr)
    j, wj, dwj = cubic_stencil_and_deriv((r′ - g.a) * inv_dr, nr)

    if U.dim == 1
        k = rr + rr′ >= dd ? 1 : 2
        v = 0.0
        dv_dr = 0.0
        dv_dr′ = 0.0
        @inbounds for b in 1:4, c in 1:4 # bounds: cubic_stencil_and_deriv keeps i,j in 1:(nr-3)
            val = table[k, i + c - 1, j + b - 1]
            v += wi[c] * wj[b] * val
            dv_dr += dwi[c] * wj[b] * val
            dv_dr′ += wi[c] * dwj[b] * val
        end
        dv_ds = (dv_dr * rs + dv_dr′ * r′s) * inv_dr
    else
        η2_raw = r * r′ > 0.0 ? (dd - (r - r′)^2) / (4 * r * r′) : 0.0
        η2 = clamp(η2_raw, 0.0, 1.0)
        η = sqrt(η2)
        nη = size(table, 1)
        k, wk, dwk = cubic_stencil_and_deriv(η * (nη - 1), nη)
        v = 0.0
        dv_dr = 0.0
        dv_dr′ = 0.0
        dv_dη = 0.0
        @inbounds for b in 1:4, c in 1:4 # bounds: stencil indices valid by cubic_stencil_and_deriv
            wbc = wi[c] * wj[b]
            dw_r = dwi[c] * wj[b]
            dw_r′ = wi[c] * dwj[b]
            ic = i + c - 1
            jb = j + b - 1
            v0 = table[k, ic, jb]
            v1 = table[k + 1, ic, jb]
            v2 = table[k + 2, ic, jb]
            v3 = table[k + 3, ic, jb]
            vk = wk[1] * v0 + wk[2] * v1 + wk[3] * v2 + wk[4] * v3
            dvk = dwk[1] * v0 + dwk[2] * v1 + dwk[3] * v2 + dwk[4] * v3
            v += wbc * vk
            dv_dr += dw_r * vk
            dv_dr′ += dw_r′ * vk
            dv_dη += wbc * dvk
        end
        if η2_raw > 1.0e-14 && η2_raw < 1.0 - 1.0e-14
            dη2_ds = -(r - r′) * (rs - r′s) / (2 * r * r′) - η2 * (rs / r + r′s / r′)
            dη_ds = dη2_ds / (2 * η)
        else
            dη_ds = 0.0
        end
        dv_ds = (dv_dr * rs + dv_dr′ * r′s) * inv_dr + dv_dη * Float64(nη - 1) * dη_ds
    end

    if g.a > 0.0
        xw = (r - g.a) * (r′ - g.a) / g.σ
        u = v + wall_log_weight(xw)
        dxw_ds = ((r′ - g.a) * rs + (r - g.a) * r′s) / g.σ
        # d/ds ln(1 - exp(-xw)) = dxw_ds / expm1(xw)
        du_ds = dv_ds + dxw_ds / expm1(xw)
    else
        u = v
        du_ds = dv_ds
    end
    return -scale * u, -scale * du_ds
end

# Rigorous upper bound on the rate max(0, -dv/ds) of the table over every point of the ray with r ∈ [r_lo, r_hi],
# r′ ∈ [r′_lo, r′_hi], η ∈ [η_lo, η_hi], dr/ds ∈ [rs_lo, rs_hi] and dr′/ds ∈ [r′s_lo, r′s_hi] (docs/derivations.md
# §27, "Thinning bound of a table"). The interpolant is a tensor product of 4-point cubic Lagrange stencils. Along
# the r axis its derivative in grid units is p′ = ∑ₘ βₘ(y) Dₘ, where Dₘ = ∑ w Δ_r v interpolates the node
# differences Δ_r v over the other axes with weights of sum 1 and modulus sum at most Λ_r′ Λ_η, so every Dₘ lies in
# [Lo, Hi] = [Δmin - c w₀, Δmax + c w₀] with w₀ = Δmax - Δmin, c = (Λ_r′ Λ_η - 1)/2 and Δmin, Δmax the extreme
# differences over the nodes the stencils of the step reach. Since ∑ₘ βₘ = 1, p′ ≤ min(Lo + A w, Hi + B w) and
# -p′ ≤ min(B w - Lo, A w - Hi) with w = Hi - Lo, A = ∑ₘ max βₘ⁺ and B = ∑ₘ max βₘ⁻ over the stencil coordinates
# the step can take (`stencil_constants`). The r and r′ terms of -dv/ds = -(p′_r r_s + p′_r′ r′_s)/Δr - ∂_η v η_s
# are bounded at the corners of their intervals of p′ and r_s; the η term by D Λ_r Λ_r′ max |Δ_η v| (nη - 1) times
# the bound of |dη/ds|, where D bounds ∑ₘ |βₘ|.
@noinline function propagator_table_bound(
        U::PairPotentialPropagator, r_lo::Float64, r_hi::Float64, r′_lo::Float64, r′_hi::Float64,
        η_lo::Float64, η_hi::Float64, rs_lo::Float64, rs_hi::Float64, r′s_lo::Float64, r′s_hi::Float64,
    )
    table = U.action
    g = U.grid
    nr = size(table, 2)
    inv_dr = inv(g.Δr)
    i_lo = clamp(floor(Int, (r_lo - g.a) * inv_dr) - 1, 0, nr - 4) + 1
    i_hi = clamp(floor(Int, (r_hi - g.a) * inv_dr) - 1, 0, nr - 4) + 4
    j_lo = clamp(floor(Int, (r′_lo - g.a) * inv_dr) - 1, 0, nr - 4) + 1
    j_hi = clamp(floor(Int, (r′_hi - g.a) * inv_dr) - 1, 0, nr - 4) + 4
    if U.dim == 1
        k_lo, k_hi = 1, size(table, 1)
    else
        nη = size(table, 1)
        k_lo = clamp(floor(Int, η_lo * (nη - 1)) - 1, 0, nη - 4) + 1
        k_hi = clamp(floor(Int, η_hi * (nη - 1)) - 1, 0, nη - 4) + 4
    end
    di_min, di_max = Inf, -Inf
    dj_min, dj_max = Inf, -Inf
    max_dk = 0.0
    @inbounds for j in j_lo:j_hi, i in i_lo:i_hi, k in k_lo:k_hi # bounds: clamped above to table axes
        v = table[k, i, j]
        # plain comparisons: `min` and `max` also order NaN and signed zeros, which this scan, run at every step of
        # the thinning, does not need and which made it the larger part of an event-chain step
        if i < i_hi
            d = table[k, i + 1, j] - v
            d < di_min && (di_min = d)
            d > di_max && (di_max = d)
        end
        if j < j_hi
            d = table[k, i, j + 1] - v
            d < dj_min && (dj_min = d)
            d > dj_max && (dj_max = d)
        end
        if k < k_hi
            d = abs(table[k + 1, i, j] - v)
            d > max_dk && (max_dk = d)
        end
    end
    ci = stencil_constants((r_lo - g.a) * inv_dr, (r_hi - g.a) * inv_dr, nr)
    cj = stencil_constants((r′_lo - g.a) * inv_dr, (r′_hi - g.a) * inv_dr, nr)
    if U.dim == 1
        # The 1D table has one row for each ordering of the ends, chosen and not interpolated.
        return max(0.0, (axis_rate(di_min, di_max, ci, cj.Λ, rs_lo, rs_hi) + axis_rate(dj_min, dj_max, cj, ci.Λ, r′s_lo, r′s_hi)) * inv_dr)
    end
    nη = size(table, 1)
    ck = stencil_constants(η_lo * (nη - 1), η_hi * (nη - 1), nη)
    rate = (axis_rate(di_min, di_max, ci, cj.Λ * ck.Λ, rs_lo, rs_hi) + axis_rate(dj_min, dj_max, cj, ci.Λ * ck.Λ, r′s_lo, r′s_hi)) * inv_dr
    if max_dk > 0.0
        dη_bound = 0.5 * (inv(r_lo) + inv(r′_lo))
        rate += ci.Λ * cj.Λ * ck.D * max_dk * Float64(nη - 1) * dη_bound
    end
    return max(0.0, rate)
end

# Bound on -p′ r_s for one axis: node differences in [Δmin, Δmax], the constants `c` of its stencil, the
# Lebesgue constant Λo of the other axes and r_s ∈ [rs_lo, rs_hi].
@inline function axis_rate(Δmin::Float64, Δmax::Float64, c, Λo::Float64, rs_lo::Float64, rs_hi::Float64)
    w0 = Δmax - Δmin
    lo = Δmin - 0.5 * (Λo - 1.0) * w0
    hi = Δmax + 0.5 * (Λo - 1.0) * w0
    w = hi - lo
    m = c.D * Λo * max(abs(Δmin), abs(Δmax))
    p_hi = min(lo + c.A * w, hi + c.B * w, m)
    p_lo = max(lo - c.B * w, hi - c.A * w, -m)
    return max(-p_lo * rs_lo, -p_lo * rs_hi, -p_hi * rs_lo, -p_hi * rs_hi)
end

# The constants of the 4-point cubic Lagrange stencil for grid coordinates in [x_lo, x_hi] on n nodes, over the
# local coordinate y the stencil can take, with the derivative of the interpolant ∑ₘ βₘ(y) (v_{m+1} - v_m):
# Λ = max ∑|w_c|, D = max ∑ₘ |βₘ|, A = ∑ₘ max βₘ⁺ and B = ∑ₘ max βₘ⁻. For x ∈ [1, n - 2) the stencil is not
# clamped and y ∈ [1, 2], with β₁, β₃ ∈ [-1/6, 1/3] and β₂ ∈ [5/6, 13/12]: Λ = 5/4 (at y = 3/2), D = 4/3 (at y = 1
# and 2), A = 7/4 and B = 1/3. Otherwise y ∈ [0, 3], with β₁, β₃ ∈ [-1/6, 11/6] and β₂ ∈ [-7/6, 13/12]: Λ = 1.63113,
# D = 10/3, A = 19/4 and B = 3/2.
@inline stencil_constants(x_lo::Float64, x_hi::Float64, n::Int) =
    (x_lo >= 1.0 && x_hi < Float64(n - 2)) ? (Λ = 1.25, D = 4 / 3, A = 7 / 4, B = 1 / 3) :
    (Λ = 1.6312, D = 10 / 3, A = 19 / 4, B = 3 / 2)

# dr/ds = x/r at the ray coordinate x of an end at squared transverse distance rperp2; it increases with x.
@inline ray_slope(rperp2::Float64, x::Float64) = (r = sqrt(rperp2 + x * x); r > 0.0 ? x / r : 0.0)

# Exact Lewis-Shedler thinning on an active interval [s_a, s_b] where both ends of the link lie inside (a, rmax]
# and the ray does not wrap, searched up to the horizon `s_hor` with the draws of the stream `st` (s_a < s_hor).
# The steps and their rate bounds are those of the whole interval [s_a, s_b], whatever the horizon, and the horizon
# only ends the walk: a bound over a step that reaches beyond the horizon is still a bound, so the thinning stays
# exact, and the event found before a horizon is the one found before any later horizon (`pair_event_distance`).
function propagator_interval_event(
        U::PairPotentialPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x0_a::Float64, x1_a::Float64, dd::Float64, s_a::Float64, s_b::Float64, s_hor::Float64,
        scale::Float64, st::SplitMixStream, entered::Bool, exits::Bool,
    )
    g = U.grid
    # 1. Upward jump at table entry s_a (from E = 0 outside to E(s_a^+) inside), ΔE = E(s_a^+): the event
    #    occurs there with probability 1 - exp(-max(0, ΔE)), i.e. when the budget Exp(1) is at most ΔE
    if entered
        E_in = propagator_edge_energy(U, rperp0_2, rperp1_2, x0_a, x1_a, dd, scale)
        if E_in > 0.0
            b, st = exp_budget(st)
            b <= E_in && return s_a
        end
    end

    # 2. Exact Lewis-Shedler thinning over (s_a, min(s_b, s_hor))
    s = s_a
    s_end = min(s_b, s_hor)
    while s < s_end
        ds_rem = s_b - s
        x = x0_a + (s - s_a)
        x′ = x1_a + (s - s_a)
        r = sqrt(rperp0_2 + x * x)
        r′ = sqrt(rperp1_2 + x′ * x′)

        # Safe sub-interval Δs keeping r, r′ strictly above core (or 0) and within one grid step (two while both
        # recede). The steps tile the whole active interval, whatever the horizon, so the last one before the horizon
        # is a full step: one grid step balances the cost of a bound per step against the proposals of a looser bound
        # (half a step costs 28 % on He-4 and 60 % on contact, two steps 16 % on He-4, against one).
        if g.a > 0.0
            a2 = g.a * g.a
            # Only shrink Δs toward the hard core if the ray actually intersects r = a (rperp^2 < a^2).
            # Grazing rays with rperp^2 >= a^2 stay strictly above r = a for all s and take full steps.
            sc0 = (x < 0.0 && rperp0_2 < a2) ? (-sqrt(a2 - rperp0_2) - x) : Inf
            sc1 = (x′ < 0.0 && rperp1_2 < a2) ? (-sqrt(a2 - rperp1_2) - x′) : Inf
            s_core_rem = min(sc0, sc1)
            s_core_rem <= 1.0e-13 && return s
            if x >= 0.0 && x′ >= 0.0
                # Both x ≥ 0 and x′ ≥ 0: r and r′ increase monotonically, so dE_wall/ds ≤ 0.
                Δs = min(ds_rem, 2.0 * g.Δr)
                r_lo = max(g.a, r)
                r′_lo = max(g.a, r′)
                r_hi = min(U.rmax, r + Δs)
                r′_hi = min(U.rmax, r′ + Δs)
                M_wall = 0.0
            else
                # For grazing rays (rperp^2 >= a^2) approaching closest approach x = 0 with small
                # clearance δ = rperp - a, halve the distance to x = 0 while x^2 > 2 rperp δ, then
                # step to x = 0 so M_wall * Δs stays O(1) instead of blowing up as 1/δ.
                sg0 = if x < -1.0e-14 && rperp0_2 >= a2
                    rperp0 = sqrt(rperp0_2)
                    x * x > 2.0 * rperp0 * (rperp0 - g.a) ? 0.5 * (-x) : (-x)
                else
                    Inf
                end
                sg1 = if x′ < -1.0e-14 && rperp1_2 >= a2
                    rperp1 = sqrt(rperp1_2)
                    x′ * x′ > 2.0 * rperp1 * (rperp1 - g.a) ? 0.5 * (-x′) : (-x′)
                else
                    Inf
                end
                Δs = min(ds_rem, 0.5 * s_core_rem, sg0, sg1, g.Δr)
                x_end_sub = x + Δs
                x′_end_sub = x′ + Δs
                r_lo = if x >= 0.0
                    max(g.a, r)
                elseif x_end_sub <= 0.0
                    max(g.a, sqrt(rperp0_2 + x_end_sub * x_end_sub))
                else
                    max(g.a, sqrt(rperp0_2))
                end
                r′_lo = if x′ >= 0.0
                    max(g.a, r′)
                elseif x′_end_sub <= 0.0
                    max(g.a, sqrt(rperp1_2 + x′_end_sub * x′_end_sub))
                else
                    max(g.a, sqrt(rperp1_2))
                end
                r_hi = min(U.rmax, r + Δs)
                r′_hi = min(U.rmax, r′ + Δs)
                gap_lo0 = r_lo - g.a
                gap_lo1 = r′_lo - g.a
                if (x < 0.0 && gap_lo0 <= 1.0e-14) || (x′ < 0.0 && gap_lo1 <= 1.0e-14)
                    return s
                end
                xw_min = gap_lo0 * gap_lo1 / g.σ
                # Exact cancellation of receding-bead factor: for xw > 0, 1/expm1(xw) = (xw/expm1(xw))/xw,
                # where f(z) = z/expm1(z) ∈ (0, 1] is strictly decreasing with lim_{z→0+} f(z) = 1.
                # For approaching beads (x < 0), |x(s')/r(s')| ≤ min(1, (-x)/r_lo) on [s, s + Δs].
                f_xw = xw_min <= 1.0e-12 ? 1.0 : (xw_min > 35.0 ? 0.0 : xw_min / expm1(xw_min))
                c0 = x < 0.0 ? min(1.0, -x / r_lo) / gap_lo0 : 0.0
                c1 = x′ < 0.0 ? min(1.0, -x′ / r′_lo) / gap_lo1 : 0.0
                M_wall = f_xw * (c0 + c1)
            end
        else
            r_min_curr = min(r, r′)
            # For soft core (a = 0), keep r_lo > 0 when dim > 1 so 1/r_lo stays finite.
            Δs = min(ds_rem, max(0.5 * r_min_curr, 1.0e-6), g.Δr)
            r_lo = max(sqrt(rperp0_2), r - Δs)
            r′_lo = max(sqrt(rperp1_2), r′ - Δs)
            r_hi = min(U.rmax, r + Δs)
            r′_hi = min(U.rmax, r′ + Δs)
            M_wall = 0.0
        end

        if U.dim > 1
            η2_curr = r * r′ > 0.0 ? clamp((dd - (r - r′)^2) / (4 * r * r′), 0.0, 1.0) : 0.0
            η_curr = sqrt(η2_curr)
            dη_max = (r_lo > 0.0 && r′_lo > 0.0) ? 0.5 * (inv(r_lo) + inv(r′_lo)) * Δs : 1.0
            η_lo = max(0.0, η_curr - dη_max)
            η_hi = min(1.0, η_curr + dη_max)
            need_tab = r_lo > 0.0 && r′_lo > 0.0
        else
            η_lo, η_hi = 0.0, 0.0
            need_tab = true
        end
        M_tab = if need_tab
            propagator_table_bound(
                U, r_lo, r_hi, r′_lo, r′_hi, η_lo, η_hi,
                ray_slope(rperp0_2, x), ray_slope(rperp0_2, x + Δs), ray_slope(rperp1_2, x′), ray_slope(rperp1_2, x′ + Δs),
            )
        else
            1.0e6
        end

        M_local = scale * (M_wall + M_tab)
        if M_local <= 0.0
            s += Δs
            continue
        end

        b, st = exp_budget(st)
        δs = b / M_local
        if δs >= Δs
            s += Δs
            continue
        end
        s += δs
        s >= s_hor && return Inf
        xt = x0_a + (s - s_a)
        x′t = x1_a + (s - s_a)
        _, dE_ds = propagator_energy_and_deriv(U, rperp0_2, rperp1_2, xt, x′t, dd, scale)
        λ_true = max(0.0, dE_ds)
        # Accept thinned event with exact probability λ_true / M_local
        u, st = draw_uniform(st)
        if λ_true > 0.0 && u * M_local < λ_true
            return s
        end
    end

    # 3. Upward jump at table exit s_b (from E(s_b^-) inside to E = 0 outside, for attractive tails), ΔE = -E(s_b^-):
    #    the event occurs there with probability 1 - exp(-max(0, ΔE)), i.e. when the budget Exp(1) is at most ΔE.
    #    `exits` holds s_b < s_hor.
    if exits
        x_end = x0_a + (s_b - s_a)
        x′_end = x1_a + (s_b - s_a)
        E_out = propagator_edge_energy(U, rperp0_2, rperp1_2, x_end, x′_end, dd, scale)
        if E_out < 0.0
            b, st = exp_budget(st)
            b <= -E_out && return s_b
        end
    end

    return Inf
end

# Helper: intersect the active range intervals [-h0, h0] for x0(s) and [-h1, h1] for x1(s)
# on [0, s_max], and subtract any hard-core collision distance s_core.
@inline function active_link_interval(
        x0::Float64, x1::Float64, rperp0_2::Float64, rperp1_2::Float64,
        a::Float64, R::Float64, s_max::Float64,
    )
    R2 = R * R
    (rperp0_2 >= R2 || rperp1_2 >= R2) && return 1.0, 0.0, Inf
    h0 = sqrt(R2 - rperp0_2)
    h1 = sqrt(R2 - rperp1_2)
    s_enter = max(0.0, -h0 - x0, -h1 - x1)
    s_exit = min(s_max, h0 - x0, h1 - x1)
    s_core = Inf
    if a > 0.0
        a2 = a * a
        if rperp0_2 < a2
            hc0 = sqrt(a2 - rperp0_2)
            sc0 = -hc0 - x0
            sc0 >= 0.0 && (s_core = min(s_core, sc0))
        end
        if rperp1_2 < a2
            hc1 = sqrt(a2 - rperp1_2)
            sc1 = -hc1 - x1
            sc1 >= 0.0 && (s_core = min(s_core, sc1))
        end
    end
    return s_enter, s_exit, s_core
end

@inline propagator_rmax(U::PairPotentialPropagator) = (U.rmax, U.rmax * U.rmax)
@inline propagator_rmax(U::ContactPropagator) = (sqrt(U.grid.rmax2), U.grid.rmax2)

@noinline function tabulated_propagator_event_distance(
        U, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64,
    )
    R, R2 = propagator_rmax(U)
    a = U.grid.a
    L, invL = s.L, inv(s.L)
    D_gate = 0.999 * (L - 2R)
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        x0_min, rperp0_2 = ray_coords(s.r, j, p, q, α, dir, L, invL, s.dim)
        x1_min, rperp1_2 = ray_coords(s.r, j′, p′, q′, α, dir, L, invL, s.dim)
        # Hard-core exclusion applies to each bead independently, even when the other end of the
        # link lies beyond `rmax` (`pair_action` still returns `-Inf` via `inside_core`).
        if a > 0.0
            a2 = a * a
            if rperp0_2 < a2
                sc0 = -sqrt(a2 - rperp0_2) - x0_min
                sc0 < 0.0 && (sc0 += L)
                sc0 < s_best && (s_best = sc0)
            end
            if rperp1_2 < a2
                sc1 = -sqrt(a2 - rperp1_2) - x1_min
                sc1 < 0.0 && (sc1 += L)
                sc1 < s_best && (s_best = sc1)
            end
        end
        (rperp0_2 >= R2 || rperp1_2 >= R2) && continue

        # Compute invariant relative link displacement D = Δa - Δb and dd = |D|². A link that passes the antipode on an
        # axis d other than α, where D differs from r′ - r of the minimum images by L, is read jointly by
        # `link_geometry`, from the end nearer contact with the other end at a distance of at least L - R > R: its
        # action is zero on the whole ray, which leaves the transverse coordinates unchanged, and it has no event
        # (derivations §27, "Images of a link"). Both ends lie within R here, |r_d|, |r′_d| < R, so the link can
        # pass the antipode on axis d only for |D_d| > L - 2R, and only then (with a margin for rounding, `D_gate`)
        # are r_d and r′_d read.
        dd = 0.0
        D_α = 0.0
        antipodal = false
        @inbounds for d in 1:s.dim # bounds: s.dim == size(s.r, 1), j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N
            da = min_image_inv(s.r[d, j′, p′] - s.r[d, j, p], L, invL)
            db = min_image_inv(s.r[d, j′, q′] - s.r[d, j, q], L, invL)
            Dd = da - db
            dd += Dd * Dd
            if d == α
                D_α = dir * Dd
            elseif abs(Dd) >= D_gate
                rd = min_image_inv(s.r[d, j, p] - s.r[d, j, q], L, invL)
                rd′ = min_image_inv(s.r[d, j′, p′] - s.r[d, j′, q′], L, invL)
                antipodal |= abs(Dd - (rd′ - rd)) > 0.5 * L
            end
        end
        antipodal && continue

        # Since R < L/2 and s_best ≤ L/2, the active interval where BOTH |r_j(s)| ≤ R and
        # |r_{j+1}(s)| ≤ R lies around a single periodic image of contact: either the current
        # minimum image (x0_min, x0_min + D_α) or the image shifted by -L (approached from below
        # as s increases). The interval is that of the whole ray, s_exit = min(table exit, core), and the horizon
        # s_best only ends its walk, so that its event does not depend on the horizon.
        for shift_idx in 0:1
            shift = shift_idx == 0 ? 0.0 : -L
            x0 = x0_min + shift
            x1 = x0 + D_α
            s_enter, s_table, s_core = active_link_interval(x0, x1, rperp0_2, rperp1_2, a, R, Inf)
            s_exit = min(s_table, s_core)
            if s_enter < min(s_exit, s_best)
                seeded || (seed = pair_seed(k, p, q); seeded = true)
                entered = s_enter > 0.0
                exits = s_table < s_core && s_table < s_best
                s_ev = propagator_interval_event(
                    U, rperp0_2, rperp1_2, x0 + s_enter, x1 + s_enter, dd,
                    s_enter, s_exit, s_best, scale, link_stream(seed, j, shift_idx), entered, exits,
                )
                s_ev < s_best && (s_best = s_ev)
            end
            # Hard core collision at s_core (if thinning didn't already trigger before s_core)
            s_core < s_best && (s_best = s_core)
        end
    end
    return s_best
end

pair_event_distance(
    U::PairPotentialPropagator, s::System, p::Int, q::Int,
    α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
) = tabulated_propagator_event_distance(U, s, p, q, α, dir, s_max, k, scale)

# ---------------------------------------------------------------------------------------------
# 5. ContactPropagator (2D s-wave contact):
#    Exact boundary jumps + exact Lewis-Shedler thinning with rigorous local bilinear bounds.

@inline function contact_energy_and_deriv(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    return contact_energy_at(U, rperp0_2 + x * x, rperp1_2 + x′ * x′, x, x′, dd, scale)
end

# Energy E at a jump of the table, the limit from inside it, as `propagator_edge_energy`.
@inline function contact_edge_energy(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    rmax2 = U.grid.rmax2
    E, _ = contact_energy_at(U, min(rperp0_2 + x * x, rmax2), min(rperp1_2 + x′ * x′, rmax2), x, x′, dd, scale)
    return E
end

@noinline function contact_energy_at(
        U::ContactPropagator, rr::Float64, rr′::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    g = U.grid
    inside_core(g, rr, rr′) && return Inf, Inf
    beyond_table(g, rr, rr′) && return 0.0, 0.0

    r = sqrt(rr)
    r′ = sqrt(rr′)
    rs = r > 0.0 ? x / r : 0.0
    r′s = r′ > 0.0 ? x′ / r′ : 0.0

    i, j, fx, fy = table_cell(U, r, r′)
    Rtab = U.R
    @inbounds begin # bounds: table_cell clamps i, j to 1:(ngrid - 1)
        r00 = Rtab[i, j]
        r10 = Rtab[i + 1, j]
        r01 = Rtab[i, j + 1]
        r11 = Rtab[i + 1, j + 1]
    end
    Rval = (1 - fx) * (1 - fy) * r00 + fx * (1 - fy) * r10 + (1 - fx) * fy * r01 + fx * fy * r11
    inv_dr = inv(g.Δr)
    dR_dr = ((1 - fy) * (r10 - r00) + fy * (r11 - r01)) * inv_dr
    dR_dr′ = ((1 - fx) * (r01 - r00) + fx * (r11 - r10)) * inv_dr

    G = exp(-((r + r′)^2 - dd) / (4 * g.σ))
    ratio = Rval * G
    denom = 1.0 + ratio
    denom <= 0.0 && return Inf, Inf
    dratio_ds = (dR_dr * rs + dR_dr′ * r′s - Rval * ((r + r′) / (2 * g.σ)) * (rs + r′s)) * G
    return -scale * log1p(ratio), -scale * dratio_ds / denom
end

# Rigorous upper bound on |d(R*G)/ds| over [r_lo, r_hi] × [r′_lo, r′_hi] for ContactPropagator.
@noinline function contact_rg_lipschitz(
        U::ContactPropagator, r_lo::Float64, r_hi::Float64, r′_lo::Float64, r′_hi::Float64, dd::Float64,
    )
    g = U.grid
    Rtab = U.R
    ngrid = size(Rtab, 1)
    inv_dr = inv(g.Δr)
    i_lo = clamp(floor(Int, (r_lo - g.a) * inv_dr) + 1, 1, ngrid - 1)
    i_hi = clamp(floor(Int, (r_hi - g.a) * inv_dr) + 1, 1, ngrid - 1)
    j_lo = clamp(floor(Int, (r′_lo - g.a) * inv_dr) + 1, 1, ngrid - 1)
    j_hi = clamp(floor(Int, (r′_hi - g.a) * inv_dr) + 1, 1, ngrid - 1)
    max_dR_dr = 0.0
    max_dR_dr′ = 0.0
    max_absR = 0.0
    @inbounds for jj in j_lo:j_hi, ii in i_lo:i_hi # bounds: clamped to 1:(ngrid - 1)
        r00 = Rtab[ii, jj]
        r10 = Rtab[ii + 1, jj]
        r01 = Rtab[ii, jj + 1]
        r11 = Rtab[ii + 1, jj + 1]
        max_absR = max(max_absR, abs(r00), abs(r10), abs(r01), abs(r11))
        max_dR_dr = max(max_dR_dr, abs(r10 - r00), abs(r11 - r01))
        max_dR_dr′ = max(max_dR_dr′, abs(r01 - r00), abs(r11 - r10))
    end
    # G(r, r') = exp(-((r + r')^2 - dd)/(4σ)) ≤ exp(-max(0, (r_lo + r′_lo)^2 - dd)/(4σ))
    G_max = exp(-max(0.0, (r_lo + r′_lo)^2 - dd) / (4 * g.σ))
    return ((max_dR_dr + max_dR_dr′) * inv_dr + max_absR * (r_hi + r′_hi) / g.σ) * G_max
end

# As the method for `PairPotentialPropagator`: the steps are those of [s_a, s_b] and the horizon `s_hor` ends the walk.
function propagator_interval_event(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x0_a::Float64, x1_a::Float64, dd::Float64, s_a::Float64, s_b::Float64, s_hor::Float64,
        scale::Float64, st::SplitMixStream, entered::Bool, exits::Bool,
    )
    g = U.grid
    rmax = sqrt(g.rmax2)
    s_hit = Inf
    if entered
        # event at the entry jump with probability 1 - exp(-max(0, E_in)), E_in = E(s_a⁺)
        E_in = contact_edge_energy(U, rperp0_2, rperp1_2, x0_a, x1_a, dd, scale)
        if E_in > 0.0
            b, st = exp_budget(st)
            b <= E_in && (s_hit = s_a)
        end
    end

    s = s_a
    s_end = min(s_b, s_hor)
    while s < s_end && !isfinite(s_hit)
        ds_rem = s_b - s
        x = x0_a + (s - s_a)
        x′ = x1_a + (s - s_a)
        r = sqrt(rperp0_2 + x * x)
        r′ = sqrt(rperp1_2 + x′ * x′)
        gap_r = r - g.a
        gap_r′ = r′ - g.a
        gap_approach = min(x < 0.0 ? gap_r : Inf, x′ < 0.0 ? gap_r′ : Inf)
        if gap_approach <= 1.0e-13
            s_hit = s
        else
            # Current denominator 1 + R*G
            Rval = interpolate_table(U.R, table_cell(U, r, r′))
            G = exp(-((r + r′)^2 - dd) / (4 * g.σ))
            denom = 1.0 + Rval * G
            if denom <= 1.0e-13
                _, dE_now = contact_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
                if (dE_now > 0.0 || !isfinite(dE_now)) && isfinite(gap_approach)
                    s_hit = s
                else
                    s += min(ds_rem, 1.0e-9)
                end
            else
                Δs = isfinite(gap_approach) ? min(ds_rem, 0.5 * gap_approach, g.Δr) : min(ds_rem, g.Δr)
                r_lo = max(g.a, r - Δs)
                r′_lo = max(g.a, r′ - Δs)
                r_hi = min(rmax, r + Δs)
                r′_hi = min(rmax, r′ + Δs)
                L_rg = contact_rg_lipschitz(U, r_lo, r_hi, r′_lo, r′_hi, dd)
                if L_rg <= 0.0
                    s += Δs
                else
                    if L_rg * Δs > 0.5 * denom
                        Δs = 0.5 * denom / L_rg
                    end
                    if Δs <= 1.0e-14
                        _, dE_now = contact_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
                        if dE_now > 0.0
                            s_hit = s
                        else
                            s += min(ds_rem, 1.0e-9)
                        end
                    else
                        M_local = scale * (2.0 * L_rg / denom)
                        b, st = exp_budget(st)
                        δs = b / M_local
                        if δs >= Δs
                            s += Δs
                        else
                            s += δs
                            s >= s_hor && return Inf
                            xt = x0_a + (s - s_a)
                            x′t = x1_a + (s - s_a)
                            _, dE_ds = contact_energy_and_deriv(U, rperp0_2, rperp1_2, xt, x′t, dd, scale)
                            λ_true = max(0.0, dE_ds)
                            u, st = draw_uniform(st)
                            if λ_true > 0.0 && u * M_local < λ_true
                                s_hit = s
                            end
                        end
                    end
                end
            end
        end
    end

    if !isfinite(s_hit) && exits
        x_end = x0_a + (s_b - s_a)
        x′_end = x1_a + (s_b - s_a)
        # event at the exit jump with probability 1 - exp(-max(0, -E_out)), E_out = E(s_b⁻); `exits` holds s_b < s_hor
        E_out = contact_edge_energy(U, rperp0_2, rperp1_2, x_end, x′_end, dd, scale)
        if E_out < 0.0
            b, st = exp_budget(st)
            b <= -E_out && (s_hit = s_b)
        end
    end
    return s_hit
end

pair_event_distance(
    U::ContactPropagator, s::System, p::Int, q::Int,
    α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
) = tabulated_propagator_event_distance(U, s, p, q, α, dir, s_max, k, scale)

# ---------------------------------------------------------------------------------------------
# Cell list slab traversal along ray (α, dir) with early termination

# Write all non-incycle, transversely-compatible particles of slab `d_α` along axis α to `w.near[1:n]`
# and return `n`.
# Separating cell traversal from `pair_event_distance` keeps GPU/SPIR-V loop nesting shallow
# and avoids register spilling of cell indices across the event solver.
function ec_collect_slab!(
        s::System, p::Int, α::Int, d_α::Int, cx0::Int, cy0::Int, cz0::Int,
        k_perp::Int, invL::Float64,
    )
    cl = s.cells
    nc = cl.ncells
    jc = centre_slice(s)
    n_slab = 0
    cx0, cy0, cz0 = mod(cx0, nc), mod(cy0, nc), mod(cz0, nc)
    slots, occ, lab = cell_slots(cl), cl.occupancy, cl.label   # in locals, so that the stores to near do not force reloads
    w = s.work
    near = w.near
    # the slab is one cell wide along α (a window wider than the grid reaches round it more than once, so
    # its coordinate is reduced with `mod`) and the transverse window wide on the other axes, clipped to
    # the grid: a window wider than an axis is the whole axis, each cell once
    xlo, xhi = α == 1 ? (mod(cx0 + d_α, nc), mod(cx0 + d_α, nc)) : axis_span(cx0, k_perp, nc)
    ylo, yhi = s.dim < 2 ? (0, 0) : (α == 2 ? (mod(cy0 + d_α, nc), mod(cy0 + d_α, nc)) : axis_span(cy0, k_perp, nc))
    zlo, zhi = s.dim < 3 ? (0, 0) : (α == 3 ? (mod(cz0 + d_α, nc), mod(cz0 + d_α, nc)) : axis_span(cz0, k_perp, nc))
    for uz in zlo:zhi, uy in ylo:yhi, ux in xlo:xhi
        wx = wrap_cell(ux, nc)
        idx = if s.dim == 1
            wx + 1
        elseif s.dim == 2
            wx + nc * wrap_cell(uy, nc) + 1
        else
            wx + nc * (wrap_cell(uy, nc) + nc * wrap_cell(uz, nc)) + 1
        end
        base = (idx - 1) * slots
        # every read below is a checked one (the build decides whether bounds checks are on): a cell outside
        # the grid, a slot outside the labels and a full `near` fail instead of reading beyond the arrays
        for g in (base + 1):(base + occ[idx])
            q = lab[g]
            if !w.incycle[q] && !transverse_apart(s, p, q, α, jc, invL)
                n_slab += 1
                near[n_slab] = q
            end
        end
    end
    return n_slab
end

# The slabs of the walk along the ray, in the order of visit: from `k_perp` behind to the last one before the
# walk returns to it round the grid of `nc` cells; one cell wide each, so every cell of the axis once.
@inline slab_range(k_perp::Int, nc::Int) = (-k_perp):(nc - 1 - k_perp)

# Whether the walk along the ray stops before slab `m`: the nearest point of a slab beyond the first
# k + 1 is at least `(m - 1) w - D` ahead, which is not before the horizon.
@inline slab_beyond(m::Int, k_perp::Int, w_cell::Float64, D_perp::Float64, horizon::Float64) =
    m > k_perp + 1 && (m - 1) * w_cell - D_perp >= horizon

# The cell of the centre bead of `p` and the sizes of its slab walk: `cx0, cy0, cz0, w_cell, D_perp`.
@inline function slab_origin(s::System, p::Int, jc::Int, reach::Float64)
    cl = s.cells
    nc, inv_c, halfL = cl.ncells, cl.inv_cell, 0.5 * s.L
    cx0 = cell_coord(s.r[1, jc, p], halfL, inv_c, nc)
    cy0 = s.dim >= 2 ? cell_coord(s.r[2, jc, p], halfL, inv_c, nc) : 0
    cz0 = s.dim == 3 ? cell_coord(s.r[3, jc, p], halfL, inv_c, nc) : 0
    return cx0, cy0, cz0, s.L / nc, reach + cl.max_radius[]
end

# Scan partner particles for active cycle member `p`: when `query_window` decides for the cells (at
# the moment of the query, since the moves of a chain can spill a worldline from its cell), traverse
# `CellList` slabs along (α, dir) with early termination; otherwise scan 1:N directly. A single `pair_event_distance` call site
# keeps GPU/SPIR-V/PoCL kernel IR compact.
function ec_find_partner(
        s::System, p::Int, α::Int, dir::Float64, s_best::Float64, winner::Int,
        key::EventKey, ctx::Tuple,
    )
    cl = s.cells
    w = s.work
    U = s.interaction
    near = w.near
    is_pruned = pruned(s)
    jc = centre_slice(s)
    invL = inv(s.L)

    # the decision of this search, at the moment of the query (the moves of a chain can spill a
    # worldline from its cell): the slab window along the move, or the scan
    k_perp = query_window(s, view(s.r, :, jc, p), s.radius[p] + interaction_range(U) * (1 + 1.0e-9), QueryKind.Slab)
    slabs = k_perp > 0
    ms = 0:0
    w_cell = 0.0
    D_perp = 0.0
    step_sign = dir > 0.0 ? 1 : -1
    cx0, cy0, cz0 = 0, 0, 0

    if slabs
        cx0, cy0, cz0, w_cell, D_perp = slab_origin(s, p, jc, s.radius[p] + interaction_range(U) * (1 + 1.0e-9))
        ms = slab_range(k_perp, cl.ncells)
    end

    # The slabs are walked nearest first with the shrinking horizon `s_best`, and the walk stops at the
    # first slab whose nearest point is beyond it; the scan visits 1:N. The first event is the minimum over
    # the candidates of their first events, and the event of a candidate is a function of the key of the
    # segment and the pair alone, found whatever the horizon when it lies before it (`pair_event_distance`),
    # so both paths, in either order, find the same event and the same partner: the chain does not depend on
    # the path that the cost decision took.
    N = nparticles(s)
    for m in ms
        n_cand = N
        if slabs
            slab_beyond(m, k_perp, w_cell, D_perp, s_best) && break
            n_cand = ec_collect_slab!(s, p, α, step_sign * m, cx0, cy0, cz0, k_perp, invL)
        end
        @inbounds for k in 1:n_cand # bounds: n_cand ≤ N ≤ capacity
            q = slabs ? near[k] : k
            if !slabs
                w.incycle[q] && continue
                is_pruned && transverse_apart(s, p, q, α, jc, invL) && continue
            end
            s_ev = pair_event_distance(U, s, p, q, α, dir, s_best, key, 1.0, ctx)
            if s_ev < s_best
                s_best = s_ev
                winner = q
            end
        end
    end
    return s_best, winner
end

"""
    slab_candidates(s::System, p::Integer; axis::Integer, direction::Real, horizon::Real)

The worldlines `q`, in ascending order, that an [`EventChainDisplace`](@ref) move of the permutation
cycle of `p` along `axis` in the sign of `direction`, over at most `horizon ≤ L/2`, can meet: those
outside the cycle that are not transversely apart from `p` (the beads of the two cannot come within the
interaction range along the ray) and of which some periodic image of the centre bead lies ahead of that
of `p` by no more than `horizon` plus the bounds of the two worldlines and the range, and behind it by
no more than their sum. The result holds every such worldline on either path (see
[`cells_ready`](@ref)) and the slabs of the cell list may hold more, from the slabs the walk reads up to
the horizon, which the event chain discards; the scan lists exactly the worldlines of the description. The result is new,
not a view of the buffers of `s`. Throws an `ArgumentError` for a system that does not prune pairs (no finite-range
interaction), a `p` outside `1:nparticles(s)`, an `axis` outside `1:s.dim`, a `direction` that is
zero, or a `horizon` outside `0:L/2`.
"""
function slab_candidates(s::System, p::Integer; axis::Integer, direction::Real, horizon::Real)
    pruned(s) || throw(ArgumentError("the system does not prune pairs: it has no finite-range interaction"))
    1 <= p <= nparticles(s) || throw(ArgumentError("p must lie in 1:$(nparticles(s)), got $p"))
    1 <= axis <= s.dim || throw(ArgumentError("axis must lie in 1:$(s.dim), got $axis"))
    direction != 0 || throw(ArgumentError("direction must not be zero"))
    0 <= horizon <= s.L / 2 || throw(ArgumentError("horizon must lie in 0:$(s.L / 2), got $horizon"))
    w, jc, invL, α, h = s.work, centre_slice(s), inv(s.L), Int(axis), Float64(horizon)
    ncycle = collect_cycle!(w, s, Int(p), true)
    sgn = direction > 0 ? 1 : -1
    reach = s.radius[p] + interaction_range(s.interaction) * (1 + 1.0e-9)
    k_perp = query_window(s, view(s.r, :, jc, p), reach, QueryKind.Slab)
    out = Int[]
    if k_perp > 0
        cx0, cy0, cz0, w_cell, D_perp = slab_origin(s, Int(p), jc, reach)
        for m in slab_range(k_perp, s.cells.ncells)
            slab_beyond(m, k_perp, w_cell, D_perp, h) && break
            n = ec_collect_slab!(s, Int(p), α, sgn * m, cx0, cy0, cz0, k_perp, invL)
            append!(out, view(w.near, 1:n))
        end
        sort!(out)
    else
        for q in 1:nparticles(s)
            (w.incycle[q] || transverse_apart(s, Int(p), q, α, jc, invL)) && continue
            x0 = sgn * min_image_inv(s.r[α, jc, q] - s.r[α, jc, p], s.L, invL)
            slack = s.radius[p] + s.radius[q] + interaction_range(s.interaction) * (1 + 1.0e-9)
            # the first image of the centre bead of q that is not behind p by more than the slack
            ahead = x0 + s.L * ceil((-slack - x0) * invL)
            ahead <= h + slack && push!(out, q)
        end
    end
    clear_cycle!(w, ncycle)
    return out
end

# ---------------------------------------------------------------------------------------------
# Pair-cache maintenance when `pair_cached(s)` is true

function ec_zero_old_pairs!(s::System, p::Int)
    if pruned(s)
        mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
        return clear_particle_pairs!(s, p, view(s.work.near, 1:s.work.nnear[]))
    end
    return clear_particle_pairs!(s, p, 1:nparticles(s))
end

function ec_fill_new_pairs!(s::System, p::Int)
    if pruned(s)
        mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
        return refresh_particle_pairs!(s, p, view(s.work.near, 1:s.work.nnear[]))
    end
    return refresh_particle_pairs!(s, p, 1:nparticles(s))
end

# Rigidly advance the active cycle w.cycle[1:ncycle] by `delta = dir * s_step` along axis `α`,
# maintaining `s.r`, `s.radius`, `s.cells`, and `s.pairs`.
function ec_advance_cycle!(s::System, ncycle::Int, α::Int, delta::Float64)
    delta == 0.0 && return nothing
    w = s.work
    cached = pair_cached(s)
    if cached
        @inbounds for c in 1:ncycle # bounds: w.cycle[1:ncycle] ⊆ 1:N
            ec_zero_old_pairs!(s, w.cycle[c])
        end
    end
    shift_cycle_positions!(s, ncycle, α, delta)
    if cached
        @inbounds for c in 1:ncycle # bounds: w.cycle[1:ncycle] ⊆ 1:N
            ec_fill_new_pairs!(s, w.cycle[c])
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Main attempt! entry point

function attempt!(move::EventChainDisplace, s::System, ::Solo)
    sector(s) == Sector.Z || return false
    N = nparticles(s)
    N >= 1 || return false
    rng = s.rng
    w = s.work

    # Choose axis α ∈ 1:dim and direction dir ∈ {-1, +1} uniformly.
    α = ec_rand_int(rng, s.dim)
    dir = uniform(rng) < 0.5 ? 1.0 : -1.0

    # Enumerate all N_c permutation cycles and choose the starting cycle uniformly (1 / N_c).
    # Global balance requires uniform lifting weight over cycles, not particles (derivations §27).
    ncycles = 0
    @inbounds for p in 1:N # bounds: p ∈ 1:N ⊆ 1:capacity
        w.incycle[p] && continue
        ncycles += 1
        w.cycle[ncycles] = p
        q = p
        while !w.incycle[q]
            w.incycle[q] = true
            q = s.next[q]
        end
    end
    @inbounds for p in 1:N # bounds: p ∈ 1:N ⊆ 1:capacity
        w.incycle[p] = false
    end

    # Single cycle (N == 1 or all N particles in one permutation cycle): pure rigid translation.
    if ncycles == 1 || !interacting(s.interaction)
        start_rep = @inbounds w.cycle[ec_rand_int(rng, ncycles)] # bounds: 1 ≤ idx ≤ ncycles ≤ N
        ncycle = collect_cycle!(w, s, start_rep, false)
        ec_advance_cycle!(s, ncycle, α, dir * move.chain_length)
        return true
    end

    active_rep = @inbounds w.cycle[ec_rand_int(rng, ncycles)] # bounds: 1 ≤ idx ≤ ncycles ≤ N
    ctx = ec_context(s.interaction)
    ℓ_rem = move.chain_length
    ℓ_tol = 1.0e-14 * move.chain_length
    halfL = 0.5 * s.L

    while ℓ_rem > ℓ_tol
        # Collect the active permutation cycle into w.cycle[1:ncycle] and mark w.incycle.
        ncycle = collect_cycle!(w, s, active_rep, true)

        # Cap each ray segment at L/2 so every bead wraps across ±L/2 at most once; by
        # memorylessness of the inhomogeneous Poisson event process this is exact. The budgets of the
        # segment are keyed by one draw (`EventKey`), fresh for every segment.
        s_best = min(ℓ_rem, halfL)
        winner = 0
        key = EventKey(rand(rng, UInt64))
        @inbounds for c in 1:ncycle # bounds: 1 ≤ c ≤ ncycle ≤ N
            p = w.cycle[c]
            s_best, winner = ec_find_partner(s, p, α, dir, s_best, winner, key, ctx)
        end

        ec_advance_cycle!(s, ncycle, α, dir * s_best)

        clear_cycle!(w, ncycle)

        ℓ_rem -= s_best
        if winner != 0
            active_rep = winner
        end
    end
    return true
end

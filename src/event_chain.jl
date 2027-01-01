# Rejection-free lifted Event-Chain Monte Carlo worldline move (Michel, Kapfer & Krauth,
# J. Chem. Phys. 140, 054116 (2014); Krauth, Front. Phys. 9, 663457 (2021); ADR 0108,
# ADR 0153, ADR 0157, ADR 0161; docs/derivations.md §27, §40).

"""
    EventChainDisplace(chain_length; weight = 1)

Rejection-free lifted event-chain displacement of closed permutation cycles under every action
([`Primitive`](@ref), [`TakahashiImada`](@ref), and [`Chin`](@ref)) in `Sector.Z`, for every
external potential and pair interaction supported by the package. In [`GrandCanonical`](@ref) or
worm-algorithm runs it acts whenever the system is in `Sector.Z` and is skipped in `Sector.G`,
composing cleanly with [`OpenClose`](@ref), [`AdvanceRecede`](@ref) and [`Swap`](@ref) while
preserving exact stationarity.

At each step a permutation cycle C is chosen uniformly among the N_c cycles of the current
permutation (so the lifted stationary distribution is uniform over cycles and directions,
π(R, P)/(2 N_c)), together with a uniformly random axis α ∈ {1, …, dim} and direction
σ ∈ {-1, +1}. The active cycle moves rigidly along σ e_α so that all kinetic spring terms
and intra-cycle pair separations stay invariant. Every inter-cycle pair factor (p ∈ C, q ∉ C)
proposes an independent factorised Metropolis event distance from rate λ(s) = max(0, ∂_s E_{pq}(s)),
and every external-potential bead factor (p ∈ C, j ∈ 1:M) proposes an independent reflection
event distance from rate λ_ext(s) = max(0, ∂_s [τ c_j V(r_{p,j}(s))]). Under
[`TakahashiImada`](@ref) and [`Chin`](@ref), each slice with force weight d_j > 0 also carries
an independent reflection event factor for the fourth-order squared-force term
E_{force,j}(s) = d_j τ³ λ Σ_w |F_{w,j}(s)|² (or d_j τ³ λ |∇V(r_{p,j}(s))|² per cycle bead when
forces are uncoupled). The active cycle advances to the earliest event s* ≤ ℓ_rem: on a pair
event, lifting transfers to the cycle containing the colliding partner q while keeping
direction σ; on an external-potential or fourth-order force event, the active cycle stays C and
reverses direction σ → -σ. The chain continues until the total displacement reaches `chain_length`.

Global balance holds identically without discretization error (`docs/derivations.md` §27, §40):
analytically monotone, quadratic, cosine, spline and short-range Coulomb factors use exact
inversion, and exact propagators, optical lattices, Ewald sums and fourth-order force terms use
exact hard-core collision bounds, exact boundary-jump accounting, and Lewis-Shedler thinning
with rigorous local or global derivative bounds. When `CellList` is active, partner search
traverses cell slabs along σ e_α with early termination. The budgets of every candidate factor
are keyed by the candidate (ADR 0153, ADR 0157, ADR 0161), so the chain is the same whichever
path the partner search takes (cells or scan), bit for bit. The lanes of a kernel draw the same
budgets and find the same event, but evaluate `exp` and `log` with the library of the device,
so a kernel chain follows the host chain to rounding and parts from it over tens of steps.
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

# Per-move context of `pair_event_distance`, computed once per attempt:
# - `PrimitivePairInteraction{AzizPotential}`: `(rmin, v_cut)`
# - `PrimitivePairInteraction{TabulatedPairPotential}`: `(R_eff, v_cut)`
# - `EwaldCoulomb`: `(Kx, Ky, Kz, rcut, v_rcut)`
# - `EwaldDipolar`: `(Kx, Ky, Kz, rcut)`
# - every other interaction: `(0.0, 0.0)`
@inline ec_context(::AbstractInteraction) = (0.0, 0.0)
@inline function ec_context(U::PrimitivePairInteraction{AzizPotential})
    rmin = aziz_rmin(U)
    v_cut = U.cutoff == CutoffMode.ShiftedForce ? 0.0 : pair_potential(U.potential, U.rmax)
    return (rmin, v_cut)
end
@inline function ec_context(U::PrimitivePairInteraction{<:TabulatedPairPotential})
    R_eff = min(U.rmax, U.potential.rmax)
    v_cut = U.cutoff == CutoffMode.ShiftedForce ? 0.0 : pair_potential(U.potential, R_eff)
    return (R_eff, v_cut)
end
@inline function ewald_kmax(U)
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    Kx, Ky, Kz = 0.0, 0.0, 0.0
    # bounds: EwaldCoulomb and EwaldDipolar build kx, ky, kz, wk with identical axes
    @inbounds for m in eachindex(wk)
        wm = abs(wk[m])
        Kx += wm * abs(kx[m])
        Ky += wm * abs(ky[m])
        Kz += wm * abs(kz[m])
    end
    return Kx, Ky, Kz
end
@inline function ec_context(U::EwaldCoulomb)
    Kx, Ky, Kz = ewald_kmax(U)
    rcut = sqrt(U.rcut2)
    e, q = ewald_exp_erfcx(U.α * rcut)
    v_rcut = U.g * INV_SQRT_PI * e * q / rcut
    return (Kx, Ky, Kz, rcut, v_rcut)
end
@inline function ec_context(U::EwaldDipolar)
    Kx, Ky, Kz = ewald_kmax(U)
    return (Kx, Ky, Kz, sqrt(U.rcut2))
end
@inline ec_context(U::ScaledInteraction) = ec_context(U.interaction)
@inline ec_context(S::InteractionSum) = map(ec_context, S.terms)

# Per-move context of `external_event_distance`, computed once per attempt:
# - `OpticalLattice`: global bounds `(Mx, My)` on |∂_x V|, |∂_y V|
# - every other potential: `(0.0, 0.0)`
@inline external_ec_context(::AbstractPotential) = (0.0, 0.0)
@inline external_ec_context(S::PotentialSum) = map(external_ec_context, S.terms)
@inline function external_ec_context(V::OpticalLattice)
    V.depth == 0.0 && return (0.0, 0.0)
    ad = abs(V.depth)
    invn = inv(Float64(V.nbeams))
    if V.paired
        sx, sy = 0.0, 0.0
        # bounds: the constructor gives kx and ky equal axes
        @inbounds for j in eachindex(V.kx)
            sx += abs(V.kx[j])
            sy += abs(V.ky[j])
        end
        f = (1.0 + 1.0e-12) * 4.0 * ad * invn
        return (f * sx, f * sy)
    end
    bx, by = 0.0, 0.0
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        bx += V.kx[j]
        by += V.ky[j]
    end
    bx *= invn
    by *= invn
    sx, sy = 0.0, 0.0
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        sx += abs(V.kx[j] - bx)
        sy += abs(V.ky[j] - by)
    end
    f = (1.0 + 1.0e-12) * 2.0 * ad * invn
    return (f * sx, f * sy)
end

# External potentials with exact event-rate implementations for EventChainDisplace.
event_chain_supported(::AbstractPotential) = false
event_chain_supported(::NoPotential) = true
event_chain_supported(::HarmonicTrap) = true
event_chain_supported(::OpticalLattice) = true
event_chain_supported(::StandingWaves) = true
event_chain_supported(S::PotentialSum) = term_all(event_chain_supported, S.terms)

# Interactions with exact event-rate implementations for EventChainDisplace.
event_chain_supported(::AbstractInteraction) = false
event_chain_supported(::NoInteraction) = true
event_chain_supported(::HarmonicInteraction) = true
event_chain_supported(::HardRodInteraction) = true
event_chain_supported(::LiebLinigerInteraction) = true
event_chain_supported(::InverseSquarePropagator) = true
event_chain_supported(::PrimitivePairInteraction{AzizPotential}) = true
event_chain_supported(::PrimitivePairInteraction{<:TabulatedPairPotential}) = true
event_chain_supported(::PairPotentialPropagator) = true
event_chain_supported(::AnisotropicPairPropagator) = true
event_chain_supported(::ContactPropagator) = true
event_chain_supported(U::EwaldCoulomb) = U.breakup isa GaussianBreakup && U.open_axis == 0
event_chain_supported(U::EwaldDipolar) = U.breakup isa GaussianBreakup && U.open_axis == 0
event_chain_supported(U::ScaledInteraction) = event_chain_supported(U.interaction)
event_chain_supported(S::InteractionSum) = term_all(event_chain_supported, S.terms)

function check_move(::EventChainDisplace, f::SystemFacts)
    f.open_time && throw(
        ArgumentError("EventChainDisplace is not supported on OpenTime systems"),
    )
    f.event_chain_potential || throw(
        ArgumentError("EventChainDisplace does not support potential $(f.potential_type)"),
    )
    f.event_chain || throw(
        ArgumentError("EventChainDisplace does not support interaction $(f.interaction_type)"),
    )
    return nothing
end

# Potential slice weight c_j of `action` (1.0 for Primitive and TakahashiImada, alternating
# 2/3 and 4/3 for Chin). Resolved statically for Primitive and TakahashiImada.
@inline slice_potential_weight(::Primitive, ::Int) = 1.0
@inline slice_potential_weight(::TakahashiImada, ::Int) = 1.0
@inline slice_potential_weight(::Chin, j::Int) = isodd(j) ? (2.0 / 3.0) : (4.0 / 3.0)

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
@inline splitmix_draw(seed::UInt64, i::Integer) = mix64(seed + SPLITMIX_GAMMA * (i % UInt64))

# The key of term `t` of a sum.
@inline term_key(k::EventKey, t::Int) = EventKey(splitmix_draw(k.key, t))

# The seed of the draws of the pair (p, q).
@inline pair_seed(k::EventKey, p::Int, q::Int) = splitmix_draw(splitmix_draw(k.key, p), q)

# The seed of the external-potential draws of particle p (domain index 0, disjoint from positive pair/term indices).
@inline external_seed(k::EventKey, p::Int) = splitmix_draw(splitmix_draw(k.key, 0), p)

# The base seed of the fourth-order force-term draws (domain (0, 0), disjoint from pair p >= 1 and external p >= 1).
@inline force_seed(k::EventKey) = splitmix_draw(splitmix_draw(k.key, 0), 0)

# The stream of the draws on link `j` and periodic image `image` of the pair of seed `seed`.
@inline link_stream(seed::UInt64, j::Int, image::Int) = SplitMixStream(splitmix_draw(seed, 2 * (j - 1) + image + 1), UInt64(0))

# The single budget of link `j` of the pair of seed `seed`, for a link whose event is an exact inversion.
@inline link_budget(seed::UInt64, j::Int) = keyed_exponential(splitmix_draw(seed, j))

# Random integer in 1:n drawn from `uniform(rng)` (trim-safe and GPU-compatible).
@inline function ec_rand_int(rng, n::Int)
    return clamped_floor(uniform(rng) * n, 0, n - 1) + 1
end

# Squared transverse separation between two beads (all axes except α) and signed longitudinal
# separation x0 = dir * min_image(a[α] - b[α], cell, α) so that moving `a` by `dir * s` increases
# x(s) = wrap(x0 + s, cell, α) linearly with +s.
@inline function ray_coords(
        r::AbstractArray{Float64, 3}, j::Int, p::Int, q::Int, α::Int, dir::Float64, cell::Box, dim::Int,
    )
    rperp2 = 0.0
    x0 = 0.0
    halfL = 0.5 * cell.length[α]
    @inbounds for d in 1:dim # bounds: dim == size(r, 1), j ∈ 1:M, p, q ∈ 1:N
        dx = min_image(r[d, j, p] - r[d, j, q], cell, d)
        if d == α
            x0 = clamp(dir * dx, -halfL, halfL)
        else
            rperp2 += dx * dx
        end
    end
    return x0, rperp2
end

# Transverse distance between the centre beads of worldlines p and q (all axes except α).
@inline function centre_transverse_distance(s::System, p::Int, q::Int, α::Int, jc::Int)
    cell = s.cell
    rperp2 = 0.0
    @inbounds for d in 1:s.dim # bounds: s.dim == size(s.r, 1), jc ∈ 1:M, p, q ∈ 1:N
        d == α && continue
        dx = min_image(s.r[d, jc, p] - s.r[d, jc, q], cell, d)
        rperp2 += dx * dx
    end
    return sqrt(rperp2)
end

# Whether a link (or bead) of particle p and particle q can never come within `interaction_range`
# along the ray e_α. Only called when `pruned(s)` is true.
@inline function transverse_apart(s::System, p::Int, q::Int, α::Int, jc::Int)
    gap = centre_transverse_distance(s, p, q, α, jc) - s.radius[p] - s.radius[q]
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
    N = nparticles(sys)
    1 <= p <= N || throw(ArgumentError("particle index p must lie in 1:$N, got $p"))
    1 <= q <= N || throw(ArgumentError("particle index q must lie in 1:$N, got $q"))
    1 <= α <= sys.dim || throw(ArgumentError("axis α must lie in 1:$(sys.dim), got $α"))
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

@noinline function pair_event_distance(
        U::HarmonicInteraction, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    c_base = 0.5 * s.τ * U.κ * scale
    c_base == 0.0 && return Inf
    cell = s.cell
    halfL = 0.5 * cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        c = c_base * slice_potential_weight(s.action, j)
        x0, _ = ray_coords(s.r, j, p, q, α, dir, cell, s.dim)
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

@noinline function pair_event_distance(
        U::HardRodInteraction, s::System, p::Int, q::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    scale == 0.0 && return Inf
    a = U.a
    σ = 2 * s.λ * s.τ
    L = s.cell.length[1]
    fold = s.cell.fold[1]
    invL = s.cell.inverse[1]
    s_best = s_max
    seed = pair_seed(k, p, q)
    for j in 1:s.M
        @inbounds begin # bounds: s.dim == 1, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N ⊆ 1:capacity
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            dx0 = dir * min_image_axis(s.r[1, j, p] - s.r[1, j, q], fold, invL)
            # Link relative displacement D = Δa - Δb is invariant under rigid shift of cycle.
            da = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j, p], fold, invL)
            db = dir * min_image_axis(s.r[1, j′, q′] - s.r[1, j, q], fold, invL)
            # Read the link against the contact image nearest to it, matching `link_geometry`.
            dx1_min = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j′, q′], fold, invL)
        end
        D = da - db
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
    scale == 0.0 && return Inf
    # Two rods on a ring of length L cannot cross: as x increases, the nearest core ahead is
    # at -a (when x0, x1 < -a) or, after the link midpoint m(s) = (x0 + x1)/2 + s crosses +L/2,
    # at the periodic image L - a (when x0, x1 > a).
    # On the receding branch (x0, x1 > a and m0 < L/2), E(s) decreases until s_wrap = L/2 - m0,
    # so the event rate is zero on [0, s_wrap] and inversion starts at s_wrap with the link
    # wrapped to the approaching side of L - a.
    if x0 < -a && x1 < -a
        s_offset = 0.0
        u0 = -a - x0
        u1 = -a - x1
    else
        halfL = 0.5 * L
        m0 = 0.5 * (x0 + x1)
        s_offset = max(0.0, halfL - m0)
        s_offset >= s_max && return s_max
        u0 = (L - a) - (x0 + s_offset)
        u1 = (L - a) - (x1 + s_offset)
    end
    s_wall = min(u0, u1)
    s_wall <= 0.0 && return max(0.0, s_offset + s_wall)
    # E_ahead(s_offset + t) = -scale * ln(1 - exp(-(u0 - t)(u1 - t) / σ)) is strictly increasing
    # on t ∈ [0, s_wall).
    w0 = u0 * u1 / σ
    ΔE = budget / scale
    # Solve -ln(1 - exp(-w*)) = -ln(1 - exp(-w0)) + ΔE
    # => 1 - exp(-w*) = (1 - exp(-w0)) * exp(-ΔE)
    # => exp(-w*) = 1 - (1 - exp(-w0)) * exp(-ΔE) = exp(-w0 - ΔE) - expm1(-ΔE)
    exp_neg_wstar = exp(-w0 - ΔE) - expm1(-ΔE)
    exp_neg_wstar >= 1.0 && return min(s_offset + s_wall, s_max)
    w_star = -log(exp_neg_wstar)
    # Solve (u0 - t)(u1 - t) = σ * w_star => t² - (u0 + u1) t + (u0 u1 - σ w_star) = 0
    # Root in [0, min(u0, u1)]: t = 0.5 * ((u0 + u1) - sqrt((u0 - u1)^2 + 4 σ w_star))
    t_star = 0.5 * ((u0 + u1) - sqrt((u0 - u1)^2 + 4 * σ * w_star))
    return s_offset + clamp(t_star, 0.0, s_wall)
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
    dv_cut = U.cutoff == CutoffMode.ShiftedForce ? U.dv_rmax : 0.0
    (U.cutoff == CutoffMode.ShiftedForce ? dv_cut : pair_potential_derivative(U.potential, rmax)) <= 0.0 && return rmax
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

@noinline function pair_event_distance(
        U::PrimitivePairInteraction{AzizPotential}, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::Tuple{Float64, Float64},
    )
    τ_base = s.τ * scale
    τ_base == 0.0 && return Inf
    rmax2 = U.rmax * U.rmax
    rmin, v_cut = ctx
    rmin2 = rmin * rmin
    cell = s.cell
    halfL = 0.5 * cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        τ_scale = τ_base * slice_potential_weight(s.action, j)
        x0, rperp2 = ray_coords(s.r, j, p, q, α, dir, cell, s.dim)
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
    inv_dr = g.inv_Δr
    i, wi, dwi = cubic_stencil_and_derivative((r - g.a) * inv_dr, nr)
    j, wj, dwj = cubic_stencil_and_derivative((r′ - g.a) * inv_dr, nr)
    wi1, wi2, wi3, wi4 = wi
    dwi1, dwi2, dwi3, dwi4 = dwi

    if U.dim == 1
        k = rr + rr′ >= dd ? 1 : 2
        v = 0.0
        dv_dr = 0.0
        dv_dr′ = 0.0
        i1, i2, i3 = i + 1, i + 2, i + 3
        @inbounds for b in 0:3 # bounds: cubic_stencil_and_derivative keeps i,j in 1:(nr-3)
            jb = j + b
            a0, a1, a2, a3 = table[k, i, jb], table[k, i1, jb], table[k, i2, jb], table[k, i3, jb]
            ra = (wi1 * a0 + wi2 * a1) + (wi3 * a2 + wi4 * a3)
            rda = (dwi1 * a0 + dwi2 * a1) + (dwi3 * a2 + dwi4 * a3)
            wjb = wj[b + 1]
            v += wjb * ra
            dv_dr += wjb * rda
            dv_dr′ += dwj[b + 1] * ra
        end
        dv_ds = (dv_dr * rs + dv_dr′ * r′s) * inv_dr
    else
        η2_raw = r * r′ > 0.0 ? (dd - (r - r′)^2) / (4 * r * r′) : 0.0
        η2 = clamp(η2_raw, 0.0, 1.0)
        η = sqrt(η2)
        nη = size(table, 1)
        k, wk, dwk = cubic_stencil_and_derivative(η * (nη - 1), nη)
        @inbounds begin # bounds: stencil indices valid by cubic_stencil_and_derivative
            e_vec, r_vec, rp_vec = contract4_tricubic_and_derivs(table, IndexStyle(table), k, i, j, wi, dwi, wj, dwj)
            wk1, wk2, wk3, wk4 = wk
            dwk1, dwk2, dwk3, dwk4 = dwk
            v = muladd(wk1, e_vec[1], muladd(wk2, e_vec[2], muladd(wk3, e_vec[3], wk4 * e_vec[4])))
            dv_dη = muladd(dwk1, e_vec[1], muladd(dwk2, e_vec[2], muladd(dwk3, e_vec[3], dwk4 * e_vec[4])))
            dv_dr = muladd(wk1, r_vec[1], muladd(wk2, r_vec[2], muladd(wk3, r_vec[3], wk4 * r_vec[4])))
            dv_dr′ = muladd(wk1, rp_vec[1], muladd(wk2, rp_vec[2], muladd(wk3, rp_vec[3], wk4 * rp_vec[4])))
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
        dη_bound::Float64,
    )
    table = U.action
    g = U.grid
    nr = size(table, 2)
    inv_dr = g.inv_Δr
    i_lo = clamped_floor((r_lo - g.a) * inv_dr, 1, nr - 3)
    i_hi = clamped_floor((r_hi - g.a) * inv_dr, 1, nr - 3) + 3
    j_lo = clamped_floor((r′_lo - g.a) * inv_dr, 1, nr - 3)
    j_hi = clamped_floor((r′_hi - g.a) * inv_dr, 1, nr - 3) + 3
    if U.dim == 1
        k_lo, k_hi = 1, size(table, 1)
    else
        nη = size(table, 1)
        k_lo = clamped_floor(η_lo * (nη - 1), 1, nη - 3)
        k_hi = clamped_floor(η_hi * (nη - 1), 1, nη - 3) + 3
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
    if max_dk > 0.0 && dη_bound > 0.0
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

# Grazing-ray step cap toward closest approach x = 0 for hard core radius `core`, keeping
# `M_wall * Δs` O(1) as clearance `rperp - core -> 0`.
@inline function core_grazing_step(x::Float64, rperp::Float64, core::Float64)
    (x < -1.0e-14 && rperp >= core) || return Inf
    return x * x > 2.0 * rperp * (rperp - core) ? 0.5 * (-x) : (-x)
end

# Overflow-safe hard-core wall derivative thinning bound `M_wall` and `xw_min` over `[s, s + Δs]`:
# -d/ds ln(1 - exp(-xw)) = (xw / expm1(xw)) * (-(dr0/ds)/(r0 - core) - (dr1/ds)/(r1 - core)).
@inline function wall_thinning_bound(
        x0::Float64, x1::Float64, r_lo0::Float64, r_lo1::Float64, core::Float64, σ::Float64,
    )
    gap_lo0 = r_lo0 - core
    gap_lo1 = r_lo1 - core
    xw_min = gap_lo0 * gap_lo1 / σ
    f_xw = if xw_min <= 1.0e-12
        1.0
    elseif xw_min > 700.0
        em = exp(-xw_min)
        em == 0.0 ? 0.0 : xw_min * em
    else
        xw_min / expm1(xw_min)
    end
    c0 = x0 < 0.0 ? min(1.0, -x0 / r_lo0) / gap_lo0 : 0.0
    c1 = x1 < 0.0 ? min(1.0, -x1 / r_lo1) / gap_lo1 : 0.0
    return f_xw * (c0 + c1), xw_min
end

# Periodic hard-core ray collision distance for one bead against a sphere/disk of squared radius `a2`.
@inline function hard_core_ray_collision(x_min::Float64, rperp2::Float64, a2::Float64, L::Float64, s_best::Float64)
    rperp2 < a2 || return s_best
    sc = -sqrt(a2 - rperp2) - x_min
    sc < 0.0 && (sc += L)
    return sc < s_best ? sc : s_best
end

"""
    thinning_step(U, rperp0_2, rperp1_2, x, x′, dd, ds_rem, scale) -> (Δs, bound)

One step of the Lewis-Shedler thinning of a tabulated propagator (`PairPotentialPropagator` or
`ContactPropagator`) along a ray where the two ends of a link lie at squared transverse
separations `rperp0_2` and `rperp1_2`, longitudinal separations `x` and `x′` (each advancing by
`+s` along the ray), and squared relative link displacement `dd = |Δ_p - Δ_q|²`, with `ds_rem > 0`
remaining in the active interval and energy multiplier `scale`.

Returns `(Δs, bound)` where `0 < Δs ≤ ds_rem` and `bound ≥ 0` is an upper bound on
[`thinning_rate`](@ref) at every point `(x + t, x′ + t)` for `t ∈ [0, Δs]`. When the ray has
reached the hard-core collision tolerance (or the contact denominator tolerance with positive
derivative), returns `(0.0, Inf)` to signal an immediate event at the current point.
"""
@inline function thinning_step(
        U::PairPotentialPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, ds_rem::Float64, scale::Float64,
    )
    g = U.grid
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
        s_core_rem <= 1.0e-13 && return 0.0, Inf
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
            sg0 = (x < -1.0e-14 && rperp0_2 >= a2) ? core_grazing_step(x, sqrt(rperp0_2), g.a) : Inf
            sg1 = (x′ < -1.0e-14 && rperp1_2 >= a2) ? core_grazing_step(x′, sqrt(rperp1_2), g.a) : Inf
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
            if (x < 0.0 && r_lo - g.a <= 1.0e-14) || (x′ < 0.0 && r′_lo - g.a <= 1.0e-14)
                return 0.0, Inf
            end
            M_wall, _ = wall_thinning_bound(x, x′, r_lo, r′_lo, g.a, g.σ)
        end
    else
        # For soft core (a = 0), stop at head-on origin crossings (rperp == 0, x < 0) so the ray
        # direction does not flip sign inside a step, and take a geometric step near r = 0.
        sh0 = (rperp0_2 == 0.0 && x < -1.0e-14) ? -x : Inf
        sh1 = (rperp1_2 == 0.0 && x′ < -1.0e-14) ? -x′ : Inf
        r_min_curr = min(r, r′)
        Δs = min(ds_rem, sh0, sh1, max(0.5 * r_min_curr, 1.0e-6), g.Δr)
        x_end_sub = x + Δs
        x′_end_sub = x′ + Δs
        r_lo = x >= 0.0 ? r : (x_end_sub <= 0.0 ? sqrt(rperp0_2 + x_end_sub * x_end_sub) : sqrt(rperp0_2))
        r′_lo = x′ >= 0.0 ? r′ : (x′_end_sub <= 0.0 ? sqrt(rperp1_2 + x′_end_sub * x′_end_sub) : sqrt(rperp1_2))
        r_hi = min(U.rmax, r + Δs)
        r′_hi = min(U.rmax, r′ + Δs)
        M_wall = 0.0
    end

    if U.dim > 1
        # Exact geometric bound on |dη/ds| along a straight ray: |d r̂/ds| = sqrt(rperp²)/r²,
        # which vanishes identically on a head-on ray (rperp == 0) where r̂ = ±e_α is constant.
        ω0 = rperp0_2 > 0.0 ? (sqrt(rperp0_2) / r_lo) / r_lo : 0.0
        ω1 = rperp1_2 > 0.0 ? (sqrt(rperp1_2) / r′_lo) / r′_lo : 0.0
        dη_bound = 0.5 * (ω0 + ω1)
        crosses_origin = (rperp0_2 == 0.0 && x <= 0.0 && x + Δs > 0.0) ||
            (rperp1_2 == 0.0 && x′ <= 0.0 && x′ + Δs > 0.0)
        if crosses_origin
            η_lo, η_hi = 0.0, 1.0
        else
            η2_curr = r * r′ > 0.0 ? clamp((dd - (r - r′)^2) / (4 * r * r′), 0.0, 1.0) : 0.0
            η_curr = sqrt(η2_curr)
            dη_max = dη_bound * Δs
            η_lo = max(0.0, η_curr - dη_max)
            η_hi = min(1.0, η_curr + dη_max)
        end
    else
        η_lo, η_hi, dη_bound = 0.0, 0.0, 0.0
    end
    M_tab = propagator_table_bound(
        U, r_lo, r_hi, r′_lo, r′_hi, η_lo, η_hi,
        ray_slope(rperp0_2, x), ray_slope(rperp0_2, x + Δs), ray_slope(rperp1_2, x′), ray_slope(rperp1_2, x′ + Δs),
        dη_bound,
    )
    return Δs, scale * (M_wall + M_tab)
end

"""
    thinning_rate(U, rperp0_2, rperp1_2, x, x′, dd, scale) -> Float64

True event rate `max(0, ∂_s E)` of a tabulated propagator (`PairPotentialPropagator` or
`ContactPropagator`) along a ray at longitudinal coordinates `x` and `x′`, squared transverse
separations `rperp0_2` and `rperp1_2`, squared relative link displacement `dd = |Δ_p - Δ_q|²`,
and energy multiplier `scale`. Bounded above over each step returned by [`thinning_step`](@ref).
"""
@inline function thinning_rate(
        U::PairPotentialPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    _, dE_ds = propagator_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
    return max(0.0, dE_ds)
end

# Exact Lewis-Shedler thinning on an active interval [s_a, s_b] where both ends of the link lie inside (a, rmax]
# and the ray does not wrap, searched up to the horizon `s_hor` with the draws of the stream `st` (s_a < s_hor).
# The steps and their rate bounds are those of the whole interval [s_a, s_b], whatever the horizon, and the horizon
# only ends the walk: a bound over a step that reaches beyond the horizon is still a bound, so the thinning stays
# exact, and the event found before a horizon is the one found before any later horizon (`pair_event_distance`).
function propagator_interval_event(
        U, rperp0_2::Float64, rperp1_2::Float64,
        x0_a::Float64, x1_a::Float64, dd::Float64, s_a::Float64, s_b::Float64, s_hor::Float64,
        scale::Float64, st::SplitMixStream, entered::Bool, exits::Bool,
    )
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
        Δs, M_local = thinning_step(U, rperp0_2, rperp1_2, x, x′, dd, ds_rem, scale)
        Δs == 0.0 && return s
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
        λ_true = thinning_rate(U, rperp0_2, rperp1_2, xt, x′t, dd, scale)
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
    cell = s.cell
    Lα = cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        # bounds: p, q ∈ 1:N ⊆ 1:capacity, j ∈ 1:M
        @inbounds begin
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
        end
        x0_min, rperp0_2 = ray_coords(s.r, j, p, q, α, dir, cell, s.dim)
        x1_min, rperp1_2 = ray_coords(s.r, j′, p′, q′, α, dir, cell, s.dim)
        # Hard-core exclusion applies to each bead independently, even when the other end of the
        # link lies beyond `rmax` (`pair_action` still returns `-Inf` via `inside_core`).
        if a > 0.0
            a2 = a * a
            s_best = hard_core_ray_collision(x0_min, rperp0_2, a2, Lα, s_best)
            s_best = hard_core_ray_collision(x1_min, rperp1_2, a2, Lα, s_best)
        end
        (rperp0_2 >= R2 || rperp1_2 >= R2) && continue

        # Compute invariant relative link displacement D = Δa - Δb and dd = |D|². A link that passes the antipode on an
        # axis d other than α, where D differs from r′ - r of the minimum images by L_d, is read jointly by
        # `link_geometry`, from the end nearer contact with the other end at a distance of at least L_d - R > R: its
        # action is zero on the whole ray, which leaves the transverse coordinates unchanged, and it has no event
        # (derivations §27, "Images of a link"). Both ends lie within R here, |r_d|, |r′_d| < R, so the link can
        # pass the antipode on axis d only for |D_d| > L_d - 2R, and only then (with a margin for rounding)
        # are r_d and r′_d read.
        dd = 0.0
        D_α = 0.0
        antipodal = false
        @inbounds for d in 1:s.dim # bounds: s.dim == size(s.r, 1), j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N
            da = min_image(s.r[d, j′, p′] - s.r[d, j, p], cell, d)
            db = min_image(s.r[d, j′, q′] - s.r[d, j, q], cell, d)
            Dd = da - db
            dd += Dd * Dd
            if d == α
                D_α = dir * Dd
            else
                Ld = cell.length[d]
                if abs(Dd) >= 0.999 * (Ld - 2R)
                    rd = min_image(s.r[d, j, p] - s.r[d, j, q], cell, d)
                    rd′ = min_image(s.r[d, j′, p′] - s.r[d, j′, q′], cell, d)
                    antipodal |= abs(Dd - (rd′ - rd)) > 0.5 * Ld
                end
            end
        end
        antipodal && continue

        # Since R < L_α/2 and s_best ≤ L_α/2, the active interval where BOTH |r_j(s)| ≤ R and
        # |r_{j+1}(s)| ≤ R lies around a single periodic image of contact: either the current
        # minimum image (x0_min, x0_min + D_α) or the image shifted by -L_α (approached from below
        # as s increases). The interval is that of the whole ray, s_exit = min(table exit, core), and the horizon
        # s_best only ends its walk, so that its event does not depend on the horizon.
        for shift_idx in 0:(isfinite(Lα) ? 1 : 0) # an open axis has no second image
            shift = shift_idx == 0 ? 0.0 : -Lα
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

# 4b. AnisotropicPairPropagator (2D Cartesian & 3D cylindrical B-spline tables):
#     Exact hard-core collision + exact boundary jumps + exact Lewis-Shedler thinning with
#     rigorous convex-hull B-spline derivative bounds.

@inline function anisotropic_ray_point(r0::NTuple{3, Float64}, α::Int, dir::Float64, s::Float64)
    δ = dir * s
    return (α == 1 ? r0[1] + δ : r0[1], α == 2 ? r0[2] + δ : r0[2], α == 3 ? r0[3] + δ : r0[3])
end

@inline function anisotropic_ray_deriv(
        U::AnisotropicPairPropagator, r0::NTuple{3, Float64}, r1::NTuple{3, Float64},
        α::Int, dir::Float64, s::Float64, scale::Float64,
    )
    a = anisotropic_ray_point(r0, α, dir, s)
    b = anisotropic_ray_point(r1, α, dir, s)
    u, gx, gy, gz, gx′, gy′, gz′ = anisotropic_action_and_gradients_level(
        U, U.default_level, a[1], a[2], a[3], b[1], b[2], b[3],
    )
    u == -Inf && return Inf
    du_dα = α == 1 ? (gx + gx′) : α == 2 ? (gy + gy′) : (gz + gz′)
    return -scale * dir * du_dα
end

# Edge energy at table entry/exit: only pull an endpoint radially inward if it lies near rmax,
# so a non-moving endpoint near the hard core is never shrunk below `U.core`.
@inline function anisotropic_ray_edge_energy(
        U::AnisotropicPairPropagator, r0::NTuple{3, Float64}, r1::NTuple{3, Float64},
        α::Int, dir::Float64, s::Float64, scale::Float64,
    )
    a = anisotropic_ray_point(r0, α, dir, s)
    b = anisotropic_ray_point(r1, α, dir, s)
    ra2 = (a[1] * a[1] + a[2] * a[2]) + a[3] * a[3]
    rb2 = (b[1] * b[1] + b[2] * b[2]) + b[3] * b[3]
    eps_in = 1.0 - 1.0e-12
    gate2 = U.rmax2 * (1.0 - 1.0e-9)^2
    sa = ra2 >= gate2 ? eps_in : 1.0
    sb = rb2 >= gate2 ? eps_in : 1.0
    u = anisotropic_pair_action_level(
        U, U.default_level, a[1] * sa, a[2] * sa, a[3] * sa,
        b[1] * sb, b[2] * sb, b[3] * sb,
    )
    u == -Inf && return Inf
    return -scale * u
end

# Rigorous upper bound on |∂_s S(x(s))| for a B-spline field with convex-hull bounds `bnd`
# over a subinterval where the minimum radius is `r_lo` (`r_lo == 0` marks a ray through the
# origin with `rperp == 0`, along which `w = cos²θ` is constant so `dw/ds == 0`).
@inline function bspline_ray_grad_bound(
        U::AnisotropicPairPropagator, bnd::NTuple{3, Float64}, α::Int, r_lo::Float64,
    )
    if U.dim == 2
        return α == 1 ? bnd[2] * U.inv_dx1 : bnd[3] * U.inv_dx2
    end
    # In 3D: |∂_s S| <= |∂S/∂r| + |∂S/∂w| * |dw/ds|. For rperp == 0, w is constant along the ray
    # so dw/ds == 0; for rperp > 0, r(t) >= r_lo >= rperp and |dw/ds| <= 1/r(t) <= 1/r_lo.
    g_r = bnd[2] * U.inv_dx1
    g_w = r_lo > 0.0 ? (bnd[3] * U.inv_dx2 / r_lo) : 0.0
    return g_r + g_w
end

@inline function ray_subinterval_radii(x_s::Float64, rperp::Float64, ds::Float64)
    x_e = x_s + ds
    xmin2 = (x_s <= 0.0 && x_e >= 0.0) ? 0.0 : min(x_s * x_s, x_e * x_e)
    xmax2 = max(x_s * x_s, x_e * x_e)
    rp2 = rperp * rperp
    return sqrt(rp2 + xmin2), sqrt(rp2 + xmax2)
end

# Adaptive step cap toward/away from closest approach x = 0 so Δs / r_lo <= 2 along 3D rays
# grazing the origin (rperp > 0 small), preventing O(rmax / rperp) thinning rejections.
@inline function origin_grazing_step(x::Float64, rperp::Float64)
    rperp > 0.0 || return Inf
    if x < -rperp
        return 0.5 * (-x)
    elseif x < rperp
        return max(2.0 * rperp, 1.0e-14)
    else
        return x
    end
end

# Rigorous local upper bound on |dE/ds| over [s, s + ds] for AnisotropicPairPropagator
# (3D path; 2D uses the loop-invariant bound directly in `anisotropic_interval_event`).
@inline function anisotropic_ray_lip_bound_3d(
        U::AnisotropicPairPropagator,
        x0_s::Float64, x1_s::Float64,
        r_lo0::Float64, r_hi0::Float64, r_lo1::Float64, r_hi1::Float64, r_loq::Float64,
        rperp0::Float64, rperp1::Float64, rperpq::Float64,
        sa2::Float64, sb2::Float64, a_max::Float64, α::Int, scale::Float64,
    )
    g0 = 0.5 * (
        bspline_ray_grad_bound(U, U.bound_u0, α, rperp0 > 0.0 ? r_lo0 : 0.0) +
            bspline_ray_grad_bound(U, U.bound_u0, α, rperp1 > 0.0 ? r_lo1 : 0.0)
    )
    if U.has_offdiag
        r_q_arg = rperpq > 0.0 ? r_loq : 0.0
        g0 += bspline_ray_grad_bound(U, U.bound_u2a, α, r_q_arg) * sa2 +
            bspline_ray_grad_bound(U, U.bound_u2b, α, r_q_arg) * sb2
    end
    bound = g0
    wall_max = 0.0
    if U.core > 0.0
        m_wall, xw_min = wall_thinning_bound(x0_s, x1_s, r_lo0, r_lo1, U.core, U.σ)
        bound += m_wall
        wall_max = abs(wall_log_weight(xw_min))
    end
    if U.taper
        r0_tap = U.core + PAIR_TAPER_FRAC * (U.rmax - U.core)
        if r_hi0 > r0_tap || r_hi1 > r0_tap
            dw_max = 1.875 / (U.rmax - r0_tap)   # max |W′(r)| = 15/8 / (rmax - r0)
            bound += 2.0 * dw_max * (a_max + wall_max)
        end
    end
    return scale * (1.0 + 1.0e-9) * bound
end

@noinline function anisotropic_interval_event(
        U::AnisotropicPairPropagator, r0::NTuple{3, Float64}, r1::NTuple{3, Float64},
        rperp0_2::Float64, rperp1_2::Float64, α::Int, dir::Float64,
        s_a::Float64, s_b::Float64, s_hor::Float64, scale::Float64,
        st::SplitMixStream, entered::Bool, exits::Bool,
    )
    if entered && !U.taper
        E_in = anisotropic_ray_edge_energy(U, r0, r1, α, dir, s_a, scale)
        if E_in > 0.0
            b, st = exp_budget(st)
            b <= E_in && return s_a
        end
    end

    # Link displacement s_link and loop-invariant B-spline value/2D-gradient bounds along the ray.
    sa2, sb2 = link_offdiag_s2(U, r1[1] - r0[1], r1[2] - r0[2], U.dim == 2 ? 0.0 : (r1[3] - r0[3]))
    a_max = U.bound_u0[1]
    if U.has_offdiag
        a_max += U.bound_u2a[1] * sa2 + U.bound_u2b[1] * sb2
    end
    rperp0 = U.dim == 3 ? sqrt(rperp0_2) : 0.0
    rperp1 = U.dim == 3 ? sqrt(rperp1_2) : 0.0
    if U.dim == 3 && U.has_offdiag
        q0x = 0.5 * (r0[1] + r1[1])
        q0y = 0.5 * (r0[2] + r1[2])
        q0z = 0.5 * (r0[3] + r1[3])
        q_α = α == 1 ? q0x : α == 2 ? q0y : q0z
        q2 = (q0x * q0x + q0y * q0y) + q0z * q0z
        rperpq = sqrt(max(0.0, q2 - q_α * q_α))
    else
        rperpq = 0.0
    end
    g0_2d = if U.dim == 2
        g0 = bspline_ray_grad_bound(U, U.bound_u0, α, 0.0)
        if U.has_offdiag
            g0 += bspline_ray_grad_bound(U, U.bound_u2a, α, 0.0) * sa2 +
                bspline_ray_grad_bound(U, U.bound_u2b, α, 0.0) * sb2
        end
        g0
    else
        0.0
    end
    r0_tap = U.core + PAIR_TAPER_FRAC * (U.rmax - U.core)
    r0_tap2 = r0_tap * r0_tap
    tap_extra_2d = U.taper ? (2.0 * (1.875 / (U.rmax - r0_tap)) * a_max) : 0.0

    x0_0 = (α == 1 ? r0[1] : α == 2 ? r0[2] : r0[3]) * dir
    x1_0 = (α == 1 ? r1[1] : α == 2 ? r1[2] : r1[3]) * dir
    s = s_a
    s_end = min(s_b, s_hor)
    step_cap = 0.25 * (U.rmax - U.core)
    while s < s_end
        x0_s = x0_0 + s
        x1_s = x1_0 + s
        Δs = min(s_b - s, step_cap)
        if U.dim == 2
            bound_2d = g0_2d
            if U.taper
                x0_e = x0_s + Δs
                x1_e = x1_s + Δs
                if rperp0_2 + max(x0_s * x0_s, x0_e * x0_e) > r0_tap2 ||
                        rperp1_2 + max(x1_s * x1_s, x1_e * x1_e) > r0_tap2
                    bound_2d += tap_extra_2d
                end
            end
            M_local = scale * (1.0 + 1.0e-9) * bound_2d
        else
            if U.core > 0.0
                sc0 = (x0_s < 0.0 && rperp0 < U.core) ? (-sqrt(max(0.0, U.core2 - rperp0_2)) - x0_s) : Inf
                sc1 = (x1_s < 0.0 && rperp1 < U.core) ? (-sqrt(max(0.0, U.core2 - rperp1_2)) - x1_s) : Inf
                s_core_rem = min(sc0, sc1)
                s_core_rem <= 1.0e-13 && return s
                sg0 = core_grazing_step(x0_s, rperp0, U.core)
                sg1 = core_grazing_step(x1_s, rperp1, U.core)
                Δs = min(Δs, 0.5 * s_core_rem, sg0, sg1)
            else
                Δs = min(Δs, origin_grazing_step(x0_s, rperp0), origin_grazing_step(x1_s, rperp1))
            end
            if U.has_offdiag
                xq_s = 0.5 * (x0_s + x1_s)
                Δs = min(Δs, origin_grazing_step(xq_s, rperpq))
                r_loq, _ = ray_subinterval_radii(xq_s, rperpq, Δs)
            else
                r_loq = 0.0
            end
            r_lo0, r_hi0 = ray_subinterval_radii(x0_s, rperp0, Δs)
            r_lo1, r_hi1 = ray_subinterval_radii(x1_s, rperp1, Δs)
            if U.core > 0.0
                gap_lo0 = r_lo0 - U.core
                gap_lo1 = r_lo1 - U.core
                if (x0_s < 0.0 && gap_lo0 <= 1.0e-14) || (x1_s < 0.0 && gap_lo1 <= 1.0e-14) ||
                        (U.taper && (gap_lo0 <= 0.0 || gap_lo1 <= 0.0))
                    return s
                end
            end
            M_local = anisotropic_ray_lip_bound_3d(
                U, x0_s, x1_s, r_lo0, r_hi0, r_lo1, r_hi1, r_loq,
                rperp0, rperp1, rperpq, sa2, sb2, a_max, α, scale,
            )
        end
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
        dE = anisotropic_ray_deriv(U, r0, r1, α, dir, s, scale)
        u, st = draw_uniform(st)
        if dE > 0.0 && u * M_local < dE
            return s
        end
    end

    if exits && !U.taper
        E_out = anisotropic_ray_edge_energy(U, r0, r1, α, dir, s_b, scale)
        if E_out < 0.0
            b, st = exp_budget(st)
            b <= -E_out && return s_b
        end
    end
    return Inf
end

@noinline function pair_event_distance(
        U::AnisotropicPairPropagator, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    R = U.rmax
    R2 = U.rmax2
    a = U.core
    cell = s.cell
    # bounds: α ∈ 1:s.dim, and the cell holds three axes
    Lα = @inbounds cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    dim = s.dim
    for j in 1:s.M
        # bounds: p, q ∈ 1:N ⊆ 1:capacity, j ∈ 1:M
        @inbounds begin
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
        end
        # bounds: dim ∈ {2, 3}, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N
        @inbounds begin
            rx0 = min_image(s.r[1, j, p] - s.r[1, j, q], cell, 1)
            ry0 = min_image(s.r[2, j, p] - s.r[2, j, q], cell, 2)
            rz0 = dim >= 3 ? min_image(s.r[3, j, p] - s.r[3, j, q], cell, 3) : 0.0
            rx1 = min_image(s.r[1, j′, p′] - s.r[1, j′, q′], cell, 1)
            ry1 = min_image(s.r[2, j′, p′] - s.r[2, j′, q′], cell, 2)
            rz1 = dim >= 3 ? min_image(s.r[3, j′, p′] - s.r[3, j′, q′], cell, 3) : 0.0
        end
        x0_min = dir * (α == 1 ? rx0 : α == 2 ? ry0 : rz0)
        x1_min = dir * (α == 1 ? rx1 : α == 2 ? ry1 : rz1)
        r0_2 = (rx0 * rx0 + ry0 * ry0) + rz0 * rz0
        r1_2 = (rx1 * rx1 + ry1 * ry1) + rz1 * rz1
        rperp0_2 = max(0.0, r0_2 - x0_min * x0_min)
        rperp1_2 = max(0.0, r1_2 - x1_min * x1_min)

        if a > 0.0
            a2 = a * a
            s_best = hard_core_ray_collision(x0_min, rperp0_2, a2, Lα, s_best)
            s_best = hard_core_ray_collision(x1_min, rperp1_2, a2, Lα, s_best)
        end
        (rperp0_2 >= R2 || rperp1_2 >= R2) && continue

        # Antipode check on axes != α (matching `tabulated_propagator_event_distance`)
        D_α = 0.0
        antipodal = false
        # bounds: d ∈ 1:dim, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N ⊆ 1:capacity
        @inbounds for d in 1:dim
            da = min_image(s.r[d, j′, p′] - s.r[d, j, p], cell, d)
            db = min_image(s.r[d, j′, q′] - s.r[d, j, q], cell, d)
            Dd = da - db
            if d == α
                D_α = dir * Dd
            elseif abs(Dd) >= 0.999 * (cell.length[d] - 2R)
                rd = d == 1 ? rx0 : d == 2 ? ry0 : rz0
                rd′ = d == 1 ? rx1 : d == 2 ? ry1 : rz1
                antipodal |= abs(Dd - (rd′ - rd)) > 0.5 * cell.length[d]
            end
        end
        antipodal && continue

        for shift_idx in 0:1
            shift = shift_idx == 0 ? 0.0 : -Lα
            x0 = x0_min + shift
            x1 = x0 + D_α
            s_enter, s_table, s_core = active_link_interval(x0, x1, rperp0_2, rperp1_2, a, R, Inf)
            s_exit = min(s_table, s_core)
            if s_enter < min(s_exit, s_best)
                seeded || (seed = pair_seed(k, p, q); seeded = true)
                entered = s_enter > 0.0
                exits = s_table < s_core && s_table < s_best
                # Build exact initial link end vectors for this periodic image (shifted by dir * shift along α)
                v0 = (α == 1 ? dir * x0 : rx0, α == 2 ? dir * x0 : ry0, α == 3 ? dir * x0 : rz0)
                v1 = (α == 1 ? dir * x1 : rx1, α == 2 ? dir * x1 : ry1, α == 3 ? dir * x1 : rz1)
                s_ev = anisotropic_interval_event(
                    U, v0, v1, rperp0_2, rperp1_2, α, dir,
                    s_enter, s_exit, s_best, scale, link_stream(seed, j, shift_idx), entered, exits,
                )
                s_ev < s_best && (s_best = s_ev)
            end
            s_core < s_best && (s_best = s_core)
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# 5. ContactPropagator (2D s-wave contact):
#    Exact boundary jumps + exact Lewis-Shedler thinning with rigorous local bilinear bounds.

@inline function contact_energy_and_deriv(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    return contact_energy_at(U, rperp0_2 + x * x, rperp1_2 + x′ * x′, x, x′, dd, scale)
end

# Energy E at a jump of the table, the limit from inside it, as `PairPotentialPropagator`.
@inline function propagator_edge_energy(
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
    inv_dr = g.inv_Δr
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
    inv_dr = g.inv_Δr
    i_lo = clamped_floor((r_lo - g.a) * inv_dr, 0, ngrid - 2) + 1
    i_hi = clamped_floor((r_hi - g.a) * inv_dr, 0, ngrid - 2) + 1
    j_lo = clamped_floor((r′_lo - g.a) * inv_dr, 0, ngrid - 2) + 1
    j_hi = clamped_floor((r′_hi - g.a) * inv_dr, 0, ngrid - 2) + 1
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

@inline function thinning_step(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, ds_rem::Float64, scale::Float64,
    )
    g = U.grid
    rmax = sqrt(g.rmax2)
    r = sqrt(rperp0_2 + x * x)
    r′ = sqrt(rperp1_2 + x′ * x′)
    gap_r = r - g.a
    gap_r′ = r′ - g.a
    gap_approach = min(x < 0.0 ? gap_r : Inf, x′ < 0.0 ? gap_r′ : Inf)
    gap_approach <= 1.0e-13 && return 0.0, Inf
    # Current denominator 1 + R*G
    # bounds: table_cell clamps i, j to 1:(size(U.R, 1) - 1) on square U.R
    Rval = @inbounds interpolate_table(U.R, table_cell(U, r, r′))
    G = exp(-((r + r′)^2 - dd) / (4 * g.σ))
    denom = 1.0 + Rval * G
    if denom <= 1.0e-13
        denom <= 0.0 && return 0.0, Inf
        _, dE_now = contact_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
        if dE_now > 0.0 || !isfinite(dE_now)
            return 0.0, Inf
        end
        return min(ds_rem, 1.0e-9), 0.0
    end
    Δs = isfinite(gap_approach) ? min(ds_rem, 0.5 * gap_approach, g.Δr) : min(ds_rem, g.Δr)
    r_lo = max(g.a, r - Δs)
    r′_lo = max(g.a, r′ - Δs)
    r_hi = min(rmax, r + Δs)
    r′_hi = min(rmax, r′ + Δs)
    L_rg = contact_rg_lipschitz(U, r_lo, r_hi, r′_lo, r′_hi, dd)
    L_rg <= 0.0 && return Δs, 0.0
    if L_rg * Δs > 0.5 * denom
        Δs = 0.5 * denom / L_rg
    end
    if Δs <= 1.0e-14
        _, dE_now = contact_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
        dE_now > 0.0 && return 0.0, Inf
        return min(ds_rem, 1.0e-9), 0.0
    end
    return Δs, scale * (2.0 * L_rg / denom)
end

@inline function thinning_rate(
        U::ContactPropagator, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, scale::Float64,
    )
    _, dE_ds = contact_energy_and_deriv(U, rperp0_2, rperp1_2, x, x′, dd, scale)
    return max(0.0, dE_ds)
end

pair_event_distance(
    U::ContactPropagator, s::System, p::Int, q::Int,
    α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
) = tabulated_propagator_event_distance(U, s, p, q, α, dir, s_max, k, scale)

# ---------------------------------------------------------------------------------------------
# 6. LiebLinigerInteraction (1D exact pair propagator): exact piecewise-monotone inversion
#
# In 1D, `link_geometry` reads link j against the nearest image of contact so that the link
# midpoint m(s) = (x(s) + x'(s))/2 lies in [-L/2, L/2] and wraps continuously across ±L/2.
# With d = |D|/2 = |x' - x|/2 fixed along the ray, E(m) = -ln(1 - E_0 Q) is:
#   - strictly increasing on m ∈ [-L/2, -d] (approaching contact from the left),
#   - identically constant on m ∈ [-d, +d] (crossing contact: a = 0, u = d/√σ),
#   - strictly decreasing on m ∈ [+d, +L/2] (receding from contact to the right).
# Thus at most one non-wrapping segment of [0, s_max] (s_max ≤ L/2) intersects [-L/2, -d],
# and exact safeguarded Newton-bisection on the unclipped bracket [m_lo, -d] gives the
# horizon-independent first event with a single Exp(1) budget per link.

@inline function lieb_liniger_energy_and_deriv(U::LiebLinigerInteraction, m::Float64, d::Float64, σ::Float64, λ::Float64, scale::Float64)
    sqσ = sqrt(σ)
    w = U.g / (4.0 * λ) * sqσ
    am = -m
    a = max(0.0, (m * m - d * d) / σ)
    u = am / sqσ
    q, h, _ = reflection_terms(w + u)
    E0 = exp(-a)
    Q = w * q
    EQ = E0 * Q
    F = -expm1(-a) + E0 * (h + u * q)
    E = EQ < 0.5 ? -log1p(-EQ) : -log(F)
    dE_dm = (2.0 * E0 / F) * (am * Q / σ + w * h / sqσ)
    return scale * E, scale * dE_dm
end

@inline function invert_lieb_liniger(
        U::LiebLinigerInteraction, m_lo::Float64, m_cap::Float64, d::Float64,
        σ::Float64, λ::Float64, E_target::Float64, scale::Float64,
    )
    a, b = m_lo, m_cap
    m = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + abs(m)) && return m
        E, dE = lieb_liniger_energy_and_deriv(U, m, d, σ, λ, scale)
        f = E - E_target
        if f < 0.0
            a = m
        else
            b = m
        end
        if dE > 0.0
            m_new = m - f / dE
            m = (m_new > a && m_new < b) ? m_new : 0.5 * (a + b)
        else
            m = 0.5 * (a + b)
        end
    end
    return 0.5 * (a + b)
end

@noinline function pair_event_distance(
        U::LiebLinigerInteraction, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    scale == 0.0 && return Inf
    σ = 2.0 * s.λ * s.τ
    L = s.cell.length[1]
    fold = s.cell.fold[1]
    halfL, invL = 0.5 * L, s.cell.inverse[1]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        @inbounds begin # bounds: s.dim == 1, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N ⊆ 1:capacity
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            dx0 = dir * min_image_axis(s.r[1, j, p] - s.r[1, j, q], fold, invL)
            da = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j, p], fold, invL)
            db = dir * min_image_axis(s.r[1, j′, q′] - s.r[1, j, q], fold, invL)
            dx1_min = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j′, q′], fold, invL)
        end
        D = da - db
        d = 0.5 * abs(D)
        d >= halfL && continue
        if abs(dx0) <= abs(dx1_min)
            m0 = dx0 + 0.5 * D
        else
            m0 = dx1_min - 0.5 * D
        end
        m0 = clamp(m0, -halfL, halfL)
        s_wrap = halfL - m0
        # Determine the unique sub-segment (if any) intersecting [-halfL, -d]:
        # m0 < -d => Segment 1 (s_a = 0, m_lo = m0); m0 >= 0 with s_wrap < s_best => Segment 2 (s_a = s_wrap, m_lo = -halfL).
        if m0 < -d
            s_a = 0.0
            m_lo = m0
            m_hi = min(m0 + s_best, -d)
        elseif s_wrap < s_best
            s_a = s_wrap
            m_lo = -halfL
            m_hi = min(-halfL + (s_best - s_wrap), -d)
        else
            continue
        end
        m_hi <= m_lo && continue
        seeded || (seed = pair_seed(k, p, q); seeded = true)
        ΔE = link_budget(seed, j)
        E_lo, _ = lieb_liniger_energy_and_deriv(U, m_lo, d, σ, s.λ, scale)
        E_hi, _ = lieb_liniger_energy_and_deriv(U, m_hi, d, σ, s.λ, scale)
        if ΔE <= E_hi - E_lo
            m_star = invert_lieb_liniger(U, m_lo, -d, d, σ, s.λ, E_lo + ΔE, scale)
            s_ev = s_a + (m_star - m_lo)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# 7. InverseSquarePropagator (1D exact monotone inversion; 2D/3D exact joint_link pieces +
#    rigorous Bessel-ratio Lewis-Shedler thinning)

@inline function inverse_square_1d_energy_and_deriv(ν::Float64, m::Float64, d::Float64, σ::Float64, scale::Float64)
    z = (m * m - d * d) / (2.0 * σ)
    z <= 0.0 && return Inf, Inf
    I, slope = scaled_besseli_slope(ν, z)
    F = sqrt(2π * z) * I
    F <= 0.0 && return Inf, Inf
    F >= 1.0 && return 0.0, 0.0
    # E = -scale * ln F; dE/dm = scale * (slope / (z * I)) * (-m / σ) > 0 on m < -d
    return -scale * log(F), scale * (slope / (z * I)) * ((-m) / σ)
end

@inline function invert_inverse_square_1d(
        ν::Float64, m_lo::Float64, m_cap::Float64, d::Float64,
        σ::Float64, E_target::Float64, scale::Float64,
    )
    a, b = m_lo, m_cap
    m = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + abs(m)) && return m
        E, dE = inverse_square_1d_energy_and_deriv(ν, m, d, σ, scale)
        f = E - E_target
        if f < 0.0
            a = m
        else
            b = m
        end
        if isfinite(f) && isfinite(dE) && dE > 0.0
            m_new = m - f / dE
            m = (m_new > a && m_new < b) ? m_new : 0.5 * (a + b)
        else
            m = 0.5 * (a + b)
        end
    end
    return 0.5 * (a + b)
end

@noinline function inverse_square_1d_event_distance(
        U::InverseSquarePropagator, s::System, p::Int, q::Int,
        dir::Float64, s_max::Float64, k::EventKey, scale::Float64,
    )
    σ = 2.0 * s.λ * s.τ
    ν = sqrt(0.25 + U.g / (2.0 * s.λ))
    L = s.cell.length[1]
    fold = s.cell.fold[1]
    halfL, invL = 0.5 * L, s.cell.inverse[1]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        @inbounds begin # bounds: s.dim == 1, j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N ⊆ 1:capacity
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            dx0 = dir * min_image_axis(s.r[1, j, p] - s.r[1, j, q], fold, invL)
            da = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j, p], fold, invL)
            db = dir * min_image_axis(s.r[1, j′, q′] - s.r[1, j, q], fold, invL)
            dx1_min = dir * min_image_axis(s.r[1, j′, p′] - s.r[1, j′, q′], fold, invL)
        end
        D = da - db
        d = 0.5 * abs(D)
        if abs(dx0) <= abs(dx1_min)
            m0 = dx0 + 0.5 * D
        else
            m0 = dx1_min - 0.5 * D
        end
        m0 = clamp(m0, -halfL, halfL)
        abs(m0) <= d && return 0.0
        s_wrap = halfL - m0
        if m0 < -d
            s_a = 0.0
            m_lo = m0
            m_hi = min(m0 + s_best, -d)
        elseif s_wrap < s_best && d < halfL
            s_a = s_wrap
            m_lo = -halfL
            m_hi = min(-halfL + (s_best - s_wrap), -d)
        else
            continue
        end
        m_hi <= m_lo && continue
        seeded || (seed = pair_seed(k, p, q); seeded = true)
        ΔE = link_budget(seed, j)
        E_lo, _ = inverse_square_1d_energy_and_deriv(ν, m_lo, d, σ, scale)
        E_hi = m_hi >= -d ? Inf : first(inverse_square_1d_energy_and_deriv(ν, m_hi, d, σ, scale))
        if ΔE <= E_hi - E_lo
            m_star = invert_inverse_square_1d(ν, m_lo, -d, d, σ, E_lo + ΔE, scale)
            s_ev = s_a + (m_star - m_lo)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

# Energy and ray derivative dE/ds for 2D/3D InverseSquarePropagator on a smooth link piece.
@inline function inverse_square_23d_energy_and_deriv(
        U::InverseSquarePropagator, γ::Float64, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, τ::Float64, λ::Float64, scale::Float64,
    )
    rr = rperp0_2 + x * x
    rr′ = rperp1_2 + x′ * x′
    (rr <= 0.0 || rr′ <= 0.0) && return Inf, Inf
    F, dF, dcF = inverse_square_ratio_gradient(U, γ, rr, rr′, dd, τ, λ)
    F <= 0.0 && return Inf, Inf
    F >= 1.0 && return 0.0, 0.0
    A, B, C = inverse_square_gradients(F, dF, dcF, rr, rr′, dd, 2.0 * λ * τ)
    # ∇_r u = A r + C r′, ∇_{r′} u = B r′ + C r => du/ds = A x + B x′ + C (x + x′)
    du_ds = A * x + B * x′ + C * (x + x′)
    return -scale * log(F), -scale * du_ds
end

# Fast scalar energy E(s) = -scale * log(F) on a smooth piece of 2D/3D InverseSquarePropagator.
@inline function inverse_square_23d_energy(
        U::InverseSquarePropagator, γ::Float64, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, τ::Float64, λ::Float64, scale::Float64,
    )
    rr = rperp0_2 + x * x
    rr′ = rperp1_2 + x′ * x′
    (rr <= 0.0 || rr′ <= 0.0) && return Inf
    F, _ = inverse_square_ratio(U, γ, rr, rr′, dd, τ, λ, false)
    F <= 0.0 && return Inf
    F >= 1.0 && return 0.0
    return -scale * log(F)
end

# Exact safeguarded Newton-bisection on the strictly increasing Region I (x <= 0 and x' <= 0)
# of a smooth 2D/3D InverseSquarePropagator piece. Bracket [s_lo, s_hi] is unclipped by horizon.
@inline function invert_monotone_isq_23d(
        U::InverseSquarePropagator, γ::Float64, rperp0_2::Float64, rperp1_2::Float64,
        x0_a::Float64, x1_a::Float64, s_a::Float64, dd::Float64,
        s_lo::Float64, s_hi::Float64, E_target::Float64, τ::Float64, λ::Float64, scale::Float64,
    )
    a, b = s_lo, s_hi
    s = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + s) && return s
        x = x0_a + (s - s_a)
        x′ = x1_a + (s - s_a)
        E, dE = inverse_square_23d_energy_and_deriv(U, γ, rperp0_2, rperp1_2, x, x′, dd, τ, λ, scale)
        if !isfinite(E)
            b = s
            s = 0.5 * (a + b)
            continue
        end
        f = E - E_target
        if f < 0.0
            a = s
        else
            b = s
        end
        if isfinite(dE) && dE > 0.0
            s_new = s - f / dE
            s = (a < s_new < b) ? s_new : 0.5 * (a + b)
        else
            s = 0.5 * (a + b)
        end
    end
    return 0.5 * (a + b)
end

# Rigorous thinning step (Δs, M_local) for Region II (x * x' < 0) of a 2D/3D
# InverseSquarePropagator smooth piece (docs/derivations.md §27). Primary bound uses the
# explicit Local Souplet-Zhang (2006) parabolic gradient estimate for ∂_t u = 2λ Δ u - (g/|x|²) u
# combined with Gronwall's lemma on [s, s + Δs], which depends only logarithmically on F = ρ/ρ₀
# and never overflows at large spread = z(1 - c) or small τ. At small spread (< 3) and moderate F,
# takes the tighter of this bound and the Bessel-ratio Jacobi-Anger/Rayleigh bound (which decays
# as O(γ/r³) at large separation).
@inline function inverse_square_23d_thinning_step(
        U::InverseSquarePropagator, γ::Float64, rperp0_2::Float64, rperp1_2::Float64,
        x::Float64, x′::Float64, dd::Float64, ds_rem::Float64, τ::Float64, λ::Float64, scale::Float64,
    )
    σ = 2.0 * λ * τ
    rr = rperp0_2 + x * x
    rr′ = rperp1_2 + x′ * x′
    (rr <= 0.0 || rr′ <= 0.0) && return 0.0, Inf
    F0, _ = inverse_square_ratio(U, γ, rr, rr′, dd, τ, λ, false)
    F0 <= 0.0 && return 0.0, Inf
    F_eff = min(F0, 1.0)
    r = sqrt(rr)
    r′ = sqrt(rr′)
    sqσ = sqrt(σ)
    Δs = min(ds_rem, 0.5 * sqσ, max(0.5 * min(r, r′), 1.0e-6 * sqσ))
    if x < 0.0 && x * x > rperp0_2
        Δs = min(Δs, 0.5 * (-x))
    end
    if x′ < 0.0 && x′ * x′ > rperp1_2
        Δs = min(Δs, 0.5 * (-x′))
    end
    x_e = x + Δs
    x′_e = x′ + Δs
    r_e = sqrt(rperp0_2 + x_e * x_e)
    r′_e = sqrt(rperp1_2 + x′_e * x′_e)
    r_lo = x >= 0.0 ? r : (x_e <= 0.0 ? r_e : sqrt(rperp0_2))
    r′_lo = x′ >= 0.0 ? r′ : (x′_e <= 0.0 ? r′_e : sqrt(rperp1_2))
    (r_lo <= 0.0 || r′_lo <= 0.0) && return 0.0, Inf

    # 1. Exponent-free Local Souplet-Zhang + Gronwall bound (valid for all r_lo, r'_lo, F0 > 0)
    d_dim = Float64(U.dim)
    d_len = sqrt(dd)
    c_g = cbrt(0.5 * γ)
    R_frac = inv(1.0 + max(1.0, c_g / 6.0))
    R_opt = sqrt(36.0 * σ * sqσ / max(d_len, sqσ))
    R = min(R_frac * r_lo, R_opt)
    R′ = min(R_frac * r′_lo, R_opt)
    c_lap = 6.0
    K_r = 4.0 / R + sqrt(0.5 / σ + c_lap / (R * R)) + c_g / (r_lo - R)
    K_r′ = 4.0 / R′ + sqrt(0.5 / σ + c_lap / (R′ * R′)) + c_g / (r′_lo - R′)
    K_sum = K_r + K_r′
    d_min = max(0.0, d_len - R)
    d_min′ = max(0.0, d_len - R′)
    c0 = 2.0 + 0.5 * d_dim * log(2.0)
    C_r = c0 + (dd - d_min * d_min) / (4.0 * σ)
    C_r′ = c0 + (dd - d_min′ * d_min′) / (4.0 * σ)
    C_eff = (K_r * C_r + K_r′ * C_r′) / K_sum
    Δs_sz = min(Δs, log(2.0) / K_sum)
    E0 = -log(F_eff)
    M_sz = (1.0 + 1.0e-12) * scale * exp(K_sum * Δs_sz) * K_sum * (C_eff + E0)

    # 2. Small-spread Bessel-ratio bound (tighter at large separation where |E'| = O(γ/r³))
    if F_eff > 1.0e-3
        r_hi = max(r, r_e)
        r′_hi = max(r′, r′_e)
        z_lo = r_lo * r′_lo / (2.0 * σ)
        z_hi = r_hi * r′_hi / (2.0 * σ)
        d_diff_lo = max(0.0, r_lo - r′_hi, r′_lo - r_hi)
        spread_max = min(max(0.0, (dd - d_diff_lo * d_diff_lo) / (4.0 * σ)), 2.0 * z_hi)
        if z_lo > 0.0 && spread_max < 3.0
            d_diff_hi = min(d_len, max(abs(r_hi - r′_lo), abs(r′_hi - r_lo)))
            E_sp = exp(spread_max)
            μ = U.dim == 2 ? 0.0 : 0.5
            ν0 = sqrt(μ * μ + γ)
            I_mu = scaled_besseli(μ, z_lo)
            I_nu0 = scaled_besseli(ν0, z_lo)
            ε = I_mu > 0.0 ? clamp(1.0 - I_nu0 / I_mu, 0.0, 1.0) : 1.0
            D_max = min(1.0, E_sp * ε)
            dH_dz_max = ε * (1.0 + sqrt(Float64(U.dim - 1) / z_lo)) + (ν0 - μ) / z_lo
            L_F = (d_diff_hi / σ) * D_max + E_sp * (dH_dz_max * ((r_hi + r′_hi) / (2.0 * σ)) + ε * (d_len / σ))
            if isfinite(L_F) && L_F > 0.0
                Δs_b = min(Δs, 0.5 * F_eff / L_F)
                M_b = (1.0 + 1.0e-12) * scale * (2.0 * L_F / F_eff)
                if M_b < M_sz && Δs_b >= 0.5 * Δs_sz
                    return Δs_b, M_b
                end
            end
        end
    end

    return Δs_sz, M_sz
end

# Run one smooth piece [s_a, s_b] of a 2D/3D InverseSquarePropagator link, with optional upward
# jump test from E_prev to E(s_a^+) when has_prev is true. By reflection positivity of the even
# repulsive heat kernel (docs/derivations.md §27):
#   - Region I  [s_a, s_1] (x <= 0, x' <= 0): E'(s) >= 0 strictly -> exact Newton-bisection;
#   - Region II [s_1, s_2] (x * x' < 0):      opposite signs -> rigorous local-bound thinning;
#   - Region III [s_2, s_b] (x >= 0, x' >= 0): E'(s) <= 0 strictly -> zero events.
@noinline function inverse_square_23d_piece_event(
        U::InverseSquarePropagator, γ::Float64, rperp0_2::Float64, rperp1_2::Float64,
        x0_a::Float64, x1_a::Float64, dd::Float64, s_a::Float64, s_b::Float64, s_hor::Float64,
        τ::Float64, λ::Float64, scale::Float64, st::SplitMixStream, has_prev::Bool, E_prev::Float64,
    )
    E_a = 0.0
    have_Ea = false
    if has_prev
        E_a = inverse_square_23d_energy(U, γ, rperp0_2, rperp1_2, x0_a, x1_a, dd, τ, λ, scale)
        have_Ea = true
        jump = E_a - E_prev
        if jump > 0.0
            !isfinite(jump) && return s_a, E_a
            b, st = exp_budget(st)
            b <= jump && return s_a, E_a
        end
    end

    # Partition [s_a, s_b] into Regions I, II, III (independent of s_hor).
    u_lo = min(-x0_a, -x1_a)
    u_hi = max(-x0_a, -x1_a)
    s_1 = clamp(s_a + u_lo, s_a, s_b)
    s_2 = clamp(s_a + u_hi, s_a, s_b)

    # Region I: [s_a, s_1] where both x <= 0 and x' <= 0 -> E strictly increasing.
    if s_1 > s_a
        E_lo = have_Ea ? E_a : inverse_square_23d_energy(U, γ, rperp0_2, rperp1_2, x0_a, x1_a, dd, τ, λ, scale)
        E_hi = inverse_square_23d_energy(U, γ, rperp0_2, rperp1_2, x0_a + (s_1 - s_a), x1_a + (s_1 - s_a), dd, τ, λ, scale)
        b1, st = exp_budget(st)
        rise = E_hi - E_lo
        if rise > b1
            s_ev = invert_monotone_isq_23d(U, γ, rperp0_2, rperp1_2, x0_a, x1_a, s_a, dd, s_a, s_1, E_lo + b1, τ, λ, scale)
            return ifelse(s_ev < s_hor, s_ev, Inf), 0.0
        end
    end

    # Region II: [s_1, s_2] where x and x' have opposite signs -> exact local-bound thinning.
    if s_2 > s_1 && s_1 < s_hor
        s = s_1
        s_end = min(s_2, s_hor)
        while s < s_end
            ds_rem = s_2 - s
            ds_rem <= 1.0e-14 && break
            x = x0_a + (s - s_a)
            x′ = x1_a + (s - s_a)
            Δs, M_local = inverse_square_23d_thinning_step(U, γ, rperp0_2, rperp1_2, x, x′, dd, ds_rem, τ, λ, scale)
            Δs == 0.0 && return s, Inf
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
            s >= s_hor && return Inf, 0.0
            xt = x0_a + (s - s_a)
            x′t = x1_a + (s - s_a)
            _, dE_ds = inverse_square_23d_energy_and_deriv(U, γ, rperp0_2, rperp1_2, xt, x′t, dd, τ, λ, scale)
            u, st = draw_uniform(st)
            if dE_ds > 0.0 && u * M_local < dE_ds
                return s, 0.0
            end
        end
    end

    # Region III: [s_2, s_b] where both x >= 0 and x' >= 0 -> E strictly decreasing (zero events).
    if s_b < s_hor
        E_out = inverse_square_23d_energy(U, γ, rperp0_2, rperp1_2, x0_a + (s_b - s_a), x1_a + (s_b - s_a), dd, τ, λ, scale)
        return Inf, E_out
    end
    return Inf, 0.0
end

# Run one non-wrapping interval [t_a, t_b] ⊆ [0, halfL] of a 2D/3D InverseSquarePropagator link,
# splitting at the unique |r_0(s)|² == |r_1(s)|² switch point when `joint_link` is active.
@inline function inverse_square_23d_interval_event(
        U::InverseSquarePropagator, γ::Float64,
        rperp0_2::Float64, rperp1_2::Float64, far0_perp2::Float64, far1_perp2::Float64,
        y0_a::Float64, y1_a::Float64, D_α::Float64, dd::Float64, joint_trans::Bool,
        t_a::Float64, t_b::Float64, s_best::Float64, L::Float64, τ::Float64, λ::Float64, scale::Float64,
        seed::UInt64, base_idx::Int, has_prev::Bool, E_prev::Float64,
    )
    (t_b <= t_a || t_a >= s_best) && return s_best, has_prev, E_prev
    is_joint = joint_trans || abs(D_α - (y1_a - y0_a)) > 0.5 * L
    if !is_joint
        st = SplitMixStream(splitmix_draw(seed, base_idx), UInt64(0))
        s_ev, E_end = inverse_square_23d_piece_event(
            U, γ, rperp0_2, rperp1_2, y0_a, y1_a, dd, t_a, t_b, s_best, τ, λ, scale, st, has_prev, E_prev,
        )
        return ifelse(s_ev < s_best, s_ev, s_best), true, E_end
    end
    # f(u) = |r_0(t_a + u)|² - |r_1(t_a + u)|² = c0 + c1 * u is linear in u ∈ [0, t_b - t_a].
    # Branch A (f <= 0): (r_0, r_0 + D); Branch B (f > 0): (r_1 - D, r_1).
    dt = t_b - t_a
    c0 = (rperp0_2 + y0_a * y0_a) - (rperp1_2 + y1_a * y1_a)
    c1 = 2.0 * (y0_a - y1_a)
    u_sw = c1 != 0.0 ? -c0 / c1 : -1.0
    if 0.0 < u_sw < dt
        t_mid = t_a + u_sw
        branch1_A = c0 < 0.0 || (c0 == 0.0 && c1 <= 0.0)
        rp0_1, rp1_1, x0_1, x1_1 = branch1_A ? (rperp0_2, far1_perp2, y0_a, y0_a + D_α) : (far0_perp2, rperp1_2, y1_a - D_α, y1_a)
        st1 = SplitMixStream(splitmix_draw(seed, base_idx), UInt64(0))
        s_ev, E_mid = inverse_square_23d_piece_event(
            U, γ, rp0_1, rp1_1, x0_1, x1_1, dd, t_a, t_mid, s_best, τ, λ, scale, st1, has_prev, E_prev,
        )
        s_ev < s_best && return s_ev, true, E_mid
        t_mid >= s_best && return s_best, true, E_mid
        y0_m = y0_a + u_sw
        y1_m = y1_a + u_sw
        rp0_2, rp1_2, x0_2, x1_2 = branch1_A ? (far0_perp2, rperp1_2, y1_m - D_α, y1_m) : (rperp0_2, far1_perp2, y0_m, y0_m + D_α)
        st2 = SplitMixStream(splitmix_draw(seed, base_idx + 1), UInt64(0))
        s_ev2, E_end = inverse_square_23d_piece_event(
            U, γ, rp0_2, rp1_2, x0_2, x1_2, dd, t_mid, t_b, s_best, τ, λ, scale, st2, true, E_mid,
        )
        return ifelse(s_ev2 < s_best, s_ev2, s_best), true, E_end
    end
    branch_A = isfinite(dt) ? (c0 + 0.5 * c1 * dt <= 0.0) : (c1 < 0.0 || (c1 == 0.0 && c0 <= 0.0))
    rp0, rp1, x0, x1 = branch_A ? (rperp0_2, far1_perp2, y0_a, y0_a + D_α) : (far0_perp2, rperp1_2, y1_a - D_α, y1_a)
    st = SplitMixStream(splitmix_draw(seed, base_idx), UInt64(0))
    s_ev, E_end = inverse_square_23d_piece_event(
        U, γ, rp0, rp1, x0, x1, dd, t_a, t_b, s_best, τ, λ, scale, st, has_prev, E_prev,
    )
    return ifelse(s_ev < s_best, s_ev, s_best), true, E_end
end

@noinline function inverse_square_23d_event_distance(
        U::InverseSquarePropagator, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64,
    )
    γ = U.g / (2.0 * s.λ)
    cell = s.cell
    Lα = cell.length[α]
    halfL = 0.5 * Lα
    s_best = s_max
    seed = pair_seed(k, p, q)
    for j in 1:s.M
        # bounds: p, q ∈ 1:N ⊆ 1:capacity, j ∈ 1:M
        @inbounds begin
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
        end
        rperp0_2, rperp1_2 = 0.0, 0.0
        far0_perp2, far1_perp2 = 0.0, 0.0
        x0, x1, D_α, dd = 0.0, 0.0, 0.0, 0.0
        joint_trans = false
        @inbounds for d in 1:s.dim # bounds: s.dim == size(s.r, 1), j, j′ ∈ 1:M, p, p′, q, q′ ∈ 1:N
            rd = min_image(s.r[d, j, p] - s.r[d, j, q], cell, d)
            rd′ = min_image(s.r[d, j′, p′] - s.r[d, j′, q′], cell, d)
            da = min_image(s.r[d, j′, p′] - s.r[d, j, p], cell, d)
            db = min_image(s.r[d, j′, q′] - s.r[d, j, q], cell, d)
            Dd = da - db
            dd += Dd * Dd
            if d == α
                x0 = dir * rd
                x1 = dir * rd′
                D_α = dir * Dd
            else
                rperp0_2 += rd * rd
                rperp1_2 += rd′ * rd′
                f1 = rd + Dd
                f0 = rd′ - Dd
                far1_perp2 += f1 * f1
                far0_perp2 += f0 * f0
                joint_trans |= abs(Dd - (rd′ - rd)) > 0.5 * cell.length[d]
            end
        end
        # Wrap points of x0(s) and x1(s) in (0, halfL), independent of s_best.
        sw0 = halfL - x0
        sw1 = halfL - x1
        w0_in = 0.0 < sw0 < halfL
        w1_in = 0.0 < sw1 < halfL
        t1 = w0_in ? (w1_in ? min(sw0, sw1) : sw0) : (w1_in ? sw1 : halfL)
        t2 = (w0_in && w1_in) ? max(sw0, sw1) : halfL
        # Start coordinates on [0, t1]: if x0 == halfL (sw0 == 0), wrapped immediately to -halfL.
        y0_0 = sw0 <= 0.0 ? -halfL : x0
        y1_0 = sw1 <= 0.0 ? -halfL : x1
        base = 6 * (j - 1) + 1
        s_best, hp, Ep = inverse_square_23d_interval_event(
            U, γ, rperp0_2, rperp1_2, far0_perp2, far1_perp2,
            y0_0, y1_0, D_α, dd, joint_trans, 0.0, t1, s_best, Lα, s.τ, s.λ, scale, seed, base, false, 0.0,
        )
        if t1 < halfL && t1 < s_best
            y0_1 = (w0_in && sw0 <= t1) ? -halfL : y0_0 + t1
            y1_1 = (w1_in && sw1 <= t1) ? -halfL : y1_0 + t1
            s_best, hp, Ep = inverse_square_23d_interval_event(
                U, γ, rperp0_2, rperp1_2, far0_perp2, far1_perp2,
                y0_1, y1_1, D_α, dd, joint_trans, t1, t2, s_best, Lα, s.τ, s.λ, scale, seed, base + 2, hp, Ep,
            )
        end
        if t2 < halfL && t2 < s_best
            y0_2 = (w0_in && sw0 <= t2) ? -halfL + (t2 - sw0) : y0_0 + t2
            y1_2 = (w1_in && sw1 <= t2) ? -halfL + (t2 - sw1) : y1_0 + t2
            s_best, _, _ = inverse_square_23d_interval_event(
                U, γ, rperp0_2, rperp1_2, far0_perp2, far1_perp2,
                y0_2, y1_2, D_α, dd, joint_trans, t2, halfL, s_best, Lα, s.τ, s.λ, scale, seed, base + 4, hp, Ep,
            )
        end
    end
    return s_best
end

function pair_event_distance(
        U::InverseSquarePropagator, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ::Tuple{Float64, Float64},
    )
    scale == 0.0 && return Inf
    U.dim == 1 && return inverse_square_1d_event_distance(U, s, p, q, dir, s_max, k, scale)
    return inverse_square_23d_event_distance(U, s, p, q, α, dir, s_max, k, scale)
end

# ---------------------------------------------------------------------------------------------
# 8. PrimitivePairInteraction{<:TabulatedPairPotential}: exact piecewise-monotone spline inversion
#
# Each knot interval [r_i, r_{i+1}] of `TabulatedPairPotential` is a cubic polynomial, so its
# radial derivative U'(r) = (b_i - dv_cut) + 2 c_i t + 3 d_i t² is a quadratic with at most two
# stationary points. Splitting each knot interval at its stationary points yields strictly monotone
# sub-intervals inverted to machine precision on the unclipped sub-interval bracket, with exact
# Hard-cutoff boundary jumps at R_eff = min(U.rmax, V.rmax).

@inline function tab_prim_energy_and_deriv(U::PrimitivePairInteraction{<:TabulatedPairPotential}, r::Float64, τ_scale::Float64)
    v, dv = pair_potential_and_derivative(U.potential, r)
    if U.cutoff == CutoffMode.ShiftedForce
        return τ_scale * (v - U.v_rmax - (r - U.rmax) * U.dv_rmax), τ_scale * (dv - U.dv_rmax)
    end
    return τ_scale * v, τ_scale * dv
end

# Solve E(r) = E_target on [r_lo, r_hi] where E(r) is strictly monotone (increasing if `inc`,
# decreasing if `!inc`). Bracket is unclipped by horizon so the root is horizon-independent.
@inline function invert_monotone_tab_r(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, r_lo::Float64, r_hi::Float64,
        E_target::Float64, τ_scale::Float64, inc::Bool,
    )
    a, b = r_lo, r_hi
    r = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + r) && return r
        E, dE = tab_prim_energy_and_deriv(U, r, τ_scale)
        f = E - E_target
        if inc
            if f < 0.0
                a = r
            else
                b = r
            end
            if dE > 0.0
                rn = r - f / dE
                r = (rn > a && rn < b) ? rn : 0.5 * (a + b)
            else
                r = 0.5 * (a + b)
            end
        else
            if f > 0.0
                a = r
            else
                b = r
            end
            if dE < 0.0
                rn = r - f / dE
                r = (rn > a && rn < b) ? rn : 0.5 * (a + b)
            else
                r = 0.5 * (a + b)
            end
        end
    end
    return 0.5 * (a + b)
end

# Consume budget ΔE over one strictly monotone radial sub-interval [sub_lo, sub_hi]
# traversed from `r_from` to `r_to` (`r_from > r_to` approaching along x ≤ 0, `r_from < r_to`
# receding along x ≥ 0). `full_end` is the unclipped far end of the monotone sub-interval
# (independent of the search horizon). Returns (r_star, ΔE_rem) with r_star = NaN if no event.
@inline function tab_monotone_step(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, r_from::Float64, r_to::Float64,
        full_end::Float64, ΔE::Float64, τ_scale::Float64, approaching::Bool,
    )
    r_from == r_to && return NaN, ΔE
    E_from, _ = tab_prim_energy_and_deriv(U, r_from, τ_scale)
    E_to, _ = tab_prim_energy_and_deriv(U, r_to, τ_scale)
    dE_seg = E_to - E_from
    dE_seg <= 0.0 && return NaN, ΔE
    if ΔE <= dE_seg
        if approaching
            r_star = invert_monotone_tab_r(U, full_end, r_from, E_from + ΔE, τ_scale, false)
        else
            r_star = invert_monotone_tab_r(U, r_from, full_end, E_from + ΔE, τ_scale, true)
        end
        return r_star, 0.0
    end
    return NaN, ΔE - dE_seg
end

# Stationary points of U'(r) = (b_i - dv_cut) + 2 c_i t + 3 d_i t² in (0, h_i), sorted as (t1, t2)
# with values outside (0, h_i) set to -1.0.
@inline function spline_stationary_points(bi::Float64, ci::Float64, di::Float64, dv_cut::Float64, hi::Float64)
    A = 3.0 * di
    B = 2.0 * ci
    C = bi - dv_cut
    if abs(A) <= 1.0e-15 * (abs(B) + abs(C) + 1.0)
        if abs(B) <= 1.0e-15 * (abs(C) + 1.0)
            return -1.0, -1.0
        end
        t = -C / B
        return (0.0 < t < hi) ? t : -1.0, -1.0
    end
    disc = B * B - 4.0 * A * C
    disc <= 0.0 && return -1.0, -1.0
    sq = sqrt(disc)
    inv2A = 0.5 / A
    r1 = (-B - sq) * inv2A
    r2 = (-B + sq) * inv2A
    t1, t2 = r1 <= r2 ? (r1, r2) : (r2, r1)
    return (0.0 < t1 < hi) ? t1 : -1.0, (0.0 < t2 < hi) ? t2 : -1.0
end

# Process one knot interval [r_k, r_{k+1}] (with radial endpoints r_start -> r_end inside it,
# where r_end may be clipped by horizon while `r_full` is the unclipped chord limit).
Base.@propagate_inbounds @inline function tab_knot_interval_event(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, idx::Int, r_start::Float64, r_end::Float64,
        r_full::Float64, ΔE::Float64, τ_scale::Float64, dv_cut::Float64, approaching::Bool,
    )
    V = U.potential
    @boundscheck checkbounds(V.r, idx:(idx + 1))
    # bounds: V.r checked above; V.coeffs has size (4, length(V.r) - 1) fixed by TabulatedPairPotential constructor
    @inbounds begin
        rk = V.r[idx]
        rk1 = V.r[idx + 1]
        bi, ci, di = V.coeffs[2, idx], V.coeffs[3, idx], V.coeffs[4, idx]
    end
    t1, t2 = spline_stationary_points(bi, ci, di, dv_cut, rk1 - rk)
    # Build up to 3 sorted breakpoints in [rk, rk1]
    p1 = t1 > 0.0 ? rk + t1 : -1.0
    p2 = t2 > 0.0 ? rk + t2 : -1.0
    if approaching
        # Traverse downward from r_start down to r_end (r_full <= r_end <= r_start)
        cur = r_start
        for bp in (p2, p1, rk)
            bp < 0.0 && continue
            bp >= cur && continue
            sub_end = max(bp, r_end)
            sub_full = max(bp, r_full)
            r_star, ΔE = tab_monotone_step(U, cur, sub_end, sub_full, ΔE, τ_scale, true)
            !isnan(r_star) && return r_star, 0.0
            cur = sub_end
            cur <= r_end && break
        end
    else
        # Traverse upward from r_start up to r_end (r_start <= r_end <= r_full)
        cur = r_start
        for bp in (p1, p2, rk1)
            bp < 0.0 && continue
            bp <= cur && continue
            sub_end = min(bp, r_end)
            sub_full = min(bp, r_full)
            r_star, ΔE = tab_monotone_step(U, cur, sub_end, sub_full, ΔE, τ_scale, false)
            !isnan(r_star) && return r_star, 0.0
            cur = sub_end
            cur >= r_end && break
        end
    end
    return NaN, ΔE
end

# Exact event distance for one non-wrapping segment x ∈ [x_a, x_b] of a tabulated primitive pair potential.
@noinline function prim_tab_segment_event(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, rperp2::Float64, R_eff::Float64,
        s_a::Float64, x_a::Float64, x_b::Float64, ΔE::Float64, τ_scale::Float64, v_cut::Float64,
    )
    h_max = sqrt(R_eff * R_eff - rperp2)
    (x_b <= -h_max || x_a >= h_max) && return Inf, ΔE
    V = U.potential
    dv_cut = U.cutoff == CutoffMode.ShiftedForce ? U.dv_rmax : 0.0
    nm1 = length(V.r) - 1
    rperp = sqrt(rperp2)

    # 1. Entry step jump at x = -h_max (CutoffMode.Hard, v_cut > 0)
    if v_cut > 0.0 && x_a < -h_max && -h_max <= x_b
        jump = τ_scale * v_cut
        if ΔE <= jump
            return s_a + (-h_max - x_a), 0.0
        end
        ΔE -= jump
    end

    # 2. Approaching half: x ∈ [max(x_a, -h_max), min(x_b, 0)] (r decreases from r_lo_x down to r_hi_x)
    xa_app = max(x_a, -h_max)
    xb_app = min(x_b, 0.0)
    if xb_app > xa_app
        r_start = min(R_eff, sqrt(rperp2 + xa_app * xa_app))
        r_end = min(r_start, sqrt(rperp2 + xb_app * xb_app))
        r_full = rperp
        cur = r_start
        # Spline region [V.rmin, R_eff] traversed downward
        if cur > V.rmin && r_end < cur
            r_spl_end = max(r_end, V.rmin)
            r_spl_full = max(r_full, V.rmin)
            idx = spline_interval(V, cur)
            # If cur lands exactly on an interior knot V.r[idx], start in idx - 1 going downward
            # bounds: 1 <= idx <= nm1
            @inbounds if idx > 1 && cur <= V.r[idx]
                idx -= 1
            end
            while idx >= 1 && cur > r_spl_end
                # bounds: 1 <= idx <= nm1
                rk = @inbounds V.r[idx]
                seg_end = max(r_spl_end, rk)
                seg_full = max(r_spl_full, rk)
                r_star, ΔE = tab_knot_interval_event(U, idx, cur, seg_end, seg_full, ΔE, τ_scale, dv_cut, true)
                if !isnan(r_star)
                    x_star = -sqrt(max(0.0, r_star * r_star - rperp2))
                    return s_a + (x_star - x_a), 0.0
                end
                cur = seg_end
                idx -= 1
            end
        end
        # Linear inner extrapolation region [0, V.rmin] traversed downward
        if cur > r_end && r_end < V.rmin
            slope = @inbounds V.coeffs[2, 1] - dv_cut # bounds: TabulatedPairPotential has size(coeffs, 2) >= 3
            if slope < 0.0
                rate_r = -τ_scale * slope
                dE_seg = rate_r * (cur - r_end)
                if ΔE <= dE_seg
                    r_star = cur - ΔE / rate_r
                    x_star = -sqrt(max(0.0, r_star * r_star - rperp2))
                    return s_a + (x_star - x_a), 0.0
                end
                ΔE -= dE_seg
            end
        end
    end

    # 3. Receding half: x ∈ [max(x_a, 0), min(x_b, +h_max)] (r increases from r_start up to r_end)
    xa_rec = max(x_a, 0.0)
    xb_rec = min(x_b, h_max)
    if xb_rec > xa_rec
        r_start = min(R_eff, sqrt(rperp2 + xa_rec * xa_rec))
        r_end = min(R_eff, sqrt(rperp2 + xb_rec * xb_rec))
        r_full = R_eff
        cur = r_start
        # Linear inner extrapolation region [0, V.rmin] traversed upward
        if cur < V.rmin && r_end > cur
            lin_end = min(r_end, V.rmin)
            slope = @inbounds V.coeffs[2, 1] - dv_cut # bounds: TabulatedPairPotential has size(coeffs, 2) >= 3
            if slope > 0.0
                rate_r = τ_scale * slope
                dE_seg = rate_r * (lin_end - cur)
                if ΔE <= dE_seg
                    r_star = cur + ΔE / rate_r
                    x_star = sqrt(max(0.0, r_star * r_star - rperp2))
                    return s_a + (x_star - x_a), 0.0
                end
                ΔE -= dE_seg
            end
            cur = lin_end
        end
        # Spline region [V.rmin, R_eff] traversed upward
        if cur < r_end && r_end > V.rmin
            idx = spline_interval(V, cur)
            while idx <= nm1 && cur < r_end
                # bounds: 1 <= idx <= nm1
                rk1 = @inbounds V.r[idx + 1]
                seg_end = min(r_end, rk1)
                seg_full = min(r_full, rk1)
                r_star, ΔE = tab_knot_interval_event(U, idx, cur, seg_end, seg_full, ΔE, τ_scale, dv_cut, false)
                if !isnan(r_star)
                    x_star = sqrt(max(0.0, r_star * r_star - rperp2))
                    return s_a + (x_star - x_a), 0.0
                end
                cur = seg_end
                idx += 1
            end
        end
    end

    # 4. Exit step jump at x = +h_max (CutoffMode.Hard, v_cut < 0)
    if v_cut < 0.0 && x_a <= h_max && h_max < x_b
        jump = -τ_scale * v_cut
        if ΔE <= jump
            return s_a + (h_max - x_a), 0.0
        end
        ΔE -= jump
    end

    return Inf, ΔE
end

@noinline function pair_event_distance(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::Tuple{Float64, Float64},
    )
    τ_base = s.τ * scale
    τ_base == 0.0 && return Inf
    R_eff, v_cut = ctx
    R_eff2 = R_eff * R_eff
    cell = s.cell
    halfL = 0.5 * cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        τ_scale = τ_base * slice_potential_weight(s.action, j)
        x0, rperp2 = ray_coords(s.r, j, p, q, α, dir, cell, s.dim)
        rperp2 >= R_eff2 && continue
        h_max = sqrt(R_eff2 - rperp2)
        s_wrap = halfL - x0
        if s_wrap >= s_best
            (x0 + s_best <= -h_max || x0 >= h_max) && continue
            seeded || (seed = pair_seed(k, p, q); seeded = true)
            s_ev, _ = prim_tab_segment_event(U, rperp2, R_eff, 0.0, x0, x0 + s_best, link_budget(seed, j), τ_scale, v_cut)
            s_ev < s_best && (s_best = s_ev)
        else
            x_end = -halfL + (s_best - s_wrap)
            ((halfL <= -h_max || x0 >= h_max) && (x_end <= -h_max || -halfL >= h_max)) && continue
            seeded || (seed = pair_seed(k, p, q); seeded = true)
            ΔE = link_budget(seed, j)
            s_ev, ΔE = prim_tab_segment_event(U, rperp2, R_eff, 0.0, x0, halfL, ΔE, τ_scale, v_cut)
            if s_ev < s_best
                s_best = s_ev
                continue
            end
            s_ev, _ = prim_tab_segment_event(U, rperp2, R_eff, s_wrap, -halfL, x_end, ΔE, τ_scale, v_cut)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# 9. EwaldCoulomb and EwaldDipolar (3D periodic Ewald sums):
#    Factorised into reciprocal-space sum (C^∞ periodic with global derivative bound Σ|w_m k_{m,α}|)
#    plus individual real-space lattice images n ∈ Z³ inside rcut:
#    - EwaldCoulomb real space: strictly decreasing erfc(αR)/R => exact entry jump + monotone inversion;
#    - EwaldDipolar real space: exact hard-core collision + entry/exit jumps + rigorous local-bound thinning.

@inline function ewald_recip_deriv(U, dx::Float64, dy::Float64, dz::Float64, α::Int)
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    g = 0.0
    # bounds: EwaldCoulomb and EwaldDipolar build kx, ky, kz, wk with identical axes
    @inbounds for m in eachindex(wk)
        kxm, kym, kzm = kx[m], ky[m], kz[m]
        kα = α == 1 ? kxm : (α == 2 ? kym : kzm)
        kα == 0.0 && continue
        g -= wk[m] * kα * sin(kxm * dx + kym * dy + kzm * dz)
    end
    return g
end

# Constant-bound Lewis-Shedler thinning for the reciprocal-space Ewald sum on [0, s_hor].
@inline function ewald_recip_event(
        U, dx0::Float64, dy0::Float64, dz0::Float64, α::Int, dir::Float64, s_hor::Float64,
        τ_scale::Float64, Kmax::Float64, st::SplitMixStream,
    )
    M_rate = (1.0 + 1.0e-12) * τ_scale * Kmax
    M_rate <= 0.0 && return Inf
    inv_M = inv(M_rate)
    t = 0.0
    while true
        b, st = exp_budget(st)
        t += b * inv_M
        t >= s_hor && return Inf
        dt = dir * t
        dx = α == 1 ? dx0 + dt : dx0
        dy = α == 2 ? dy0 + dt : dy0
        dz = α == 3 ? dz0 + dt : dz0
        λ_true = τ_scale * dir * ewald_recip_deriv(U, dx, dy, dz, α)
        u, st = draw_uniform(st)
        if λ_true > 0.0 && u * M_rate < λ_true
            return t
        end
    end
    return Inf
end

@inline function ewald_coulomb_sr_energy_and_deriv(U::EwaldCoulomb, rperp2::Float64, x::Float64, τ_scale::Float64)
    R2 = rperp2 + x * x
    R2 <= 0.0 && return Inf, Inf
    R = sqrt(R2)
    invR = inv(R)
    e, q = ewald_exp_erfcx(U.α * R)
    c = τ_scale * U.g * INV_SQRT_PI * e
    E = c * q * invR
    # dE/dx = -c * (q/R + 2α) * (x / R²) > 0 for x < 0
    dE = -c * (q * invR + 2.0 * U.α) * (x * invR * invR)
    return E, dE
end

@inline function invert_ewald_coulomb_sr(
        U::EwaldCoulomb, rperp2::Float64, x_lo::Float64, E_target::Float64, τ_scale::Float64,
    )
    a, b = x_lo, 0.0
    x = 0.5 * (a + b)
    for _ in 1:52
        (b - a) <= 1.0e-13 * (1.0 + abs(x)) && return x
        E, dE = ewald_coulomb_sr_energy_and_deriv(U, rperp2, x, τ_scale)
        f = E - E_target
        if f < 0.0
            a = x
        else
            b = x
        end
        if isfinite(f) && isfinite(dE) && dE > 0.0
            xn = x - f / dE
            x = (xn > a && xn < b) ? xn : 0.5 * (a + b)
        else
            x = 0.5 * (a + b)
        end
    end
    return 0.5 * (a + b)
end

# The real-space images on one axis: one more on the axis of motion, where the separation leaves the minimum image.
@inline image_range(nmax::Int, longitudinal::Bool) = (-(nmax + longitudinal), nmax + longitudinal)

@noinline function pair_event_distance(
        U::EwaldCoulomb, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::NTuple{5, Float64},
    )
    τ_base = s.τ * scale
    τ_base == 0.0 && return Inf
    Kx, Ky, Kz, rcut, v_rcut = ctx
    Kmax = α == 1 ? Kx : (α == 2 ? Ky : Kz)
    Lx, Ly, Lz = U.L
    invLx, invLy, invLz = s.cell.inverse
    rcut2 = U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    stride_y = 2 * nmax_y + 3
    stride_z = 2 * nmax_z + 3
    s_best = s_max
    seed = pair_seed(k, p, q)
    for j in 1:s.M
        τ_scale = τ_base * slice_potential_weight(s.action, j)
        @inbounds begin # bounds: s.dim == 3, j ∈ 1:M, p, q ∈ 1:N
            dx0 = min_image_inv(s.r[1, j, p] - s.r[1, j, q], Lx, invLx)
            dy0 = min_image_inv(s.r[2, j, p] - s.r[2, j, q], Ly, invLy)
            dz0 = min_image_inv(s.r[3, j, p] - s.r[3, j, q], Lz, invLz)
        end
        bead_seed = splitmix_draw(seed, j)

        # 1. Reciprocal-space factor (stream index 0)
        s_rec = ewald_recip_event(
            U, dx0, dy0, dz0, α, dir, s_best, τ_scale, Kmax,
            SplitMixStream(splitmix_draw(bead_seed, 0), UInt64(0)),
        )
        s_rec < s_best && (s_best = s_rec)

        # 2. Real-space images: transverse in -nmax:nmax, longitudinal in -(nmax + 1):(nmax + 1)
        nx_lo, nx_hi = image_range(nmax_x, α == 1)
        ny_lo, ny_hi = image_range(nmax_y, α == 2)
        nz_lo, nz_hi = image_range(nmax_z, α == 3)
        for nx in nx_lo:nx_hi
            rx = dx0 + nx * Lx
            rx2 = α == 1 ? 0.0 : rx * rx
            rx2 >= rcut2 && continue
            for ny in ny_lo:ny_hi
                ry = dy0 + ny * Ly
                rxy2 = α == 2 ? rx2 : rx2 + ry * ry
                rxy2 >= rcut2 && continue
                for nz in nz_lo:nz_hi
                    rz = dz0 + nz * Lz
                    rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                    rperp2 >= rcut2 && continue
                    h_cut = sqrt(rcut2 - rperp2)
                    x_a = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                    x_b = x_a + s_best
                    # Strictly increasing only on [-h_cut, 0], plus positive entry jump at -h_cut
                    (x_a >= 0.0 || x_b < -h_cut) && continue
                    img_idx = ((nx + nmax_x + 1) * stride_y + (ny + nmax_y + 1)) * stride_z + (nz + nmax_z + 1) + 1
                    ΔE = keyed_exponential(splitmix_draw(bead_seed, img_idx))
                    if x_a < -h_cut && -h_cut <= x_b
                        jump = τ_scale * v_rcut
                        if ΔE <= jump
                            s_ev = -h_cut - x_a
                            s_ev < s_best && (s_best = s_ev)
                            continue
                        end
                        ΔE -= jump
                    end
                    lo = max(x_a, -h_cut)
                    hi = min(x_b, 0.0)
                    hi <= lo && continue
                    E_lo = lo <= -h_cut ? τ_scale * v_rcut : first(ewald_coulomb_sr_energy_and_deriv(U, rperp2, lo, τ_scale))
                    E_hi = first(ewald_coulomb_sr_energy_and_deriv(U, rperp2, hi, τ_scale))
                    if ΔE <= E_hi - E_lo
                        x_star = invert_ewald_coulomb_sr(U, rperp2, lo, E_lo + ΔE, τ_scale)
                        s_ev = x_star - x_a
                        s_ev < s_best && (s_best = s_ev)
                    end
                end
            end
        end
    end
    return s_best
end

# Real-space dipolar image potential v_n(R) and directional derivative ∂_α v_n(R).
@inline function ewald_dipolar_sr_val_and_deriv(
        U::EwaldDipolar, rx::Float64, ry::Float64, rz::Float64, α::Int,
    )
    R2 = rx * rx + ry * ry + rz * rz
    R2 <= 0.0 && return Inf, Inf
    R = sqrt(R2)
    invR = inv(R)
    invR2 = invR * invR
    invR3 = invR * invR2
    invR4 = invR2 * invR2
    a = U.α
    a2 = a * a
    e, q = ewald_exp_erfcx(a * R)
    c = INV_SQRT_PI * e * invR2
    B = c * (q * invR + 2.0 * a)
    C = c * (3.0 * q * invR3 + 6.0 * a * invR2 + 4.0 * a * a2)
    Dew = c * (15.0 * q * invR3 * invR2 + 30.0 * a * invR4 + 20.0 * a * a2 * invR2 + 8.0 * a * a2 * a2)
    rn = rx * U.nx + ry * U.ny + rz * U.nz
    rn2 = rn * rn
    val = U.D * (B - rn2 * C)
    Rα = α == 1 ? rx : (α == 2 ? ry : rz)
    nα = α == 1 ? U.nx : (α == 2 ? U.ny : U.nz)
    dα = U.D * ((rn2 * Dew - C) * Rα - 2.0 * rn * C * nα)
    return val, dα
end

# Sharp upper bound on |∂_α v_n(R)| ≤ |∇ v_n(R)| over R ∈ [R_lo, R_hi] (docs/derivations.md §27,
# "Ewald dipolar real-space bound"): with P = R³ Dew(R) and Q = R C(R), P > 4 Q > 0 makes
# |∇ v_n(R)|² / D² convex in (n̂·R̂)² ∈ [0, 1], attaining its exact maximum D (P(R) - 3 Q(R)) at
# R̂ = ±n̂. Every decreasing term is evaluated at R_lo, and the single non-monotone 4 α⁴ R e^{-α²R²}
# term at R* = clamp(1/(√2 α), R_lo, R_hi).
@inline function ewald_dipolar_sr_bound(U::EwaldDipolar, R_lo::Float64, R_hi::Float64)
    a = U.α
    a2 = a * a
    invR = inv(R_lo)
    invR2 = invR * invR
    invR3 = invR * invR2
    invR4 = invR2 * invR2
    e, q = ewald_exp_erfcx(a * R_lo)
    erfc_lo = INV_SQRT_PI * e * q
    two_a_invsqpi = 2.0 * a * INV_SQRT_PI
    R_star = clamp(inv(sqrt(2.0) * a), R_lo, R_hi)
    term_peak = 4.0 * a2 * a2 * R_star * exp(-a2 * R_star * R_star)
    return (1.0 + 1.0e-12) * U.D * (
        6.0 * erfc_lo * invR4 +
            two_a_invsqpi * (e * (6.0 * invR3 + 4.0 * a2 * invR) + term_peak)
    )
end

# Exact Lewis-Shedler thinning with entry/exit jumps on one dipolar real-space image active interval
# [s_enter, s_exit] (with s_exit = min(s_cut_out, s_core_n), independent of s_hor).
@noinline function ewald_dipolar_image_event(
        U::EwaldDipolar, rx0::Float64, ry0::Float64, rz0::Float64, rperp2::Float64, x0::Float64,
        α::Int, dir::Float64, s_enter::Float64, s_exit::Float64, s_hor::Float64,
        τ_scale::Float64, st::SplitMixStream, entered::Bool, exits::Bool,
    )
    # 1. Upward jump at entry into R <= rcut
    if entered
        dt = dir * s_enter
        v_in, _ = ewald_dipolar_sr_val_and_deriv(
            U, α == 1 ? rx0 + dt : rx0, α == 2 ? ry0 + dt : ry0, α == 3 ? rz0 + dt : rz0, α,
        )
        E_in = τ_scale * v_in
        if E_in > 0.0
            b, st = exp_budget(st)
            b <= E_in && return s_enter
        end
    end

    # 2. Rigorous local-bound Lewis-Shedler thinning over (s_enter, min(s_exit, s_hor))
    s = s_enter
    s_end = min(s_exit, s_hor)
    step_cap = 0.5 / U.α
    while s < s_end
        ds_rem = s_exit - s
        ds_rem <= 1.0e-14 && break
        x = x0 + s
        R = sqrt(rperp2 + x * x)
        x < 0.0 && R <= U.rcore && return s
        U.rcore == 0.0 && x < 0.0 && rperp2 == 0.0 && -x <= 1.0e-12 && return s
        Δs = min(ds_rem, max(0.25 * R, 0.25 * U.rcore), step_cap)
        if x < 0.0 && x * x > rperp2
            Δs = min(Δs, 0.5 * (-x))
        end
        Δs <= 1.0e-14 && break
        x_e = x + Δs
        R_e = sqrt(rperp2 + x_e * x_e)
        R_lo = max(U.rcore, x >= 0.0 ? R : (x_e <= 0.0 ? R_e : sqrt(rperp2)))
        R_hi = max(R, R_e, R_lo)
        M_local = τ_scale * ewald_dipolar_sr_bound(U, R_lo, R_hi)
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
        dt = dir * s
        _, dα = ewald_dipolar_sr_val_and_deriv(
            U, α == 1 ? rx0 + dt : rx0, α == 2 ? ry0 + dt : ry0, α == 3 ? rz0 + dt : rz0, α,
        )
        λ_true = τ_scale * dir * dα
        u, st = draw_uniform(st)
        if λ_true > 0.0 && u * M_local < λ_true
            return s
        end
    end

    # 3. Upward jump at exit from R <= rcut (only when s_exit == s_cut_out < s_hor)
    if exits
        dt = dir * s_exit
        v_out, _ = ewald_dipolar_sr_val_and_deriv(
            U, α == 1 ? rx0 + dt : rx0, α == 2 ? ry0 + dt : ry0, α == 3 ? rz0 + dt : rz0, α,
        )
        E_out = τ_scale * v_out
        if E_out < 0.0
            b, st = exp_budget(st)
            b <= -E_out && return s_exit
        end
    end

    return Inf
end

@noinline function pair_event_distance(
        U::EwaldDipolar, s::System, p::Int, q::Int,
        α::Int, dir::Float64, s_max::Float64, k::EventKey, scale::Float64, ctx::NTuple{4, Float64},
    )
    τ_base = s.τ * scale
    τ_base == 0.0 && return Inf
    Kx, Ky, Kz, _ = ctx
    Kmax = α == 1 ? Kx : (α == 2 ? Ky : Kz)
    Lx, Ly, Lz = U.L
    invLx, invLy, invLz = s.cell.inverse
    L_α = α == 1 ? Lx : (α == 2 ? Ly : Lz)
    rcut2 = U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    rcore, rcore2 = U.rcore, U.rcore2
    stride_y = 2 * nmax_y + 3
    stride_z = 2 * nmax_z + 3
    s_best = s_max
    seed = pair_seed(k, p, q)
    for j in 1:s.M
        τ_scale = τ_base * slice_potential_weight(s.action, j)
        @inbounds begin # bounds: s.dim == 3, j ∈ 1:M, p, q ∈ 1:N
            dx0 = min_image_inv(s.r[1, j, p] - s.r[1, j, q], Lx, invLx)
            dy0 = min_image_inv(s.r[2, j, p] - s.r[2, j, q], Ly, invLy)
            dz0 = min_image_inv(s.r[3, j, p] - s.r[3, j, q], Lz, invLz)
        end
        # Hard-core collision at |Δ_min| == rcore (only on approach x0_min < 0, or after wrapping L_α)
        if rcore > 0.0
            x0_min = dir * (α == 1 ? dx0 : (α == 2 ? dy0 : dz0))
            rp0_2 = α == 1 ? (dy0 * dy0 + dz0 * dz0) : (α == 2 ? (dx0 * dx0 + dz0 * dz0) : (dx0 * dx0 + dy0 * dy0))
            if rp0_2 < rcore2
                h_core = sqrt(rcore2 - rp0_2)
                sc = x0_min < 0.0 ? max(0.0, -h_core - x0_min) : (-h_core - x0_min + L_α)
                sc > 0.0 && (sc = prevfloat(sc))
                sc < s_best && (s_best = sc)
                s_best == 0.0 && return 0.0
            end
        end
        bead_seed = splitmix_draw(seed, j)

        # 1. Reciprocal-space factor (stream index 0)
        s_rec = ewald_recip_event(
            U, dx0, dy0, dz0, α, dir, s_best, τ_scale, Kmax,
            SplitMixStream(splitmix_draw(bead_seed, 0), UInt64(0)),
        )
        s_rec < s_best && (s_best = s_rec)

        # 2. Real-space images
        nx_lo, nx_hi = image_range(nmax_x, α == 1)
        ny_lo, ny_hi = image_range(nmax_y, α == 2)
        nz_lo, nz_hi = image_range(nmax_z, α == 3)
        for nx in nx_lo:nx_hi
            rx = dx0 + nx * Lx
            rx2 = α == 1 ? 0.0 : rx * rx
            rx2 >= rcut2 && continue
            for ny in ny_lo:ny_hi
                ry = dy0 + ny * Ly
                rxy2 = α == 2 ? rx2 : rx2 + ry * ry
                rxy2 >= rcut2 && continue
                for nz in nz_lo:nz_hi
                    rz = dz0 + nz * Lz
                    rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                    rperp2 >= rcut2 && continue
                    h_cut = sqrt(rcut2 - rperp2)
                    x0_n = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                    s_enter = max(0.0, -h_cut - x0_n)
                    s_cut_out = h_cut - x0_n
                    s_core_n = Inf
                    if rcore > 0.0 && x0_n < 0.0 && rperp2 < rcore2
                        sc_n = max(0.0, -sqrt(rcore2 - rperp2) - x0_n)
                        s_core_n = sc_n > 0.0 ? prevfloat(sc_n) : 0.0
                    end
                    s_exit = min(s_cut_out, s_core_n)
                    if s_enter < min(s_exit, s_best)
                        img_idx = ((nx + nmax_x + 1) * stride_y + (ny + nmax_y + 1)) * stride_z + (nz + nmax_z + 1) + 1
                        st = SplitMixStream(splitmix_draw(bead_seed, img_idx), UInt64(0))
                        entered = s_enter > 0.0
                        exits = s_cut_out < s_core_n && s_cut_out < s_best
                        s_ev = ewald_dipolar_image_event(
                            U, rx, ry, rz, rperp2, x0_n, α, dir, s_enter, s_exit, s_best,
                            τ_scale, st, entered, exits,
                        )
                        s_ev < s_best && (s_best = s_ev)
                    end
                end
            end
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# External-potential event solvers (velocity reflection, docs/derivations.md §27, ADR 0157)

"""
    external_event_distance(V, sys, p, α, dir, s_max, key::UInt64) -> Float64

Displacement `d` along axis `α` in direction `dir` (`±1.0`) at which the first external-potential
reflection event occurs when worldline `p` moves rigidly through `V`. The result is `d < s_max`
when an event occurs before `s_max`, and a value `≥ s_max` (`s_max` or `Inf`) when none does.
With `E_j(d) = τ V(r_{p,j} + dir * d e_α)` (or its wave factors for [`StandingWaves`](@ref)),
the survival `P(distance > d)` is `exp(-Σ_f V_f(d))` with `V_f` the positive variation of `E_f`
on `[0, d]`. Budgets are keyed by `(key, 0, p)` (disjoint from pair-interaction keys), so the
event is independent of the search horizon `s_max` whenever it lies before `s_max`.
"""
function external_event_distance(V::AbstractPotential, sys::System, p::Int, α::Int, dir::Float64, s_max::Float64, key::UInt64)
    N = nparticles(sys)
    1 <= p <= N || throw(ArgumentError("particle index p must lie in 1:$N, got $p"))
    1 <= α <= sys.dim || throw(ArgumentError("axis α must lie in 1:$(sys.dim), got $α"))
    return external_event_distance(V, sys, p, α, dir, s_max, EventKey(key), external_ec_context(V))
end

external_event_distance(::NoPotential, ::System, ::Int, ::Int, ::Float64, ::Float64, ::EventKey, ::Tuple{Float64, Float64}) = Inf

# PotentialSum: the weight exp(-τ Σₖ Vₖ) is the product of the factors of the terms, each with budgets of its own
# (`term_key`), and the first event of all of them is the event of the sum.
external_event_distance(S::PotentialSum, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, ctx::Tuple) =
    first_potential_event(S.terms, ctx, s, p, α, dir, s_max, k, 1)
@inline first_potential_event(::Tuple{}, ::Tuple{}, ::System, ::Int, ::Int, ::Float64, s_best::Float64, ::EventKey, ::Int) = s_best
@inline function first_potential_event(terms::Tuple, ctx::Tuple, s::System, p::Int, α::Int, dir::Float64, s_best::Float64, k::EventKey, t::Int)
    d = external_event_distance(first(terms), s, p, α, dir, s_best, term_key(k, t), first(ctx))
    return first_potential_event(Base.tail(terms), Base.tail(ctx), s, p, α, dir, min(d, s_best), k, t + 1)
end

# 1. HarmonicTrap: E_j(s) = (τ c_j k_α / 2) x_j(s)² + const, exact quadratic inversion per bead.
@noinline function external_event_distance(
        V::HarmonicTrap, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, ::Tuple{Float64, Float64},
    )
    c_base = 0.5 * s.τ * trap_strength(V, α)
    c_base == 0.0 && return Inf
    halfL = 0.5 * s.cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        c = c_base * slice_potential_weight(s.action, j)
        # bounds: α ∈ 1:s.dim, j ∈ 1:s.M, p ∈ 1:N
        x0 = clamp(dir * @inbounds(s.r[α, j, p]), -halfL, halfL)
        s_wrap = halfL - x0
        (s_wrap >= s_best && (c > 0.0 ? x0 + s_best <= 0.0 : x0 >= 0.0)) && continue
        seeded || (seed = external_seed(k, p); seeded = true)
        ΔE = link_budget(seed, j)
        if s_wrap < s_best
            s_ev, ΔE = harmonic_segment_event(c, 0.0, x0, halfL, ΔE)
            if s_ev < s_best
                s_best = s_ev
                continue
            end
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

# Scalar allocation-free ∂_α V(x1, x2) for OpticalLattice (matching `lattice_intensity_and_gradient`).
@inline function optical_lattice_deriv(V::OpticalLattice, x1::Float64, x2::Float64, α::Int)
    s, c, ds, dc = 0.0, 0.0, 0.0, 0.0
    if V.paired
        # bounds: the constructor gives kx and ky equal axes
        @inbounds for j in eachindex(V.kx)
            sφ, cφ = sincos(V.kx[j] * x1 + V.ky[j] * x2)
            c += cφ
            kα = α == 1 ? V.kx[j] : V.ky[j]
            dc -= 2.0 * sφ * kα
        end
        c = 2.0 * c / V.nbeams
        return V.depth * 2.0 * (c * dc) / V.nbeams
    end
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        sφ, cφ = sincos(V.kx[j] * x1 + V.ky[j] * x2)
        kα = α == 1 ? V.kx[j] : V.ky[j]
        s += sφ
        c += cφ
        ds += cφ * kα
        dc -= sφ * kα
    end
    invn = inv(Float64(V.nbeams))
    s *= invn
    c *= invn
    return V.depth * 2.0 * (s * ds + c * dc) * invn
end

# 2. OpticalLattice: exact constant-bound Lewis-Shedler thinning per bead.
@noinline function external_event_distance(
        V::OpticalLattice, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, ctx::Tuple{Float64, Float64},
    )
    M_base = s.τ * (α == 1 ? ctx[1] : ctx[2])
    M_base <= 0.0 && return Inf
    s_best = s_max
    seed = external_seed(k, p)
    for j in 1:s.M
        cj = slice_potential_weight(s.action, j)
        τ_j = s.τ * cj
        M_rate = M_base * cj
        inv_M = inv(M_rate)
        # bounds: OpticalLattice requires dim == 2, j ∈ 1:s.M, p ∈ 1:N
        @inbounds begin
            x1 = s.r[1, j, p]
            x2 = s.r[2, j, p]
        end
        st = SplitMixStream(splitmix_draw(seed, j), UInt64(0))
        t = 0.0
        while true
            b, st = exp_budget(st)
            t += b * inv_M
            t >= s_best && break
            dt = dir * t
            dV = optical_lattice_deriv(V, α == 1 ? x1 + dt : x1, α == 2 ? x2 + dt : x2, α)
            λ_true = τ_j * dir * dV
            u, st = draw_uniform(st)
            if λ_true > 0.0 && u * M_rate < λ_true
                s_best = t
                break
            end
        end
    end
    return s_best
end

# Exact closed-form first event distance for canonical cosine energy A cos(θ0 + Ω s),
# with A > 0, Ω > 0, θ0 ∈ [0, 2π), and Exp(1) budget ΔE.
@inline function cosine_event_distance(A::Float64, Ω::Float64, θ0::Float64, ΔE::Float64)
    if θ0 >= π
        c0 = cos(θ0)
        rise_rem = A * (1.0 - c0)
        if ΔE <= rise_rem
            c_star = clamp(c0 + ΔE / A, -1.0, 1.0)
            return max(0.0, (2π - acos(c_star) - θ0) / Ω)
        end
        ΔE -= rise_rem
        Δθ_base = 3π - θ0
    else
        Δθ_base = π - θ0
    end
    twoA = 2.0 * A
    n_full = floor(ΔE / twoA)
    ΔE_rem = ΔE - n_full * twoA
    u = acos(clamp(1.0 - ΔE_rem / A, -1.0, 1.0))
    return (Δθ_base + n_full * (2π) + u) / Ω
end

# 3. StandingWaves: V(x) = Σ_k V_k cos²(G_k·x) = Σ_k (V_k/2)(1 + cos(2 G_k·x)), exact closed-form
#    inversion per bead and wave factor.
@noinline function external_event_distance(
        V::StandingWaves, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, ::Tuple{Float64, Float64},
    )
    nwaves = length(V.amplitudes)
    s_best = s_max
    seed, seeded = UInt64(0), false
    twoπ = 2.0 * π
    inv_twoπ = inv(twoπ)
    for j in 1:s.M
        τ_j = s.τ * slice_potential_weight(s.action, j)
        for kw in 1:nwaves
            # bounds: StandingWaves constructor guarantees size(wavevectors) == (dim, nwaves)
            @inbounds begin
                Vk = V.amplitudes[kw]
                Gα = V.wavevectors[α, kw]
            end
            A = 0.5 * τ_j * abs(Vk)
            ω = dir * Gα
            Ω = 2.0 * abs(ω)
            (A == 0.0 || Ω == 0.0) && continue
            φ0 = 0.0
            # bounds: d ∈ 1:s.dim == axes(V.wavevectors, 1), j ∈ 1:s.M, p ∈ 1:N
            @inbounds for d in 1:s.dim
                φ0 += V.wavevectors[d, kw] * s.r[d, j, p]
            end
            θ = ω < 0.0 ? -2.0 * φ0 : 2.0 * φ0
            Vk < 0.0 && (θ += π)
            θ0 = θ - twoπ * floor(θ * inv_twoπ)
            seeded || (seed = external_seed(k, p); seeded = true)
            ΔE = keyed_exponential(splitmix_draw(seed, (j - 1) * nwaves + kw))
            s_ev = cosine_event_distance(A, Ω, θ0, ΔE)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    return s_best
end

# ---------------------------------------------------------------------------------------------
# Fourth-order force-term event solvers (velocity reflection, docs/derivations.md §40, ADR 0161)
#
# Under TakahashiImada and Chin, slice j with force weight d_j > 0 carries the squared-force
# energy E_{force,j}(s) = w_j Σ_w |F_{w,j}(s)|² with w_j = d_j τ³ λ (or w_j |∇V(r_{p,j}(s))|²
# per cycle bead when forces are uncoupled). Pure factorised velocity reflection (C, σ) -> (C, -σ)
# at rate λ_j(s) = max(0, ∂_s E_{force,j}(s)) satisfies exact global balance identically.

@inline norm3(x::Float64, y::Float64, z::Float64) = sqrt(x * x + y * y + z * z)
@inline dot3(ax::Float64, ay::Float64, az::Float64, bx::Float64, by::Float64, bz::Float64) =
    ax * bx + ay * by + az * bz

# Per-move external force context: (HV_1..3, M_unc_1..3, TV_1..3), where HV_α bounds ||∂_α ∇V||_2,
# M_unc_α bounds |∂_α |∇V|²| for uncoupled thinning, and TV_α bounds ||∂_α² ∇V||_2 globally.
@inline ext_force_context(::AbstractPotential) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
@inline function ext_force_context(V::HarmonicTrap)
    return (abs(trap_strength(V, 1)), abs(trap_strength(V, 2)), abs(trap_strength(V, 3)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
end
# The norms of the Hessian and third-derivative columns of a sum are at most the sums of those of the terms. |∇V|² has
# cross terms, so the bounds on its derivative do not add: the sum has none (`uncoupled_force_event`).
@inline function ext_force_context(S::PotentialSum)
    b = sum_force_bounds(S.terms)
    return (b[1], b[2], b[3], Inf, Inf, Inf, b[7], b[8], b[9])
end
@inline sum_force_bounds(terms::Tuple{AbstractPotential}) = ext_force_context(first(terms))
@inline sum_force_bounds(terms::Tuple) = map(+, ext_force_context(first(terms)), sum_force_bounds(Base.tail(terms)))
@inline function ext_force_context(V::OpticalLattice)
    V.depth == 0.0 && return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ad = abs(V.depth)
    w = V.paired ? 2.0 : 1.0
    invn = w * inv(Float64(V.nbeams))
    K1, K2, K11, K12, K22 = 0.0, 0.0, 0.0, 0.0, 0.0
    K111, K112, K122, K222 = 0.0, 0.0, 0.0, 0.0
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        ak1 = abs(V.kx[j])
        ak2 = abs(V.ky[j])
        K1 += ak1
        K2 += ak2
        K11 += ak1 * ak1
        K12 += ak1 * ak2
        K22 += ak2 * ak2
        K111 += ak1 * ak1 * ak1
        K112 += ak1 * ak1 * ak2
        K122 += ak1 * ak2 * ak2
        K222 += ak2 * ak2 * ak2
    end
    K1 *= invn
    K2 *= invn
    K11 *= invn
    K12 *= invn
    K22 *= invn
    K111 *= invn
    K112 *= invn
    K122 *= invn
    K222 *= invn
    G1 = 2.0 * ad * K1
    G2 = 2.0 * ad * K2
    H11 = 2.0 * ad * (K1 * K1 + K11)
    H12 = 2.0 * ad * (K1 * K2 + K12)
    H22 = 2.0 * ad * (K2 * K2 + K22)
    T111 = 2.0 * ad * (K111 + 3.0 * K1 * K11)
    T112 = 2.0 * ad * (K112 + 2.0 * K1 * K12 + K2 * K11)
    T221 = 2.0 * ad * (K122 + 2.0 * K2 * K12 + K1 * K22)
    T222 = 2.0 * ad * (K222 + 3.0 * K2 * K22)
    f = 1.0 + 1.0e-12
    HV1 = f * hypot(H11, H12)
    HV2 = f * hypot(H12, H22)
    M1 = f * 2.0 * (G1 * H11 + G2 * H12)
    M2 = f * 2.0 * (G1 * H12 + G2 * H22)
    TV1 = f * hypot(T111, T112)
    TV2 = f * hypot(T221, T222)
    return (HV1, HV2, 0.0, M1, M2, 0.0, TV1, TV2, 0.0)
end
@inline function ext_force_context(V::StandingWaves)
    dim = size(V.wavevectors, 1)
    nwaves = length(V.amplitudes)
    G1, G2, G3 = 0.0, 0.0, 0.0
    H11, H12, H13, H22, H23, H33 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    HV1, HV2, HV3 = 0.0, 0.0, 0.0
    TV1, TV2, TV3 = 0.0, 0.0, 0.0
    # bounds: StandingWaves constructor guarantees size(wavevectors) == (dim, nwaves)
    @inbounds for kw in 1:nwaves
        ak = abs(V.amplitudes[kw])
        ak == 0.0 && continue
        g1 = abs(V.wavevectors[1, kw])
        g2 = dim >= 2 ? abs(V.wavevectors[2, kw]) : 0.0
        g3 = dim == 3 ? abs(V.wavevectors[3, kw]) : 0.0
        gn = norm3(g1, g2, g3)
        G1 += ak * g1
        G2 += ak * g2
        G3 += ak * g3
        HV1 += 2.0 * ak * g1 * gn
        HV2 += 2.0 * ak * g2 * gn
        HV3 += 2.0 * ak * g3 * gn
        TV1 += 4.0 * ak * g1 * g1 * gn
        TV2 += 4.0 * ak * g2 * g2 * gn
        TV3 += 4.0 * ak * g3 * g3 * gn
        H11 += 2.0 * ak * g1 * g1
        H12 += 2.0 * ak * g1 * g2
        H13 += 2.0 * ak * g1 * g3
        H22 += 2.0 * ak * g2 * g2
        H23 += 2.0 * ak * g2 * g3
        H33 += 2.0 * ak * g3 * g3
    end
    f = 1.0 + 1.0e-12
    M1 = f * 2.0 * (G1 * H11 + G2 * H12 + G3 * H13)
    M2 = f * 2.0 * (G1 * H12 + G2 * H22 + G3 * H23)
    M3 = f * 2.0 * (G1 * H13 + G2 * H23 + G3 * H33)
    return (f * HV1, f * HV2, f * HV3, M1, M2, M3, f * TV1, f * TV2, f * TV3)
end

@inline ext_hess_bound(ext_fctx::NTuple{9, Float64}, α::Int) =
    α == 1 ? ext_fctx[1] : (α == 2 ? ext_fctx[2] : ext_fctx[3])
@inline ext_uncoupled_bound(ext_fctx::NTuple{9, Float64}, α::Int) =
    α == 1 ? ext_fctx[4] : (α == 2 ? ext_fctx[5] : ext_fctx[6])
@inline ext_third_bound(ext_fctx::NTuple{9, Float64}, α::Int) =
    α == 1 ? ext_fctx[7] : (α == 2 ? ext_fctx[8] : ext_fctx[9])

# Per-move pair force context: reciprocal Hessian (K2x..z) and third-derivative (K3x..z) column 2-norm bounds.
@inline function ewald_k23max(U)
    kx, ky, kz, wk = U.kx, U.ky, U.kz, U.wk
    K2x, K2y, K2z = 0.0, 0.0, 0.0
    K3x, K3y, K3z = 0.0, 0.0, 0.0
    # bounds: EwaldCoulomb and EwaldDipolar build kx, ky, kz, wk with identical axes
    @inbounds for m in eachindex(wk)
        wm = abs(wk[m])
        kxm, kym, kzm = abs(kx[m]), abs(ky[m]), abs(kz[m])
        kn = norm3(kxm, kym, kzm)
        K2x += wm * kxm * kn
        K2y += wm * kym * kn
        K2z += wm * kzm * kn
        K3x += wm * kxm * kxm * kn
        K3y += wm * kym * kym * kn
        K3z += wm * kzm * kzm * kn
    end
    return (K2x, K2y, K2z, K3x, K3y, K3z)
end

@inline pair_force_context(::AbstractInteraction) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
@inline pair_force_context(U::EwaldCoulomb) = ewald_k23max(U)
@inline pair_force_context(U::EwaldDipolar) = ewald_k23max(U)
@inline pair_force_context(U::ScaledInteraction) = pair_force_context(U.interaction)
@inline pair_force_context(S::InteractionSum) = map(pair_force_context, S.terms)

@inline force_ec_context(::AbstractPotential, ::AbstractInteraction, ::Primitive) =
    ((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
@inline force_ec_context(V::AbstractPotential, U::AbstractInteraction, ::AbstractAction) =
    (ext_force_context(V), pair_force_context(U))

# Pure-register external gradient ∇V and Hessian column ∂_α ∇V (zero allocations, race-free).
@inline ext_grad_reg(::NoPotential, ::Float64, ::Float64, ::Float64, ::Int) = (0.0, 0.0, 0.0)
@inline ext_grad_reg(V::HarmonicTrap, x1::Float64, x2::Float64, x3::Float64, dim::Int) =
    (trap_strength(V, 1) * x1, dim >= 2 ? trap_strength(V, 2) * x2 : 0.0, dim == 3 ? trap_strength(V, 3) * x3 : 0.0)
@inline ext_grad_reg(S::PotentialSum, x1::Float64, x2::Float64, x3::Float64, dim::Int) = sum_ext_grad_reg(S.terms, x1, x2, x3, dim)
@inline sum_ext_grad_reg(terms::Tuple{AbstractPotential}, x1, x2, x3, dim) = ext_grad_reg(first(terms), x1, x2, x3, dim)
@inline sum_ext_grad_reg(terms::Tuple, x1, x2, x3, dim) =
    map(+, ext_grad_reg(first(terms), x1, x2, x3, dim), sum_ext_grad_reg(Base.tail(terms), x1, x2, x3, dim))
@inline function ext_grad_reg(V::OpticalLattice, x1::Float64, x2::Float64, ::Float64, ::Int)
    s, c, ds1, ds2, dc1, dc2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if V.paired
        # bounds: the constructor gives kx and ky equal axes
        @inbounds for j in eachindex(V.kx)
            sφ, cφ = sincos(V.kx[j] * x1 + V.ky[j] * x2)
            c += cφ
            t = 2.0 * sφ
            dc1 -= t * V.kx[j]
            dc2 -= t * V.ky[j]
        end
        c = 2.0 * c / V.nbeams
        f = V.depth * 2.0 / V.nbeams
        return (f * c * dc1, f * c * dc2, 0.0)
    end
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        sφ, cφ = sincos(V.kx[j] * x1 + V.ky[j] * x2)
        s += sφ
        c += cφ
        ds1 += cφ * V.kx[j]
        ds2 += cφ * V.ky[j]
        dc1 -= sφ * V.kx[j]
        dc2 -= sφ * V.ky[j]
    end
    invn = inv(Float64(V.nbeams))
    s *= invn
    c *= invn
    f = V.depth * 2.0 * invn
    return (f * (s * ds1 + c * dc1), f * (s * ds2 + c * dc2), 0.0)
end
@inline function ext_grad_reg(V::StandingWaves, x1::Float64, x2::Float64, x3::Float64, dim::Int)
    g1, g2, g3 = 0.0, 0.0, 0.0
    nwaves = length(V.amplitudes)
    # bounds: StandingWaves constructor guarantees size(wavevectors) == (dim, nwaves)
    @inbounds for kw in 1:nwaves
        k1 = V.wavevectors[1, kw]
        k2 = dim >= 2 ? V.wavevectors[2, kw] : 0.0
        k3 = dim == 3 ? V.wavevectors[3, kw] : 0.0
        s, c = sincos(k1 * x1 + k2 * x2 + k3 * x3)
        f = V.amplitudes[kw] * 2.0 * s * c
        g1 -= f * k1
        g2 -= f * k2
        g3 -= f * k3
    end
    return (g1, g2, g3)
end

@inline ext_grad_and_hess_col_reg(::NoPotential, ::Float64, ::Float64, ::Float64, ::Int, ::Int) =
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
@inline function ext_grad_and_hess_col_reg(V::HarmonicTrap, x1::Float64, x2::Float64, x3::Float64, α::Int, dim::Int)
    k = trap_strength(V, α)
    return (ext_grad_reg(V, x1, x2, x3, dim)..., α == 1 ? k : 0.0, α == 2 ? k : 0.0, α == 3 ? k : 0.0)
end
@inline ext_grad_and_hess_col_reg(S::PotentialSum, x1::Float64, x2::Float64, x3::Float64, α::Int, dim::Int) =
    sum_ext_grad_and_hess_col_reg(S.terms, x1, x2, x3, α, dim)
@inline sum_ext_grad_and_hess_col_reg(terms::Tuple{AbstractPotential}, x1, x2, x3, α, dim) =
    ext_grad_and_hess_col_reg(first(terms), x1, x2, x3, α, dim)
@inline sum_ext_grad_and_hess_col_reg(terms::Tuple, x1, x2, x3, α, dim) =
    map(+, ext_grad_and_hess_col_reg(first(terms), x1, x2, x3, α, dim), sum_ext_grad_and_hess_col_reg(Base.tail(terms), x1, x2, x3, α, dim))
@inline function ext_grad_and_hess_col_reg(V::OpticalLattice, x1::Float64, x2::Float64, ::Float64, α::Int, ::Int)
    w = V.paired ? 2.0 : 1.0
    s, c, ds1, ds2, dc1, dc2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    s11, s12, s22, c11, c12, c22 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    # bounds: the constructor gives kx and ky equal axes
    @inbounds for j in eachindex(V.kx)
        k1, k2 = V.kx[j], V.ky[j]
        sφ, cφ = sincos(k1 * x1 + k2 * x2)
        if !V.paired
            s += sφ
            ds1 += cφ * k1
            ds2 += cφ * k2
            s11 -= sφ * k1 * k1
            s12 -= sφ * k1 * k2
            s22 -= sφ * k2 * k2
        end
        c += w * cφ
        dc1 -= w * sφ * k1
        dc2 -= w * sφ * k2
        c11 -= w * cφ * k1 * k1
        c12 -= w * cφ * k1 * k2
        c22 -= w * cφ * k2 * k2
    end
    f = V.depth * 2.0 / (Float64(V.nbeams) * Float64(V.nbeams))
    g1 = f * (s * ds1 + c * dc1)
    g2 = f * (s * ds2 + c * dc2)
    h1 = α == 1 ? f * (ds1 * ds1 + dc1 * dc1 + s * s11 + c * c11) : f * (ds1 * ds2 + dc1 * dc2 + s * s12 + c * c12)
    h2 = α == 1 ? f * (ds1 * ds2 + dc1 * dc2 + s * s12 + c * c12) : f * (ds2 * ds2 + dc2 * dc2 + s * s22 + c * c22)
    return (g1, g2, 0.0, h1, h2, 0.0)
end
@inline function ext_grad_and_hess_col_reg(V::StandingWaves, x1::Float64, x2::Float64, x3::Float64, α::Int, dim::Int)
    g1, g2, g3 = 0.0, 0.0, 0.0
    h1, h2, h3 = 0.0, 0.0, 0.0
    nwaves = length(V.amplitudes)
    # bounds: StandingWaves constructor guarantees size(wavevectors) == (dim, nwaves)
    @inbounds for kw in 1:nwaves
        k1 = V.wavevectors[1, kw]
        k2 = dim >= 2 ? V.wavevectors[2, kw] : 0.0
        k3 = dim == 3 ? V.wavevectors[3, kw] : 0.0
        kα = α == 1 ? k1 : (α == 2 ? k2 : k3)
        s, c = sincos(k1 * x1 + k2 * x2 + k3 * x3)
        Vk = V.amplitudes[kw]
        fg = Vk * 2.0 * s * c
        fh = Vk * 2.0 * (c * c - s * s) * kα
        g1 -= fg * k1
        g2 -= fg * k2
        g3 -= fg * k3
        h1 -= fh * k1
        h2 -= fh * k2
        h3 -= fh * k3
    end
    return (g1, g2, g3, h1, h2, h3)
end

# Pure-register pair gradient ∇U(Δ) and Hessian column ∂_α ∇U(Δ) for force-coupled terms.
@inline pair_grad_reg(::AbstractInteraction, ::Float64, ::Float64, ::Float64, ::Float64, ::Float64) = (0.0, 0.0, 0.0)
@inline function pair_grad_reg(U::HarmonicInteraction, dx::Float64, dy::Float64, dz::Float64, ::Float64, scale::Float64)
    c = scale * U.κ
    return (c * dx, c * dy, c * dz)
end
@inline function pair_grad_reg(U::PrimitivePairInteraction, dx::Float64, dy::Float64, dz::Float64, rr::Float64, scale::Float64)
    g = scale * pair_gradient(U, rr)
    return (g * dx, g * dy, g * dz)
end
@inline function pair_grad_reg(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64, ::Float64, scale::Float64)
    _, gx, gy, gz = pair_value_and_gradient_vec(U, dx, dy, dz)
    return (scale * gx, scale * gy, scale * gz)
end
@inline function pair_grad_reg(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64, ::Float64, scale::Float64)
    _, gx, gy, gz = pair_value_and_gradient_vec(U, dx, dy, dz)
    return (scale * gx, scale * gy, scale * gz)
end
@inline pair_grad_reg(U::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64, rr::Float64, scale::Float64) =
    pair_grad_reg(U.interaction, dx, dy, dz, rr, scale * U.scale)
@inline pair_grad_reg(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64, rr::Float64, scale::Float64) =
    sum_pair_grad_reg(S.terms, dx, dy, dz, rr, scale)
@inline sum_pair_grad_reg(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Float64, ::Float64) = (0.0, 0.0, 0.0)
@inline function sum_pair_grad_reg(terms::Tuple, dx::Float64, dy::Float64, dz::Float64, rr::Float64, scale::Float64)
    g1, g2, g3 = pair_grad_reg(first(terms), dx, dy, dz, rr, scale)
    r1, r2, r3 = sum_pair_grad_reg(Base.tail(terms), dx, dy, dz, rr, scale)
    return (g1 + r1, g2 + r2, g3 + r3)
end

@inline pair_hess_col_reg(::AbstractInteraction, ::Float64, ::Float64, ::Float64, ::Float64, ::Int, ::Int, ::Float64) = (0.0, 0.0, 0.0)
@inline function pair_hess_col_reg(U::HarmonicInteraction, ::Float64, ::Float64, ::Float64, ::Float64, α::Int, ::Int, scale::Float64)
    c = scale * U.κ
    return (α == 1 ? c : 0.0, α == 2 ? c : 0.0, α == 3 ? c : 0.0)
end
@inline function pair_hess_col_reg(U::PrimitivePairInteraction, dx::Float64, dy::Float64, dz::Float64, rr::Float64, α::Int, dim::Int, scale::Float64)
    rr >= U.rmax * U.rmax && return (0.0, 0.0, 0.0)
    if dim == 1
        return (scale * pair_hessian(U, rr), 0.0, 0.0)
    end
    rr <= 0.0 && return (0.0, 0.0, 0.0)
    g = pair_gradient(U, rr)
    h = pair_hessian(U, rr)
    k = (h - g) / rr
    if α == 1
        return (scale * (g + k * dx * dx), scale * (k * dy * dx), scale * (k * dz * dx))
    elseif α == 2
        return (scale * (k * dx * dy), scale * (g + k * dy * dy), scale * (k * dz * dy))
    else
        return (scale * (k * dx * dz), scale * (k * dy * dz), scale * (g + k * dz * dz))
    end
end
@inline function pair_hess_col_ewald(hxx::Float64, hyy::Float64, hzz::Float64, hxy::Float64, hxz::Float64, hyz::Float64, α::Int, scale::Float64)
    if α == 1
        return (scale * hxx, scale * hxy, scale * hxz)
    elseif α == 2
        return (scale * hxy, scale * hyy, scale * hyz)
    else
        return (scale * hxz, scale * hyz, scale * hzz)
    end
end
@inline function pair_hess_col_reg(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64, ::Float64, α::Int, ::Int, scale::Float64)
    hxx, hyy, hzz, hxy, hxz, hyz = pair_hessian_vec(U, dx, dy, dz)
    return pair_hess_col_ewald(hxx, hyy, hzz, hxy, hxz, hyz, α, scale)
end
@inline function pair_hess_col_reg(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64, ::Float64, α::Int, ::Int, scale::Float64)
    hxx, hyy, hzz, hxy, hxz, hyz = pair_hessian_vec(U, dx, dy, dz)
    return pair_hess_col_ewald(hxx, hyy, hzz, hxy, hxz, hyz, α, scale)
end
@inline pair_hess_col_reg(U::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64, rr::Float64, α::Int, dim::Int, scale::Float64) =
    pair_hess_col_reg(U.interaction, dx, dy, dz, rr, α, dim, scale * U.scale)
@inline pair_hess_col_reg(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64, rr::Float64, α::Int, dim::Int, scale::Float64) =
    sum_pair_hess_col_reg(S.terms, dx, dy, dz, rr, α, dim, scale)
@inline sum_pair_hess_col_reg(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Float64, ::Int, ::Int, ::Float64) = (0.0, 0.0, 0.0)
@inline function sum_pair_hess_col_reg(terms::Tuple, dx::Float64, dy::Float64, dz::Float64, rr::Float64, α::Int, dim::Int, scale::Float64)
    h1, h2, h3 = pair_hess_col_reg(first(terms), dx, dy, dz, rr, α, dim, scale)
    r1, r2, r3 = sum_pair_hess_col_reg(Base.tail(terms), dx, dy, dz, rr, α, dim, scale)
    return (h1 + r1, h2 + r2, h3 + r3)
end

# Exact radial interval [r_lo, r_hi] of a wrap-free ray step Δ(t) = Δ + dir * t * e_α for t ∈ [0, Δs].
@inline function step_radial_bounds(dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, Δs::Float64)
    x = dir * (α == 1 ? dx : (α == 2 ? dy : dz))
    rperp2 = α == 1 ? (dy * dy + dz * dz) : (α == 2 ? (dx * dx + dz * dz) : (dx * dx + dy * dy))
    xe = x + Δs
    xmin = (x <= 0.0 && xe >= 0.0) ? 0.0 : min(abs(x), abs(xe))
    xmax = max(abs(x), abs(xe))
    return sqrt(rperp2 + xmin * xmin), sqrt(rperp2 + xmax * xmax)
end

# Rigorous upper bounds (H_pq, T_pq) on ||∂_α ∇U(Δ(t))||_2 and ||∂_α² ∇U(Δ(t))||_2 over t ∈ [0, Δs]
# (wrap-free and breakpoint-free). T_pq returns Inf if U'' has a cutoff jump inside [0, Δs], in which
# case the caller falls back cleanly to the unsigned bound M_abs.
@inline pair_hess_and_third_bound(::AbstractInteraction, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Float64, ::Int, ::Float64, ::Any) = (0.0, 0.0)
@inline pair_hess_and_third_bound(U::HarmonicInteraction, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Float64, ::Int, scale::Float64, ::Any) =
    (abs(scale * U.κ), 0.0)

@inline function unimodal_u_pow_exp(m::Int, u_lo::Float64, u_hi::Float64)
    u_star = 0.5 * (sqrt(1.0 + 2.0 * Float64(m)) - 1.0)
    u = clamp(u_star, u_lo, u_hi)
    return (1.0 + u)^m * exp(-u * u)
end

function pair_hess_and_third_bound(
        U::PrimitivePairInteraction{AzizPotential}, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, Δs::Float64, dim::Int, scale::Float64, ::Any,
    )
    scale == 0.0 && return (0.0, 0.0)
    r_lo, r_hi = step_radial_bounds(dx, dy, dz, α, dir, Δs)
    r_lo > U.rmax * (1.0 + 1.0e-12) && return (0.0, 0.0)
    crosses_cut = r_hi >= U.rmax * (1.0 - 1.0e-12)
    r_lo_c = min(r_lo, U.rmax)
    r_hi_c = min(r_hi, U.rmax)
    rm = 2.9673
    x_lo = r_lo_c / rm
    x_hi = r_hi_c / rm
    α_az = 13.353384
    D = 1.241314
    crosses_D = x_lo <= D * (1.0 + 1.0e-12) && x_hi >= D * (1.0 - 1.0e-12)
    crosses_jump = crosses_cut || crosses_D
    rep1 = α_az * 0.5448504e6 * exp(-α_az * x_lo)
    rep2 = α_az * rep1
    rep3 = α_az * rep2
    d1_disp = 0.0
    d2_disp = 0.0
    d3_disp = 0.0
    if x_hi >= D / 40.0
        xd_lo = max(x_lo, D / 40.0)
        if xd_lo < D
            xd_hi = min(x_hi, D)
            u_lo = max(0.0, D / xd_hi - 1.0)
            u_hi = D / xd_lo - 1.0
            invD = inv(D)
            invD2 = invD * invD
            invD3 = invD2 * invD
            invD6 = invD2 * invD2 * invD2
            c6 = 1.3732412 * invD6
            c8 = 0.4253785 * invD6 * invD2
            c10 = 0.1781 * invD6 * invD2 * invD2
            m7 = unimodal_u_pow_exp(7, u_lo, u_hi)
            m8 = unimodal_u_pow_exp(8, u_lo, u_hi)
            m9 = unimodal_u_pow_exp(9, u_lo, u_hi)
            m10 = unimodal_u_pow_exp(10, u_lo, u_hi)
            m11 = unimodal_u_pow_exp(11, u_lo, u_hi)
            m12 = unimodal_u_pow_exp(12, u_lo, u_hi)
            m13 = unimodal_u_pow_exp(13, u_lo, u_hi)
            m14 = unimodal_u_pow_exp(14, u_lo, u_hi)
            m15 = unimodal_u_pow_exp(15, u_lo, u_hi)
            m16 = unimodal_u_pow_exp(16, u_lo, u_hi)
            m17 = unimodal_u_pow_exp(17, u_lo, u_hi)
            m18 = unimodal_u_pow_exp(18, u_lo, u_hi)
            m19 = unimodal_u_pow_exp(19, u_lo, u_hi)
            u_hi2 = u_hi * u_hi
            u_hi3 = u_hi2 * u_hi
            m1_8 = min(u_hi * m8, m9)
            m1_9 = min(u_hi * m9, m10)
            m1_10 = min(u_hi * m10, m11)
            m1_11 = min(u_hi * m11, m12)
            m1_12 = min(u_hi * m12, m13)
            m1_13 = min(u_hi * m13, m14)
            m1_14 = min(u_hi * m14, m15)
            m1_15 = min(u_hi * m15, m16)
            m2_10 = min(u_hi2 * m10, m12)
            m2_11 = min(u_hi2 * m11, m13)
            m2_12 = min(u_hi2 * m12, m14)
            m2_13 = min(u_hi2 * m13, m15)
            m2_14 = min(u_hi2 * m14, m16)
            m2_15 = min(u_hi2 * m15, m17)
            m3_12 = min(u_hi3 * m12, m15)
            m3_14 = min(u_hi3 * m14, m17)
            m3_16 = min(u_hi3 * m16, m19)
            f_gS = 2.0 * invD * (c6 * m1_8 + c8 * m1_10 + c10 * m1_12)
            f_dS = invD * (6.0 * c6 * m7 + 8.0 * c8 * m9 + 10.0 * c10 * m11)
            f_dgS = 2.0 * invD2 * (c6 * (3.0 * m1_9 + m9) + c8 * (3.0 * m1_11 + m11) + c10 * (3.0 * m1_13 + m13))
            f_g2S = 4.0 * invD2 * (c6 * m2_10 + c8 * m2_12 + c10 * m2_14)
            f_2gdS = 4.0 * invD2 * (6.0 * c6 * m1_9 + 8.0 * c8 * m1_11 + 10.0 * c10 * m1_13)
            f_d2S = invD2 * (42.0 * c6 * m8 + 72.0 * c8 * m10 + 110.0 * c10 * m12)
            d1_disp = max(d1_disp, f_gS + f_dS)
            d2_disp = max(d2_disp, f_dgS + f_g2S + f_2gdS + f_d2S)
            # (F S)''' = (g'' + 3 g g' + g^3) F S + 3 (g' + g^2) F S' + 3 g F S'' + F S'''
            f_d2gS = 12.0 * invD3 * (c6 * (2.0 * m1_10 + m10) + c8 * (2.0 * m1_12 + m12) + c10 * (2.0 * m1_14 + m14))
            f_3ggdS = 12.0 * invD3 * (c6 * (3.0 * m2_11 + m1_11) + c8 * (3.0 * m2_13 + m1_13) + c10 * (3.0 * m2_15 + m1_15))
            f_g3S = 8.0 * invD3 * (c6 * m3_12 + c8 * m3_14 + c10 * m3_16)
            f_3dgdS = 6.0 * invD3 * (6.0 * c6 * (3.0 * m1_10 + m10) + 8.0 * c8 * (3.0 * m1_12 + m12) + 10.0 * c10 * (3.0 * m1_14 + m14))
            f_3g2dS = 12.0 * invD3 * (6.0 * c6 * m2_11 + 8.0 * c8 * m2_13 + 10.0 * c10 * m2_15)
            f_3gd2S = 6.0 * invD3 * (42.0 * c6 * m1_10 + 72.0 * c8 * m1_12 + 110.0 * c10 * m1_14)
            f_d3S = invD3 * (336.0 * c6 * m9 + 720.0 * c8 * m11 + 1320.0 * c10 * m13)
            d3_disp = max(d3_disp, f_d2gS + f_3ggdS + f_g3S + f_3dgdS + f_3g2dS + f_3gd2S + f_d3S)
        end
        if x_hi >= D
            xu = max(x_lo, D)
            inv_x = inv(xu)
            inv_x2 = inv_x * inv_x
            inv_x6 = inv_x2 * inv_x2 * inv_x2
            dS = (6.0 * 1.3732412 + (8.0 * 0.4253785 + 10.0 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x
            d2S = (42.0 * 1.3732412 + (72.0 * 0.4253785 + 110.0 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x2
            d3S = (336.0 * 1.3732412 + (720.0 * 0.4253785 + 1320.0 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x2 * inv_x
            d1_disp = max(d1_disp, dS)
            d2_disp = max(d2_disp, d2S)
            d3_disp = max(d3_disp, d3S)
        end
    end
    dU_max = (10.8 / rm) * (rep1 + d1_disp) + abs(U.dv_rmax)
    d2U_max = (10.8 / (rm * rm)) * (rep2 + d2_disp)
    d3U_max = (10.8 / (rm * rm * rm)) * (rep3 + d3_disp)
    asc = abs(scale)
    if dim == 1
        return asc * d2U_max, crosses_jump ? Inf : asc * d3U_max
    end
    r_lo_c <= 0.0 && return (Inf, Inf)
    H_b = asc * max(d2U_max, dU_max / r_lo_c)
    T_b = crosses_jump ? Inf : asc * (d3U_max + 4.0 * (d2U_max + dU_max / r_lo_c) / r_lo_c)
    return H_b, T_b
end

function pair_hess_and_third_bound(
        U::PrimitivePairInteraction{<:TabulatedPairPotential}, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, Δs::Float64, dim::Int, scale::Float64, ::Any,
    )
    scale == 0.0 && return (0.0, 0.0)
    V = U.potential
    R_eff = min(U.rmax, V.rmax)
    r_lo, r_hi = step_radial_bounds(dx, dy, dz, α, dir, Δs)
    r_lo > R_eff * (1.0 + 1.0e-12) && return (0.0, 0.0)
    crosses_cut = r_hi >= R_eff * (1.0 - 1.0e-12)
    r_lo_c = min(r_lo, R_eff)
    r_hi_c = min(r_hi, R_eff)
    crosses_rmin = V.rmin > 0.0 && r_lo_c <= V.rmin * (1.0 + 1.0e-12) && r_hi_c >= V.rmin * (1.0 - 1.0e-12)
    crosses_jump = crosses_cut || crosses_rmin
    dv_cut = U.cutoff == CutoffMode.ShiftedForce ? U.dv_rmax : 0.0
    max_d1 = 0.0
    max_d2 = 0.0
    max_d3 = 0.0
    if r_lo_c < V.rmin
        # bounds: TabulatedPairPotential constructor guarantees size(V.coeffs, 2) >= 3
        max_d1 = max(max_d1, abs(@inbounds(V.coeffs[2, 1]) - dv_cut))
    end
    if r_hi_c >= V.rmin
        r_spl_lo = max(r_lo_c, V.rmin)
        i_lo = spline_interval(V, r_spl_lo)
        i_hi = spline_interval(V, r_hi_c)
        # bounds: spline_interval keeps i_lo, i_hi in 1:(length(V.r) - 1)
        @inbounds for i in i_lo:i_hi
            rk = V.r[i]
            rk1 = V.r[i + 1]
            xa = max(0.0, r_spl_lo - rk)
            xb = min(rk1 - rk, r_hi_c - rk)
            xb < xa && continue
            bi = V.coeffs[2, i] - dv_cut
            ci = V.coeffs[3, i]
            di = V.coeffs[4, i]
            max_d3 = max(max_d3, 6.0 * abs(di))
            max_d2 = max(max_d2, abs(2.0 * ci + 6.0 * di * xa), abs(2.0 * ci + 6.0 * di * xb))
            max_d1 = max(max_d1, abs(bi + xa * (2.0 * ci + 3.0 * di * xa)), abs(bi + xb * (2.0 * ci + 3.0 * di * xb)))
            if abs(di) > 0.0
                xs = -ci / (3.0 * di)
                if xa < xs < xb
                    max_d1 = max(max_d1, abs(bi + xs * (2.0 * ci + 3.0 * di * xs)))
                end
            end
        end
    end
    asc = abs(scale)
    if dim == 1
        return asc * max_d2, crosses_jump ? Inf : asc * max_d3
    end
    r_lo_c <= 0.0 && return (Inf, Inf)
    H_b = asc * max(max_d2, max_d1 / r_lo_c)
    T_b = crosses_jump ? Inf : asc * (max_d3 + 4.0 * (max_d2 + max_d1 / r_lo_c) / r_lo_c)
    return H_b, T_b
end

function pair_hess_and_third_bound(
        U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, Δs::Float64, ::Int, scale::Float64, fctx::NTuple{6, Float64},
    )
    scale == 0.0 && return (0.0, 0.0)
    K2 = α == 1 ? fctx[1] : (α == 2 ? fctx[2] : fctx[3])
    K3 = α == 1 ? fctx[4] : (α == 2 ? fctx[5] : fctx[6])
    Lx, Ly, Lz = U.L
    a, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    a2 = a * a
    two_a = 2.0 * a
    four_a3 = 4.0 * a * a2
    eight_a5_invsqpi = 8.0 * a * a2 * a2 * INV_SQRT_PI
    r1_peak = inv(a * sqrt(2.0))
    real_H = 0.0
    real_T = 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = α == 1 ? 0.0 : rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = α == 2 ? rx2 : rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                rperp2 >= rcut2 && continue
                xn = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                xne = xn + Δs
                xmin = (xn <= 0.0 && xne >= 0.0) ? 0.0 : min(abs(xn), abs(xne))
                xmax = max(abs(xn), abs(xne))
                R_lo2 = rperp2 + xmin * xmin
                R_lo2 > rcut2 && continue
                R_lo2 <= 0.0 && return (Inf, Inf)
                R_lo = sqrt(R_lo2)
                R_hi = sqrt(rperp2 + xmax * xmax)
                invR = inv(R_lo)
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(a * R_lo)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_a)
                RC = 3.0 * B * invR + four_a3 * c * R_lo
                R1 = clamp(r1_peak, R_lo, R_hi)
                real_H += 2.0 * B + four_a3 * INV_SQRT_PI * e
                real_T += 8.0 * RC + eight_a5_invsqpi * R1 * exp(-a2 * R1 * R1)
            end
        end
    end
    asc = abs(scale)
    ag = abs(U.g)
    return asc * (K2 + ag * real_H), asc * (K3 + ag * real_T)
end

function pair_hess_and_third_bound(
        U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, Δs::Float64, ::Int, scale::Float64, fctx::NTuple{6, Float64},
    )
    scale == 0.0 && return (0.0, 0.0)
    K2 = α == 1 ? fctx[1] : (α == 2 ? fctx[2] : fctx[3])
    K3 = α == 1 ? fctx[4] : (α == 2 ? fctx[5] : fctx[6])
    Lx, Ly, Lz = U.L
    a, rcut2 = U.α, U.rcut2
    nmax_x, nmax_y, nmax_z = U.nmax
    a2 = a * a
    two_a = 2.0 * a
    four_a3 = 4.0 * a * a2
    eight_a5 = 8.0 * a * a2 * a2
    sixteen_a7_invsqpi = 16.0 * a * a2 * a2 * a2 * INV_SQRT_PI
    thirtytwo_a9_invsqpi = 32.0 * a * a2 * a2 * a2 * a2 * INV_SQRT_PI
    r1_peak = inv(a * sqrt(2.0))
    r2_peak = inv(a)
    r3_peak = sqrt(1.5) / a
    real_H = 0.0
    real_T = 0.0
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = α == 1 ? 0.0 : rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = α == 2 ? rx2 : rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                rperp2 >= rcut2 && continue
                xn = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                xne = xn + Δs
                xmin = (xn <= 0.0 && xne >= 0.0) ? 0.0 : min(abs(xn), abs(xne))
                xmax = max(abs(xn), abs(xne))
                R_lo2 = rperp2 + xmin * xmin
                R_lo2 > rcut2 && continue
                R_lo2 <= 0.0 && return (Inf, Inf)
                R_lo = sqrt(R_lo2)
                R_hi = sqrt(rperp2 + xmax * xmax)
                invR = inv(R_lo)
                invR2 = invR * invR
                e, q = ewald_exp_erfcx(a * R_lo)
                c = INV_SQRT_PI * e * invR2
                B = c * (q * invR + two_a)
                C = 3.0 * B * invR2 + four_a3 * c
                R2Dew = 5.0 * C + eight_a5 * INV_SQRT_PI * e
                RDew = R2Dew * invR
                R1 = clamp(r1_peak, R_lo, R_hi)
                R2 = clamp(r2_peak, R_lo, R_hi)
                R3 = clamp(r3_peak, R_lo, R_hi)
                real_H += 12.0 * R2Dew + 2.0 * C + sixteen_a7_invsqpi * (R2 * R2) * exp(-a2 * R2 * R2)
                real_T += 148.0 * RDew + 19.0 * sixteen_a7_invsqpi * R1 * exp(-a2 * R1 * R1) +
                    thirtytwo_a9_invsqpi * (R3 * R3 * R3) * exp(-a2 * R3 * R3)
            end
        end
    end
    asc = abs(scale)
    return asc * (K2 + U.D * real_H), asc * (K3 + U.D * real_T)
end

@inline pair_hess_and_third_bound(
    U::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64,
    α::Int, dir::Float64, Δs::Float64, dim::Int, scale::Float64, fctx,
) = pair_hess_and_third_bound(U.interaction, dx, dy, dz, α, dir, Δs, dim, scale * U.scale, fctx)

@inline pair_hess_and_third_bound(
    S::InteractionSum, dx::Float64, dy::Float64, dz::Float64,
    α::Int, dir::Float64, Δs::Float64, dim::Int, scale::Float64, fctx::Tuple,
) = sum_pair_hess_and_third_bound(S.terms, fctx, dx, dy, dz, α, dir, Δs, dim, scale)
@inline sum_pair_hess_and_third_bound(::Tuple{}, ::Tuple{}, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Float64, ::Int, ::Float64) = (0.0, 0.0)
@inline function sum_pair_hess_and_third_bound(
        terms::Tuple, fctx::Tuple, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, Δs::Float64, dim::Int, scale::Float64,
    )
    h1, t1 = pair_hess_and_third_bound(first(terms), dx, dy, dz, α, dir, Δs, dim, scale, first(fctx))
    h2, t2 = sum_pair_hess_and_third_bound(Base.tail(terms), Base.tail(fctx), dx, dy, dz, α, dir, Δs, dim, scale)
    return (h1 + h2, t1 + t2)
end

# Adaptive step cap for coupled-force thinning on a wrap-free, breakpoint-free segment of length `ds_rem`.
# Returns 0.0 if a singular pair is within collision tolerance on approach.
@inline pair_force_step_cap(::AbstractInteraction, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Int, ds_rem::Float64) = ds_rem

@inline function pair_force_step_cap(
        U::PrimitivePairInteraction, dx::Float64, dy::Float64, dz::Float64,
        α::Int, dir::Float64, ::Int, ds_rem::Float64,
    )
    R = U.potential isa TabulatedPairPotential ? min(U.rmax, U.potential.rmax) : U.rmax
    R2 = R * R
    x = dir * (α == 1 ? dx : (α == 2 ? dy : dz))
    rperp2 = α == 1 ? (dy * dy + dz * dz) : (α == 2 ? (dx * dx + dz * dz) : (dx * dx + dy * dy))
    rperp2 >= R2 && return ds_rem
    r2 = rperp2 + x * x
    if r2 < R2
        r = sqrt(r2)
        cap = min(ds_rem, max(0.25 * r, 1.0e-8), 0.25)
        if x < 0.0 && x * x > rperp2
            cap = min(cap, max(0.5 * (-x), 1.0e-8))
        end
        return cap
    elseif x < 0.0
        # Outside R, approaching -h_cut: step right up to the cutoff boundary in one step.
        s_in = -sqrt(R2 - rperp2) - x
        return s_in > 1.0e-9 ? min(ds_rem, s_in) : min(ds_rem, 0.25)
    end
    return ds_rem
end

@inline function ewald_force_step_cap(
        L::NTuple{3, Float64}, a::Float64, rcut2::Float64, nmax::NTuple{3, Int},
        dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, ds_rem::Float64,
    )
    Lx, Ly, Lz = L
    nmax_x, nmax_y, nmax_z = nmax
    cap = min(ds_rem, 0.5 / a)
    for nx in (-nmax_x):nmax_x
        rx = dx + nx * Lx
        rx2 = α == 1 ? 0.0 : rx * rx
        rx2 >= rcut2 && continue
        for ny in (-nmax_y):nmax_y
            ry = dy + ny * Ly
            rxy2 = α == 2 ? rx2 : rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in (-nmax_z):nmax_z
                rz = dz + nz * Lz
                rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                rperp2 >= rcut2 && continue
                xn = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                R2 = rperp2 + xn * xn
                R2 > rcut2 && continue
                R = sqrt(R2)
                xn < 0.0 && R <= 1.0e-12 && return 0.0
                cap = min(cap, max(0.25 * R, 1.0e-12))
                if xn < 0.0 && xn * xn > rperp2
                    cap = min(cap, max(0.5 * (-xn), 1.0e-12))
                end
            end
        end
    end
    return cap
end

@inline pair_force_step_cap(U::EwaldCoulomb, dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, ::Int, ds_rem::Float64) =
    ewald_force_step_cap(U.L, U.α, U.rcut2, U.nmax, dx, dy, dz, α, dir, ds_rem)
@inline pair_force_step_cap(U::EwaldDipolar, dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, ::Int, ds_rem::Float64) =
    ewald_force_step_cap(U.L, U.α, U.rcut2, U.nmax, dx, dy, dz, α, dir, ds_rem)
@inline pair_force_step_cap(U::ScaledInteraction, dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, dim::Int, ds_rem::Float64) =
    U.scale == 0.0 ? ds_rem : pair_force_step_cap(U.interaction, dx, dy, dz, α, dir, dim, ds_rem)
@inline pair_force_step_cap(S::InteractionSum, dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, dim::Int, ds_rem::Float64) =
    min_pair_force_step_cap(S.terms, dx, dy, dz, α, dir, dim, ds_rem)
@inline min_pair_force_step_cap(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Int, cap::Float64) = cap
@inline function min_pair_force_step_cap(terms::Tuple, dx::Float64, dy::Float64, dz::Float64, α::Int, dir::Float64, dim::Int, cap::Float64)
    c = pair_force_step_cap(first(terms), dx, dy, dz, α, dir, dim, cap)
    c == 0.0 && return 0.0
    return min_pair_force_step_cap(Base.tail(terms), dx, dy, dz, α, dir, dim, c)
end

# Earliest discontinuity/wrap breakpoint strictly in (s_cur, s_bp] for one inter-cycle pair (p, q).
# Independent of the search horizon.
@inline pair_next_breakpoint(::AbstractInteraction, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Float64, s_bp::Float64, ::Float64, ::Int) = s_bp

@inline function pair_next_breakpoint(
        ::HarmonicInteraction, dx0::Float64, dy0::Float64, dz0::Float64,
        α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, L::Float64, ::Int,
    )
    x0 = dir * (α == 1 ? dx0 : (α == 2 ? dy0 : dz0))
    sw = 0.5 * L - x0
    return (s_cur < sw < s_bp) ? sw : s_bp
end

@inline function pair_next_breakpoint(
        ::PrimitivePairInteraction, dx0::Float64, dy0::Float64, dz0::Float64,
        α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, L::Float64, ::Int,
    )
    x0 = dir * (α == 1 ? dx0 : (α == 2 ? dy0 : dz0))
    rperp2 = α == 1 ? (dy0 * dy0 + dz0 * dz0) : (α == 2 ? (dx0 * dx0 + dz0 * dz0) : (dx0 * dx0 + dy0 * dy0))
    sw = 0.5 * L - x0
    (s_cur < sw < s_bp) && (s_bp = sw)
    # At r = 0 (rperp2 == 0, x = 0), ∇U(Δ) = sign(x) U′(|x|) jumps if U′(0) != 0.
    if rperp2 == 0.0
        s0 = -x0
        (s_cur < s0 < s_bp) && (s_bp = s0)
        s0_next = L - x0
        (s_cur < s0_next < s_bp) && (s_bp = s0_next)
    end
    return s_bp
end

@inline function ewald_next_breakpoint(
        L::NTuple{3, Float64}, rcut2::Float64, nmax::NTuple{3, Int},
        dx0::Float64, dy0::Float64, dz0::Float64, α::Int, dir::Float64, s_cur::Float64, s_bp::Float64,
    )
    Lx, Ly, Lz = L
    nmax_x, nmax_y, nmax_z = nmax
    Lα = α == 1 ? Lx : (α == 2 ? Ly : Lz)
    x0 = dir * (α == 1 ? dx0 : (α == 2 ? dy0 : dz0))
    sw = 0.5 * Lα - x0
    (s_cur < sw < s_bp) && (s_bp = sw)
    nx_lo, nx_hi = image_range(nmax_x, α == 1)
    ny_lo, ny_hi = image_range(nmax_y, α == 2)
    nz_lo, nz_hi = image_range(nmax_z, α == 3)
    for nx in nx_lo:nx_hi
        rx = dx0 + nx * Lx
        rx2 = α == 1 ? 0.0 : rx * rx
        rx2 >= rcut2 && continue
        for ny in ny_lo:ny_hi
            ry = dy0 + ny * Ly
            rxy2 = α == 2 ? rx2 : rx2 + ry * ry
            rxy2 >= rcut2 && continue
            for nz in nz_lo:nz_hi
                rz = dz0 + nz * Lz
                rperp2 = α == 3 ? rxy2 : rxy2 + rz * rz
                rperp2 >= rcut2 && continue
                h_cut = sqrt(rcut2 - rperp2)
                x0_n = dir * (α == 1 ? rx : (α == 2 ? ry : rz))
                s_in = -h_cut - x0_n
                s_out = h_cut - x0_n
                (s_cur < s_in < s_bp) && (s_bp = s_in)
                (s_cur < s_out < s_bp) && (s_bp = s_out)
            end
        end
    end
    return s_bp
end

@inline pair_next_breakpoint(
    U::EwaldCoulomb, dx0::Float64, dy0::Float64, dz0::Float64,
    α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, ::Float64, ::Int,
) = ewald_next_breakpoint(U.L, U.rcut2, U.nmax, dx0, dy0, dz0, α, dir, s_cur, s_bp)
@inline pair_next_breakpoint(
    U::EwaldDipolar, dx0::Float64, dy0::Float64, dz0::Float64,
    α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, ::Float64, ::Int,
) = ewald_next_breakpoint(U.L, U.rcut2, U.nmax, dx0, dy0, dz0, α, dir, s_cur, s_bp)
@inline pair_next_breakpoint(
    U::ScaledInteraction, dx0::Float64, dy0::Float64, dz0::Float64,
    α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, L::Float64, dim::Int,
) = U.scale == 0.0 ? s_bp : pair_next_breakpoint(U.interaction, dx0, dy0, dz0, α, dir, s_cur, s_bp, L, dim)
@inline pair_next_breakpoint(
    S::InteractionSum, dx0::Float64, dy0::Float64, dz0::Float64,
    α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, L::Float64, dim::Int,
) = min_pair_next_breakpoint(S.terms, dx0, dy0, dz0, α, dir, s_cur, s_bp, L, dim)
@inline min_pair_next_breakpoint(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Int, ::Float64, ::Float64, s_bp::Float64, ::Float64, ::Int) = s_bp
@inline function min_pair_next_breakpoint(
        terms::Tuple, dx0::Float64, dy0::Float64, dz0::Float64,
        α::Int, dir::Float64, s_cur::Float64, s_bp::Float64, L::Float64, dim::Int,
    )
    bp = pair_next_breakpoint(first(terms), dx0, dy0, dz0, α, dir, s_cur, s_bp, L, dim)
    return min_pair_next_breakpoint(Base.tail(terms), dx0, dy0, dz0, α, dir, s_cur, bp, L, dim)
end

# Next breakpoint in (s_cur, s_lim) across all cycle beads and inter-cycle pairs on slice j.
function next_force_breakpoint(s::System, ncycle::Int, j::Int, α::Int, dir::Float64, s_cur::Float64, s_lim::Float64)
    w = s.work
    cell = s.cell
    Lα = cell.length[α]
    N, dim = nparticles(s), s.dim
    halfL = 0.5 * Lα
    s_bp = s_lim
    has_ext = !(s.potential isa NoPotential)
    # bounds: w.cycle[1:ncycle] ⊆ 1:N, j ∈ 1:M, α ∈ 1:dim
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        if has_ext
            x0 = dir * s.r[α, j, p]
            sw = halfL - x0
            (s_cur < sw < s_bp) && (s_bp = sw)
        end
        p1 = s.r[1, j, p]
        p2 = dim >= 2 ? s.r[2, j, p] : 0.0
        p3 = dim == 3 ? s.r[3, j, p] : 0.0
        for q in 1:N
            w.incycle[q] && continue
            dx0 = min_image(p1 - s.r[1, j, q], cell, 1)
            dy0 = dim >= 2 ? min_image(p2 - s.r[2, j, q], cell, 2) : 0.0
            dz0 = dim == 3 ? min_image(p3 - s.r[3, j, q], cell, 3) : 0.0
            s_bp = pair_next_breakpoint(s.interaction, dx0, dy0, dz0, α, dir, s_cur, s_bp, Lα, dim)
        end
    end
    return s_bp
end

# Total force F_{p,j}(t) on a cycle member p ∈ C at displacement t (pure registers, reads non-stale force_cache).
@inline function particle_force_in_cycle(s::System, j::Int, p::Int, α::Int, dir::Float64, t::Float64)
    w = s.work
    cell = s.cell
    N, dim = nparticles(s), s.dim
    fc = s.force_cache.forces
    # bounds: j ∈ 1:M, p ∈ 1:N ≤ capacity, d ∈ 1:dim
    @inbounds begin
        f1 = fc[1, j, p]
        f2 = dim >= 2 ? fc[2, j, p] : 0.0
        f3 = dim == 3 ? fc[3, j, p] : 0.0
        p1_0 = s.r[1, j, p]
        p2_0 = dim >= 2 ? s.r[2, j, p] : 0.0
        p3_0 = dim == 3 ? s.r[3, j, p] : 0.0
    end
    t == 0.0 && return (f1, f2, f3)
    dt = dir * t
    p1 = α == 1 ? wrap(p1_0 + dt, cell, 1) : p1_0
    p2 = (dim >= 2 && α == 2) ? wrap(p2_0 + dt, cell, 2) : p2_0
    p3 = (dim == 3 && α == 3) ? wrap(p3_0 + dt, cell, 3) : p3_0
    if !(s.potential isa NoPotential)
        g1_0, g2_0, g3_0 = ext_grad_reg(s.potential, p1_0, p2_0, p3_0, dim)
        g1_t, g2_t, g3_t = ext_grad_reg(s.potential, p1, p2, p3, dim)
        f1 += g1_t - g1_0
        f2 += g2_t - g2_0
        f3 += g3_t - g3_0
    end
    U = s.interaction
    # bounds: q ∈ 1:N ≤ capacity, j ∈ 1:M, d ∈ 1:dim
    @inbounds for q in 1:N
        w.incycle[q] && continue
        q1 = s.r[1, j, q]
        q2 = dim >= 2 ? s.r[2, j, q] : 0.0
        q3 = dim == 3 ? s.r[3, j, q] : 0.0
        dx0 = min_image(p1_0 - q1, cell, 1)
        dy0 = dim >= 2 ? min_image(p2_0 - q2, cell, 2) : 0.0
        dz0 = dim == 3 ? min_image(p3_0 - q3, cell, 3) : 0.0
        rr0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0
        u1_0, u2_0, u3_0 = pair_grad_reg(U, dx0, dy0, dz0, rr0, 1.0)
        dxt = α == 1 ? min_image(p1 - q1, cell, 1) : dx0
        dyt = (dim >= 2 && α == 2) ? min_image(p2 - q2, cell, 2) : dy0
        dzt = (dim == 3 && α == 3) ? min_image(p3 - q3, cell, 3) : dz0
        rrt = dxt * dxt + dyt * dyt + dzt * dzt
        u1_t, u2_t, u3_t = pair_grad_reg(U, dxt, dyt, dzt, rrt, 1.0)
        f1 += u1_t - u1_0
        f2 += u2_t - u2_0
        f3 += u3_t - u3_0
    end
    return (f1, f2, f3)
end

# Total force F_{q,j}(t) on a non-cycle particle q ∉ C at displacement t (pure registers).
@inline function particle_force_outside_cycle(s::System, ncycle::Int, j::Int, q::Int, α::Int, dir::Float64, t::Float64)
    w = s.work
    cell = s.cell
    dim = s.dim
    fc = s.force_cache.forces
    # bounds: j ∈ 1:M, q ∈ 1:N ≤ capacity, d ∈ 1:dim
    @inbounds begin
        f1 = fc[1, j, q]
        f2 = dim >= 2 ? fc[2, j, q] : 0.0
        f3 = dim == 3 ? fc[3, j, q] : 0.0
        q1 = s.r[1, j, q]
        q2 = dim >= 2 ? s.r[2, j, q] : 0.0
        q3 = dim == 3 ? s.r[3, j, q] : 0.0
    end
    t == 0.0 && return (f1, f2, f3)
    dt = dir * t
    U = s.interaction
    # bounds: w.cycle[1:ncycle] ⊆ 1:N, j ∈ 1:M, d ∈ 1:dim
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        p1_0 = s.r[1, j, p]
        p2_0 = dim >= 2 ? s.r[2, j, p] : 0.0
        p3_0 = dim == 3 ? s.r[3, j, p] : 0.0
        dx0 = min_image(p1_0 - q1, cell, 1)
        dy0 = dim >= 2 ? min_image(p2_0 - q2, cell, 2) : 0.0
        dz0 = dim == 3 ? min_image(p3_0 - q3, cell, 3) : 0.0
        rr0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0
        u1_0, u2_0, u3_0 = pair_grad_reg(U, dx0, dy0, dz0, rr0, 1.0)
        dxt = α == 1 ? min_image(p1_0 + dt - q1, cell, 1) : dx0
        dyt = (dim >= 2 && α == 2) ? min_image(p2_0 + dt - q2, cell, 2) : dy0
        dzt = (dim == 3 && α == 3) ? min_image(p3_0 + dt - q3, cell, 3) : dz0
        rrt = dxt * dxt + dyt * dyt + dzt * dzt
        u1_t, u2_t, u3_t = pair_grad_reg(U, dxt, dyt, dzt, rrt, 1.0)
        f1 -= u1_t - u1_0
        f2 -= u2_t - u2_0
        f3 -= u3_t - u3_0
    end
    return (f1, f2, f3)
end

# Exact ray derivative dE_{force,j}/ds at displacement t for coupled forces.
function coupled_force_slice_deriv(s::System, ncycle::Int, j::Int, α::Int, dir::Float64, t::Float64, w_j::Float64)
    w = s.work
    cell = s.cell
    N, dim = nparticles(s), s.dim
    dt = dir * t
    U = s.interaction
    V = s.potential
    has_ext = !(V isa NoPotential)
    total = 0.0
    # bounds: w.cycle[1:ncycle] ⊆ 1:N, q ∈ 1:N, j ∈ 1:M, d ∈ 1:dim
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        fp1, fp2, fp3 = particle_force_in_cycle(s, j, p, α, dir, t)
        p1_0 = s.r[1, j, p]
        p2_0 = dim >= 2 ? s.r[2, j, p] : 0.0
        p3_0 = dim == 3 ? s.r[3, j, p] : 0.0
        p1 = α == 1 ? wrap(p1_0 + dt, cell, 1) : p1_0
        p2 = (dim >= 2 && α == 2) ? wrap(p2_0 + dt, cell, 2) : p2_0
        p3 = (dim == 3 && α == 3) ? wrap(p3_0 + dt, cell, 3) : p3_0
        if has_ext
            _, _, _, hv1, hv2, hv3 = ext_grad_and_hess_col_reg(V, p1, p2, p3, α, dim)
            total += dot3(fp1, fp2, fp3, hv1, hv2, hv3)
        end
        for q in 1:N
            w.incycle[q] && continue
            dx = min_image(p1 - s.r[1, j, q], cell, 1)
            dy = dim >= 2 ? min_image(p2 - s.r[2, j, q], cell, 2) : 0.0
            dz = dim == 3 ? min_image(p3 - s.r[3, j, q], cell, 3) : 0.0
            rr = dx * dx + dy * dy + dz * dz
            hu1, hu2, hu3 = pair_hess_col_reg(U, dx, dy, dz, rr, α, dim, 1.0)
            (hu1 == 0.0 && hu2 == 0.0 && hu3 == 0.0) && continue
            fq1, fq2, fq3 = particle_force_outside_cycle(s, ncycle, j, q, α, dir, t)
            total += dot3(fp1 - fq1, fp2 - fq2, fp3 - fq3, hu1, hu2, hu3)
        end
    end
    return 2.0 * w_j * dir * total
end

# Exact energy difference E_{force,j}(s_plus) - E_{force,j}(s_minus) across a breakpoint.
function coupled_force_slice_energy_diff(
        s::System, ncycle::Int, j::Int, α::Int, dir::Float64, s_minus::Float64, s_plus::Float64, w_j::Float64,
    )
    w = s.work
    N = nparticles(s)
    diff = 0.0
    # bounds: w.cycle[1:ncycle] ⊆ 1:N
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        m1, m2, m3 = particle_force_in_cycle(s, j, p, α, dir, s_minus)
        p1, p2, p3 = particle_force_in_cycle(s, j, p, α, dir, s_plus)
        diff += dot3(p1 - m1, p2 - m2, p3 - m3, p1 + m1, p2 + m2, p3 + m3)
    end
    # bounds: q ∈ 1:N ≤ capacity
    @inbounds for q in 1:N
        w.incycle[q] && continue
        m1, m2, m3 = particle_force_outside_cycle(s, ncycle, j, q, α, dir, s_minus)
        p1, p2, p3 = particle_force_outside_cycle(s, ncycle, j, q, α, dir, s_plus)
        diff += dot3(p1 - m1, p2 - m2, p3 - m3, p1 + m1, p2 + m2, p3 + m3)
    end
    return w_j * diff
end

# Rigorous local thinning step (Δs, M_local) on a breakpoint-free sub-interval [t, t + ds_rem] of slice j.
function coupled_force_slice_step(
        s::System, ncycle::Int, j::Int, α::Int, dir::Float64, t::Float64, ds_rem::Float64, w_j::Float64, force_ctx,
    )
    w = s.work
    cell = s.cell
    N, dim = nparticles(s), s.dim
    dt = dir * t
    U = s.interaction
    ext_fctx, pair_fctx = force_ctx
    Δs = ds_rem
    # 1. Adaptive step cap keeping all singular separations strictly positive and step sizes tight.
    # bounds: w.cycle[1:ncycle] ⊆ 1:N, q ∈ 1:N, j ∈ 1:M, d ∈ 1:dim
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        p1 = α == 1 ? wrap(s.r[1, j, p] + dt, cell, 1) : s.r[1, j, p]
        p2 = dim >= 2 ? (α == 2 ? wrap(s.r[2, j, p] + dt, cell, 2) : s.r[2, j, p]) : 0.0
        p3 = dim == 3 ? (α == 3 ? wrap(s.r[3, j, p] + dt, cell, 3) : s.r[3, j, p]) : 0.0
        for q in 1:N
            w.incycle[q] && continue
            dx = min_image(p1 - s.r[1, j, q], cell, 1)
            dy = dim >= 2 ? min_image(p2 - s.r[2, j, q], cell, 2) : 0.0
            dz = dim == 3 ? min_image(p3 - s.r[3, j, q], cell, 3) : 0.0
            cap = pair_force_step_cap(U, dx, dy, dz, α, dir, dim, Δs)
            cap == 0.0 && return 0.0, Inf
            Δs = min(Δs, cap)
        end
    end
    # 2. Rigorous unsigned and signed upper bounds on max(0, g(u)) over u ∈ [t, t + Δs]:
    #      M_abs(Δs_eff)    = 2 w_j (bound_A + bound_B * Δs_eff),
    #      M_signed(Δs_eff) = max(0, g(t) + 2 w_j (bound_B + bound_TA + bound_TB * Δs_eff) * Δs_eff),
    #    where bound_B = Σ_w S_w² bounds Σ_w ||F_w'||₂² and bound_TA + bound_TB * Δs_eff bounds
    #    |Σ_w F_w ⋅ F_w''| (docs/derivations.md §40.2). On steeply receding singular rays (g(t) << 0),
    #    choosing Δs_eff <= 0.99 * (-g(t)) / L_g gives M_signed == 0.0 with zero thinning draws.
    HV = ext_hess_bound(ext_fctx, α)
    TV = ext_third_bound(ext_fctx, α)
    bound_A = 0.0
    bound_B = 0.0
    bound_TA = 0.0
    bound_TB = 0.0
    # bounds: w.cycle[1:ncycle] ⊆ 1:N, q ∈ 1:N, j ∈ 1:M, d ∈ 1:dim
    @inbounds for c in 1:ncycle
        p = w.cycle[c]
        fp1, fp2, fp3 = particle_force_in_cycle(s, j, p, α, dir, t)
        p1 = α == 1 ? wrap(s.r[1, j, p] + dt, cell, 1) : s.r[1, j, p]
        p2 = dim >= 2 ? (α == 2 ? wrap(s.r[2, j, p] + dt, cell, 2) : s.r[2, j, p]) : 0.0
        p3 = dim == 3 ? (α == 3 ? wrap(s.r[3, j, p] + dt, cell, 3) : s.r[3, j, p]) : 0.0
        Sp = HV
        for q in 1:N
            w.incycle[q] && continue
            dx = min_image(p1 - s.r[1, j, q], cell, 1)
            dy = dim >= 2 ? min_image(p2 - s.r[2, j, q], cell, 2) : 0.0
            dz = dim == 3 ? min_image(p3 - s.r[3, j, q], cell, 3) : 0.0
            Hpq, _ = pair_hess_and_third_bound(U, dx, dy, dz, α, dir, Δs, dim, 1.0, pair_fctx)
            Sp += Hpq
        end
        if HV > 0.0 || TV > 0.0
            nfp = norm3(fp1, fp2, fp3)
            bound_A += nfp * HV
            bound_B += Sp * HV
            bound_TA += nfp * TV
            bound_TB += Sp * TV
        end
        for q in 1:N
            w.incycle[q] && continue
            dx = min_image(p1 - s.r[1, j, q], cell, 1)
            dy = dim >= 2 ? min_image(p2 - s.r[2, j, q], cell, 2) : 0.0
            dz = dim == 3 ? min_image(p3 - s.r[3, j, q], cell, 3) : 0.0
            Hpq, Tpq = pair_hess_and_third_bound(U, dx, dy, dz, α, dir, Δs, dim, 1.0, pair_fctx)
            (Hpq == 0.0 && Tpq == 0.0) && continue
            fq1, fq2, fq3 = particle_force_outside_cycle(s, ncycle, j, q, α, dir, t)
            if ncycle == 1
                Sq = Hpq
            else
                Sq = 0.0
                q1 = s.r[1, j, q]
                q2 = dim >= 2 ? s.r[2, j, q] : 0.0
                q3 = dim == 3 ? s.r[3, j, q] : 0.0
                for c2 in 1:ncycle
                    p2id = w.cycle[c2]
                    r1 = α == 1 ? wrap(s.r[1, j, p2id] + dt, cell, 1) : s.r[1, j, p2id]
                    r2 = dim >= 2 ? (α == 2 ? wrap(s.r[2, j, p2id] + dt, cell, 2) : s.r[2, j, p2id]) : 0.0
                    r3 = dim == 3 ? (α == 3 ? wrap(s.r[3, j, p2id] + dt, cell, 3) : s.r[3, j, p2id]) : 0.0
                    dx2 = min_image(r1 - q1, cell, 1)
                    dy2 = dim >= 2 ? min_image(r2 - q2, cell, 2) : 0.0
                    dz2 = dim == 3 ? min_image(r3 - q3, cell, 3) : 0.0
                    H2, _ = pair_hess_and_third_bound(U, dx2, dy2, dz2, α, dir, Δs, dim, 1.0, pair_fctx)
                    Sq += H2
                end
            end
            nfpq = norm3(fp1 - fq1, fp2 - fq2, fp3 - fq3)
            bound_A += nfpq * Hpq
            bound_B += (Sp + Sq) * Hpq
            bound_TA += nfpq * Tpq
            bound_TB += (Sp + Sq) * Tpq
        end
    end
    Δs_eff = Δs
    if bound_B > 0.0 && bound_B * Δs_eff > bound_A
        target = max(bound_A / bound_B, sqrt(1.0 / max(2.0 * w_j * bound_B, 1.0e-30)))
        Δs_eff = clamp(target, min(Δs, 1.0e-9), Δs)
    end
    f_tol = 1.0 + 1.0e-12
    M_abs = f_tol * 2.0 * w_j * (bound_A + bound_B * Δs_eff)
    if M_abs * Δs_eff > 1.0 && isfinite(bound_TA) && isfinite(bound_TB)
        g0 = coupled_force_slice_deriv(s, ncycle, j, α, dir, t, w_j)
        if g0 < 0.0
            L_g = f_tol * 2.0 * w_j * (bound_B + bound_TA + bound_TB * Δs_eff)
            if L_g <= 0.0 || g0 + L_g * Δs_eff <= 0.0
                return Δs_eff, 0.0
            end
            M_signed = max(0.0, g0 + L_g * Δs_eff)
            M_best = min(M_abs, M_signed)
            if M_best * Δs_eff > 2.0
                Δs_zero = 0.99 * (-g0) / L_g
                if M_best * Δs_zero > 2.0 && Δs_zero >= min(Δs_eff, 1.0e-9) && Δs_zero < Δs_eff
                    return Δs_zero, 0.0
                end
            end
            return Δs_eff, M_best
        end
    end
    return Δs_eff, M_abs
end

# Exact first-event distance of the coupled fourth-order force factor on slice j, searched up to
# `s_hor <= L/2`. Assumes `s.force_cache` is non-stale on slice j and `w.cycle`/`w.incycle` hold C.
@noinline function coupled_force_slice_event(
        s::System, ncycle::Int, j::Int, α::Int, dir::Float64, s_hor::Float64, k::EventKey, force_ctx,
    )
    _, dj = action_slice_weights(s.action, j)
    dj == 0.0 && return Inf
    w_j = dj * s.τ * s.τ * s.τ * s.λ
    w_j == 0.0 && return Inf
    halfL = 0.5 * s.cell.length[α]
    st = SplitMixStream(splitmix_draw(force_seed(k), j), UInt64(0))
    t = 0.0
    while t < s_hor && t < halfL
        s_bp = next_force_breakpoint(s, ncycle, j, α, dir, t, halfL + 1.0e-9)
        has_jump = isfinite(s_bp) && s_bp <= halfL
        ε = has_jump ? min(1.0e-11, 0.25 * (s_bp - t)) : 0.0
        s_seg_end = has_jump ? s_bp - ε : halfL
        s_walk_end = min(s_seg_end, s_hor)
        while t < s_walk_end
            ds_rem = isfinite(s_seg_end) ? s_seg_end - t : 1.0
            ds_rem <= 1.0e-14 && break
            Δs, M_local = coupled_force_slice_step(s, ncycle, j, α, dir, t, ds_rem, w_j, force_ctx)
            Δs == 0.0 && return t
            if M_local <= 0.0
                t += Δs
                continue
            end
            b, st = exp_budget(st)
            δs = b / M_local
            if δs >= Δs
                t += Δs
                continue
            end
            t += δs
            t >= s_hor && return Inf
            λ_true = coupled_force_slice_deriv(s, ncycle, j, α, dir, t, w_j)
            u, st = draw_uniform(st)
            if λ_true > 0.0 && u * M_local < λ_true
                return t
            end
        end
        !has_jump && break
        s_bp >= s_hor && return Inf
        s_plus = min(halfL, s_bp + 1.0e-11)
        ΔE = coupled_force_slice_energy_diff(s, ncycle, j, α, dir, s_seg_end, s_plus, w_j)
        if ΔE > 0.0
            !isfinite(ΔE) && return s_bp
            b, st = exp_budget(st)
            b <= ΔE && return s_bp
        end
        t = s_plus
    end
    return Inf
end

# Exact first-event distance of the uncoupled fourth-order external force factor
# E_{force,p,j}(s) = d_j τ³ λ |∇V(r_{p,j}(s))|² for particle p.
@inline uncoupled_force_event(::NoPotential, ::System, ::Int, ::Int, ::Float64, ::Float64, ::EventKey, ::Any) = Inf

@noinline function uncoupled_force_event(
        V::HarmonicTrap, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, ::Any,
    )
    c_base = s.τ * s.τ * s.τ * s.λ * trap_strength(V, α) * trap_strength(V, α)
    c_base == 0.0 && return Inf
    halfL = 0.5 * s.cell.length[α]
    s_best = s_max
    seed, seeded = UInt64(0), false
    for j in 1:s.M
        _, dj = action_slice_weights(s.action, j)
        dj == 0.0 && continue
        c = dj * c_base
        # bounds: α ∈ 1:s.dim, j ∈ 1:s.M, p ∈ 1:N
        x0 = clamp(dir * @inbounds(s.r[α, j, p]), -halfL, halfL)
        s_wrap = halfL - x0
        (s_wrap >= s_best && x0 + s_best <= 0.0) && continue
        seeded || (seed = splitmix_draw(force_seed(k), p); seeded = true)
        ΔE = link_budget(seed, j)
        if s_wrap < s_best
            s_ev, ΔE = harmonic_segment_event(c, 0.0, x0, halfL, ΔE)
            if s_ev < s_best
                s_best = s_ev
                continue
            end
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

@noinline function uncoupled_periodic_force_event(
        V, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, force_ctx,
    )
    ext_fctx = first(force_ctx)
    M_unit = ext_uncoupled_bound(ext_fctx, α)
    M_unit <= 0.0 && return Inf
    dim, cell = s.dim, s.cell
    w_base = s.τ * s.τ * s.τ * s.λ
    s_best = s_max
    seed = splitmix_draw(force_seed(k), p)
    for j in 1:s.M
        _, dj = action_slice_weights(s.action, j)
        dj == 0.0 && continue
        w_j = dj * w_base
        M_rate = w_j * M_unit
        M_rate <= 0.0 && continue
        inv_M = inv(M_rate)
        # bounds: j ∈ 1:s.M, p ∈ 1:N, d ∈ 1:dim
        @inbounds begin
            x1_0 = s.r[1, j, p]
            x2_0 = dim >= 2 ? s.r[2, j, p] : 0.0
            x3_0 = dim == 3 ? s.r[3, j, p] : 0.0
        end
        st = SplitMixStream(splitmix_draw(seed, j), UInt64(0))
        t = 0.0
        while true
            b, st = exp_budget(st)
            t += b * inv_M
            t >= s_best && break
            dt = dir * t
            x1 = α == 1 ? wrap(x1_0 + dt, cell, 1) : x1_0
            x2 = (dim >= 2 && α == 2) ? wrap(x2_0 + dt, cell, 2) : x2_0
            x3 = (dim == 3 && α == 3) ? wrap(x3_0 + dt, cell, 3) : x3_0
            g1, g2, g3, h1, h2, h3 = ext_grad_and_hess_col_reg(V, x1, x2, x3, α, dim)
            λ_true = 2.0 * w_j * dir * dot3(g1, g2, g3, h1, h2, h3)
            u, st = draw_uniform(st)
            if λ_true > 0.0 && u * M_rate < λ_true
                s_best = t
                break
            end
        end
    end
    return s_best
end

uncoupled_force_event(V::OpticalLattice, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, force_ctx) =
    uncoupled_periodic_force_event(V, s, p, α, dir, s_max, k, force_ctx)
uncoupled_force_event(V::StandingWaves, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, force_ctx) =
    uncoupled_periodic_force_event(V, s, p, α, dir, s_max, k, force_ctx)

# PotentialSum: |∇V|² has cross terms between the terms, so the whole of w|∇V|² is one factor per bead. Its rate
# g(y) = 2w dir ∇V·∂_α∇V along the ray coordinate y = dir·x_α has |g′| ≤ 2w (H² + (|∇V(y)| + H Δy) T), with H and T the
# bounds on the norms of ∂_α∇V and ∂_α²∇V, which holds for a trap on an open axis too. A step (Δy, bound) is chosen
# from the state at y alone, so that the event does not depend on the search horizon.
@inline function summed_force_step(V::PotentialSum, x::NTuple{3, Float64}, α::Int, dir::Float64, y::Float64, w::Float64, ext_fctx, dim::Int)
    H, T = ext_hess_bound(ext_fctx, α), ext_third_bound(ext_fctx, α)
    g1, g2, g3, h1, h2, h3 = ext_grad_and_hess_col_reg(V, ray_point(x, α, dir * y)..., α, dim)
    rate = 2.0 * w * dir * dot3(g1, g2, g3, h1, h2, h3)
    slope = 2.0 * w * (H * H + norm3(g1, g2, g3) * T)
    curve = 2.0 * w * H * T
    Δ = inv(max(rate, 0.0) + sqrt(slope) + cbrt(curve))
    return Δ, (1.0 + 1.0e-12) * max(0.0, rate + (slope + curve * Δ) * Δ)
end
@inline ray_point(x::NTuple{3, Float64}, α::Int, xα::Float64) = (α == 1 ? xα : x[1], α == 2 ? xα : x[2], α == 3 ? xα : x[3])

@noinline function uncoupled_force_event(
        V::PotentialSum, s::System, p::Int, α::Int, dir::Float64, s_max::Float64, k::EventKey, force_ctx,
    )
    ext_fctx = first(force_ctx)
    ext_hess_bound(ext_fctx, α) == 0.0 && return Inf
    dim = s.dim
    halfL = 0.5 * s.cell.length[α]
    seed = splitmix_draw(force_seed(k), p)
    s_best = s_max
    for j in 1:s.M
        _, dj = action_slice_weights(s.action, j)
        dj == 0.0 && continue
        w = dj * s.τ * s.τ * s.τ * s.λ
        # bounds: j ∈ 1:s.M, p ∈ 1:N, d ∈ 1:dim
        x = @inbounds (s.r[1, j, p], dim >= 2 ? s.r[2, j, p] : 0.0, dim == 3 ? s.r[3, j, p] : 0.0)
        st = SplitMixStream(splitmix_draw(seed, j), UInt64(0))
        y = clamp(dir * x[α], -halfL, halfL)
        t = 0.0
        while t < s_best
            Δ, bound = summed_force_step(V, x, α, dir, y, w, ext_fctx, dim)
            to_wrap = halfL - y
            step = min(Δ, to_wrap)
            δ = step
            if bound > 0.0
                b, st = exp_budget(st)
                δ = min(step, b / bound)
            end
            t += δ
            y += δ
            if δ < step
                t >= s_best && break
                g1, g2, g3, h1, h2, h3 = ext_grad_and_hess_col_reg(V, ray_point(x, α, dir * y)..., α, dim)
                u, st = draw_uniform(st)
                if u * bound < 2.0 * w * dir * dot3(g1, g2, g3, h1, h2, h3)
                    s_best = t
                    break
                end
            elseif step == to_wrap
                # the gradient of a trap changes sign at the face of the box, so |∇V|² jumps there
                a1, a2, a3 = ext_grad_reg(V, ray_point(x, α, dir * halfL)..., dim)
                b1, b2, b3 = ext_grad_reg(V, ray_point(x, α, -dir * halfL)..., dim)
                ΔE = w * (dot3(b1, b2, b3, b1, b2, b3) - dot3(a1, a2, a3, a1, a2, a3))
                y = -halfL
                if ΔE > 0.0
                    b, st = exp_budget(st)
                    if b <= ΔE
                        s_best = min(s_best, t)
                        break
                    end
                end
            end
        end
    end
    return s_best
end

# One thinning step of the uncoupled force factor of bead (p, j), see `force_thinning_step`.
uncoupled_force_step(::AbstractPotential, ::System, ::Int, ::Int, α::Int, ::Float64, ::Float64, ds_rem::Float64, w_j::Float64, ext_fctx) =
    (ds_rem, w_j * ext_uncoupled_bound(ext_fctx, α))
function uncoupled_force_step(V::HarmonicTrap, s::System, p::Int, j::Int, α::Int, ::Float64, s_cur::Float64, ds_rem::Float64, w_j::Float64, _)
    Lα = s.cell.length[α]
    xmax = isfinite(Lα) ? 0.5 * Lα : abs(s.r[α, j, p]) + s_cur + ds_rem
    return ds_rem, 2.0 * w_j * trap_strength(V, α)^2 * xmax
end
function uncoupled_force_step(V::PotentialSum, s::System, p::Int, j::Int, α::Int, dir::Float64, s_cur::Float64, ds_rem::Float64, w_j::Float64, ext_fctx)
    ext_hess_bound(ext_fctx, α) == 0.0 && return ds_rem, 0.0
    x = (s.r[1, j, p], s.dim >= 2 ? s.r[2, j, p] : 0.0, s.dim == 3 ? s.r[3, j, p] : 0.0)
    y = dir * wrap(x[α] + dir * s_cur, s.cell, α)
    Δ, bound = summed_force_step(V, x, α, dir, y, w_j, ext_fctx, s.dim)
    to_wrap = 0.5 * s.cell.length[α] - y
    return min(Δ, ds_rem, to_wrap > 0.0 ? to_wrap : ds_rem), bound
end

"""
    force_event_distance(sys, p, α, dir, s_max, key::UInt64) -> Float64

Displacement `d` along axis `α` in direction `dir` (`±1.0`) at which the first fourth-order
squared-force reflection event occurs when the permutation cycle of `p` moves rigidly under
[`TakahashiImada`](@ref) or [`Chin`](@ref). Returns `Inf` under [`Primitive`](@ref). The result
is `d < s_max` when an event occurs before `s_max`, and a value `≥ s_max` (`s_max` or `Inf`) when
none does. With `E_{force,j}(d) = d_j τ³ λ Σ_w |F_{w,j}(d)|²` (or `d_j τ³ λ |∇V(r_{q,j}(d))|²`
summed over cycle members `q` when forces are uncoupled), the survival `P(distance > d)` is
`exp(-Σ_j V_j(d))` with `V_j` the positive variation of `E_{force,j}` on `[0, d]`, jumps included.
Budgets are keyed by `(key, 0, 0)` (disjoint from pair and leading-order external keys), so the
event is independent of the search horizon `s_max` whenever it lies before `s_max`.
"""
function force_event_distance(sys::System, p::Int, α::Int, dir::Float64, s_max::Float64, key::UInt64)
    N = nparticles(sys)
    1 <= p <= N || throw(ArgumentError("particle index p must lie in 1:$N, got $p"))
    1 <= α <= sys.dim || throw(ArgumentError("axis α must lie in 1:$(sys.dim), got $α"))
    sys.action isa Primitive && return Inf
    w = sys.work
    ncycle = collect_cycle!(w, sys, p, true)
    force_ctx = force_ec_context(sys.potential, sys.interaction, sys.action)
    k = EventKey(key)
    s_best = s_max
    if coupled_forces(sys)
        for j in 1:sys.M
            _, dj = action_slice_weights(sys.action, j)
            dj == 0.0 && continue
            force_sum(sys, j)
            s_ev = coupled_force_slice_event(sys, ncycle, j, α, dir, s_best, k, force_ctx)
            s_ev < s_best && (s_best = s_ev)
        end
    else
        # bounds: w.cycle[1:ncycle] ⊆ 1:N
        @inbounds for c in 1:ncycle
            s_ev = uncoupled_force_event(sys.potential, sys, w.cycle[c], α, dir, s_best, k, force_ctx)
            s_ev < s_best && (s_best = s_ev)
        end
    end
    clear_cycle!(w, ncycle)
    return s_best
end

"""
    force_thinning_step(sys, p, j, α, dir, s_cur, s_end) -> (Δs, bound)

One thinning step `(Δs, bound)` of the fourth-order squared-force factor on slice `j` at
displacement `s_cur` along axis `α` in direction `dir` (`±1.0`). When forces are coupled, the
factor is the slice total `E_{force,j}` as the permutation cycle of `p` moves rigidly over a
breakpoint-free interval ending at `s_end > s_cur`; when forces are uncoupled, it is the
single-particle external factor `d_j τ³ λ |∇V(r_{p,j})|²` for particle `p`. `bound` is a
rigorous upper bound on [`force_thinning_rate`](@ref) at every `t ∈ [s_cur, s_cur + Δs]`.
Returns `(s_end - s_cur, 0.0)` under [`Primitive`](@ref) or when slice `j` has `d_j == 0`.
"""
function force_thinning_step(sys::System, p::Int, j::Int, α::Int, dir::Float64, s_cur::Float64, s_end::Float64)
    N = nparticles(sys)
    1 <= p <= N || throw(ArgumentError("particle index p must lie in 1:$N, got $p"))
    1 <= j <= sys.M || throw(ArgumentError("slice index j must lie in 1:$(sys.M), got $j"))
    1 <= α <= sys.dim || throw(ArgumentError("axis α must lie in 1:$(sys.dim), got $α"))
    ds_rem = s_end - s_cur
    ds_rem <= 0.0 && return 0.0, 0.0
    sys.action isa Primitive && return ds_rem, 0.0
    _, dj = action_slice_weights(sys.action, j)
    dj == 0.0 && return ds_rem, 0.0
    w_j = dj * sys.τ * sys.τ * sys.τ * sys.λ
    force_ctx = force_ec_context(sys.potential, sys.interaction, sys.action)
    if coupled_forces(sys)
        w = sys.work
        ncycle = collect_cycle!(w, sys, p, true)
        force_sum(sys, j)
        s_bp = next_force_breakpoint(sys, ncycle, j, α, dir, s_cur, s_end + 1.0e-9)
        seg = s_bp <= s_end ? max(0.0, s_bp - s_cur - min(1.0e-11, 0.25 * (s_bp - s_cur))) : ds_rem
        Δs, bound = seg > 0.0 ? coupled_force_slice_step(sys, ncycle, j, α, dir, s_cur, seg, w_j, force_ctx) : (0.0, 0.0)
        clear_cycle!(w, ncycle)
        return Δs, bound
    end
    return uncoupled_force_step(sys.potential, sys, p, j, α, dir, s_cur, ds_rem, w_j, first(force_ctx))
end

"""
    force_thinning_rate(sys, p, j, α, dir, s_cur) -> Float64

Exact fourth-order squared-force event rate `max(0, ∂_s E_{force,j})` on slice `j` at displacement
`s_cur` along axis `α` in direction `dir` (`±1.0`). When forces are coupled, `E_{force,j}` is the
slice total as the permutation cycle of `p` moves rigidly; when forces are uncoupled, it is the
single-particle external factor `d_j τ³ λ |∇V(r_{p,j})|²` for particle `p`. Bounded above over
each step returned by [`force_thinning_step`](@ref).
"""
function force_thinning_rate(sys::System, p::Int, j::Int, α::Int, dir::Float64, s_cur::Float64)
    N = nparticles(sys)
    1 <= p <= N || throw(ArgumentError("particle index p must lie in 1:$N, got $p"))
    1 <= j <= sys.M || throw(ArgumentError("slice index j must lie in 1:$(sys.M), got $j"))
    1 <= α <= sys.dim || throw(ArgumentError("axis α must lie in 1:$(sys.dim), got $α"))
    sys.action isa Primitive && return 0.0
    _, dj = action_slice_weights(sys.action, j)
    dj == 0.0 && return 0.0
    w_j = dj * sys.τ * sys.τ * sys.τ * sys.λ
    if coupled_forces(sys)
        w = sys.work
        ncycle = collect_cycle!(w, sys, p, true)
        force_sum(sys, j)
        rate = max(0.0, coupled_force_slice_deriv(sys, ncycle, j, α, dir, s_cur, w_j))
        clear_cycle!(w, ncycle)
        return rate
    end
    V = sys.potential
    V isa NoPotential && return 0.0
    dim, cell = sys.dim, sys.cell
    dt = dir * s_cur
    # bounds: j ∈ 1:M, p ∈ 1:N, d ∈ 1:dim
    @inbounds begin
        x1 = α == 1 ? wrap(sys.r[1, j, p] + dt, cell, 1) : sys.r[1, j, p]
        x2 = dim >= 2 ? (α == 2 ? wrap(sys.r[2, j, p] + dt, cell, 2) : sys.r[2, j, p]) : 0.0
        x3 = dim == 3 ? (α == 3 ? wrap(sys.r[3, j, p] + dt, cell, 3) : sys.r[3, j, p]) : 0.0
    end
    g1, g2, g3, h1, h2, h3 = ext_grad_and_hess_col_reg(V, x1, x2, x3, α, dim)
    return max(0.0, 2.0 * w_j * dir * dot3(g1, g2, g3, h1, h2, h3))
end

# ---------------------------------------------------------------------------------------------
# Cell list slab traversal along ray (α, dir) with early termination

# The least distance from the centre bead of the moved worldline to a point of cell `c` of the ray axis,
# ahead of it and behind it along `step_sign`: both ways round a periodic axis, and one of them infinite
# on an open axis. `c0`, `below` and `above` are as in `point_axis_gap`.
@inline function ray_gaps(c::Int, c0::Int, nc::Int, w::Float64, below::Float64, above::Float64, step_sign::Int, per::Bool)
    c == c0 && return 0.0, 0.0
    near, far = step_sign > 0 ? (above, below) : (below, above)
    cells = step_sign * (c - c0)
    if per
        cells = mod(cells, nc)
        return (cells - 1) * w + near, (nc - cells - 1) * w + far
    end
    return cells > 0 ? ((cells - 1) * w + near, Inf) : (Inf, (-cells - 1) * w + far)
end

# Write to `w.near[1:n]` the particles outside the cycle in slab `m` ahead of `p` along `step_sign` on axis α
# that are not transversely apart from `p`, and return `n`. A cell is left out when its largest worldline
# bound cannot reach the ray: when it is transversely too far, or when no image of it lies between `reach`
# behind and `horizon + reach` ahead of `p`.
# Separating cell traversal from `pair_event_distance` keeps GPU/SPIR-V loop nesting shallow
# and avoids register spilling of cell indices across the event solver.
function ec_collect_slab!(
        s::System, p::Int, α::Int, m::Int, step_sign::Int, (cx0, cy0, cz0)::NTuple{3, Int},
        ks::NTuple{3, Int}, reach::Float64, horizon::Float64,
    )
    cl = s.cells
    dim = s.dim
    grid = cl.grid
    nx, ny, nz = grid.ncells
    jc = centre_slice(s)
    # in locals, so that the stores to near do not force reloads
    slots, occ, lab, cen, rad, cmax = cell_slots(cl), cl.occupancy, cl.label, cl.centre, cl.radius, cl.cell_radius
    w = s.work
    near = w.near
    # bounds: p ∈ 1:nparticles(s) and jc ∈ 1:M under the System shape invariant, and dim ∈ 1:3 with a cell list
    x, rp = @inbounds view(s.r, :, jc, p), s.radius[p]
    ox = @inbounds cell_offset(grid, x[1], cx0, 1)
    oy = dim >= 2 ? @inbounds(cell_offset(grid, x[2], cy0, 2)) : (0.0, 0.0)
    oz = dim == 3 ? @inbounds(cell_offset(grid, x[3], cz0, 3)) : (0.0, 0.0)
    threshold, pad = range_threshold(s), cell_pad(grid)
    # the slab is one cell wide along α (a window wider than the grid reaches round a periodic axis more than
    # once, so its coordinate is reduced with `mod`, which leaves the offsets of an open axis as they are) and
    # the transverse window wide on the other axes, clipped to the grid: a window wider than an axis is the
    # whole axis, each cell once
    c0, nc = (cx0, cy0, cz0)[α], grid.ncells[α]
    cα = mod(c0 + step_sign * m, nc)
    ahead, behind = ray_gaps(cα, c0, nc, grid.width[α], (ox, oy, oz)[α]..., step_sign, grid.periodic[α])
    xs = α == 1 ? (cα:cα) : axis_span(grid, cx0, ks[1], 1)
    ys = dim < 2 ? (0:0) : (α == 2 ? (cα:cα) : axis_span(grid, cy0, ks[2], 2))
    zs = dim < 3 ? (0:0) : (α == 3 ? (cα:cα) : axis_span(grid, cz0, ks[3], 3))
    n_slab = 0
    for uz in zs, uy in ys, ux in xs
        wx, wy, wz = wrap_cell(ux, nx), wrap_cell(uy, ny), wrap_cell(uz, nz)
        gx = α == 1 ? 0.0 : point_axis_gap(grid, wx, cx0, ox, 1)
        gy = (dim < 2 || α == 2) ? 0.0 : point_axis_gap(grid, wy, cy0, oy, 2)
        gz = (dim < 3 || α == 3) ? 0.0 : point_axis_gap(grid, wz, cz0, oz, 3)
        idx = linear_cell(grid, (wx, wy, wz))
        # every read below is a checked one (the build decides whether bounds checks are on): a cell outside
        # the grid, a slot outside the labels and a full `near` fail instead of reading beyond the arrays
        cell_reach = reach + cmax[idx] + pad
        (gx * gx + gy * gy) + gz * gz > cell_reach * cell_reach && continue
        ahead > horizon + cell_reach && behind > cell_reach && continue
        base = (idx - 1) * slots
        for g in (base + 1):(base + occ[idx])
            q = lab[g]
            w.incycle[q] && continue
            sqrt(slot_transverse_squared(cen, g, x, α, s.cell)) - rp - rad[g] > threshold && continue
            n_slab += 1
            near[n_slab] = q
        end
    end
    return n_slab
end

# The squared transverse distance (all axes except α) between `x` and the centre bead of slot `g`.
@inline function slot_transverse_squared(cen, g::Int, x::AbstractVector{Float64}, α::Int, cell::Box)
    rperp2 = 0.0
    for d in 1:cell.dim
        d == α && continue
        dx = min_image(x[d] - cen[cell.dim * (g - 1) + d], cell, d)
        rperp2 += dx * dx
    end
    return rperp2
end

# The slabs of the walk along the ray, in the order of visit: on a periodic axis, from `k_α` behind
# to the last one before the walk returns to it round the grid of `nc` cells; on an open axis, the
# non-wrapping range of offsets keeping `c0 + step_sign * m` inside `0:(nc - 1)`.
@inline function slab_range(k_α::Int, nc::Int, c0::Int, step_sign::Int, per::Bool)
    per && return (-k_α):(nc - 1 - k_α)
    if step_sign > 0
        return (-min(k_α, c0)):(nc - 1 - c0)
    end
    return (-min(k_α, nc - 1 - c0)):c0
end

# Whether the walk along the ray stops before slab `m`: the nearest point of a slab beyond the first
# k + 1 is at least `(m - 1) w - D` ahead, which is not before the horizon.
@inline slab_beyond(m::Int, k_α::Int, w_cell::Float64, D_perp::Float64, horizon::Float64) =
    m > k_α + 1 && (m - 1) * w_cell - D_perp >= horizon

# The cell of the centre bead of `p` and the sizes of its slab walk along axis `α`: the cell coordinates, the one of
# them along α, the cell width along α and the distance within which a worldline can matter.
@inline function slab_origin(s::System, p::Int, jc::Int, α::Int, reach::Float64)
    cl = s.cells
    c = cell_coords(cl.grid, view(s.r, :, jc, p), s.dim)
    return c, c[α], cl.grid.width[α], reach + cl.max_radius[]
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

    # the decision of this search, at the moment of the query (the moves of a chain can spill a
    # worldline from its cell): the slab window along the move, or the scan
    reach = s.radius[p] + interaction_range(U) * (1 + 1.0e-9)
    ks = query_window(s, view(s.r, :, jc, p), reach, QueryKind.Slab)
    slabs = ks[1] > 0
    k_α = ks[α]
    ms = 0:0
    w_cell = 0.0
    D_perp = 0.0
    step_sign = dir > 0.0 ? 1 : -1
    origin = (0, 0, 0)

    if slabs
        origin, c0, w_cell, D_perp = slab_origin(s, p, jc, α, reach)
        ms = slab_range(k_α, cl.grid.ncells[α], c0, step_sign, cl.grid.periodic[α])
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
            slab_beyond(m, k_α, w_cell, D_perp, s_best) && break
            n_cand = ec_collect_slab!(s, p, α, m, step_sign, origin, ks, reach, s_best)
        end
        @inbounds for k in 1:n_cand # bounds: n_cand ≤ N ≤ capacity
            q = slabs ? near[k] : k
            if !slabs
                w.incycle[q] && continue
                is_pruned && transverse_apart(s, p, q, α, jc) && continue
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
cycle of `p` along `axis` in the sign of `direction`, over at most `horizon ≤ L_axis/2`, can meet: those
outside the cycle that are not transversely apart from `p` (the beads of the two cannot come within the
interaction range along the ray) and of which some periodic image of the centre bead lies ahead of that
of `p` by no more than `horizon` plus the bounds of the two worldlines and the range, and behind it by
no more than their sum. The result holds every such worldline on either path (see
[`cells_ready`](@ref)) and the slabs of the cell list may hold more, from the slabs the walk reads up to
the horizon, which the event chain discards; the scan lists exactly the worldlines of the description. The result is new,
not a view of the buffers of `s`. Throws an `ArgumentError` for a system that does not prune pairs (no finite-range
interaction), a `p` outside `1:nparticles(s)`, an `axis` outside `1:s.dim`, a `direction` that is
zero, or a `horizon` outside `0:L_axis/2`.
"""
function slab_candidates(s::System, p::Integer; axis::Integer, direction::Real, horizon::Real)
    pruned(s) || throw(ArgumentError("the system does not prune pairs: it has no finite-range interaction"))
    1 <= p <= nparticles(s) || throw(ArgumentError("p must lie in 1:$(nparticles(s)), got $p"))
    1 <= axis <= s.dim || throw(ArgumentError("axis must lie in 1:$(s.dim), got $axis"))
    direction != 0 || throw(ArgumentError("direction must not be zero"))
    α = Int(axis)
    Lα = s.cell.length[α]
    0 <= horizon < Inf && horizon <= Lα / 2 || throw(ArgumentError("horizon must be finite and lie in 0:$(Lα / 2), got $horizon"))
    w, jc, invLα, h = s.work, centre_slice(s), s.cell.inverse[α], Float64(horizon)
    ncycle = collect_cycle!(w, s, Int(p), true)
    sgn = direction > 0 ? 1 : -1
    reach = s.radius[p] + interaction_range(s.interaction) * (1 + 1.0e-9)
    ks = query_window(s, view(s.r, :, jc, p), reach, QueryKind.Slab)
    out = Int[]
    if ks[1] > 0
        k_α = ks[α]
        origin, c0, w_cell, D_perp = slab_origin(s, Int(p), jc, α, reach)
        for m in slab_range(k_α, s.cells.grid.ncells[α], c0, sgn, isfinite(Lα))
            slab_beyond(m, k_α, w_cell, D_perp, h) && break
            n = ec_collect_slab!(s, Int(p), α, m, sgn, origin, ks, reach, h)
            append!(out, view(w.near, 1:n))
        end
        sort!(out)
    else
        for q in 1:nparticles(s)
            (w.incycle[q] || transverse_apart(s, Int(p), q, α, jc)) && continue
            x0 = sgn * min_image(s.r[α, jc, q] - s.r[α, jc, p], s.cell, α)
            slack = s.radius[p] + s.radius[q] + interaction_range(s.interaction) * (1 + 1.0e-9)
            if isfinite(Lα)
                # the first image of the centre bead of q that is not behind p by more than the slack
                ahead = x0 + Lα * ceil((-slack - x0) * invLα)
                ahead <= h + slack && push!(out, q)
            else
                -slack <= x0 <= h + slack && push!(out, q)
            end
        end
    end
    clear_cycle!(w, ncycle)
    return out
end

# ---------------------------------------------------------------------------------------------
# Pair-cache maintenance when `pair_cached(s)` is true

function ec_zero_old_pairs!(s::System, p::Int)
    if pruned(s)
        # bounds: p ∈ 1:N ⊆ 1:capacity, s.work.nnear[] ≤ capacity
        @inbounds mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
        return @inbounds clear_particle_pairs!(s, p, view(s.work.near, 1:s.work.nnear[]))
    end
    return clear_particle_pairs!(s, p, 1:nparticles(s))
end

function ec_fill_new_pairs!(s::System, p::Int)
    if pruned(s)
        # bounds: p ∈ 1:N ⊆ 1:capacity, s.work.nnear[] ≤ capacity
        @inbounds mark_within!(s, view(s.r, :, centre_slice(s), p), s.radius[p])
        return @inbounds refresh_particle_pairs!(s, p, view(s.work.near, 1:s.work.nnear[]))
    end
    return refresh_particle_pairs!(s, p, 1:nparticles(s))
end

# Rigidly advance the active cycle w.cycle[1:ncycle] by `delta = dir * s_step` along axis `α`,
# maintaining `s.r`, `s.radius`, `s.cells`, and `s.pairs`.
@noinline function ec_advance_cycle!(s::System, ncycle::Int, α::Int, delta::Float64)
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

@noinline function attempt!(move::EventChainDisplace, s::System, ::Solo)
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

    # Single cycle (N == 1 or all N particles in one permutation cycle) or non-interacting,
    # with no external potential: pure rigid translation.
    has_ext = !(s.potential isa NoPotential)
    has_pairs = ncycles > 1 && interacting(s.interaction)
    if !has_ext && !has_pairs
        start_rep = @inbounds w.cycle[ec_rand_int(rng, ncycles)] # bounds: 1 ≤ idx ≤ ncycles ≤ N
        ncycle = collect_cycle!(w, s, start_rep, false)
        ec_advance_cycle!(s, ncycle, α, dir * move.chain_length)
        return true
    end

    active_rep = @inbounds w.cycle[ec_rand_int(rng, ncycles)] # bounds: 1 ≤ idx ≤ ncycles ≤ N
    ctx = ec_context(s.interaction)
    ext_ctx = external_ec_context(s.potential)
    force_ctx = force_ec_context(s.potential, s.interaction, s.action)
    is_coupled = coupled_forces(s)
    has_force = !(s.action isa Primitive) && (has_ext || (is_coupled && ncycles > 1))
    ℓ_rem = move.chain_length
    ℓ_tol = 1.0e-14 * move.chain_length
    halfL = 0.5 * s.cell.length[α]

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
            if has_pairs
                s_best, winner = ec_find_partner(s, p, α, dir, s_best, winner, key, ctx)
            end
            if has_ext
                s_ev = external_event_distance(s.potential, s, p, α, dir, s_best, key, ext_ctx)
                if s_ev < s_best
                    s_best = s_ev
                    winner = -1
                end
            end
        end
        if has_force
            if is_coupled
                for j in 1:s.M
                    _, dj = action_slice_weights(s.action, j)
                    dj == 0.0 && continue
                    force_sum(s, j)
                    s_ev = coupled_force_slice_event(s, ncycle, j, α, dir, s_best, key, force_ctx)
                    if s_ev < s_best
                        s_best = s_ev
                        winner = -1
                    end
                end
            else
                # bounds: 1 ≤ c ≤ ncycle ≤ N
                @inbounds for c in 1:ncycle
                    s_ev = uncoupled_force_event(s.potential, s, w.cycle[c], α, dir, s_best, key, force_ctx)
                    if s_ev < s_best
                        s_best = s_ev
                        winner = -1
                    end
                end
            end
        end

        ec_advance_cycle!(s, ncycle, α, dir * s_best)

        clear_cycle!(w, ncycle)

        ℓ_rem -= s_best
        if winner > 0
            active_rep = winner
        elseif winner < 0
            dir = -dir
        end
    end
    return true
end

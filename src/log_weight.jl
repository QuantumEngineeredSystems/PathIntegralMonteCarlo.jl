# The brute-force finite-M weight of a configuration, the definition that every incremental
# formula of the package is checked against
# (docs/architecture/decisions/0130-log-weight-oracle.md, docs/derivations.md §34).

"""
    Centre

The point about which [`log_weight`](@ref) scales the lengths of a configuration:

- `Centre.Origin`: every bead position is multiplied by the scale, the flow behind
  [`VirialEnergy`](@ref);
- `Centre.Centroids`: the bead positions of every permutation cycle move by `(scale - 1) δR`, with
  `δR` the deviation of the bead from the centroid of the unwrapped bridge fluctuation of its
  cycle (`CentroidVirialEnergy`, docs/derivations.md §9.1), the winding drift of the cycle
  untouched.
"""
@enumx Centre Origin Centroids

# The cycle of `p0` as a list of particles, and the unwrapped positions R_k of its L_C = l M beads
# along the chain (k = 0 is slice 1 of p0), with the winding vector W of the closed cycle.
function unwrapped_cycle(s::System, p0::Int)
    cycle = [p0]
    while s.next[cycle[end]] != p0
        push!(cycle, s.next[cycle[end]])
    end
    beads = length(cycle) * s.M
    R = zeros(s.dim, beads + 1)
    for k in 1:(beads + 1)
        p, j = cycle[(k - 1) ÷ s.M % length(cycle) + 1], (k - 1) % s.M + 1
        x = view(s.r, :, j, p)
        for d in 1:s.dim
            R[d, k] = k == 1 ? x[d] : R[d, k - 1] + min_image(x[d] - R[d, k - 1], s.cell, d)
        end
    end
    return cycle, R
end

function centroid_scaled_positions(s::System, scale::Float64)
    n = nparticles(s)
    x = s.r[:, :, 1:n]
    seen = fill(false, n)
    for p0 in 1:n
        seen[p0] && continue
        cycle, R = unwrapped_cycle(s, p0)
        beads = length(cycle) * s.M
        winding = [R[d, beads + 1] - R[d, 1] for d in 1:s.dim]
        u = [R[d, k] - R[d, 1] - (k - 1) / beads * winding[d] for d in 1:s.dim, k in 1:beads]
        ū = [sum(u[d, :]) / beads for d in 1:s.dim]
        for k in 1:beads
            p, j = cycle[(k - 1) ÷ s.M + 1], (k - 1) % s.M + 1
            seen[p] = true
            for d in 1:s.dim
                x[d, j, p] = wrap(R[d, k] + (scale - 1) * (u[d, k] - ū[d]), s.cell, d)
            end
        end
    end
    return x
end

function scaled_positions(s::System, scale::Float64, about::Centre.T)
    about == Centre.Origin && return scale .* s.r[:, :, 1:nparticles(s)]
    is_open_time(s) && throw(ArgumentError("Centre.Centroids is defined for periodic closed worldlines only, not OpenTime"))
    worm_open(s) && throw(ArgumentError("Centre.Centroids is defined for closed configurations: the cycle of an open worm has no centroid"))
    return centroid_scaled_positions(s, scale)
end

"""
    log_weight(s::System; τ = timestep(s), scale = 1.0, scale_cell = false, about = Centre.Origin,
        V = s.potential, U = s.interaction, μ = chemical potential of s, sector_weight, largest_gap = the worm's) -> Float64

The natural logarithm of the sampled finite-`M` weight of the current configuration of `s`,
evaluated from the definitions in one O(N² M) pass: it reads the positions and the permutation
and no cache of `s`, and shares with the moves and estimators only the functions that define the
physics (docs/architecture/decisions/0130-log-weight-oracle.md lists them). It is the weight that
[`thermalise!`](@ref) samples, with the factors that depend on the parameters (the link
normalisation, βμN, the worm constant) though not on the configuration, so that its derivatives
are those of the free energy; a factor of neither (a constant of the sector weight beyond `w`)
is not in it:

    ln W = Σ_{present links} [-(d/2) ln(4πλτ) + ln ρ_T-link] - τ Σ_{present beads} (action term)
           + Σ_{slices j, pairs p<q of present links} (pair action) - Σ_j (force term of slice j)
           + βμ N + ln C

with the links on the torus of side `L` (image sum included), the action term of
[`Primitive`](@ref), [`TakahashiImada`](@ref) or [`Chin`](@ref) per bead (the self energy of the
interaction included), the pair action of every pair of links on one slice (with the slice
weights of [`Chin`](@ref) where the forces are coupled), the squared total forces of the slices where they are coupled,
βμN in the [`GrandCanonical`](@ref) ensemble (β = Mτ) and, with a worm open, the constant
C = w (4πλm̄τ)^(-d/2) / (N M m̄) of docs/derivations.md §12. The system holds m̄ (`largest_gap`, the
worm's by default) and not `w`, which belongs to the [`OpenClose`](@ref) that opened it: with a worm open
`sector_weight` is required, and an `ArgumentError` says so. The weight is that of a configuration of unlabelled
worldlines, without the 1/n! of the labelled one (docs/derivations.md §12.8). A configuration of
zero weight gives `-Inf`.

The keywords evaluate the same configuration under a changed parameter, which is how the
derivatives that the estimators carry are checked:

- `τ`: the time step at fixed `M`, hence β = Mτ. A prepared interaction holds a table for one τ,
  so `U` must be the interaction as the user gave it (`ContactInteraction`, not a
  `ContactPropagator`) for a τ other than that of `s`; it is prepared here
  ([`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction)), which throws an `ArgumentError` for a
  table of another τ.
- `scale` and `about`: every bead position is multiplied by `scale` about [`Centre`](@ref) `about`,
  and with `scale_cell` the side of the box too. The external potential and the interaction are the functions
  of `s`, evaluated at the scaled positions, and a link or a pair is the minimum image in the cell of the
  difference of two scaled positions. With the cell scaled along every length is multiplied by `scale`. With
  the cell fixed it is the position that is, so a link or a pair across a face is not (a link from 2.9 to -2.9 in a
  box of 6 is 0.2 long, and 0.142 at `scale = 1.01`): the flow of [`VirialEnergy`](@ref) is that of beads
  away from the faces, which a confining trap and its box size guarantee. The derivative at 1 with the cell
  scaled along is that of the weight with respect to the volume (`Centre.Origin` only).
- `V`, `U`, `μ`: another external potential, interaction (a parameter θ of
  [`Parameter`](@ref) changed) or chemical potential. A canonical system has no `μ`.

Not hot-path code: it allocates. Throws an `ArgumentError` for a non-positive `τ` or `scale`.
"""
function log_weight(
        s::System; τ::Real = s.τ, scale::Real = 1.0, scale_cell::Bool = false, about::Centre.T = Centre.Origin,
        V::AbstractPotential = s.potential, U::AbstractInteraction = s.interaction,
        μ::Real = ensemble_μ(s.ensemble), sector_weight::Real = NaN, largest_gap::Integer = worm_state(s).limit,
    )
    0 < τ < Inf && 0 < scale < Inf || throw(ArgumentError("τ and scale must be positive and finite, got τ = $τ, scale = $scale"))
    scale_cell && about != Centre.Origin && throw(ArgumentError("a scaled cell goes with Centre.Origin"))
    fixed_particle_number(s) && μ != 0 && throw(ArgumentError("a canonical system has no chemical potential"))
    cell = scale_cell ? scale_box(s.cell, Float64(scale)) : s.cell
    Up = prepare_interaction(U, s.dim, Float64(τ), s.λ, cell)
    x = scaled_positions(s, Float64(scale), about)
    worm_open(s) && !isfinite(sector_weight) &&
        throw(ArgumentError("a worm is open: give the sector weight w of the OpenClose that holds it (sector_weight(move)), which the system does not store"))
    return configuration_log_weight(s, x, V, Up, Float64(τ), cell, Float64(μ), Float64(sector_weight), Int(largest_gap))
end

# Whether the link leaving bead j of particle p is present and whether the bead is, from the worm
# alone: the `gap` links after the head are absent, and the beads strictly between head and tail.
function present_beads_and_links(s::System)
    n, M = nparticles(s), s.M
    link, bead = fill(true, M, n), fill(true, M, n)
    if is_open_time(s)
        for p in 1:n
            link[M, p] = false
        end
        return link, bead
    end
    (; head, slice, gap) = worm_state(s)
    p, j = head, slice
    for k in 0:(gap - 1)
        link[j, p] = false
        k > 0 && (bead[j, p] = false)
        p, j = j < M ? (p, j + 1) : (s.next[p], 1)
    end
    return link, bead
end

function configuration_log_weight(
        s::System, x::Array{Float64, 3}, V::AbstractPotential, U::AbstractInteraction,
        τ::Float64, cell::Box, μ::Float64, sector_weight::Float64, mbar::Int,
    )
    n, M, dim, λ = nparticles(s), s.M, s.dim, s.λ
    link, bead = present_beads_and_links(s)
    succ(p, j) = j < M ? (p, j + 1) : (s.next[p], 1)
    coupled = coupled_forces(s.action, U)
    logw = -0.5 * dim * count(link) * log(4π * λ * τ)
    for p in 1:n, j in 1:M
        link[j, p] || continue
        p′, j′ = succ(p, j)
        logw += torus_log_propagator(view(x, :, j, p), view(x, :, j′, p′), cell, λ, τ)
    end
    # the potential term of every present bead
    g = zeros(dim)
    v_self = interaction_self_energy(U)
    for p in 1:n, j in 1:M
        bead[j, p] || continue
        η = endpoint_factor(s.time, j, M)
        c0, d0 = action_slice_weights(s.action, j)
        c, d = η * c0, η * d0
        xb = view(x, :, j, p)
        if d == 0.0 || coupled
            logw -= τ * c * (potential(V, xb) + v_self)
        else
            v = potential_and_gradient!(g, V, xb)
            logw -= τ * (c * (v + v_self) + d * τ^2 * λ * sum(abs2, g))
        end
    end
    # the squared total force of every slice, where the forces are coupled
    if coupled
        F = zeros(dim, n)
        for j in 1:M
            _, d0 = action_slice_weights(s.action, j)
            d = endpoint_factor(s.time, j, M) * d0
            d == 0.0 && continue
            fill!(F, 0.0)
            for p in 1:n
                bead[j, p] || continue
                potential_and_gradient!(g, V, view(x, :, j, p))
                F[:, p] .= g
            end
            for p in 1:(n - 1), q in (p + 1):n
                (bead[j, p] && bead[j, q]) || continue
                Δ = [min_image(x[a, j, p] - x[a, j, q], cell, a) for a in 1:dim]
                h = pair_gradient_vec(U, Δ, sum(abs2, Δ))
                for a in 1:dim
                    F[a, p] += gradient_component(h, Δ, a)
                    F[a, q] -= gradient_component(h, Δ, a)
                end
            end
            logw -= d * τ^3 * λ * sum(abs2, F)
        end
    end
    # the pair action of every pair of links of one slice
    if interacting(U)
        u_tail = interaction_tail_energy(U)
        if u_tail != 0.0
            n_link_pairs = 0
            for j in 1:M
                c_links = count(p -> link[j, p], 1:n)
                n_link_pairs += c_links * (c_links - 1) ÷ 2
            end
            logw -= τ * n_link_pairs * u_tail
        end
        for j in 1:M, p in 1:(n - 1)
            link[j, p] || continue
            p′, j′ = succ(p, j)
            for q in (p + 1):n
                link[j, q] || continue
                q′, _ = succ(q, j)
                c1, _ = action_slice_weights(s.action, j)
                c2, _ = action_slice_weights(s.action, j + 1)
                # one term at a time, each read with the link geometry it has on its own: an anisotropic term from the
                # separation vectors of the two ends, any other from `link_geometry` of the term alone. The slice weights
                # of a Chin action belong to the pair potentials, the force-coupled terms, and not to an exact propagator.
                u = sum(interaction_terms(U)) do t
                    chin = coupled_forces(s.action, t) && s.action isa Chin
                    if is_anisotropic(t)
                        if is_exact_propagator(t)
                            lnk = link_geometry(
                                t, view(x, :, j, p), view(x, :, j′, p′), view(x, :, j, q), view(x, :, j′, q′), NoShift(), cell,
                            )
                            pair_action_vec(t, lnk[6], lnk[7], lnk[8], lnk[9], lnk[10], lnk[11], τ, λ)
                        else
                            a, b = view(x, :, j, p), view(x, :, j, q)
                            a′, b′ = view(x, :, j′, p′), view(x, :, j′, q′)
                            g1 = bead_term_vec(t, min_image(a[1] - b[1], cell, 1), min_image(a[2] - b[2], cell, 2), min_image(a[3] - b[3], cell, 3))
                            g2 = bead_term_vec(t, min_image(a′[1] - b′[1], cell, 1), min_image(a′[2] - b′[2], cell, 2), min_image(a′[3] - b′[3], cell, 3))
                            chin ? 0.5 * (c1 * bead_pair_action(t, g1, g1, τ) + c2 * bead_pair_action(t, g2, g2, τ)) : bead_pair_action(t, g1, g2, τ)
                        end
                    else
                        rr, rr′, dd = link_geometry(
                            t, view(x, :, j, p), view(x, :, j′, p′), view(x, :, j, q), view(x, :, j′, q′), NoShift(), cell,
                        )
                        chin ? 0.5 * (c1 * pair_action(t, rr, rr, 0.0, τ, λ) + c2 * pair_action(t, rr′, rr′, 0.0, τ, λ)) : pair_action(t, rr, rr′, dd, τ, λ)
                    end
                end
                u == -Inf && return -Inf
                logw += u
            end
        end
    end
    if is_open_time(s)
        lt = endpoints_log_trial(s.time, x, n, cell)
        lt == -Inf && return -Inf
        logw += lt
    end
    logw += link_count(s) * τ * μ * n
    gap = worm_gap(s)
    if gap > 0
        logw += log(sector_weight) - 0.5 * dim * log(4π * λ * mbar * τ) - log(n * M * mbar)
    end
    return logw
end

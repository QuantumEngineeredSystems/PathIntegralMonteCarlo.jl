# Population annealing on a `Replicas` ensemble along a schedule of inverse temperatures at
# fixed bead count M (docs/derivations.md §25, §37; ADR 0090, ADR 0158). At each stage
# β_{k-1} -> β_k (τ_k = β_k / M) every replica is reweighted by the exact finite-M Boltzmann
# weight ratio (including the free-particle propagator normalisation (4πλτ)^(-d/2) per present
# link, the grand-canonical chemical potential Δ(βμ)N, the open-worm sector-constant scaling
# (τ_{k-1}/τ_k)^(d/2), and re-prepared per-τ pair tables where provided), resampled by
# systematic resampling, refreshed for (β_k, τ_k, U_k), and equilibrated with frozen move
# sizes. When worm moves (`OpenClose`) are present, the extended-space stage factor is
# converted to the physical Z-sector partition-function ratio via the telescoping Z-sector
# fraction ratio p_Z(k) / p_Z(k-1) measured over the frozen-step equilibration sweeps.
# On `KernelEx` the `Chains` batch stays on the device across all stages; only R scalars
# (log-weights, parent indices, and Z-sector counts for worm runs) cross between device and
# host per stage.

"""
    AnnealingResult

Result of [`anneal!`](@ref) along an inverse-temperature schedule `β₀, β₁, ..., β_K` at
fixed bead count `M`.

Fields:
- `schedule::Vector{Float64}`: inverse temperatures `[β₀, β₁, ..., β_K]` of length `K + 1`.
- `log_Z_ratio::Float64`: `Σ_{k=1}^K ln Q_k`, estimating `ln(Z_M(β_K) / Z_M(β₀))` in
  [`Canonical`](@ref) or `ln(Ξ_M(β_K, μ) / Ξ_M(β₀, μ))` in [`GrandCanonical`](@ref) at fixed `M`.
- `free_energy_diff::Float64`: `-log_Z_ratio`, estimating the dimensionless free-energy
  difference `Δ(βF) = β_K F_M(β_K) - β₀ F_M(β₀)` in [`Canonical`](@ref) or grand-potential
  difference `Δ(βΩ) = β_K Ω_M(β_K, μ) - β₀ Ω_M(β₀, μ)` in [`GrandCanonical`](@ref).
- `stage_log_Q::Vector{Float64}`: per-stage `ln Q_k` for `k = 1, ..., K`.
- `entropic_family_size::Vector{Float64}`: `ρ_s(k) = R exp(Σ_f (n_f/R) ln(n_f/R))` after
  resampling stage `k`, where `n_f` is the number of replicas descending from initial
  replica `f`. Lies in `[1, R]`; `R / ρ_s` is the entropic effective population size.
- `mean_square_family_size::Vector{Float64}`: `ρ_t(k) = R Σ_f (n_f/R)²` after resampling
  stage `k`. Lies in `[1, R]` with `ρ_s(k) ≤ ρ_t(k)`; `R / ρ_t` is the mean-square
  effective population size.
"""
struct AnnealingResult
    schedule::Vector{Float64}
    log_Z_ratio::Float64
    free_energy_diff::Float64
    stage_log_Q::Vector{Float64}
    entropic_family_size::Vector{Float64}
    mean_square_family_size::Vector{Float64}
end

# A `Chains` batch sharing the device arrays and streams of `b` at inverse temperature `β`,
# time step `τ`, and prepared interaction `interaction` (of the same concrete type).
function with_stage(b::Chains, β::Float64, τ::Float64, interaction)
    s = b.setup
    setup = (; s.dim, s.M, β, τ, s.cell, s.λ, s.potential, interaction, s.action, s.ensemble, s.time)
    return Chains(b.layout, setup, b.arrays, b.work, b.forces, b.cells, b.counters, b.key, b.shared, b.moves, b.observables)
end

with_temperature(b::Chains, β::Float64, τ::Float64) = with_stage(b, β, τ, b.setup.interaction)

# Exact finite-M importance log-weight ratio ln[W_ext(X; τ_new, U_new) / W_ext(X; τ_old, U_old)]
# for population annealing (docs/derivations.md §25, §37):
#   ln w = (β_new - β_old) μ N
#        + (d/2) (L_present + 1_{G}) ln(τ_old / τ_new)
#        + Σ_{present links} [ln ρ̃₀(·; τ_new) - ln ρ̃₀(·; τ_old)]
#        - [S_pot(X; τ_new) - S_pot(X; τ_old)]
#        + Σ_{pairs of present links} [u_pair(U_new; τ_new) - u_pair(U_old; τ_old)]
#        - Σ_j [w_force(j; τ_new) - w_force(j; τ_old)] Σ_p |F_{p,j}|²
# where L_present = N M - g is the number of present links and 1_{G} = 1 when a worm is open
# (carrying the τ^(-d/2) factor of the G-sector constant C(n) = w (4πλm̄τ)^(-d/2) / (n M m̄)).
# GPU-safe: zero allocations, scalar-only equality (`same_model`), no throw branches.
function pa_log_weight_ratio(s::System, τ_new::Float64, U_new)
    τ_old = s.τ
    same_τ = τ_new == τ_old
    same_U = same_model(s.interaction, U_new)
    same_τ && same_U && return 0.0
    n = nparticles(s)
    M = s.M
    logw = (M * (τ_new - τ_old)) * ensemble_μ(s.ensemble) * n
    if !same_τ
        links = present_links(s) + (worm_open(s) ? 1 : 0)
        logw += 0.5 * s.dim * links * log(τ_old / τ_new)
        for p in 1:n, j in 1:M
            link_present(s, p, j) || continue
            p′, j′ = successor(s, p, j)
            x = view(s.r, :, j, p)
            y = view(s.r, :, j′, p′)
            logw += torus_log_propagator(x, y, s.cell, s.λ, τ_new) - torus_log_propagator(x, y, s.cell, s.λ, τ_old)
        end
        if s.action isa Primitive || coupled_forces(s)
            logw -= (τ_new - τ_old) * cached_potential_sum(s)
        else
            for p in 1:n, j in 1:M
                bead_present(s, p, j) || continue
                logw += τ_old * s.pot[j, p] - τ_new * bead_potential_at(s.action, s, view(s.r, :, j, p), j, τ_new)
            end
        end
    end
    dv_self = interaction_self_energy(U_new) - interaction_self_energy(s.interaction)
    if dv_self != 0.0
        for p in 1:n, j in 1:M
            bead_present(s, p, j) || continue
            c_j, _ = action_slice_weights(s.action, j)
            logw -= τ_new * c_j * dv_self
        end
    end
    du_tail = τ_new * interaction_tail_energy(U_new) - τ_old * interaction_tail_energy(s.interaction)
    if du_tail != 0.0
        logw -= Float64(present_link_pairs(s)) * du_tail
    end
    if interacting(s.interaction)
        cached = pair_cached(s)
        U_old = s.interaction
        for j in 1:M, p in 1:(n - 1)
            link_present(s, p, j) || continue
            p′, j′ = successor(s, p, j)
            for q in (p + 1):n
                link_present(s, q, j) || continue
                q′, _ = successor(s, q, j)
                u_new, u_old = if is_anisotropic(U_old) && has_bead_terms(U_old)
                    g_new = bead_term_at(U_new, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
                    g′_new = bead_term_at(U_new, view(s.r, :, j′, p′), view(s.r, :, j′, q′), s.cell)
                    u_n = slice_bead_pair_action_at(s, U_new, g_new, g′_new, τ_new, j)
                    u_o = if cached
                        s.pairs[q, p, j]
                    elseif same_U
                        slice_bead_pair_action_at(s, U_old, g_new, g′_new, τ_old, j)
                    else
                        g_old = bead_term_at(U_old, view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
                        g′_old = bead_term_at(U_old, view(s.r, :, j′, p′), view(s.r, :, j′, q′), s.cell)
                        slice_bead_pair_action_at(s, U_old, g_old, g′_old, τ_old, j)
                    end
                    (u_n, u_o)
                else
                    link = link_geometry(
                        U_new,
                        view(s.r, :, j, p), view(s.r, :, j′, p′),
                        view(s.r, :, j, q), view(s.r, :, j′, q′),
                        NoShift(), s.cell,
                    )
                    u_n = slice_pair_action_at(s, U_new, link, τ_new, j)
                    u_o = cached ? s.pairs[q, p, j] : slice_pair_action_at(s, U_old, link, τ_old, j)
                    (u_n, u_o)
                end
                u_new == -Inf && return -Inf
                logw += u_new - u_old
            end
        end
    end
    if !same_τ && coupled_forces(s)
        for j in 1:M
            dw = force_weight_at(s.action, τ_new, s.λ, j) - force_weight(s, j)
            dw == 0.0 && continue
            logw -= dw * force_sum(s, j)
        end
    end
    return logw
end

# Log-sum-exp normalisation, systematic resampling with one uniform draw, and ancestral
# family-size diagnostics. Overwrites `logw` with shifted weights and writes `parents`.
function pa_resample_step!(
        logw::Vector{Float64}, parents::Vector{Int},
        ancestors::Vector{Int}, new_ancestors::Vector{Int}, counts::Vector{Int},
        rng::AbstractRNG,
    )
    R = length(logw)
    m = maximum(logw)
    isfinite(m) || error("all population annealing weights vanished (maximum log-weight is $m)")
    total = 0.0
    for c in 1:R
        w = exp(logw[c] - m)
        logw[c] = w
        total += w
    end
    log_Q = m + log(total / R)
    u = uniform(rng)
    inv_total = 1.0 / total
    cum = logw[1] * inv_total
    c = 1
    for i in 1:R
        threshold = (u + (i - 1)) / R
        while cum < threshold && c < R
            c += 1
            cum += logw[c] * inv_total
        end
        parents[i] = c
    end
    fill!(counts, 0)
    for i in 1:R
        f = ancestors[parents[i]]
        new_ancestors[i] = f
        counts[f] += 1
    end
    copyto!(ancestors, new_ancestors)
    inv_R = 1.0 / R
    sum_sq = 0.0
    neg_entropy = 0.0
    for f in 1:R
        nf = counts[f]
        nf == 0 && continue
        frac = nf * inv_R
        sum_sq += frac * frac
        neg_entropy += frac * log(frac)
    end
    rho_t = R * sum_sq
    rho_s = R * exp(neg_entropy)
    return log_Q, rho_s, rho_t
end

# Copy bead positions, permutation, particle count, and worm state of chain `src_c` from
# scratch buffers into chain `dst_c` of `b`, preserving `dst_c`'s observer stream state.
@inline function copy_chain_positions!(b::Chains, r_buf, next_buf, state_buf, dst_c::Int, src_c::Int)
    layout = b.layout
    dst_r = chain_view(layout, b.arrays.r, dst_c)
    src_r = chain_view(layout, r_buf, src_c)
    dst_next = chain_view(layout, b.arrays.next, dst_c)
    dst_prev = chain_view(layout, b.arrays.prev, dst_c)
    src_next = chain_view(layout, next_buf, src_c)
    dst_state = chain_view(layout, b.arrays.state, dst_c)
    src_state = chain_view(layout, state_buf, src_c)
    n = state_count(src_state)
    set_state_count!(dst_state, n)
    set_state_worm!(dst_state, state_head(src_state), state_slice(src_state), state_gap(src_state), state_limit(src_state))
    dim, M, cap = b.setup.dim, b.setup.M, size(dst_r, 3)
    # bounds: dst_r and src_r are dim × M × cap; dst_next, dst_prev, src_next have length cap; 0 <= n <= cap
    @inbounds for p in 1:n
        q = src_next[p]
        dst_next[p] = q
        dst_prev[q] = p
        for j in 1:M, d in 1:dim
            dst_r[d, j, p] = src_r[d, j, p]
        end
    end
    @inbounds for p in (n + 1):cap
        dst_next[p] = p
        dst_prev[p] = p
        for j in 1:M, d in 1:dim
            dst_r[d, j, p] = 0.0
        end
    end
    return nothing
end

# Copy buffered host configuration `(r_src, next_src, count, head, slice, gap, limit)` into `dst`
# and rebuild every cache for `dst`'s current `(β, τ, interaction)`.
function copy_pa_configuration!(
        dst::System, r_src::Array{Float64, 3}, next_src::Vector{Int}, cfg_state::NTuple{5, Int},
    )
    n, head, slice, gap, limit = cfg_state
    set_state_count!(dst.state, n)
    set_state_worm!(dst.state, head, slice, gap, limit)
    cap = capacity(dst)
    # bounds: dst.r and r_src are dim × M × cap; dst.next and next_src have length cap; 0 <= n <= cap
    @inbounds for p in 1:n
        dst.next[p] = next_src[p]
        for j in 1:dst.M, d in 1:dst.dim
            dst.r[d, j, p] = r_src[d, j, p]
        end
    end
    @inbounds for p in (n + 1):cap
        dst.next[p] = p
        for j in 1:dst.M, d in 1:dst.dim
            dst.r[d, j, p] = 0.0
        end
    end
    return refresh_caches!(dst)
end

function pa_log_weights!(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, logw::Vector{Float64}, b::Chains, τ_new::Float64, U_new)
    Threads.@threads for c in 1:nchains(b)
        logw[c] = pa_log_weight_ratio(chain(b, c), τ_new, U_new)
    end
    return logw
end
pa_log_weights!(ex::KernelEx, ::Vector{Float64}, ::Chains, ::Float64, ::Any) = throw(missing_extension(ex))

function pa_resample_chains!(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, b::Chains, r_buf, next_buf, state_buf, parents::Vector{Int})
    copyto!(r_buf, b.arrays.r)
    copyto!(next_buf, b.arrays.next)
    copyto!(state_buf, b.arrays.state)
    Threads.@threads for c in 1:nchains(b)
        copy_chain_positions!(b, r_buf, next_buf, state_buf, c, parents[c])
        refresh_caches!(chain(b, c))
    end
    return nothing
end
pa_resample_chains!(ex::KernelEx, ::Chains, ::Any, ::Any, ::Any, ::Vector{Int}) = throw(missing_extension(ex))

# Count how many chains of `b` are currently in Sector.Z (gap == 0).
function pa_z_count(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, b::Chains)
    z = 0
    for c in 1:nchains(b)
        z += Int(sector(chain(b, c)) == Sector.Z)
    end
    return z
end
pa_z_count(ex::KernelEx, ::Chains) = throw(missing_extension(ex))

# Sum `(z_count, total_count)` across all chains of a `SectorCounter` observable in `b` and reset it to zero.
function pa_read_and_reset_sector_counter!(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, b::Chains)
    sc = first(b.observables)
    z, total = 0, 0
    for c in 1:nchains(b)
        o = chain_observable(sc, b.layout, c)
        # bounds: o.counts has length 2
        @inbounds begin
            z += o.counts[1]
            total += o.counts[2]
            o.counts[1] = 0
            o.counts[2] = 0
        end
    end
    return z, total
end
pa_read_and_reset_sector_counter!(ex::KernelEx, ::Chains) = throw(missing_extension(ex))

# Pool the `OpenClose` sector weight across all replicas so every replica shares one frozen
# extended-ensemble weight w₀ during population annealing.
function pool_worm_weight(ocs)
    R = length(ocs)
    z_cycles = 0.0
    g_cycles = 0.0
    total_cycles = 0
    any_windows = false
    log_w_sum = 0.0
    for oc in ocs
        t = sector_tally(oc.ledger)
        z_cycles += t.z_cycles
        g_cycles += t.g_cycles
        total_cycles += t.cycles
        any_windows |= oc.ledger.state[LEDGER_WINDOWS] > 0
        log_w_sum += log(sector_weight(oc))
    end
    w0 = if total_cycles > 0 && z_cycles > 0.0 && g_cycles > 0.0
        clamp(G_TARGET / (1 - G_TARGET) * z_cycles / g_cycles, 1 / SECTOR_RANGE, SECTOR_RANGE)
    else
        exp(log_w_sum / R)
    end
    is_settled = !any_windows || total_cycles >= SECTOR_CYCLES
    return w0, is_settled
end

function unify_worm_weight!(moves_list::Vector{<:Tuple}; pool_ledger::Bool = true)
    ocs = [worm_move(m) for m in moves_list]
    if pool_ledger
        w0, is_settled = pool_worm_weight(ocs)
        for oc in ocs
            oc.weights[OC_WEIGHT] = w0
            oc.weights[OC_ESTIMATE] = w0
            oc.tuned[] = is_settled
        end
        return w0
    end
    w_first = sector_weight(first(ocs))
    if all(oc -> sector_weight(oc) == w_first, ocs)
        return w_first
    end
    w0 = exp(sum(oc -> log(sector_weight(oc)), ocs) / length(ocs))
    for oc in ocs
        oc.weights[OC_WEIGHT] = w0
        oc.weights[OC_ESTIMATE] = w0
    end
    return w0
end

function pa_unify_worm_weight!(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, b::Chains)
    R = nchains(b)
    ocs = [worm_move(chain_moves(b, c)) for c in 1:R]
    w0, is_settled = pool_worm_weight(ocs)
    for c in 1:R
        settle_all!(chain_moves(b, c))
        # keep pooled weight and pooled settled flag after settle_all!
        oc = ocs[c]
        oc.weights[OC_WEIGHT] = w0
        oc.weights[OC_ESTIMATE] = w0
        oc.tuned[] = is_settled
    end
    return w0
end
pa_unify_worm_weight!(ex::KernelEx, ::Chains) = throw(missing_extension(ex))

function pa_check_tuned_chains!(::KernelEx{HostLoop, <:ChainLayout, SingleDevice}, b::Chains)
    for c in 1:nchains(b)
        check_tuned_all(chain_moves(b, c))
    end
    return nothing
end
pa_check_tuned_chains!(ex::KernelEx, ::Chains) = throw(missing_extension(ex))

function prepare_anneal_tables(s::System, sched::Vector{Float64}, interaction::AbstractInteraction)
    U_type = typeof(s.interaction)
    cell = s.cell
    if !(interaction === s.interaction)
        U0 = prepare_interaction(interaction, s.dim, sched[1] / s.M, s.λ, cell)
        (U0 isa U_type && same_model(U0, s.interaction)) ||
            throw(ArgumentError("interaction prepared at schedule[1] = $(sched[1]) does not match the replicas' interaction"))
    end
    tables = Vector{U_type}(undef, length(sched))
    tables[1] = s.interaction
    for k in 2:length(sched)
        τ = sched[k] / s.M
        if isapprox(sched[k], sched[k - 1]; rtol = 1.0e-12)
            tables[k] = tables[k - 1]
        else
            Uk = prepare_interaction(interaction, s.dim, τ, s.λ, cell)
            Uk isa U_type ||
                throw(ArgumentError("interaction prepared at β = $(sched[k]) has type $(typeof(Uk)), expected $U_type"))
            tables[k] = Uk
        end
    end
    return tables
end

function check_anneal(
        r::Replicas, sched::Vector{Float64}, steps_per_stage::Int, thermalise_initial::Int,
        executor::AbstractExecutor, interaction::AbstractInteraction,
    )
    (executor isa SerialEx || executor isa ThreadedEx || executor isa KernelEx || executor isa CheckerboardEx) ||
        throw(unsupported_executor("Population annealing", executor))
    if executor isa KernelEx && !(executor.topology isa SingleDevice)
        throw(ArgumentError("population annealing requires a single-device KernelEx executor, got $(typeof(executor))"))
    end
    length(sched) >= 2 || throw(ArgumentError("schedule must contain at least two inverse temperatures, got $(length(sched))"))
    for β in sched
        0 < β < Inf || throw(ArgumentError("every inverse temperature in schedule must be positive and finite, got $β"))
    end
    steps_per_stage >= 0 || throw(ArgumentError("steps_per_stage must be non-negative, got $steps_per_stage"))
    thermalise_initial >= 0 || throw(ArgumentError("thermalise_initial must be non-negative, got $thermalise_initial"))
    s = first(r.systems)
    is_open_time(s) && throw(ArgumentError("population annealing is not supported on OpenTime systems"))
    isapprox(sched[1], s.β; rtol = 1.0e-12) ||
        throw(ArgumentError("schedule[1] = $(sched[1]) must match the replicas' current inverse temperature β = $(s.β)"))
    all(sys -> isapprox(sys.β, s.β; rtol = 1.0e-12), r.systems) ||
        throw(ArgumentError("all replicas must share the same inverse temperature"))
    if executor isa CheckerboardEx
        check_checkerboard(r, executor)
    end
    tables = prepare_anneal_tables(s, sched, interaction)
    cell = s.cell
    Lmin = min_periodic_length(cell)
    for k in eachindex(sched)
        β = sched[k]
        τ = β / s.M
        Uk = tables[k]
        (MAX_IMAGES * Lmin)^2 >= 4 * IMAGES_VANISH * s.λ * β ||
            throw(ArgumentError("the box side L = $Lmin is too small for β = $β in schedule: L must be at least $(sqrt(4 * IMAGES_VANISH * s.λ * β) / MAX_IMAGES)"))
        check_pair_box(Uk, cell, τ, s.λ)
        reach = potential_range(Uk)
        isfinite(reach) && 2 * reach >= Lmin &&
            throw(ArgumentError("the interaction range $reach must be below half the shortest box side, L/2 = $(Lmin / 2)"))
        check_action(s.action, s.potential, Uk, s.M, s.ensemble, s.time)
        if executor isa CheckerboardEx
            !is_anisotropic(Uk) || throw(ArgumentError("CheckerboardEx requires an isotropic interaction, got $(typeof(Uk))"))
            r_cut = pair_cutoff(Uk)
            isfinite(r_cut) || throw(ArgumentError("CheckerboardEx requires a finite-range interaction, got $(typeof(Uk))"))
            eff_cut = cb_effective_cutoff(s.action, Uk)
            σ = is_all_periodic(cell) ? 0.0 : cloud_size(s.potential, s.λ, β)
            checkerboard_axes(cell, capacity(s), eff_cut, σ, executor.ncells)
        end
    end
    check_thermalise(s, first(r.moves))
    thermalise_initial == 0 && check_measure(s, first(r.moves), ())
    if executor isa KernelEx
        check_batchable(r)
    end
    return tables
end

function anneal_chains_impl!(
        r::Replicas, sched::Vector{Float64}, tables::Vector, steps_per_stage::Int, thermalise_initial::Int,
        executor::SingleDeviceKernelEx, resample_rng::AbstractRNG, obs::Tuple,
    )
    R = length(r)
    nstages = length(sched) - 1
    M = first(r.systems).M
    worm = has_worm(first(r.moves))
    stage1_worm_shift = zeros(Float64, R)
    if thermalise_initial > 0
        foreach(resume_all!, r.moves)
    else
        foreach(check_tuned_all, r.moves)
        if worm
            initial_w = Float64[sector_weight(worm_move(m)) for m in r.moves]
            w0 = unify_worm_weight!(r.moves; pool_ledger = false)
            for c in 1:R
                if worm_open(r.systems[c]) && initial_w[c] != w0
                    stage1_worm_shift[c] = log(w0 / initial_w[c])
                end
            end
        end
    end
    b = to_device(executor, Chains(r, obs, executor))
    cumulative = cumulative_weights(b.moves)
    p_Z_prev = 1.0
    if worm
        if thermalise_initial > 0
            tune_steps = thermalise_initial ÷ 2
            eq_steps = thermalise_initial - tune_steps
            burn_steps = eq_steps ÷ 2
            obs_steps = eq_steps - burn_steps
            if tune_steps > 0
                sweep_chains!(executor, b, cumulative, tune_steps, typemax(Int), true, false)
            end
            pa_unify_worm_weight!(executor, b)
            pa_check_tuned_chains!(executor, b)
            if burn_steps > 0
                sweep_chains!(executor, b, cumulative, burn_steps, typemax(Int), false, false)
            end
            obs_every = max(1, obs_steps ÷ 20)
            sweep_chains!(executor, b, cumulative, obs_steps, obs_every, false, true)
            z_obs, n_obs = pa_read_and_reset_sector_counter!(executor, b)
            p_Z_prev = z_obs / n_obs
        else
            p_Z_prev = pa_z_count(executor, b) / R
        end
        p_Z_prev > 0.0 || error("no replica visited Sector.Z at the initial annealing stage; run thermalise_initial > 0 or include Sector.Z replicas")
    elseif thermalise_initial > 0
        sweep_chains!(executor, b, cumulative, thermalise_initial, typemax(Int), true, false)
    end
    r_buf = similar(b.arrays.r)
    next_buf = similar(b.arrays.next)
    state_buf = similar(b.arrays.state)
    logw = Vector{Float64}(undef, R)
    parents = Vector{Int}(undef, R)
    ancestors = collect(1:R)
    new_ancestors = Vector{Int}(undef, R)
    counts = zeros(Int, R)
    stage_log_Q = Vector{Float64}(undef, nstages)
    rho_s = Vector{Float64}(undef, nstages)
    rho_t = Vector{Float64}(undef, nstages)
    log_Z_ratio = 0.0
    for k in 1:nstages
        β_new = sched[k + 1]
        τ_new = β_new / M
        U_dev = tables[k + 1] === tables[k] ? b.setup.interaction : to_device(executor, tables[k + 1])
        pa_log_weights!(executor, logw, b, τ_new, U_dev)
        if k == 1 && worm && thermalise_initial == 0
            for c in 1:R
                logw[c] += stage1_worm_shift[c]
            end
        end
        log_Q_ext, rs, rt = pa_resample_step!(logw, parents, ancestors, new_ancestors, counts, resample_rng)
        rho_s[k] = rs
        rho_t[k] = rt
        b = with_stage(b, β_new, τ_new, U_dev)
        pa_resample_chains!(executor, b, r_buf, next_buf, state_buf, parents)
        if worm
            z_snap = pa_z_count(executor, b)
            if steps_per_stage > 0
                obs_every = max(1, steps_per_stage ÷ 20)
                sweep_chains!(executor, b, cumulative, steps_per_stage, obs_every, false, true)
                z_obs, n_obs = pa_read_and_reset_sector_counter!(executor, b)
                z_tot = z_snap + z_obs
                n_tot = R + n_obs
            else
                z_tot = z_snap
                n_tot = R
            end
            if z_tot > 0
                p_Z_k = z_tot / n_tot
            elseif k < nstages
                p_Z_k = p_Z_prev
            else
                error("no replica visited Sector.Z at the final annealing stage; adjust OpenClose sector_weight or increase steps_per_stage")
            end
            log_Q = log_Q_ext + log(p_Z_k) - log(p_Z_prev)
            p_Z_prev = p_Z_k
        else
            if steps_per_stage > 0
                sweep_chains!(executor, b, cumulative, steps_per_stage, typemax(Int), false, false)
            end
            log_Q = log_Q_ext
        end
        stage_log_Q[k] = log_Q
        log_Z_ratio += log_Q
    end
    h = to_host(executor, b)
    β_final = last(sched)
    τ_final = β_final / M
    U_final = last(tables)
    for c in 1:R
        s_new = with_stage(r.systems[c], β_final, τ_final, U_final)
        copy_system!(s_new, chain(h, c))
        r.systems[c] = s_new
        copy_moves!(r.moves[c], chain_moves(h, c))
        !worm && thermalise_initial > 0 && settle_all!(r.moves[c])
    end
    return AnnealingResult(sched, log_Z_ratio, -log_Z_ratio, stage_log_Q, rho_s, rho_t)
end

function anneal_chains!(
        r::Replicas, sched::Vector{Float64}, tables::Vector, steps_per_stage::Int, thermalise_initial::Int,
        executor::SingleDeviceKernelEx, resample_rng::AbstractRNG,
    )
    if has_worm(first(r.moves))
        return anneal_chains_impl!(r, sched, tables, steps_per_stage, thermalise_initial, executor, resample_rng, (SectorCounter(),))
    end
    return anneal_chains_impl!(r, sched, tables, steps_per_stage, thermalise_initial, executor, resample_rng, ())
end

count_z_sector(systems::Vector{<:System}) = count(sys -> sector(sys) == Sector.Z, systems)

function anneal_replicas!(
        r::Replicas, sched::Vector{Float64}, tables::Vector, steps_per_stage::Int, thermalise_initial::Int,
        executor::AbstractExecutor, resample_rng::AbstractRNG,
    )
    R = length(r)
    nstages = length(sched) - 1
    M = first(r.systems).M
    worm = has_worm(first(r.moves))
    p_Z_prev = 1.0
    stage1_worm_shift = zeros(Float64, R)
    if worm
        if thermalise_initial > 0
            tune_steps = thermalise_initial ÷ 2
            eq_steps = thermalise_initial - tune_steps
            burn_steps = eq_steps ÷ 2
            obs_steps = eq_steps - burn_steps
            if tune_steps > 0
                thermalise_replicas!(r, tune_steps, executor)
            end
            unify_worm_weight!(r.moves)
            foreach(check_tuned_all, r.moves)
            if burn_steps > 0
                measure_replicas!(r, (), burn_steps, typemax(Int), executor)
            end
            sc = SectorCounter()
            obs_every = max(1, obs_steps ÷ 20)
            measure_replicas!(r, (sc,), obs_steps, obs_every, executor)
            p_Z_prev = sc.counts[1] / sc.counts[2]
        else
            foreach(check_tuned_all, r.moves)
            initial_w = Float64[sector_weight(worm_move(m)) for m in r.moves]
            w0 = unify_worm_weight!(r.moves; pool_ledger = false)
            for c in 1:R
                if worm_open(r.systems[c]) && initial_w[c] != w0
                    stage1_worm_shift[c] = log(w0 / initial_w[c])
                end
            end
            p_Z_prev = count_z_sector(r.systems) / R
        end
        p_Z_prev > 0.0 || error("no replica visited Sector.Z at the initial annealing stage; run thermalise_initial > 0 or include Sector.Z replicas")
    elseif thermalise_initial > 0
        thermalise_replicas!(r, thermalise_initial, executor)
    end
    r_buf = [copy(sys.r) for sys in r.systems]
    next_buf = [copy(sys.next) for sys in r.systems]
    state_buf = Vector{NTuple{5, Int}}(undef, R)
    logw = Vector{Float64}(undef, R)
    parents = Vector{Int}(undef, R)
    ancestors = collect(1:R)
    new_ancestors = Vector{Int}(undef, R)
    counts = zeros(Int, R)
    stage_log_Q = Vector{Float64}(undef, nstages)
    rho_s = Vector{Float64}(undef, nstages)
    rho_t = Vector{Float64}(undef, nstages)
    log_Z_ratio = 0.0
    for k in 1:nstages
        β_new = sched[k + 1]
        τ_new = β_new / M
        U_new = tables[k + 1]
        foreach_replica(c -> (logw[c] = pa_log_weight_ratio(r.systems[c], τ_new, U_new)), executor, R)
        if k == 1 && worm && thermalise_initial == 0
            for c in 1:R
                logw[c] += stage1_worm_shift[c]
            end
        end
        log_Q_ext, rs, rt = pa_resample_step!(logw, parents, ancestors, new_ancestors, counts, resample_rng)
        rho_s[k] = rs
        rho_t[k] = rt
        for c in 1:R
            sys = r.systems[c]
            copyto!(r_buf[c], sys.r)
            copyto!(next_buf[c], sys.next)
            st = sys.state
            state_buf[c] = (state_count(st), state_head(st), state_slice(st), state_gap(st), state_limit(st))
        end
        foreach_replica(
            c -> begin
                s_new = with_stage(r.systems[c], β_new, τ_new, U_new)
                copy_pa_configuration!(s_new, r_buf[parents[c]], next_buf[parents[c]], state_buf[parents[c]])
                r.systems[c] = s_new
            end, executor, R,
        )
        if worm
            z_snap = count_z_sector(r.systems)
            if steps_per_stage > 0
                sc = SectorCounter()
                obs_every = max(1, steps_per_stage ÷ 20)
                measure_replicas!(r, (sc,), steps_per_stage, obs_every, executor)
                z_tot = z_snap + sc.counts[1]
                n_tot = R + sc.counts[2]
            else
                z_tot = z_snap
                n_tot = R
            end
            if z_tot > 0
                p_Z_k = z_tot / n_tot
            elseif k < nstages
                p_Z_k = p_Z_prev
            else
                error("no replica visited Sector.Z at the final annealing stage; adjust OpenClose sector_weight or increase steps_per_stage")
            end
            log_Q = log_Q_ext + log(p_Z_k) - log(p_Z_prev)
            p_Z_prev = p_Z_k
        else
            if steps_per_stage > 0
                measure_replicas!(r, (), steps_per_stage, typemax(Int), executor)
            end
            log_Q = log_Q_ext
        end
        stage_log_Q[k] = log_Q
        log_Z_ratio += log_Q
    end
    return AnnealingResult(sched, log_Z_ratio, -log_Z_ratio, stage_log_Q, rho_s, rho_t)
end

"""
    anneal!(r::Replicas, schedule; steps_per_stage, executor = KernelEx(HostLoop()), thermalise_initial = 0, interaction = first(r.systems).interaction) -> AnnealingResult

Run population annealing on the replicas `r` (in [`Canonical`](@ref) or [`GrandCanonical`](@ref),
with canonical or worm moves) along the inverse-temperature `schedule = [β₀, β₁, ..., β_K]` at
fixed bead count `M` (`τ_k = β_k / M`).

If `thermalise_initial > 0`, `r` is first thermalised at `β₀` with adaptive move-size tuning
(when [`OpenClose`](@ref) is present, the first half tunes move sizes and pools one common
sector weight `w₀` across all replicas, and the second half equilibrates at frozen `w₀` to
estimate the initial Z-sector fraction). At each stage `k = 1, ..., K`, every replica is
reweighted by the exact finite-`M` Boltzmann weight ratio `W_M(X; β_k) / W_M(X; β_{k-1})`
(including the free-particle propagator normalisation `(4πλτ)^(-d/2)` per present link, periodic
images, the chemical-potential factor `exp((β_k - β_{k-1}) μ N)` in [`GrandCanonical`](@ref),
and the `(τ_{k-1}/τ_k)^(d/2)` scaling of the open-worm sector constant in `Sector.G`), the
population is resampled with systematic resampling, caches are refreshed for `(β_k, τ_k, U_k)`,
and `steps_per_stage` equilibration sweeps are run with frozen move sizes. When worm moves are
present, each stage factor converts the extended-space ratio to the physical Z-sector ratio via
the Z-sector fraction `p_Z(k) / p_Z(k-1)` (docs/derivations.md §37), so `free_energy_diff`
estimates `Δ(βΩ) = β_K Ω_M(β_K, μ) - β₀ Ω_M(β₀, μ)` in [`GrandCanonical`](@ref) and `Δ(βF)` in
[`Canonical`](@ref). On completion, `r` is updated in place to the final inverse temperature
`β_K`, ready for [`measure!`](@ref).

For interactions whose prepared pair propagator is tabulated for a single `τ`
([`ContactInteraction`](@ref), [`PairPotentialInteraction`](@ref), or a [`ScaledInteraction`](@ref)
or [`InteractionSum`](@ref) containing one), pass the unprepared interaction via `interaction`
so that `anneal!` prepares the pair table at each `τ_k = β_k / M` before running.

With moves that leave every stage's distribution invariant and an initial population in
equilibrium at `β₀` (`thermalise_initial`), the product of the stage factors estimates
`Z(β_K)/Z(β₀)` (or `Ξ(β_K, μ)/Ξ(β₀, μ)`) without bias for any `steps_per_stage`. Its logarithm
`log_Z_ratio` is biased low at a finite population `count`, by about half the variance of
`log_Z_ratio`, so that `free_energy_diff` is biased high. Too few `steps_per_stage` leave the
resampled replicas correlated: the ancestral families shrink (`entropic_family_size`), the
variance grows and so does the bias, which the spread of independent runs does not reveal.

Returns an [`AnnealingResult`](@ref) containing `log_Z_ratio`, `free_energy_diff`,
per-stage `stage_log_Q`, and ancestral family-size diagnostics (`entropic_family_size`,
`mean_square_family_size`). Works with [`KernelEx`](@ref) (on `HostLoop()` or any
KernelAbstractions backend), [`CheckerboardEx`](@ref), [`SerialEx`](@ref) and [`ThreadedEx`](@ref).

Throws an `ArgumentError` if `schedule` has fewer than two entries, contains non-positive or
non-finite values, does not start at the replicas' current `β`, violates the box, action,
executor or interaction requirements at any `β_k`, or if `interaction` does not match the
replicas' interaction at `β₀`.
"""
function anneal!(
        r::Replicas, schedule::AbstractVector{<:Real};
        steps_per_stage::Integer,
        executor::AbstractExecutor = KernelEx(HostLoop()),
        thermalise_initial::Integer = 0,
        interaction::AbstractInteraction = first(r.systems).interaction,
    )
    sched = Float64[Float64(β) for β in schedule]
    steps = Int(steps_per_stage)
    init_steps = Int(thermalise_initial)
    tables = check_anneal(r, sched, steps, init_steps, executor, interaction)
    resample_rng = Xoshiro(rand(first(r.systems).rng, UInt64))
    if executor isa KernelEx
        return anneal_chains!(r, sched, tables, steps, init_steps, executor, resample_rng)
    end
    return anneal_replicas!(r, sched, tables, steps, init_steps, executor, resample_rng)
end

# Population annealing kernels: evaluate exact finite-M log-weights and gather resampled
# configurations with cache refresh on the device.
@kernel function pa_weights_kernel!(logw, b, τ_new::Float64, U_new)
    c = @index(Global, Linear)
    logw[c] = PathIntegralMonteCarlo.pa_log_weight_ratio(PathIntegralMonteCarlo.chain(b, c), τ_new, U_new)
end

@kernel function pa_resample_kernel!(b, r_buf, next_buf, state_buf, parents)
    c = @index(Global, Linear)
    PathIntegralMonteCarlo.copy_chain_positions!(b, r_buf, next_buf, state_buf, c, parents[c])
    PathIntegralMonteCarlo.refresh_caches!(PathIntegralMonteCarlo.chain(b, c))
end

function PathIntegralMonteCarlo.pa_log_weights!(
        executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice},
        logw::Vector{Float64}, b::Chains, τ_new::Float64, U_new,
    )
    backend = executor.backend
    n = PathIntegralMonteCarlo.nchains(b)
    logw_dev = similar(b.counters.rng, Float64)
    pa_weights_kernel!(backend)(logw_dev, PathIntegralMonteCarlo.without_observables(b), τ_new, U_new; ndrange = n)
    synchronize(backend)
    copyto!(logw, adapt(Array, logw_dev))
    return logw
end

function PathIntegralMonteCarlo.pa_resample_chains!(
        executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice},
        b::Chains, r_buf, next_buf, state_buf, parents::Vector{Int},
    )
    backend = executor.backend
    n = PathIntegralMonteCarlo.nchains(b)
    copyto!(r_buf, b.arrays.r)
    copyto!(next_buf, b.arrays.next)
    copyto!(state_buf, b.arrays.state)
    parents_dev = adapt(backend, parents)
    pa_resample_kernel!(backend)(PathIntegralMonteCarlo.without_observables(b), r_buf, next_buf, state_buf, parents_dev; ndrange = n)
    synchronize(backend)
    return nothing
end

function PathIntegralMonteCarlo.pa_z_count(executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains)
    synchronize(executor.backend)
    st_host = adapt(Array, b.arrays.state)
    z = 0
    for c in 1:PathIntegralMonteCarlo.nchains(b)
        v = PathIntegralMonteCarlo.chain_view(b.layout, st_host, c)
        z += Int(PathIntegralMonteCarlo.state_gap(v) == 0)
    end
    return z
end

function PathIntegralMonteCarlo.pa_read_and_reset_sector_counter!(
        executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains,
    )
    synchronize(executor.backend)
    sc = first(b.observables)
    counts_host = adapt(Array, sc.counts)
    z, total = 0, 0
    for c in 1:PathIntegralMonteCarlo.nchains(b)
        v = PathIntegralMonteCarlo.chain_view(b.layout, counts_host, c)
        # bounds: counts per chain has length 2
        @inbounds begin
            z += v[1]
            total += v[2]
        end
    end
    fill!(sc.counts, 0)
    return z, total
end

function PathIntegralMonteCarlo.pa_unify_worm_weight!(
        executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains,
    )
    synchronize(executor.backend)
    oc_dev = PathIntegralMonteCarlo.worm_move(b.moves)
    oc_host = adapt(Array, oc_dev)
    R = PathIntegralMonteCarlo.nchains(b)
    ocs = [PathIntegralMonteCarlo.chain_move(oc_host, b.layout, c) for c in 1:R]
    w0, is_settled = PathIntegralMonteCarlo.pool_worm_weight(ocs)
    for oc in ocs
        oc.weights[PathIntegralMonteCarlo.OC_WEIGHT] = w0
        oc.weights[PathIntegralMonteCarlo.OC_ESTIMATE] = w0
        oc.tuned[] = is_settled
    end
    copyto!(oc_dev.weights, oc_host.weights)
    copyto!(oc_dev.tuned, oc_host.tuned)
    return w0
end

function PathIntegralMonteCarlo.pa_check_tuned_chains!(
        executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains,
    )
    synchronize(executor.backend)
    oc_host = adapt(Array, PathIntegralMonteCarlo.worm_move(b.moves))
    for c in 1:PathIntegralMonteCarlo.nchains(b)
        PathIntegralMonteCarlo.check_tuned(PathIntegralMonteCarlo.chain_move(oc_host, b.layout, c))
    end
    return nothing
end

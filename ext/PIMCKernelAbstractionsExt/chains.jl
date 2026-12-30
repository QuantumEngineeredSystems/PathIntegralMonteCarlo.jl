# inlined, compiled once per (potential, interaction, action, moves) regardless of observables.
@kernel function move_kernel!(b, cumulative, steps::Int, tune::Bool)
    c = @index(Global, Linear)
    # bounds: launch_moves! sets ndrange = nchains(b) so c ∈ 1:nchains(b)
    @inbounds begin
        s = PathIntegralMonteCarlo.chain(b, c)
        moves = PathIntegralMonteCarlo.chain_moves(b, c)
    end
    PathIntegralMonteCarlo.sweep!(s, moves, cumulative, steps, (), typemax(Int), tune, PathIntegralMonteCarlo.Inlined())
end

# ---------------------------------------------------------------------------------------------

function launch_moves!(backend, b_state, cumulative, k::Int, tune::Bool, n::Int, ::Val{1})
    move_kernel!(backend)(b_state, cumulative, k, tune; ndrange = n)
    return nothing
end

function launch_moves!(backend, b_state, cumulative, k::Int, tune::Bool, n::Int, ::Val{W}) where {W}
    move_workgroup_kernel!(backend, W)(b_state, cumulative, k, tune, Val(W); ndrange = n * W)
    return nothing
end

# Observe kernel (one work-item per chain): evaluates the observable at position `p` across all chains, keeping
# register usage low and avoiding monolithic compilation of moves + all observables together.
@kernel function observe_kernel!(b, observable, p::Int)
    c = @index(Global, Linear)
    # bounds: launch_kernel_observables! sets ndrange = nchains(b) so c ∈ 1:nchains(b)
    @inbounds begin
        s = PathIntegralMonteCarlo.observing(PathIntegralMonteCarlo.chain(b, c))
        o = PathIntegralMonteCarlo.chain_observable(observable, b.layout, c)
    end
    PathIntegralMonteCarlo.observes(o, PathIntegralMonteCarlo.sector(s)) && PathIntegralMonteCarlo.sample!(o, s, p)
end

# The end of a sample time of every chain (`end_observation!`), after every observable of the sample.
@kernel function end_observation_kernel!(b)
    c = @index(Global, Linear)
    PathIntegralMonteCarlo.end_observation!(PathIntegralMonteCarlo.chain_view(b.layout, b.arrays.state, c))
end

# The observables of a batch at a sample time: those measured in a kernel by their kernels, and then the copies of
# the others (`ChainCopies`, `kernel_observable`) on the host, once the device has finished and the batch has been
# copied to the host. Each draws from the observer stream of its chain and position (`sample!`), so observing the
# copies after the kernels gives what observing the tuple in its order on `HostLoop` gives.
function launch_observables!(backend, b_state, observables::Tuple, n::Int, ::Val{W}) where {W}
    launch_kernel_observables!(backend, b_state, observables, n, Val(W), 1)
    finish_observation!(backend, b_state, observables, false)
    return nothing
end

# The copies of `observables` on the host (`refresh_cells` as in `observe_chain_copies!`), whose observer counters go
# back to the device with the integer state of the chains, and the end of the sample time of every chain.
function finish_observation!(backend, b_state, observables::Tuple, refresh_cells::Bool)
    if PathIntegralMonteCarlo.has_chain_copies(observables)
        synchronize(backend)
        h = adapt(Array, b_state)
        PathIntegralMonteCarlo.observe_chain_copies!(h, observables, refresh_cells)
        h.arrays.state === b_state.arrays.state || copyto!(b_state.arrays.state, h.arrays.state)
    end
    end_observation_kernel!(backend)(b_state; ndrange = PathIntegralMonteCarlo.nchains(b_state))
    return nothing
end

launch_kernel_observables!(backend, b_state, ::Tuple{}, ::Int, ::Val{1}, ::Int) = nothing
launch_kernel_observables!(backend, b_state, ::Tuple{}, ::Int, ::Val{W}, ::Int) where {W} = nothing
function launch_kernel_observables!(backend, b_state, observables::Tuple, n::Int, ::Val{1}, p::Int)
    observe_kernel!(backend)(b_state, first(observables), p; ndrange = n)
    return launch_kernel_observables!(backend, b_state, Base.tail(observables), n, Val(1), p + 1)
end
function launch_kernel_observables!(backend, b_state, observables::Tuple, n::Int, ::Val{W}, p::Int) where {W}
    launch_wg_observable!(backend, b_state, first(observables), n, Val(W), p)
    return launch_kernel_observables!(backend, b_state, Base.tail(observables), n, Val(W), p + 1)
end
launch_kernel_observables!(backend, b_state, observables::Tuple{PathIntegralMonteCarlo.ChainCopies, Vararg}, n::Int, ::Val{1}, p::Int) =
    launch_kernel_observables!(backend, b_state, Base.tail(observables), n, Val(1), p + 1)
launch_kernel_observables!(backend, b_state, observables::Tuple{PathIntegralMonteCarlo.ChainCopies, Vararg}, n::Int, ::Val{W}, p::Int) where {W} =
    launch_kernel_observables!(backend, b_state, Base.tail(observables), n, Val(W), p + 1)

# The batch goes to the device of the backend and comes back as host arrays.
PathIntegralMonteCarlo.to_device(executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains) = adapt(executor.backend, b)
PathIntegralMonteCarlo.to_host(::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains) = adapt(Array, b)
PathIntegralMonteCarlo.to_device(executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, U::PathIntegralMonteCarlo.AbstractInteraction) = adapt(executor.backend, U)

# Runs `steps` moves on `backend` for a single compile-time lane width `W`, so Julia compiles
# only the requested kernel width instead of all seven workgroup sizes at once.
function sweep_chains_val!(executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains, cumulative::Tuple, steps::Int, every::Int, tune::Bool, observe::Bool, ::Val{W}) where {W}
    backend = executor.backend
    n = PathIntegralMonteCarlo.nchains(b)
    b_state = PathIntegralMonteCarlo.without_observables(b)
    if !observe
        done = 0
        while done < steps
            k = min(LAUNCH_STEPS, steps - done)
            launch_moves!(backend, b_state, cumulative, k, tune, n, Val(W))
            done += k
        end
    else
        done = 0
        while done < steps
            next_stop = min(steps, done + every)
            rem = next_stop - done
            while rem > 0
                k = min(LAUNCH_STEPS, rem)
                launch_moves!(backend, b_state, cumulative, k, tune, n, Val(W))
                rem -= k
            end
            done = next_stop
            if done % every == 0
                launch_observables!(backend, b_state, b.observables, n, Val(W))
            end
        end
    end
    synchronize(backend)
    return nothing
end

# Runs `steps` moves on `backend`. During measurement (`observe = true`), launches move kernels
# between sample points and `observe_kernel!` per observable at each sample point `every, 2*every, ...`,
# producing the same Markov chain and sample points as `sweep!`.
function PathIntegralMonteCarlo.sweep_chains!(executor::KernelEx{<:Backend, <:ChainLayout, SingleDevice}, b::Chains, cumulative::Tuple, steps::Int, every::Int, tune::Bool, observe::Bool)
    W = executor.lanes_per_chain
    (W == 1 || W == 2 || W == 4 || W == 8 || W == 16 || W == 32 || W == 64) ||
        throw(ArgumentError("unsupported lanes_per_chain = $W; supported values are 1, 2, 4, 8, 16, 32, 64"))
    return sweep_chains_val!(executor, b, cumulative, steps, every, tune, observe, Val(W))
end

# Many independent chains of one setup, stored side by side. A chain is a `System` whose arrays
# are views into the batch's storage, its moves and observables are views into theirs, and
# `sweep!` runs on it unchanged: the physics has one implementation, and only the loop over
# chains differs between a CPU (a threaded loop, here) and a GPU (a kernel with one work-item
# per chain, in the KernelAbstractions extension). The executor `KernelEx` moves the replicas
# of a `Replicas` into a batch, runs it and moves them back. It depends on every earlier file.

"""
    ChainLayout

Where the chain index sits in the storage of a [`Chains`](@ref) batch: [`ChainLast`](@ref),
every chain one contiguous block, or [`ChainFirst`](@ref), neighbouring chains adjacent for
every entry. The physics reads a chain through views and does not see the layout.
"""
abstract type ChainLayout end

"""
    ChainLast()

Chain index slowest: each chain's arrays are one contiguous block, as those of a `System` of
its own. The layout for CPU threads, each of which runs a range of neighbouring chains; only
the chains at the ends of two ranges share cache lines.
"""
struct ChainLast <: ChainLayout end

"""
    ChainFirst()

Chain index fastest: the same entry of neighbouring chains is adjacent in memory, so GPU
work-items that read the same bead of their chains read one contiguous segment.
"""
struct ChainFirst <: ChainLayout end

"""
    batched(layout::ChainLayout, a, R::Int)

An array of `R` copies of the array `a`, one per chain, laid out by `layout`; a cell (a `Ref`) becomes a vector.
"""
batched(::ChainLast, a::AbstractArray{T, N}, R::Int) where {T, N} = repeat(a, ntuple(_ -> 1, Val(N))..., R)
batched(::ChainFirst, a::AbstractArray{T, N}, R::Int) where {T, N} = repeat(reshape(a, 1, size(a)...), R, ntuple(_ -> 1, Val(N))...)
batched(::ChainLayout, a::Ref, R::Int) = fill(a[], R)
batched(layout::ChainLayout, t::Tuple, R::Int) = map(a -> batched(layout, a, R), t)

"""
    chain_view(layout::ChainLayout, A::AbstractArray, c::Int)

The part of an array `A` batched by `batched(layout, a, R)` that belongs to chain `c`: a view of one copy.
"""
@inline chain_view(::ChainLast, A::AbstractArray{T, N}, c::Int) where {T, N} = view(A, ntuple(_ -> Colon(), Val(N - 1))..., c)
@inline chain_view(::ChainFirst, A::AbstractArray{T, N}, c::Int) where {T, N} = view(A, c, ntuple(_ -> Colon(), Val(N - 1))...)
@inline chain_view(layout::ChainLayout, t::Tuple, c::Int) = map(a -> chain_view(layout, a, c), t)

# The stream label of the choices of chain c when it does not share them: above every chain.
const OWN_CHOICES = UInt64(1) << 63

# The fields of a struct of arrays, as a tuple, to batch and to view them one by one.
fields(x) = ntuple(i -> getfield(x, i), Val(nfields(x)))

"""
    Chains

The storage of the replicas of a [`Replicas`](@ref) side by side, built and run by
[`KernelEx`](@ref): every array of a [`System`](@ref), its workspace, its moves and its
observables with a chain index, laid out by a [`ChainLayout`](@ref). [`chain`](@ref)`(b, c)` is
chain `c` as a `System` of views. Its random numbers come from Philox4x32-10 streams
([`PhiloxStream`](@ref)) labelled by the chain index, so a chain is the same on every device
and is resumed exactly from its stored counters.

The choices that do not depend on the configuration (which move, which window, which
particle) come with `shared_choices = true` from one stream that all chains follow, so they
take the same branches side by side. Each chain then mixes the same reversible kernels in the
same order, which leaves the equilibrium distribution of every chain stationary and the
chains independent given the choices (docs/derivations.md §24). With `false` every chain
draws them from a stream of its own.
"""
struct Chains{L <: ChainLayout, S <: NamedTuple, T <: NamedTuple, W <: Tuple, F <: Tuple, CL <: CellList, K <: NamedTuple, MV <: Tuple, OB <: Tuple}
    layout::L
    setup::S          # the scalar setup shared by every chain: dim, M, β, τ, cell, λ, models and seed
    arrays::T         # r, pot, radius, pairs, next, state of the System, with a chain index
    work::W           # the fields of the Workspace in their order, with a chain index
    forces::F         # the fields of the ForceCache in their order, with a chain index
    cells::CL         # the CellList, with a chain index on its arrays
    counters::K       # rng and choices: the block counters of the two streams of every chain
    key::UInt64
    shared::Bool
    moves::MV         # the moves, every mutable entry with a chain index
    observables::OB   # the observables, every accumulator with a chain index
end

abstract type DeviceTopology end

struct SingleDevice <: DeviceTopology end

struct MultiDevice{F, D} <: DeviceTopology
    activate::F
    devices::Vector{D}
end

"""
    KernelEx(backend = HostLoop(); layout = ChainFirst(), shared_choices = true, lanes_per_chain = 1)
    KernelEx(backend, activate, devices; layout = ChainFirst(), shared_choices = true, lanes_per_chain = 1)

The executor that runs the replicas of a [`Replicas`](@ref) side by side in the batch of a
[`Chains`](@ref): it moves the replicas into the batch, runs it, and moves the configurations
and tuned move sizes back, so that a later [`measure!`](@ref) or a run by another executor
continues from them. [`measure!`](@ref) measures replica i as chain i of the observables given, as for the other executors:
a batch starts from the blocking hierarchy of its chains and stores it back, so that a later call goes on with them.

`backend` is a KernelAbstractions backend (`CUDABackend()`, `ROCBackend()`, `oneAPIBackend()`,
`KernelAbstractions.CPU()`, with Adapt and KernelAbstractions loaded) or the default
[`HostLoop`](@ref), which runs the same batch on the threads of the host. Passing `activate`
(such as `CUDA.device!` or `AMDGPU.device!`) and a non-empty collection `devices` shards the
replicas evenly across those devices on separate tasks, calling `activate(d)` on each task
before launching its batch; each shard starts from, and stores back, the chains of its replicas.

`lanes_per_chain` sets how many work-items cooperate on each chain on a KernelAbstractions
backend (a power of two in `1..64`, default `1` for one work-item per chain). Values greater
than `1` launch one workgroup of `lanes_per_chain` lanes per chain, splitting the inner
particle and pair-action loops across lanes and reducing in workgroup local memory.

The replicas may hold a [`Canonical`](@ref) or [`GrandCanonical`](@ref) system and the canonical
and worm moves ([`Displace`](@ref), [`Reshape`](@ref), [`Permute`](@ref), [`OpenClose`](@ref),
[`AdvanceRecede`](@ref) and [`Swap`](@ref)); any other move throws an `ArgumentError`. Every
observable runs: one that declares [`kernel_observable`](@ref PathIntegralMonteCarlo.kernel_observable)
in the kernels, any other (an observable of your own with a method of `observe!`, [`Pressure`](@ref),
[`SpecificHeat`](@ref), a [`RegionDensityMatrix`](@ref) with [`Shell`](@ref) or [`OscillatorBasis`](@ref)
regions) from a copy per chain on the host, which on a device backend copies the whole batch to the
host at every sample time. The streams are [`PhiloxStream`](@ref)s, so the results agree with those of
the other executors within statistics, not to the bit, and are the same on every backend.
`layout` and `shared_choices` are as for [`Chains`](@ref).
"""
struct KernelEx{B, L <: ChainLayout, T <: DeviceTopology} <: AbstractExecutor
    backend::B
    layout::L
    shared_choices::Bool
    lanes_per_chain::Int
    topology::T
end
function check_lanes_per_chain(lanes_per_chain::Integer)
    W = Int(lanes_per_chain)
    (1 <= W <= 64 && ispow2(W)) || throw(ArgumentError("lanes_per_chain must be a power of two in 1..64, got $W"))
    return W
end
KernelEx(backend = HostLoop(); layout::ChainLayout = ChainFirst(), shared_choices::Bool = true, lanes_per_chain::Integer = 1) =
    KernelEx(backend, layout, shared_choices, check_lanes_per_chain(lanes_per_chain), SingleDevice())

function KernelEx(backend, activate::F, devices; layout::ChainLayout = ChainFirst(), shared_choices::Bool = true, lanes_per_chain::Integer = 1) where {F}
    devs = collect(devices)
    isempty(devs) && throw(ArgumentError("KernelEx needs at least one device"))
    return KernelEx(backend, layout, shared_choices, check_lanes_per_chain(lanes_per_chain), MultiDevice(activate, devs))
end

const SingleDeviceKernelEx{B, L <: ChainLayout} = KernelEx{B, L, SingleDevice}
const MultiDeviceKernelEx{B, L <: ChainLayout, F, D} = KernelEx{B, L, MultiDevice{F, D}}

"""The backend of a [`KernelEx`](@ref) that runs the batch on the threads of the host."""
struct HostLoop end

# The replicas are made on the host, one after the other.
foreach_replica(f::F, ::KernelEx, count::Int) where {F} = foreach_replica(f, SerialEx(), count)

missing_extension(::KernelEx) =
    ArgumentError("load Adapt and KernelAbstractions to use KernelEx with a device backend")

# A backend moves the batch to its device and back; the host loop keeps it where it is.
to_device(::SingleDeviceKernelEx{HostLoop}, b::Chains) = b
in_workgroup(::F, ::KernelEx{HostLoop}; lanes::Integer = 2) where {F} =
    throw(ArgumentError("HostLoop has no workgroups; in_workgroup needs a KernelAbstractions backend"))
to_host(::SingleDeviceKernelEx{HostLoop}, b::Chains) = b
to_device(::SingleDeviceKernelEx{HostLoop}, U::AbstractInteraction) = U
to_device(ex::MultiDeviceKernelEx, ::Any) =
    throw(unsupported_executor("Single-device batch transfer", ex))
to_host(ex::MultiDeviceKernelEx, ::Any) =
    throw(unsupported_executor("Single-device batch transfer", ex))
to_device(ex::KernelEx, ::Any) = throw(missing_extension(ex))
to_host(ex::KernelEx, ::Any) = throw(missing_extension(ex))

function check_kernel_time(s::System, executor::KernelEx)
    if is_open_time(s) && executor.lanes_per_chain > 1
        throw(ArgumentError("KernelEx with lanes_per_chain > 1 is not yet supported on OpenTime systems (see #322); use lanes_per_chain = 1"))
    end
    return nothing
end

# `observables[c]` is the tuple of observables of chain c, of one type for every chain: a batch measured in a kernel
# takes its setup from the first, a copy measured on the host is made from the one of its own chain.
function build_chains(
        systems::Vector{<:System}, moves::Vector{<:Tuple}, observables::AbstractVector{<:Tuple}, executor::KernelEx,
        β, τ, potential, interaction, action, ensemble, time;
        keep_pair_cache::Bool = true,
    )
    s = first(systems)
    check_kernel_time(s, executor)
    foreach(fit_cells!, systems)  # a batch cannot grow its cells, so it starts with room for the fullest replica
    R, layout, n = length(systems), executor.layout, capacity(s)
    setup = (; s.dim, s.M, β, τ, s.cell, s.λ, potential, interaction, action, ensemble, time)
    cached_pairs = keep_pair_cache && pair_cached(s)
    arrays = map(
        a -> batched(layout, a, R),
        (;
            r = zero(s.r), pot = zero(s.pot), radius = zero(s.radius),
            pairs = cached_pairs ? zero(s.pairs) : zeros(0, 0, 0),
            next = collect(1:n), prev = collect(1:n), state = zeros(Int, STATE_ENTRIES),
        ),
    )
    coupled = coupled_forces(s)
    work = map(a -> batched(layout, a, R), fields(Workspace(s.dim, s.M, n, cached_pairs, has_bead_terms(s.interaction), coupled)))
    forces = map(a -> batched(layout, a, R), fields(ForceCache(s.dim, s.M, n, coupled)))
    cells = batched(argmax(x -> length(x.cells.label), systems).cells, layout, R) # the slots of the fullest replica
    counters = (rng = zeros(UInt64, R), choices = zeros(UInt64, R))
    batched_moves = map(m -> batched(m, layout, R), first(moves))
    key = rand(s.rng, UInt64)
    b = Chains(
        layout, setup, arrays, work, forces, cells, counters, key, executor.shared_choices,
        batched_moves, batch_observables(observables, layout, batched_moves, moves),
    )
    for c in 1:R
        copy_system!(chain(b, c), systems[c])
        copyto!(chain(b, c).cells.paths, systems[c].cells.paths)
        copy_moves!(chain_moves(b, c), moves[c])
    end
    return b
end

# The batch of the replicas `r`, each chain starting from its replica's configuration, with
# empty observables like `observables`. The key of the streams is drawn from the generator of the
# first replica, so that a second call starts new streams.
function Chains(r::Replicas, observables::Tuple, executor::KernelEx)
    s = first(r.systems)
    return build_chains(
        r.systems, r.moves, fill(observables, length(r)), executor,
        s.β, s.τ, s.potential, s.interaction, s.action, s.ensemble, s.time,
    )
end

# The tuned size and the statistics of the move `src` in `dst`.
copy_moves!(::Tuple{}, ::Tuple{}) = nothing
function copy_moves!(dst::Tuple, src::Tuple)
    copy_move!(first(dst), first(src))
    return copy_moves!(Base.tail(dst), Base.tail(src))
end

function copy_move!(dst::Displace, src::Displace)
    dst.step[] = src.step[]
    copyto!(dst.stats.counts, src.stats.counts)
    return dst
end
function copy_move!(dst::MultiTryDisplace, src::MultiTryDisplace)
    dst.step[] = src.step[]
    copyto!(dst.stats.counts, src.stats.counts)
    return dst
end
copy_move!(dst::EventChainDisplace, src::EventChainDisplace) = (copyto!(dst.stats.counts, src.stats.counts); dst)
function copy_move!(dst::Reshape, src::Reshape)
    dst.slices[] = src.slices[]
    copyto!(dst.stats.counts, src.stats.counts)
    return dst
end
function copy_move!(dst::EndReshape, src::EndReshape)
    dst.slices[] = src.slices[]
    copyto!(dst.stats.counts, src.stats.counts)
    return dst
end
copy_move!(dst::Permute, src::Permute) = (copyto!(dst.stats.counts, src.stats.counts); dst)
copy_move!(dst::Wind, src::Wind) = (copyto!(dst.stats.counts, src.stats.counts); dst)
function copy_move!(dst::DelayedAcceptance, src::DelayedAcceptance)
    copy_move!(dst.move, src.move)
    copyto!(dst.stats.counts, src.stats.counts)
    copyto!(dst.stage1_stats.counts, src.stage1_stats.counts)
    copyto!(dst.stage2_stats.counts, src.stage2_stats.counts)
    return dst
end

copy_tail!(::AnalyticTail, ::AnalyticTail) = nothing
function copy_tail!(dst::AdaptiveTail, src::AdaptiveTail)
    copyto!(dst.counts, src.counts)
    copyto!(dst.cdf, src.cdf)
    copyto!(dst.logp, src.logp)
    return nothing
end
function copy_move!(dst::OpenClose, src::OpenClose)
    copyto!(dst.weights, src.weights)
    copyto!(dst.ledger.tallies, src.ledger.tallies)
    copyto!(dst.ledger.cycle, src.ledger.cycle)
    copyto!(dst.ledger.state, src.ledger.state)
    dst.tuned[] = src.tuned[]
    copyto!(dst.stats.counts, src.stats.counts)
    copy_tail!(dst.tail, src.tail)
    return dst
end
copy_move!(dst::AdvanceRecede, src::AdvanceRecede) = (copyto!(dst.stats.counts, src.stats.counts); dst)
copy_move!(dst::Swap, src::Swap) = (copyto!(dst.stats.counts, src.stats.counts); dst)

is_batchable_move(m) =
    m isa Displace || m isa MultiTryDisplace || m isa EventChainDisplace || m isa Reshape || m isa EndReshape ||
    m isa Permute || m isa Wind || m isa DelayedAcceptance || m isa OpenClose || m isa AdvanceRecede || m isa Swap

"""
    kernel_observable(o) -> Bool

Whether the observable `o` is measured inside the kernels of a batch ([`KernelEx`](@ref),
[`CheckerboardEx`](@ref)) on every backend; `false` unless the type of `o` declares it.

An observable for which it is `false` runs on every batch executor all the same: the batch holds one
copy of it per chain, made as [`Replicas`](@ref) makes its copies, and calls
[`observe!`](@ref PathIntegralMonteCarlo.observe!)`(copy, chain)` with the chain as a [`System`](@ref)
on the host. On [`HostLoop`](@ref) that happens inside the loop over chains and costs nothing extra.
On a device backend (any KernelAbstractions backend, `KernelAbstractions.CPU()` included) every
sample time then waits for the device and copies the whole batch to the host before calling
`observe!`: such an observable costs a transfer of the batch per sample. Among the package's
observables these are [`Pressure`](@ref), [`SpecificHeat`](@ref), [`BondOrientationalOrder`](@ref),
[`SteinhardtOrder`](@ref), [`RegionDensityMatrix`](@ref) with [`Shell`](@ref) or
[`OscillatorBasis`](@ref) regions, [`OperatorITCF`](@ref), [`FidelitySusceptibility`](@ref), and a
[`ParameterDerivative`](@ref) of one of them; every other observable of the package declares `true`.

Whichever path it takes, an observable draws its random numbers from the observer stream of its chain
and of its position in the tuple of observables, as on every executor (`observe!`), so the chains do
not depend on what is measured and the estimates are the same on every backend and those of
`SerialEx` on the same configurations. On a [`TemperingBatch`](@ref) the copy of a chain is made from
the observable of its temperature. The copies hand their samples back through their accumulators
([`BinningAccumulator`](@ref PathIntegralMonteCarlo.BinningAccumulator) and the others), so an
observable of the user's own keeps its samples in them.

A type that declares `kernel_observable(::MyObservable) = true` stores its samples with a chain index:
it provides methods of [`batched`](@ref PathIntegralMonteCarlo.batched)`(o, layout, R)` and
[`chain_observable`](@ref PathIntegralMonteCarlo.chain_observable)`(o, layout, c)`, which build its
accumulators with `batched(acc, layout, R)` and
[`chain_view`](@ref PathIntegralMonteCarlo.chain_view)`(acc, layout, c)` and its arrays with
`batched(layout, a, R)` and `chain_view(layout, a, c)`, an `Adapt.adapt_structure` method when it
holds arrays, and an `observe!` that runs in a kernel: no allocation, no exception and no global
state.
"""
kernel_observable(::Any) = false
kernel_observable(::ThermodynamicEnergy) = true
kernel_observable(::VirialEnergy) = true
kernel_observable(::CentroidVirialEnergy) = true
kernel_observable(::MixedEnergy) = true
kernel_observable(::PotentialEnergy) = true
kernel_observable(::Density) = true
kernel_observable(::PairDistance) = true
kernel_observable(::PairCorrelation) = true
kernel_observable(::PermutationCycles) = true
kernel_observable(::WindingNumber) = true
kernel_observable(::WindingSuperfluidFraction) = true
kernel_observable(::SuperfluidTensor) = true
kernel_observable(::LocalEnergyProfile) = true
kernel_observable(::LocalPressureProfile) = true
kernel_observable(::RotationalSuperfluidFraction) = true
kernel_observable(::ParticleNumber) = true
kernel_observable(::Compressibility) = true
kernel_observable(::CanonicalFreeEnergy) = true
kernel_observable(o::CanonicalProjection) = kernel_observable(o.observable)
kernel_observable(::CondensateFraction) = true
kernel_observable(::OneBodyDensityMatrix) = true
kernel_observable(::GreensFunction) = true
kernel_observable(::DensityITCF) = true
kernel_observable(::StructureFactor) = true
kernel_observable(::RegionDensityMatrix{<:Cells}) = true
kernel_observable(::FreeEnergyDerivative) = true
kernel_observable(o::ParameterDerivative) = kernel_observable(o.observable)

# An observable that is not measured in a kernel (`kernel_observable` false), held in a batch as one copy per chain:
# `copies[c]` is observed on `chain(b, c)` by the host, with the observer stream of its chain and position
# (`sample!`), as every observable is.
struct ChainCopies{O}
    copies::Vector{O}
end

# The observables at the positions of the tuples `observables[c]` (one per chain) as a batch holds them, position by
# position with the position a static parameter, so that each column has the concrete type of its observable.
batch_observables(observables::AbstractVector{T}, layout::ChainLayout, batched_moves::Tuple, moves::AbstractVector{<:Tuple}) where {T <: Tuple} =
    batch_columns(observables, layout, batched_moves, moves, Val(fieldcount(T)))
batch_columns(::AbstractVector{<:Tuple}, ::ChainLayout, ::Tuple, ::AbstractVector{<:Tuple}, ::Val{0}) = ()
batch_columns(observables::AbstractVector{<:Tuple}, layout::ChainLayout, batched_moves::Tuple, moves::AbstractVector{<:Tuple}, ::Val{N}) where {N} =
    (batch_columns(observables, layout, batched_moves, moves, Val(N - 1))..., batch_observable(column(observables, Val(N)), N, layout, batched_moves, moves))
column(observables::AbstractVector{<:Tuple}, ::Val{I}) where {I} = [t[I] for t in observables]

same_winding_profile(::GlobalWinding, ::GlobalWinding) = true
same_winding_profile(a::LocalWinding, b::LocalWinding) = a.nbins == b.nbins && a.cell == b.cell
same_winding_profile(::Any, ::Any) = false

same_batched_observable(::ThermodynamicEnergy, ::ThermodynamicEnergy) = true
same_batched_observable(::VirialEnergy, ::VirialEnergy) = true
same_batched_observable(::MixedEnergy, ::MixedEnergy) = true
same_batched_observable(::PotentialEnergy, ::PotentialEnergy) = true
same_batched_observable(a::CentroidVirialEnergy, b::CentroidVirialEnergy) =
    a.window == b.window && size(a.delta) == size(b.delta)
same_batched_observable(a::Density, b::Density) =
    a.nbins == b.nbins && a.cell == b.cell && a.M == b.M
same_batched_observable(a::PairDistance, b::PairDistance) =
    a.rmax == b.rmax && npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::PairCorrelation, b::PairCorrelation) =
    a.rmax == b.rmax && a.cell == b.cell && npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::PermutationCycles, b::PermutationCycles) =
    npoints(a.profile) == npoints(b.profile) && length(a.visited) == length(b.visited)
same_batched_observable(a::WindingNumber, b::WindingNumber) =
    a.wmax == b.wmax && a.axis == b.axis && length(a.total) == length(b.total)
same_batched_observable(a::WindingSuperfluidFraction, b::WindingSuperfluidFraction) =
    a.axis == b.axis && same_winding_profile(a.profile, b.profile) && length(a.total) == length(b.total)
same_batched_observable(a::SuperfluidTensor, b::SuperfluidTensor) =
    a.dim == b.dim && a.cell == b.cell && a.canonical == b.canonical
same_batched_observable(a::LocalEnergyProfile, b::LocalEnergyProfile) =
    a.nbins == b.nbins && a.dim == b.dim && a.cell == b.cell && a.M == b.M && a.span == b.span && size(a.bin) == size(b.bin)
same_batched_observable(a::LocalPressureProfile, b::LocalPressureProfile) =
    a.nbins == b.nbins && a.dim == b.dim && a.cell == b.cell && a.M == b.M && a.span == b.span && size(a.bin) == size(b.bin)
same_batched_observable(a::RotationalSuperfluidFraction, b::RotationalSuperfluidFraction) =
    a.rmax == b.rmax && npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::ParticleNumber, b::ParticleNumber) =
    npoints(a.profile) == npoints(b.profile)
same_batched_observable(::Compressibility, ::Compressibility) = true
same_batched_observable(a::CanonicalFreeEnergy, b::CanonicalFreeEnergy) =
    npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::CanonicalProjection, b::CanonicalProjection) =
    same_batched_observable(a.observable, b.observable) && npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::CondensateFraction, b::CondensateFraction) =
    size(a.ends.heads) == size(b.ends.heads)
same_batched_observable(a::OneBodyDensityMatrix, b::OneBodyDensityMatrix) =
    a.cell == b.cell && a.rmax == b.rmax &&
    npoints(a.profile) == npoints(b.profile) && size(a.ends.heads) == size(b.ends.heads)
same_batched_observable(a::GreensFunction, b::GreensFunction) =
    a.cell == b.cell && a.volume == b.volume && a.vectors == b.vectors &&
    a.row == b.row && a.multiplicity == b.multiplicity &&
    npoints(a.profile) == npoints(b.profile) && size(a.ends.heads) == size(b.ends.heads)
same_batched_observable(a::DensityITCF, b::DensityITCF) =
    a.M == b.M && a.cell == b.cell && a.vectors == b.vectors &&
    a.row == b.row && a.multiplicity == b.multiplicity && npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::StructureFactor, b::StructureFactor) =
    a.cell == b.cell && a.M == b.M && a.vectors == b.vectors &&
    a.row == b.row && a.multiplicity == b.multiplicity && a.partner == b.partner &&
    npoints(a.profile) == npoints(b.profile)
same_batched_observable(a::RegionDensityMatrix{<:Cells}, b::RegionDensityMatrix{<:Cells}) =
    a.cell == b.cell && a.regions == b.regions && a.scale == b.scale &&
    npoints(a.matrix) == npoints(b.matrix) && size(a.ends.heads) == size(b.ends.heads)
same_batched_observable(a::FreeEnergyDerivative, b::FreeEnergyDerivative) =
    a.parameter == b.parameter
same_batched_observable(a::ParameterDerivative, b::ParameterDerivative) =
    a.parameter == b.parameter && same_batched_observable(a.observable, b.observable)
same_batched_observable(::Any, ::Any) = true

function check_batched_observable_column(column::AbstractVector{O}) where {O}
    isempty(column) && return nothing
    o = first(column)
    kernel_observable(o) || return nothing
    for c in 2:length(column)
        same_batched_observable(o, column[c]) ||
            throw(ArgumentError("batched kernel observable $(nameof(O)) requires identical static parameters across all rungs"))
    end
    return nothing
end

function check_batched_observable_column(::AbstractVector{<:TimeSeries})
    throw(ArgumentError("TimeSeries is not supported on KernelEx, CheckerboardEx, or TemperingBatch; on Tempering use SerialEx or ThreadedEx with one TimeSeries per rung"))
end

check_batched_observables(observables::AbstractVector{T}) where {T <: Tuple} =
    check_batched_columns(observables, Val(fieldcount(T)))
check_batched_columns(::AbstractVector{<:Tuple}, ::Val{0}) = nothing
function check_batched_columns(observables::AbstractVector{<:Tuple}, ::Val{N}) where {N}
    check_batched_columns(observables, Val(N - 1))
    check_batched_observable_column(column(observables, Val(N)))
    return nothing
end

function batched_column(column::AbstractVector, layout::ChainLayout, R::Int, batched_moves::Tuple)
    check_batched_observable_column(column)
    return batched(first(column), layout, R, batched_moves)
end

function batched_column(column::AbstractVector{<:WindingNumber}, layout::ChainLayout, R::Int, ::Tuple)
    check_batched_observable_column(column)
    o = first(column)
    span = maximum(w -> length(w.work), column)
    return WindingNumber(
        o.wmax, o.axis, batched(o.profile, layout, R),
        batched(layout, zero(o.total), R),
        batched(layout, zeros(Float64, span), R),
        batched(layout, zeros(Float64, span), R),
        batched(o.acc, layout, R),
    )
end

# The observable at position `i`, of which chain c has `column[c]`: with a chain index when it is measured in a kernel,
# with the batched moves `batched_moves`, and as one copy per chain otherwise. A copy refers to the moves of its
# replica, which live on the host; a G-sector estimator reads the sector weight of its `OpenClose`, which `measure!`
# freezes, so that weight is the one of its chain throughout the measurement.
function batch_observable(column::AbstractVector, i::Int, layout::ChainLayout, batched_moves::Tuple, moves::AbstractVector{<:Tuple})
    o = first(column)
    kernel_observable(o) && return batched_column(column, layout, length(moves), batched_moves)
    copies = [fresh(column[c], moves[c]) for c in eachindex(moves)]
    return ChainCopies(copies)
end

@inline chain_observable(o::ChainCopies, ::ChainLayout, c::Int) = o.copies[c]

# The copies among `observables` observed on the chains of the host batch `h`, once the kernels of a device backend
# stopped at a sample time, each with the observer stream of its position; the observables measured in a kernel are
# not touched. `refresh_cells` rebuilds the cell list of each chain first, for an executor that does not keep it
# (`CheckerboardEx`).
function observe_chain_copies!(h::Chains, observables::Tuple, refresh_cells::Bool)
    for c in 1:nchains(h)
        s = chain(h, c)
        refresh_cells && cells_active(s) && refresh_bounds_and_cells!(s)
        observe_copies!(observables, observing(s), c, 1)
    end
    return nothing
end
observe_copies!(::Tuple{}, ::System, ::Int, ::Int) = nothing
function observe_copies!(observables::Tuple, s::System, c::Int, p::Int)
    observe_copy!(first(observables), s, c, p)
    return observe_copies!(Base.tail(observables), s, c, p + 1)
end
observe_copy!(::Any, ::System, ::Int, ::Int) = nothing
function observe_copy!(o::ChainCopies, s::System, c::Int, p::Int)
    x = o.copies[c]
    observes(x, sector(s)) && sample!(x, s, p)
    return nothing
end

# Whether a batch holds one of `observables` as copies, observed on the host.
has_chain_copies(observables::Tuple) = any(o -> o isa ChainCopies, observables)

# What a batch holds: canonical or grand-canonical systems and the built-in moves; every observable runs on it
# (`kernel_observable`).
function check_batchable(r::Replicas)
    all(is_batchable_move, first(r.moves)) ||
        throw(ArgumentError("a batch applies Displace, MultiTryDisplace, EventChainDisplace, Reshape, EndReshape, Permute, Wind, DelayedAcceptance, OpenClose, AdvanceRecede and Swap only"))
    return nothing
end

"""Number of chains in `b`."""
nchains(b::Chains) = length(b.counters.rng)

# The same batch with `observables = ()`: lets move and observe kernels compile independently
# without passing unrelated observable buffers in kernel arguments.
@inline without_observables(b::Chains) =
    Chains(b.layout, b.setup, b.arrays, b.work, b.forces, b.cells, b.counters, b.key, b.shared, b.moves, ())

# Per-rung storage for `Chains.setup` (docs/architecture/decisions/0156-general-coordinate-tempering-batch.md):
# - Shared values (all fields of `Replicas`, unchanged models of a β-only `TemperingBatch`, and
#   singleton types such as `NoPotential`, `Primitive`, `Canonical`) are stored directly.
# - Non-singleton `isbitstype` values (`Float64`, `HarmonicTrap`, `HarmonicInteraction`, `Chin`,
#   user `isbitstype` models) are held in `RungValues`, a flat vector of length `K`.
# - Array fields of non-isbits models (`ContactPropagator`, `PairPotentialPropagator`,
#   `OpticalLattice`, `StandingWaves`, `EwaldCoulomb`, `EwaldDipolar`, `GrandCanonical`,
#   `TabulatedPairPotential`) are stacked along the last axis in `RungArray`; when all `K` rungs
#   hold bit-identical arrays, only one slice is stored (`shared = true`), so views across rungs
#   are `===` and preserve the `same_potential`, `same_interaction`, and `ScaledInteraction` fast paths.
# - Composite non-isbits models are unpacked recursively into `RungStruct` and `RungTuple`, and
#   reconstructed on device without allocations or throw branches.
struct RungSlot{X}
    K::Int
    data::X
end

struct RungValues{V <: AbstractVector}
    values::V
end

struct RungArray{A <: AbstractArray}
    data::A
    shared::Bool
end

struct RungTuple{P <: Tuple}
    parts::P
end

struct RungStruct{F, P <: Tuple}
    build::F
    parts::P
end

# `build` of the entries of rung `k`. The call is written out for the length of `parts`, since a
# splatted call of more than 32 arguments is not resolved at compile time.
@generated function rung_build(build::F, parts::Tuple, k::Int) where {F}
    entries = [:(rung_at(parts[$i], k)) for i in 1:fieldcount(parts)]
    return quote
        $(Expr(:meta, :inline))
        build($(entries...))
    end
end

@inline rung_at(x, ::Int) = x
@inline function rung_at(rv::RungValues, k::Int)
    @inbounds return rv.values[k] # bounds: k = mod1(c, K) ∈ 1:K == length(rv.values)
end
@inline rung_at(ra::RungArray, k::Int) = chain_view(ChainLast(), ra.data, ra.shared ? 1 : k)
@inline rung_at(rt::RungTuple, k::Int) = rung_build(tuple, rt.parts, k)
@inline rung_at(rs::RungStruct, k::Int) = rung_build(rs.build, rs.parts, k)

@inline chain_entry(x, ::Int) = x
@inline function chain_entry(x::AbstractVector{Float64}, c::Int)
    @inbounds return x[c] # bounds: c ∈ 1:R == length(x)
end
@inline chain_entry(r::RungSlot, c::Int) = rung_at(r.data, mod1(c, r.K))

function same_array_bits(a::AbstractArray, b::AbstractArray)
    for i in eachindex(a, b)
        a[i] === b[i] || return false
    end
    return true
end

function pack_rung_array(xs::Vector{A}) where {E, N, A <: AbstractArray{E, N}}
    first_x = first(xs)
    sz = size(first_x)
    for k in 2:length(xs)
        size(xs[k]) == sz ||
            throw(ArgumentError("all rungs of a TemperingBatch must share the same array sizes: rung $k has size $(size(xs[k])), expected $sz"))
    end
    shared = all(k -> same_array_bits(xs[k], first_x), 2:length(xs))
    K = shared ? 1 : length(xs)
    data = Array{E, N + 1}(undef, sz..., K)
    for k in 1:K
        copyto!(chain_view(ChainLast(), data, k), xs[k])
    end
    return RungArray(data, shared)
end

tuple_column(xs::Vector{T}, ::Val{I}) where {T <: Tuple, I} = [x[I] for x in xs]
field_column(xs::Vector{T}, ::Val{I}) where {T, I} = [getfield(x, I) for x in xs]

@generated function pack_rung_tuple(xs::Vector{T}) where {T <: Tuple}
    isbitstype(T) && return sizeof(T) == 0 ? :(first(xs)) : :(RungValues(copy(xs)))
    parts = [:(pack_rungs(tuple_column(xs, Val($i)))) for i in 1:fieldcount(T)]
    return :(RungTuple(($(parts...),)))
end

@generated function pack_fields_or_values(build::F, xs::Vector{T}) where {F, T}
    isbitstype(T) && return sizeof(T) == 0 ? :(first(xs)) : :(RungValues(copy(xs)))
    parts = [:(pack_rungs(field_column(xs, Val($i)))) for i in 1:fieldcount(T)]
    return :(RungStruct(build, ($(parts...),)))
end

@generated function pack_rung_value(xs::Vector{T}) where {T}
    if isbitstype(T)
        return sizeof(T) == 0 ? :(first(xs)) : :(RungValues(copy(xs)))
    end
    return :(throw(ArgumentError(string("TemperingBatch cannot pack per-rung ", $(string(T)), " across chains"))))
end

@generated function pack_rung_slot(xs::Vector{T}) where {T}
    isbitstype(T) && sizeof(T) == 0 && return :(first(xs))
    return :(RungSlot(length(xs), pack_rungs(xs)))
end

reconstruct_grand_canonical(μ, capacity) = GrandCanonical(μ, capacity)
reconstruct_optical_lattice(depth, kx, ky, nbeams, paired, source) = OpticalLattice(depth, kx, ky, nbeams, paired, source)
reconstruct_standing_waves(amplitudes, wavevectors, source) = StandingWaves(amplitudes, wavevectors, source)
reconstruct_contact_propagator(grid, R, dRdσ, d2Rdσ2, dRdlna, d2Rdσdlna, virial_jump, source) =
    ContactPropagator(grid, R, dRdσ, d2Rdσ2, dRdlna, d2Rdσdlna, virial_jump, source)
reconstruct_pair_potential_propagator(
    dim, grid, rmax, action, derivative, second_derivative,
    taus, level_action, level_derivative, level_second_derivative,
    tail_energy, tail_virial, tail_volume, virial_jump, source,
) = PairPotentialPropagator(
    dim, grid, rmax, action, derivative, second_derivative,
    taus, level_action, level_derivative, level_second_derivative,
    tail_energy, tail_virial, tail_volume, virial_jump, source,
)
reconstruct_anisotropic_pair_propagator(
    dim, λ, core, rmax, rmax2, core2, taper,
    x1_min, inv_dx1, n1, x2_min, inv_dx2, n2,
    nx, ny, nz, taus, default_level, τ, σ,
    u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b, has_offdiag,
    tail_energy, tail_virial, tail_volume, virial_jump,
    bound_u0, bound_u2a, bound_u2b, source,
) = AnisotropicPairPropagator(
    dim, λ, core, rmax, rmax2, core2, taper,
    x1_min, inv_dx1, n1, x2_min, inv_dx2, n2,
    nx, ny, nz, taus, default_level, τ, σ,
    u0, du0, d2u0, u2a, du2a, d2u2a, u2b, du2b, d2u2b, has_offdiag,
    tail_energy, tail_virial, tail_volume, virial_jump,
    bound_u0, bound_u2a, bound_u2b, source,
)
reconstruct_tabulated_pair_potential(r, a, b, c, d, rmin, rmax, inv_dr, core, source) =
    TabulatedPairPotential(r, a, b, c, d, rmin, rmax, inv_dr, core, source)
reconstruct_primitive_pair_interaction(V, rmax, cutoff, v_rmax, dv_rmax, tail_energy, tail_virial, tail_volume, tail_dim) =
    PrimitivePairInteraction(V, rmax, cutoff, v_rmax, dv_rmax, tail_energy, tail_virial, tail_volume, tail_dim)
reconstruct_breakup_short_range_potential(g, rcut, poly, source) =
    BreakupShortRangePotential(g, rcut, poly, source)
reconstruct_ewald_coulomb(g, L, open_axis, α, rcut, rcut2, nmax, bg, v_self, kx, ky, kz, wk, poly, breakup, grid_source, source) =
    EwaldCoulomb(g, L, open_axis, α, rcut, rcut2, nmax, bg, v_self, kx, ky, kz, wk, poly, breakup, grid_source, source)
reconstruct_ewald_dipolar(D, nx, ny, nz, rcore, rcore2, L, open_axis, α, rcut, rcut2, nmax, surface, v_self, kx, ky, kz, wk, poly, breakup, grid_source, source) =
    EwaldDipolar(D, nx, ny, nz, rcore, rcore2, L, open_axis, α, rcut, rcut2, nmax, surface, v_self, kx, ky, kz, wk, poly, breakup, grid_source, source)
reconstruct_scaled_interaction(interaction, scale) = ScaledInteraction(Unchecked(), interaction, scale)
reconstruct_interaction_sum(terms) = InteractionSum(Unchecked(), terms)

pack_rungs(xs::Vector{A}) where {E, N, A <: AbstractArray{E, N}} = pack_rung_array(xs)
pack_rungs(xs::Vector{T}) where {T <: Tuple} = pack_rung_tuple(xs)
pack_rungs(xs::Vector{T}) where {T <: GrandCanonical} = pack_fields_or_values(reconstruct_grand_canonical, xs)
pack_rungs(xs::Vector{T}) where {T <: OpticalLattice} = pack_fields_or_values(reconstruct_optical_lattice, xs)
pack_rungs(xs::Vector{T}) where {T <: StandingWaves} = pack_fields_or_values(reconstruct_standing_waves, xs)
pack_rungs(xs::Vector{T}) where {T <: ContactPropagator} = pack_fields_or_values(reconstruct_contact_propagator, xs)
pack_rungs(xs::Vector{T}) where {T <: PairPotentialPropagator} = pack_fields_or_values(reconstruct_pair_potential_propagator, xs)
pack_rungs(xs::Vector{T}) where {T <: AnisotropicPairPropagator} = pack_fields_or_values(reconstruct_anisotropic_pair_propagator, xs)
pack_rungs(xs::Vector{T}) where {T <: TabulatedPairPotential} = pack_fields_or_values(reconstruct_tabulated_pair_potential, xs)
pack_rungs(xs::Vector{T}) where {T <: PrimitivePairInteraction} = pack_fields_or_values(reconstruct_primitive_pair_interaction, xs)
pack_rungs(xs::Vector{T}) where {T <: BreakupShortRangePotential} = pack_fields_or_values(reconstruct_breakup_short_range_potential, xs)
pack_rungs(xs::Vector{T}) where {T <: EwaldCoulomb} = pack_fields_or_values(reconstruct_ewald_coulomb, xs)
pack_rungs(xs::Vector{T}) where {T <: EwaldDipolar} = pack_fields_or_values(reconstruct_ewald_dipolar, xs)
pack_rungs(xs::Vector{T}) where {T <: ScaledInteraction} = pack_fields_or_values(reconstruct_scaled_interaction, xs)
pack_rungs(xs::Vector{T}) where {T <: InteractionSum} = pack_fields_or_values(reconstruct_interaction_sum, xs)
pack_rungs(xs::Vector{T}) where {T} = pack_rung_value(xs)

"""
    chain(b::Chains, c) -> System

Chain `c` of `b` as a [`System`](@ref) whose arrays are views into the storage of `b`: every
move and observable applies to it, and what it changes is changed in `b`.
"""
@inline function chain(b::Chains, c::Int)
    (; layout, setup, arrays) = b
    v = a -> chain_view(layout, a, c)
    work = Workspace(map(v, b.work)...)
    force_cache = ForceCache(map(v, b.forces)...)
    cells = chain_view(b.cells, layout, c)
    rng = PhiloxStream(b.key, UInt64(c), v(b.counters.rng))
    choices = PhiloxStream(b.key, b.shared ? UInt64(0) : OWN_CHOICES | UInt64(c), v(b.counters.choices))
    return System(
        setup.dim, setup.M, chain_entry(setup.β, c), chain_entry(setup.τ, c), setup.cell, setup.λ,
        chain_entry(setup.potential, c), chain_entry(setup.interaction, c),
        chain_entry(setup.action, c), chain_entry(setup.ensemble, c), chain_entry(setup.time, c),
        v(arrays.r), v(arrays.pot), v(arrays.radius), v(arrays.pairs), v(arrays.next), v(arrays.prev), v(arrays.state),
        (UInt64(0), UInt64(0)), rng, choices, NoProbe(), work, force_cache, cells,
    )
end

"""The moves of chain `c` of `b`, as a tuple that `sweep!` applies to `chain(b, c)`."""
@inline chain_moves(b::Chains, c::Int) = map(m -> chain_move(m, b.layout, c), b.moves)

"""The observables of chain `c` of `b`, as a tuple that `sweep!` fills from `chain(b, c)`."""
@inline chain_observables(b::Chains, c::Int) = map(o -> chain_observable(o, b.layout, c), b.observables)

# A move, cell list or observable with one copy of its mutable state per chain (`batched`),
# and the copy of chain c (`chain_view`, `chain_move`, `chain_observable`).

function batched(cl::CellList, layout::ChainLayout, R::Int)
    return CellList(
        cl.ncells, cl.inv_cell, cl.half,
        batched(layout, zero(cl.occupancy), R),
        batched(layout, zero(cl.label), R),
        batched(layout, zero(cl.centre), R),
        batched(layout, zero(cl.radius), R),
        batched(layout, zero(cl.cell_radius), R),
        batched(layout, zero(cl.cell), R),
        batched(layout, zero(cl.slot), R),
        batched(layout, cl.max_radius, R),
        batched(layout, cl.spilled, R), batched(layout, cl.freed, R), cl.pinned, batched(layout, zero(cl.paths), R), cl.path,
    )
end
@inline function chain_view(cl::CellList, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return CellList(
        cl.ncells, cl.inv_cell, cl.half,
        v(cl.occupancy), v(cl.label), v(cl.centre), v(cl.radius), v(cl.cell_radius), v(cl.cell), v(cl.slot),
        v(cl.max_radius), v(cl.spilled), v(cl.freed), cl.pinned, v(cl.paths), cl.path,
    )
end

batched(c::MoveStats, layout::ChainLayout, R::Int) = MoveStats(batched(layout, zero(c.counts), R))
@inline chain_view(c::MoveStats, layout::ChainLayout, i::Int) = MoveStats(chain_view(layout, c.counts, i))

batched(m::Displace, layout::ChainLayout, R::Int) = Displace(fill(m.step[], R), m.weight, batched(m.stats, layout, R))
@inline chain_move(m::Displace, layout::ChainLayout, c::Int) =
    Displace(chain_view(layout, m.step, c), m.weight, chain_view(m.stats, layout, c))

batched(m::MultiTryDisplace, layout::ChainLayout, R::Int) =
    MultiTryDisplace(fill(m.step[], R), m.trials, m.weight, batched(m.stats, layout, R))
@inline chain_move(m::MultiTryDisplace, layout::ChainLayout, c::Int) =
    MultiTryDisplace(chain_view(layout, m.step, c), m.trials, m.weight, chain_view(m.stats, layout, c))

batched(m::EventChainDisplace, layout::ChainLayout, R::Int) =
    EventChainDisplace(m.chain_length, m.weight, batched(m.stats, layout, R))
@inline chain_move(m::EventChainDisplace, layout::ChainLayout, c::Int) =
    EventChainDisplace(m.chain_length, m.weight, chain_view(m.stats, layout, c))

batched(m::Reshape, layout::ChainLayout, R::Int) =
    Reshape(fill(m.slices[], R), m.weight, m.target_low, m.target_high, m.scale, batched(m.stats, layout, R))
@inline chain_move(m::Reshape, layout::ChainLayout, c::Int) =
    Reshape(chain_view(layout, m.slices, c), m.weight, m.target_low, m.target_high, m.scale, chain_view(m.stats, layout, c))

batched(m::EndReshape, layout::ChainLayout, R::Int) =
    EndReshape(fill(m.slices[], R), m.weight, m.target_low, m.target_high, m.scale, batched(m.stats, layout, R))
@inline chain_move(m::EndReshape, layout::ChainLayout, c::Int) =
    EndReshape(chain_view(layout, m.slices, c), m.weight, m.target_low, m.target_high, m.scale, chain_view(m.stats, layout, c))

batched(m::Permute, layout::ChainLayout, R::Int) = Permute(m.slices, m.weight, m.cutoff, batched(m.stats, layout, R))
@inline chain_move(m::Permute, layout::ChainLayout, c::Int) = Permute(m.slices, m.weight, m.cutoff, chain_view(m.stats, layout, c))

batched(m::Wind, layout::ChainLayout, R::Int) = Wind(m.weight, batched(m.stats, layout, R))
@inline chain_move(m::Wind, layout::ChainLayout, c::Int) = Wind(m.weight, chain_view(m.stats, layout, c))

batched(m::DelayedAcceptance, layout::ChainLayout, R::Int) = DelayedAcceptance(
    batched(m.move, layout, R), m.screen, m.weight,
    batched(m.stats, layout, R), batched(m.stage1_stats, layout, R), batched(m.stage2_stats, layout, R),
)
@inline chain_move(m::DelayedAcceptance, layout::ChainLayout, c::Int) = DelayedAcceptance(
    chain_move(m.move, layout, c), m.screen, m.weight,
    chain_view(m.stats, layout, c), chain_view(m.stage1_stats, layout, c), chain_view(m.stage2_stats, layout, c),
)

function batched(l::SectorLedger, layout::ChainLayout, R::Int)
    return SectorLedger(
        batched(layout, copy(l.tallies), R),
        batched(layout, copy(l.cycle), R),
        batched(layout, copy(l.state), R),
    )
end
@inline function chain_view(l::SectorLedger, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return SectorLedger(v(l.tallies), v(l.cycle), v(l.state))
end

batched(t::AnalyticTail, ::ChainLayout, ::Int) = t
@inline chain_view(t::AnalyticTail, ::ChainLayout, ::Int) = t

function batched(t::AdaptiveTail, layout::ChainLayout, R::Int)
    return AdaptiveTail(
        t.dim, t.nbins, t.floor, t.smoothing,
        batched(layout, copy(t.counts), R),
        batched(layout, copy(t.cdf), R),
        batched(layout, copy(t.logp), R),
    )
end
@inline function chain_view(t::AdaptiveTail, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return AdaptiveTail(t.dim, t.nbins, t.floor, t.smoothing, v(t.counts), v(t.cdf), v(t.logp))
end

function batched(m::OpenClose, layout::ChainLayout, R::Int)
    return OpenClose(
        m.slices, batched(layout, copy(m.weights), R), batched(m.ledger, layout, R),
        fill(m.tuned[], R), m.weight, batched(m.stats, layout, R), batched(m.tail, layout, R),
    )
end
@inline function chain_move(m::OpenClose, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return OpenClose(
        m.slices, v(m.weights), chain_view(m.ledger, layout, c), v(m.tuned), m.weight,
        chain_view(m.stats, layout, c), chain_view(m.tail, layout, c),
    )
end

batched(m::AdvanceRecede, layout::ChainLayout, R::Int) = AdvanceRecede(m.slices, m.weight, batched(m.stats, layout, R))
@inline chain_move(m::AdvanceRecede, layout::ChainLayout, c::Int) = AdvanceRecede(m.slices, m.weight, chain_view(m.stats, layout, c))

batched(m::Swap, layout::ChainLayout, R::Int) = Swap(m.slices, m.weight, m.cutoff, batched(m.stats, layout, R))
@inline chain_move(m::Swap, layout::ChainLayout, c::Int) = Swap(m.slices, m.weight, m.cutoff, chain_view(m.stats, layout, c))

"""
    batched(acc, layout::ChainLayout, R::Int)
    chain_view(acc, layout::ChainLayout, c::Int)

A [`BinningAccumulator`](@ref PathIntegralMonteCarlo.BinningAccumulator),
[`RatioAccumulator`](@ref PathIntegralMonteCarlo.RatioAccumulator) or
[`HistogramAccumulator`](@ref PathIntegralMonteCarlo.HistogramAccumulator) `acc` held for `R` chains laid out by
`layout`, each starting empty with the levels of `acc`, and the accumulator of chain `c` in it, of the same type with
views into the batched storage: what a [`batched`](@ref PathIntegralMonteCarlo.batched) and a
[`chain_observable`](@ref PathIntegralMonteCarlo.chain_observable) method of an observable build its accumulators with.
"""
function batched(acc::BinningAccumulator, layout::ChainLayout, R::Int)
    levels = zero(acc.deviations)
    return BinningAccumulator(
        batched(layout, levels, R), batched(layout, levels, R), batched(layout, zero(acc.counts), R),
        batched(layout, levels, R), batched(layout, zero(acc.sums), R), batched(layout, zero(acc.first_blocks), R), batched(layout, similar(acc.chains, 0), R),
        batched(layout, fill!(similar(acc.streams, STREAM_WORDS), 0), R),
    )
end
@inline function chain_view(acc::BinningAccumulator, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return BinningAccumulator(v(acc.deviations), v(acc.squares), v(acc.counts), v(acc.pending), v(acc.sums), v(acc.first_blocks), v(acc.chains), v(acc.streams))
end

function batched(acc::RatioAccumulator, layout::ChainLayout, R::Int)
    return RatioAccumulator(batched(acc.numerator, layout, R), batched(acc.denominator, layout, R), batched(acc.sum, layout, R))
end
@inline function chain_view(acc::RatioAccumulator, layout::ChainLayout, c::Int)
    return RatioAccumulator(chain_view(acc.numerator, layout, c), chain_view(acc.denominator, layout, c), chain_view(acc.sum, layout, c))
end

function batched(acc::HistogramAccumulator, layout::ChainLayout, R::Int)
    return HistogramAccumulator(
        batched(layout, zero(acc.numerators), R),
        batched(layout, zero(acc.denominators), R),
        batched(layout, histogram_state(npoints(acc), acc.state[HIST_N1], acc.state[HIST_N2]), R),
        batched(layout, similar(acc.chains, 0), R),
        batched(layout, fill!(similar(acc.streams, STREAM_WORDS), 0), R),
        ntuple(q -> batched(acc.projections[q], layout, R), Val(NPROJECTIONS)),
    )
end
@inline function chain_view(acc::HistogramAccumulator, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return HistogramAccumulator(
        v(acc.numerators), v(acc.denominators), v(acc.state), v(acc.chains), v(acc.streams),
        ntuple(q -> chain_view(acc.projections[q], layout, c), Val(NPROJECTIONS)),
    )
end

batched(p::GlobalWinding, ::ChainLayout, ::Int) = p
@inline chain_view(p::GlobalWinding, ::ChainLayout, ::Int) = p

function batched(p::LocalWinding, layout::ChainLayout, R::Int)
    return LocalWinding(
        p.nbins, p.cell, batched(p.profile, layout, R),
        batched(layout, zero(p.mean), R), batched(layout, zero(p.first), R),
        batched(layout, zero(p.spread), R), batched(layout, zero(p.bin), R),
    )
end
@inline function chain_view(p::LocalWinding, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return LocalWinding(p.nbins, p.cell, chain_view(p.profile, layout, c), v(p.mean), v(p.first), v(p.spread), v(p.bin))
end

"""
    batched(o, layout::ChainLayout, R::Int)

The observable `o` as a batch of `R` chains holds it when it declares
[`kernel_observable`](@ref PathIntegralMonteCarlo.kernel_observable): of the same type, with every
accumulator and buffer held for `R` chains and laid out by `layout` (an array `a` as
`batched(layout, a, R)`, a [`BinningAccumulator`](@ref PathIntegralMonteCarlo.BinningAccumulator) as
`batched(acc, layout, R)`), and its setup data shared. An observable that refers to the
[`OpenClose`](@ref) of its moves adds a method `batched(o, layout, R, moves)` with the batched moves.
"""
batched(o::ThermodynamicEnergy, layout::ChainLayout, R::Int) = ThermodynamicEnergy(batched(o.acc, layout, R))

"""
    chain_observable(o, layout::ChainLayout, c::Int)

The part of chain `c` of the batched observable `o` ([`batched`](@ref PathIntegralMonteCarlo.batched)):
the same type with views of its accumulators and buffers into the storage of the batch, which
[`observe!`](@ref PathIntegralMonteCarlo.observe!) fills from [`chain`](@ref PathIntegralMonteCarlo.chain)`(b, c)`.
"""
@inline chain_observable(o::ThermodynamicEnergy, layout::ChainLayout, c::Int) = ThermodynamicEnergy(chain_view(o.acc, layout, c))

batched(o::VirialEnergy, layout::ChainLayout, R::Int) = VirialEnergy(batched(o.acc, layout, R))
@inline chain_observable(o::VirialEnergy, layout::ChainLayout, c::Int) = VirialEnergy(chain_view(o.acc, layout, c))

batched(o::MixedEnergy, layout::ChainLayout, R::Int) = MixedEnergy(batched(o.acc, layout, R))
@inline chain_observable(o::MixedEnergy, layout::ChainLayout, c::Int) = MixedEnergy(chain_view(o.acc, layout, c))

batched(o::PotentialEnergy, layout::ChainLayout, R::Int) = PotentialEnergy(batched(o.acc, layout, R))
@inline chain_observable(o::PotentialEnergy, layout::ChainLayout, c::Int) = PotentialEnergy(chain_view(o.acc, layout, c))

function batched(o::CentroidVirialEnergy, layout::ChainLayout, R::Int)
    return CentroidVirialEnergy(
        batched(o.acc, layout, R),
        batched(layout, zero(o.visited), R), batched(layout, zero(o.delta), R),
        batched(layout, zero(o.pos), R), batched(layout, zero(o.mean_u), R), batched(layout, zero(o.links), R),
        o.window,
    )
end
@inline function chain_observable(o::CentroidVirialEnergy, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return CentroidVirialEnergy(chain_view(o.acc, layout, c), v(o.visited), v(o.delta), v(o.pos), v(o.mean_u), v(o.links), o.window)
end

batched(o::Density, layout::ChainLayout, R::Int) = Density(o.nbins, o.cell, o.M, batched(o.acc, layout, R))
@inline chain_observable(o::Density, layout::ChainLayout, c::Int) = Density(o.nbins, o.cell, o.M, chain_view(o.acc, layout, c))

batched(o::PairDistance, layout::ChainLayout, R::Int) = PairDistance(o.rmax, batched(o.profile, layout, R), batched(o.acc, layout, R))
@inline chain_observable(o::PairDistance, layout::ChainLayout, c::Int) = PairDistance(o.rmax, chain_view(o.profile, layout, c), chain_view(o.acc, layout, c))

batched(o::PairCorrelation, layout::ChainLayout, R::Int) = PairCorrelation(o.rmax, o.cell, batched(o.profile, layout, R))
@inline chain_observable(o::PairCorrelation, layout::ChainLayout, c::Int) = PairCorrelation(o.rmax, o.cell, chain_view(o.profile, layout, c))

batched(o::PermutationCycles, layout::ChainLayout, R::Int) =
    PermutationCycles(batched(o.profile, layout, R), batched(o.acc, layout, R), batched(layout, zero(o.visited), R))
@inline chain_observable(o::PermutationCycles, layout::ChainLayout, c::Int) =
    PermutationCycles(chain_view(o.profile, layout, c), chain_view(o.acc, layout, c), chain_view(layout, o.visited, c))

function batched(o::WindingNumber, layout::ChainLayout, R::Int)
    return WindingNumber(
        o.wmax, o.axis, batched(o.profile, layout, R),
        batched(layout, zero(o.total), R), batched(layout, zero(o.work), R), batched(layout, zero(o.scratch), R),
        batched(o.acc, layout, R),
    )
end
@inline function chain_observable(o::WindingNumber, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return WindingNumber(o.wmax, o.axis, chain_view(o.profile, layout, c), v(o.total), v(o.work), v(o.scratch), chain_view(o.acc, layout, c))
end

batched(o::WindingSuperfluidFraction, layout::ChainLayout, R::Int) =
    WindingSuperfluidFraction(o.axis, batched(layout, zero(o.total), R), batched(o.profile, layout, R), batched(o.acc, layout, R))
@inline chain_observable(o::WindingSuperfluidFraction, layout::ChainLayout, c::Int) =
    WindingSuperfluidFraction(o.axis, chain_view(layout, o.total, c), chain_view(o.profile, layout, c), chain_view(o.acc, layout, c))

function batched(o::SuperfluidTensor, layout::ChainLayout, R::Int)
    return SuperfluidTensor(
        o.dim, o.cell, o.canonical,
        batched(layout, zero(o.total), R), batched(layout, zero(o.mean), R),
        batched(o.acc, layout, R),
    )
end
@inline function chain_observable(o::SuperfluidTensor, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return SuperfluidTensor(o.dim, o.cell, o.canonical, v(o.total), v(o.mean), chain_view(o.acc, layout, c))
end

function batched(o::LocalEnergyProfile, layout::ChainLayout, R::Int)
    return LocalEnergyProfile(
        o.nbins, o.dim, o.cell, o.M, o.span, o.cell_vol,
        batched(layout, zero(o.bin), R), batched(o.profile, layout, R), batched(o.acc, layout, R),
    )
end
@inline function chain_observable(o::LocalEnergyProfile, layout::ChainLayout, c::Int)
    return LocalEnergyProfile(
        o.nbins, o.dim, o.cell, o.M, o.span, o.cell_vol,
        chain_view(layout, o.bin, c), chain_view(o.profile, layout, c), chain_view(o.acc, layout, c),
    )
end

function batched(o::LocalPressureProfile, layout::ChainLayout, R::Int)
    return LocalPressureProfile(
        o.nbins, o.dim, o.cell, o.M, o.span, o.cell_vol, o.grid_vol,
        batched(layout, zero(o.bin), R), batched(o.profile, layout, R), batched(o.acc, layout, R),
    )
end
@inline function chain_observable(o::LocalPressureProfile, layout::ChainLayout, c::Int)
    return LocalPressureProfile(
        o.nbins, o.dim, o.cell, o.M, o.span, o.cell_vol, o.grid_vol,
        chain_view(layout, o.bin, c), chain_view(o.profile, layout, c), chain_view(o.acc, layout, c),
    )
end

batched(o::RotationalSuperfluidFraction, layout::ChainLayout, R::Int) =
    RotationalSuperfluidFraction(o.rmax, batched(o.profile, layout, R), batched(o.acc, layout, R))
@inline chain_observable(o::RotationalSuperfluidFraction, layout::ChainLayout, c::Int) =
    RotationalSuperfluidFraction(o.rmax, chain_view(o.profile, layout, c), chain_view(o.acc, layout, c))

batched(o::ParticleNumber, layout::ChainLayout, R::Int) = ParticleNumber(batched(o.profile, layout, R), batched(o.acc, layout, R))
@inline chain_observable(o::ParticleNumber, layout::ChainLayout, c::Int) = ParticleNumber(chain_view(o.profile, layout, c), chain_view(o.acc, layout, c))

batched(o::Compressibility, layout::ChainLayout, R::Int) = Compressibility(o.βV, batched(o.moments, layout, R))
@inline chain_observable(o::Compressibility, layout::ChainLayout, c::Int) = Compressibility(o.βV, chain_view(o.moments, layout, c))

batched(o::CanonicalFreeEnergy, layout::ChainLayout, R::Int) = CanonicalFreeEnergy(o.β, o.μ, batched(o.profile, layout, R))
@inline chain_observable(o::CanonicalFreeEnergy, layout::ChainLayout, c::Int) = CanonicalFreeEnergy(o.β, o.μ, chain_view(o.profile, layout, c))

batched(o::FreeEnergyDerivative, layout::ChainLayout, R::Int) = FreeEnergyDerivative(o.parameter, batched(o.acc, layout, R))
@inline chain_observable(o::FreeEnergyDerivative, layout::ChainLayout, c::Int) = FreeEnergyDerivative(o.parameter, chain_view(o.acc, layout, c))

batched(o, layout::ChainLayout, R::Int, ::Tuple) = batched(o, layout, R)

# Built-in stateless wrapped observables become zero-byte / isbits tokens in a batch so
# KernelEx / GPU runs never allocate or transfer unused histograms, projection accumulators,
# or LocalWinding link buffers. Stateful observables (CentroidVirialEnergy and arbitrary user
# types) are batched with R per-chain slots so chains never race on mutable scratch fields.
batched_wrapped_observable(o, layout::ChainLayout, R::Int) =
    batched_wrapped_observable_token(stateless_sample_token(o), layout, R)
batched_wrapped_observable_token(t::StatelessSampleToken, ::ChainLayout, ::Int) = t
batched_wrapped_observable_token(o, layout::ChainLayout, R::Int) = batched(o, layout, R)
@inline chain_wrapped_observable(o::StatelessSampleToken, ::ChainLayout, ::Int) = o
@inline chain_wrapped_observable(o, layout::ChainLayout, c::Int) = chain_observable(o, layout, c)

batched(o::CanonicalProjection, layout::ChainLayout, R::Int) =
    CanonicalProjection(batched(o.profile, layout, R), batched_wrapped_observable(o.observable, layout, R))
@inline chain_observable(o::CanonicalProjection, layout::ChainLayout, c::Int) =
    CanonicalProjection(chain_view(o.profile, layout, c), chain_wrapped_observable(o.observable, layout, c))

batched(o::ParameterDerivative, layout::ChainLayout, R::Int) =
    ParameterDerivative(o.parameter, batched_wrapped_observable(o.observable, layout, R), batched(o.moments, layout, R))
@inline chain_observable(o::ParameterDerivative, layout::ChainLayout, c::Int) =
    ParameterDerivative(o.parameter, chain_wrapped_observable(o.observable, layout, c), chain_view(o.moments, layout, c))

function batched(c::EndCandidates, layout::ChainLayout, R::Int)
    return EndCandidates(
        batched(layout, zero(c.heads), R), batched(layout, zero(c.tails), R),
        batched(layout, zero(c.a), R), batched(layout, zero(c.b), R),
        batched(layout, zero(c.scratch), R), batched(layout, zero(c.step), R),
    )
end
@inline function chain_view(e::EndCandidates, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return EndCandidates(v(e.heads), v(e.tails), v(e.a), v(e.b), v(e.scratch), v(e.step))
end

batched(o::CondensateFraction, layout::ChainLayout, R::Int, moves::Tuple) =
    CondensateFraction(worm_move(moves), batched(o.ends, layout, R), batched(o.acc, layout, R))
@inline chain_observable(o::CondensateFraction, layout::ChainLayout, c::Int) =
    CondensateFraction(chain_move(o.worm, layout, c), chain_view(o.ends, layout, c), chain_view(o.acc, layout, c))

batched(o::OneBodyDensityMatrix, layout::ChainLayout, R::Int, moves::Tuple) =
    OneBodyDensityMatrix(worm_move(moves), o.cell, o.rmax, batched(o.ends, layout, R), batched(o.profile, layout, R))
@inline chain_observable(o::OneBodyDensityMatrix, layout::ChainLayout, c::Int) =
    OneBodyDensityMatrix(chain_move(o.worm, layout, c), o.cell, o.rmax, chain_view(o.ends, layout, c), chain_view(o.profile, layout, c))

function batched(o::GreensFunction, layout::ChainLayout, R::Int, moves::Tuple)
    return GreensFunction(
        o.momenta, worm_move(moves), o.τ, o.cell, o.volume,
        o.vectors, o.row, o.multiplicity, o.k,
        batched(o.ends, layout, R),
        batched(layout, zero(o.head_waves), R),
        batched(layout, zero(o.tail_waves), R),
        batched(layout, zero(o.terms), R),
        batched(o.profile, layout, R),
    )
end
@inline function chain_observable(o::GreensFunction, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return GreensFunction(
        o.momenta, chain_move(o.worm, layout, c), o.τ, o.cell, o.volume,
        o.vectors, o.row, o.multiplicity, o.k,
        chain_view(o.ends, layout, c),
        v(o.head_waves), v(o.tail_waves), v(o.terms),
        chain_view(o.profile, layout, c),
    )
end

function batched(o::DensityITCF, layout::ChainLayout, R::Int)
    return DensityITCF(
        o.momenta, o.M, o.τ, o.cell,
        o.vectors, o.row, o.multiplicity, o.q,
        batched(layout, zero(o.waves), R),
        batched(layout, zero(o.rho), R),
        batched(layout, zero(o.terms), R),
        batched(o.profile, layout, R),
    )
end
@inline function chain_observable(o::DensityITCF, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return DensityITCF(
        o.momenta, o.M, o.τ, o.cell,
        o.vectors, o.row, o.multiplicity, o.q,
        v(o.waves), v(o.rho), v(o.terms),
        chain_view(o.profile, layout, c),
    )
end

function batched(o::StructureFactor, layout::ChainLayout, R::Int)
    return StructureFactor(
        o.momenta, o.cell, o.M,
        o.vectors, o.row, o.multiplicity, o.q,
        o.partner, batched(layout, zero(o.modes), R), batched(layout, zero(o.waves), R),
        batched(o.profile, layout, R),
    )
end
@inline function chain_observable(o::StructureFactor, layout::ChainLayout, c::Int)
    v = a -> chain_view(layout, a, c)
    return StructureFactor(
        o.momenta, o.cell, o.M,
        o.vectors, o.row, o.multiplicity, o.q,
        o.partner, v(o.modes), v(o.waves),
        chain_view(o.profile, layout, c),
    )
end

batched(r::Cells, ::ChainLayout, ::Int) = r
@inline chain_view(r::Cells, ::ChainLayout, ::Int) = r

function batched(o::RegionDensityMatrix, layout::ChainLayout, R::Int, moves::Tuple)
    return RegionDensityMatrix(
        worm_move(moves), o.cell, batched(o.regions, layout, R), o.scale,
        batched(o.ends, layout, R), batched(o.matrix, layout, R),
    )
end
@inline function chain_observable(o::RegionDensityMatrix, layout::ChainLayout, c::Int)
    return RegionDensityMatrix(
        chain_move(o.worm, layout, c), o.cell, chain_view(o.regions, layout, c), o.scale,
        chain_view(o.ends, layout, c), chain_view(o.matrix, layout, c),
    )
end

# Internal Z-sector counter observable used by grand-canonical and worm-move population annealing
# to measure the equilibrium Z-sector fraction p_Z = Ξ_M / Z_ext across equilibration sweeps on every executor.
struct SectorCounter{C <: AbstractArray{Int}}
    counts::C  # 2 entries: (z_count, total_count)
end
SectorCounter() = SectorCounter(zeros(Int, 2))
can_observe(::SectorCounter) = true
observes(::SectorCounter, ::Sector.T) = true
kernel_observable(::SectorCounter) = true
fresh(::SectorCounter, ::Tuple) = SectorCounter()
load_chains!(::SectorCounter, ::SectorCounter, streams) = nothing
select_stream!(::SectorCounter, ::Int128) = nothing
function store_chains!(dst::SectorCounter, src::SectorCounter)
    # bounds: counts has length 2 fixed by SectorCounter()
    @inbounds begin
        dst.counts[1] += src.counts[1]
        dst.counts[2] += src.counts[2]
    end
    return nothing
end
batched(o::SectorCounter, layout::ChainLayout, R::Int) = SectorCounter(batched(layout, zero(o.counts), R))
@inline chain_observable(o::SectorCounter, layout::ChainLayout, c::Int) = SectorCounter(chain_view(layout, o.counts, c))
function sample!(o::SectorCounter, s::System, ::Int)
    # bounds: counts has length 2 fixed by SectorCounter()
    @inbounds begin
        o.counts[1] += Int(sector(s) == Sector.Z)
        o.counts[2] += 1
    end
    return nothing
end

# The loop over chains. On `HostLoop` every chain runs its sweep on a thread; a KernelAbstractions
# backend adds a method for `KernelEx{<:Backend, <:ChainLayout, SingleDevice}` (in PIMCKernelAbstractionsExt).
# Either way the chain is `chain(b, c)` and its sweep is `sweep!`.
function sweep_chains!(::SingleDeviceKernelEx{HostLoop}, b::Chains, cumulative::Tuple, steps::Int, every::Int, tune::Bool, observe::Bool)
    Threads.@threads for c in 1:nchains(b)
        observables = observe ? chain_observables(b, c) : ()
        sweep!(chain(b, c), chain_moves(b, c), cumulative, steps, observables, every, tune, Inlined())
    end
    return nothing
end
sweep_chains!(ex::KernelEx, ::Chains, ::Tuple, ::Int, ::Int, ::Bool, ::Bool) = throw(missing_extension(ex))

# The batch of `r` with `observables`, run for `steps` moves, and the replicas it came from
# written back; returns the batch on the host.
function run_batch!(r::Replicas, observables::Tuple, executor::SingleDeviceKernelEx, steps::Int, every::Int, tune::Bool)
    check_batchable(r)
    check_kernel_time(first(r.systems), executor)
    if tune
        foreach(resume_all!, r.moves)
    else
        foreach(check_tuned_all, r.moves)
    end
    b = to_device(executor, with_chains(Chains(r, observables, executor), observables, r))
    sweep_chains!(executor, b, cumulative_weights(b.moves), steps, every, tune, !isempty(observables))
    h = to_host(executor, b)
    for c in 1:length(r)
        copy_system!(r.systems[c], chain(h, c))
        copyto!(r.systems[c].cells.paths, chain(h, c).cells.paths) # the counts of `query_paths` follow the batch
        copy_moves!(r.moves[c], chain_moves(h, c))
        tune && settle_all!(r.moves[c])
    end
    return h
end

thermalise_replicas!(r::Replicas, steps::Int, executor::SingleDeviceKernelEx) =
    (run_batch!(r, (), executor, steps, typemax(Int), true); nothing)

function measure_replicas!(r::Replicas, observables::Tuple, steps::Int, every::Int, executor::SingleDeviceKernelEx)
    h = run_batch!(r, observables, executor, steps, every, false)
    for c in 1:length(r)
        store_chains!(observables, chain_observables(h, c))
    end
    return nothing
end

measure_replicas!(r::Replicas, observables::NamedTuple, steps::Int, every::Int, executor::KernelEx) =
    measure_replicas!(r, values(observables), steps, every, executor)

# The host batch `b` of the replicas `r` with chain `c` of it continuing the chain of the stream of replica `c` in
# `observables`: every chain of a batch measures into observables that hold the blocking hierarchy of the chain it
# continues (see `load_chains!`).
function with_chains(b::Chains, observables::Tuple, r::Replicas)
    for c in 1:nchains(b)
        load_chains!(chain_observables(b, c), observables, (chain_label(r.systems[c]),))
    end
    return b
end

# Partition `1:R` into `k` contiguous non-empty ranges (differing in length by at most 1).
function shard_range(R::Int, nshards::Int, k::Int)
    q, rem = divrem(R, nshards)
    lo = (k - 1) * q + min(k - 1, rem) + 1
    hi = lo + q + (k <= rem ? 1 : 0) - 1
    return lo:hi
end

function thermalise_replicas!(r::Replicas, steps::Int, executor::MultiDeviceKernelEx)
    check_batchable(r)
    check_kernel_time(first(r.systems), executor)
    (; activate, devices) = executor.topology
    nshards = min(length(devices), length(r))
    single = KernelEx(executor.backend; layout = executor.layout, shared_choices = executor.shared_choices, lanes_per_chain = executor.lanes_per_chain)
    tasks = map(1:nshards) do k
        range = shard_range(length(r), nshards, k)
        dev = devices[k]
        Threads.@spawn begin
            activate(dev)
            sub = Replicas(r.systems[range], r.moves[range])
            thermalise_replicas!(sub, steps, single)
        end
    end
    foreach(fetch, tasks)
    return nothing
end

function measure_replicas!(r::Replicas, observables::Tuple, steps::Int, every::Int, executor::MultiDeviceKernelEx)
    check_batchable(r)
    check_kernel_time(first(r.systems), executor)
    (; activate, devices) = executor.topology
    nshards = min(length(devices), length(r))
    single = KernelEx(executor.backend; layout = executor.layout, shared_choices = executor.shared_choices, lanes_per_chain = executor.lanes_per_chain)
    tasks = map(1:nshards) do k
        range = shard_range(length(r), nshards, k)
        dev = devices[k]
        Threads.@spawn begin
            activate(dev)
            sub = Replicas(r.systems[range], r.moves[range])
            # every chain of the shard continues the chain of its stream in `observables`, which the shards only read
            # until all are done, and hands its samples to the shard's own observables
            h = run_batch!(sub, observables, single, steps, every, false)
            local_obs = fresh(observables, first(sub.moves))
            foreach(c -> store_chains!(local_obs, chain_observables(h, c)), 1:length(sub))
            local_obs
        end
    end
    for t in tasks
        store_chains!(observables, fetch(t))
    end
    return nothing
end

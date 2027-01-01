"""
    observe!(o, s::System)

Accumulate one sample of observable `o` from the current configuration of `s`.
[`measure!`](@ref) calls it for every observable it is given. A user-defined observable is a
type with a method of this function for every `System` (`s::System`); `measure!` refuses an
observable without one with an `ArgumentError` on every executor.

An observable that draws random numbers draws them from [`generator`](@ref)`(s)`, the generator it is handed:
on every executor that is the observer stream of its chain and of its position in the tuple of
observables, which leaves the chain as it is. It never draws from a generator it keeps itself.
"""
function observe! end

"""
Throw an `ArgumentError` unless observable `o`, built for one system, fits the system with
the facts `f` (`SystemFacts`). Observables that size buffers from their system implement
it; [`measure!`](@ref) calls it once.
"""
check_observable(o, ::SystemFacts) = nothing

# Estimators per particle or per pair (docs/derivations.md §12.9). Each sample is a pair
# (a, b), with b a function of N, and the estimate is ⟨a⟩/⟨b⟩. In the canonical ensemble b is
# fixed, so the ratio of the means is the mean of the per-sample ratios a/b, which a
# `BinningAccumulator` takes. In the grand-canonical ensemble a `RatioAccumulator` takes the
# two series and divides their means. Whether the particle number is fixed selects the accumulator.

"""Type of the accumulator of an estimator ⟨a⟩/⟨b⟩ whose denominator b depends on the particle number, which is fixed when `canonical`."""
per_particle_accumulator_type(canonical::Bool) = canonical ? BinningAccumulator : RatioAccumulator

"""
    per_particle_accumulator(e::AbstractEnsemble)

A new accumulator of an estimator ⟨a⟩/⟨b⟩ whose denominator depends on the particle number, for the
ensemble `e`: the argument that the methods of `PairDistance`, `PermutationCycles` and
`WindingSuperfluidFraction` on a [`SystemFacts`](@ref) take, since the type of the observable depends on it.
"""
per_particle_accumulator(e::AbstractEnsemble) = per_particle_accumulator_type(e isa Canonical)()

"""Add the sample (a, b) to an accumulator of `per_particle_accumulator`."""
push_ratio!(acc::BinningAccumulator, a::Float64, b::Float64) = push!(acc, a / b)
push_ratio!(acc::RatioAccumulator, a::Float64, b::Float64) = push!(acc, a, b)

"""Whether `acc` is the accumulator that `per_particle_accumulator` gives for the ensemble of the system with facts `f`."""
fits_ensemble(acc, f::SystemFacts) = f.canonical ? acc isa per_particle_accumulator_type(true) : acc isa per_particle_accumulator_type(false)

"""
    ThermodynamicEnergy(s)

Thermodynamic energy estimator, -∂ ln Z/∂β at fixed M:
E = dN/2τ - Σ⟨|Δx|²⟩/(4λτ²M) + ΣV/M - Σ ∂τ ln ρ_pair/M,
summed over all links, beads and pair links. ⟨|Δx|²⟩ is the squared length of a link
averaged over its periodic images with the weight of the free propagator on the torus; it
is the squared minimum-image distance unless one time step can carry a particle half way
across the box. Under the [`TakahashiImada`](@ref) action V is replaced by
∂(τW)/∂τ = V + (τ²λ/4)|∇V|², and with a pair potential the squared total force on every
particle replaces |∇V|² (summed over the particles of a slice). On [`OpenTime`](@ref)
(PIGS) systems, paths have `M - 1` links (`β = (M - 1) τ`) and half potential/force weights
at the two ends `j = 1, M`, giving the exact finite-M derivative `-∂ ln Z_PIGS / ∂β`.
`estimate(e)` returns the mean and its autocorrelation-corrected error.
"""
struct ThermodynamicEnergy{A <: BinningAccumulator}
    acc::A
end
ThermodynamicEnergy(::System) = ThermodynamicEnergy(BinningAccumulator())
ThermodynamicEnergy(::SystemFacts) = ThermodynamicEnergy(BinningAccumulator())

"""
    VirialEnergy(s)

Virial energy estimator E = (1/M) Σ [V + x·∇V/2] + pair virial term - Σ X/(4λτ²M),
valid for systems confined by the external potential. A primitive pair potential contributes
`(1/M) Σ_pairs [U + r·∇U/2]`; an exact pair propagator contributes its link virial at
each pair link, divided by M. X is the part of the squared length
of a link that its other periodic images add and its virial does not contain; it vanishes
unless one time step can carry a particle half way across the box. The estimator rests on a
density that vanishes at the faces of the box; a cloud that reaches them adds a boundary
term of order L n(L/2)/2τ per face that it does not contain. Throws an `ArgumentError`
unless the potential of `s` confines ([`is_confining`](@ref PathIntegralMonteCarlo.is_confining): `HarmonicTrap`),
the half side L/2 is at least six thermal cloud sizes of one particle
([`cloud_size`](@ref PathIntegralMonteCarlo.cloud_size), which the potential must implement), and the
interaction has a virial term ([`has_virial`](@ref PathIntegralMonteCarlo.has_virial)). A primitive pair
potential contributes a bead term; an exact pair propagator may contribute a link term via
[`pair_action_virial`](@ref PathIntegralMonteCarlo.pair_action_virial). The bound on the box is necessary, not
sufficient: a repulsive interaction widens the cloud. Under the [`TakahashiImada`](@ref) action the bead
term is V + (τ²λ/4)|∇V|² + x·∇V/2 + (τ²λ/12) x·H∇V with H the Hessian of V
([`hessian!`](@ref PathIntegralMonteCarlo.hessian!), which the potential must declare with
[`has_hessian`](@ref PathIntegralMonteCarlo.has_hessian)), which makes it fourth order like
[`ThermodynamicEnergy`](@ref). With a pair potential (the forces are then coupled) the bead term above is
replaced by V + x·∇V/2, and every slice adds, in its place,
(τ²λ/12) (3 Σ_p |F_p|² + Σ_p x_p·H_V(x_p) F_p + Σ_{p<q} r_pq·∇∇U(r_pq)·(F_p - F_q)) with the total
forces F_p, which needs [`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian) of the interaction
([`has_hessian`](@ref PathIntegralMonteCarlo.has_hessian)), or the Hessian tensor
[`pair_hessian_vec`](@ref PathIntegralMonteCarlo.pair_hessian_vec) of an anisotropic one
([`has_vector_hessian`](@ref PathIntegralMonteCarlo.has_vector_hessian)), at a cost of N(N - 1)/2 pair Hessians per slice.
"""
struct VirialEnergy{A <: BinningAccumulator}
    acc::A
end

VirialEnergy(s::System) = VirialEnergy(SystemFacts(s))
@noinline function VirialEnergy(f::SystemFacts)
    e = VirialEnergy(BinningAccumulator())
    check_observable(e, f)
    return e
end

"""
    CentroidVirialEnergy(s; window = 0)

Centroid virial energy estimator, valid in both periodic boxes and confining potentials,
with bosonic permutations and winding.

With the default `window = 0` (the full permutation cycle),

    E = dK/(2β) - Σ_C |W_C L|²/(4λβ² l_C)
        + (1/M) Σ_{p,j} [V(r_{p,j}) + δR_{p,j}·∇V(r_{p,j})/2]
        + (1/M) Σ_{j, p<q} [U(r_{pq,j}) + (δR_{p,j} - δR_{q,j})·∇U(r_{pq,j})/2],

where the permutation decomposes into `K` cycles `C` of `l_C` particles (`L_C = l_C M` beads)
with integer winding vectors `W_C`, and `δR_{p,j} = u_{p,j} - ū_C` is the deviation of bead
`(p, j)` from the centroid of its unwrapped Brownian-bridge fluctuation `u_k = R_k - R_0 - (k/L_C) W_C L`.

With a positive `window = W` (`1 ≤ W ≤ M`), each bead's reference point is instead the
centroid of the `W`-slice window along its worldline (following permutations),
`δR_{p,j}^{(W)} = R_{p,j} - (1/W) Σ_{m=0}^{W-1} R_{p,j+m}`, and the kinetic term becomes
`dN/(2Wτ) - Σ_{p,j} (R_{p,j+W} - R_{p,j})·(R_{p,j+1} - R_{p,j}) / (4λWτ²M)`.
This interpolates continuously between [`ThermodynamicEnergy`](@ref) (`window = 1`, where
`δR = 0`) and a per-particle `M`-slice centroid (`window = M`), bounding the thermal spread
of `δR` even on long bosonic exchange cycles.

Under [`TakahashiImada`](@ref) and [`Chin`](@ref) the bead and force terms carry the slice weights
`(c_j, d_j)` of the action (`docs/derivations.md` §23.1), `(1, 0)` for [`Primitive`](@ref).

Because the kinetic energy cancels without scaling coordinates across the box boundary,
`CentroidVirialEnergy` removes the `O(M)` variance growth of [`ThermodynamicEnergy`](@ref)
in periodic systems ([`NoPotential`](@ref), [`OpticalLattice`](@ref)) as well as in traps,
without requiring confinement or a large cloud margin.

A link of the stored path has a periodic image that weighs when it is near half the box. Given the positions on the
torus the images of the links are independent, and the estimator is linear in the unwrapped links except for the squared
winding. It therefore takes the mean over the images: each link at its mean and the variance of the images added to the
squared winding (docs/derivations.md §9.1). This is exact in a box of any size for the external potential and for a
primitive pair potential with the [`Primitive`](@ref) action, of any range (the difference from the thermodynamic energy at four link widths is below `2·10⁻⁵` of the energy). Under an action with coupled pair forces
([`TakahashiImada`](@ref)) it is exact where the pair potential vanishes continuously at a cutoff below `L/2`
(`pair_cutoff`, as for a shifted-force [`PrimitivePairInteraction`](@ref)), and is otherwise admitted from `L ≥ 8√(2λτ)`
only: the squared total force on a particle jumps where a pair separation crosses `L/2`, which leaves a boundary term of
`+3·10⁻³` of the energy for a [`HarmonicInteraction`](@ref) at `N = 3` in four link widths and below `4·10⁻⁵` at eight
(`ArgumentError` below, whatever `N`). Exact pair propagators need `L ≥ 8√(2λτ)` of the [`System`](@ref); their pair weight is
discontinuous at a link of half the box, which leaves a boundary term that is bounded by measurement, not shown to
vanish, below `3·10⁻⁴` of the energy at that box (docs/derivations.md §9.1). Where no image weighs, the minimum-image unwrapping is used, at its cost.

Throws an `ArgumentError` unless `window` is `0` or in `1:M`, the external
potential implements its gradient ([`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient)), and the
interaction is either absent, a smooth primitive pair potential implementing
[`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient) ([`has_gradient`](@ref PathIntegralMonteCarlo.has_gradient)), or
an exact pair propagator implementing [`pair_action_gradients`](@ref PathIntegralMonteCarlo.pair_action_gradients)
([`has_pair_action_gradients`](@ref PathIntegralMonteCarlo.has_pair_action_gradients)) whose pair action
vanishes continuously at its outer cutoff `rmax`. For an exact pair propagator, each pair
link `(r, r′)` contributes `-∂τ u - (∇ᵣ u · δr + ∇ᵣ′ u · δr′)/(2τ)`. Under the
[`TakahashiImada`](@ref) action, the
bead term adds `(τ²λ/4)|∇V|² + (τ²λ/12) δR·H_V∇V` (requiring [`has_hessian`](@ref PathIntegralMonteCarlo.has_hessian)),
and with coupled pair forces every slice adds the total-force scaling derivative using
`δR` and both [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient) and [`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian),
or the Hessian tensor [`pair_hessian_vec`](@ref PathIntegralMonteCarlo.pair_hessian_vec) of an anisotropic interaction.
"""
struct CentroidVirialEnergy{A <: BinningAccumulator, B <: AbstractArray{Bool}, F3 <: AbstractArray{Float64}, F1 <: AbstractArray{Float64}}
    acc::A
    visited::B
    delta::F3
    pos::F1
    mean_u::F1
    links::F1
    window::Int
end
derived_fields(::Type{<:CentroidVirialEnergy}) = (:visited, :delta, :pos, :mean_u, :links)

CentroidVirialEnergy(s::System; window::Integer = 0) = CentroidVirialEnergy(SystemFacts(s); window)
@noinline function CentroidVirialEnergy(f::SystemFacts; window::Integer = 0)
    w = Int(window)
    cap = f.capacity
    e = CentroidVirialEnergy(
        BinningAccumulator(),
        fill(false, cap),
        zeros(f.dim, f.M, cap),
        zeros(f.dim),
        zeros(f.dim),
        zeros(2 * f.M),
        w,
    )
    check_observable(e, f)
    return e
end

estimate(e::ThermodynamicEnergy) = estimate(e.acc)
estimate(e::VirialEnergy) = estimate(e.acc)
estimate(e::CentroidVirialEnergy) = estimate(e.acc)

observe!(e::ThermodynamicEnergy, s::System) = (push!(e.acc, thermodynamic_energy(s)); nothing)

"""
Throw an `ArgumentError` unless the potential of the system with facts `f` confines along the first `dim`
axes and the thermal cloud of one particle stays `CLOUD_MARGIN` sizes away from the faces of the box on
them, which `estimator` needs.
"""
function check_cloud_in_box(f::SystemFacts, estimator::String, dim::Int = f.dim)
    halfL = Inf
    for d in 1:dim
        f.confining_axes[d] || throw(ArgumentError("the $estimator needs a confining potential (is_confining is false on axis $d)"))
        halfL = min(halfL, 0.5 * f.cell.length[d])   # Inf on an open axis
    end
    size = f.cloud_size
    isfinite(size) || throw(ArgumentError("the $estimator needs cloud_size of the potential, to compare the cloud with the box"))
    halfL >= CLOUD_MARGIN * size ||
        throw(ArgumentError("the box is too small for the $estimator: L/2 = $halfL is below $CLOUD_MARGIN cloud sizes of $size, so the cloud reaches the faces of the box"))
    return nothing
end

"""
Throw an `ArgumentError` when the virial estimator of the action of a system with facts `f`
cannot be evaluated for its potential and interaction. Called by the [`VirialEnergy`](@ref) and
[`CentroidVirialEnergy`](@ref) checks.
"""
function check_virial(f::SystemFacts)
    f.primitive && return nothing
    f.potential_hessian || throw(ArgumentError("the virial estimator under $(nameof(f.action_type)) needs the Hessian of the potential: implement PathIntegralMonteCarlo.hessian! and declare PathIntegralMonteCarlo.has_hessian(V) = true"))
    # The virial of the force term needs r ⋅ ∇∇U(r) (F_p - F_q) (docs/derivations.md §17): for an isotropic
    # potential the scalar `pair_hessian`, for an anisotropic one the Hessian tensor `pair_hessian_vec`.
    f.coupled_forces || return nothing
    if f.anisotropic
        f.vector_hessian || throw(ArgumentError("the virial estimators under $(nameof(f.action_type)) with the anisotropic pair potential $(nameof(f.interaction_type)) need the Hessian tensor of the pair potential: implement PathIntegralMonteCarlo.pair_hessian_vec and declare PathIntegralMonteCarlo.has_vector_hessian(U) = true"))
        return nothing
    end
    f.interaction_hessian || throw(ArgumentError("the virial estimator under $(nameof(f.action_type)) with a pair potential needs its Hessian: implement PathIntegralMonteCarlo.pair_hessian and declare PathIntegralMonteCarlo.has_hessian(U) = true"))
    return nothing
end

# A tabulated pair propagator must vanish continuously at its outer cutoff rmax, or the
# integration by parts of the virial estimators leaves out a boundary delta (`virial_boundary_jump`).
function check_virial_boundary(f::SystemFacts, jump::Float64 = f.virial_boundary_jump)
    jump <= VIRIAL_BOUNDARY_TOL || throw(
        ArgumentError(
            "$(nameof(f.interaction_type)) has a discontinuity of $jump at its outer cutoff rmax " *
                "(limit $VIRIAL_BOUNDARY_TOL), which would bias virial estimators; increase rmax, or use cutoff = CutoffMode.ShiftedForce " *
                "where the interaction takes one, so that the pair action vanishes at the table boundary",
        ),
    )
    return nothing
end

function refuse_open_time_observable(name::String, f::SystemFacts)
    f.open_time && throw(ArgumentError("$name is not supported on OpenTime systems"))
    return nothing
end

function refuse_open_axes(name::String, f::SystemFacts)
    is_all_periodic(f.cell) || throw(ArgumentError("$name requires an all-periodic cell, got $(f.cell)"))
    return nothing
end

function check_observable(::VirialEnergy, f::SystemFacts)
    refuse_open_time_observable("VirialEnergy", f)
    check_cloud_in_box(f, "virial estimator")
    check_virial(f)
    f.virial || throw(ArgumentError("the interaction has no pair virial (has_virial is false)"))
    check_virial_boundary(f)
    return nothing
end

function check_observable(e::CentroidVirialEnergy, f::SystemFacts)
    refuse_open_time_observable("CentroidVirialEnergy", f)
    (e.window == 0 || 1 <= e.window <= f.M) ||
        throw(ArgumentError("CentroidVirialEnergy window must be 0 (full cycle) or in 1:$(f.M), got $(e.window)"))
    size(e.delta, 1) == f.dim && size(e.delta, 2) == f.M && size(e.delta, 3) >= f.capacity &&
        length(e.visited) >= f.capacity && length(e.pos) == f.dim && length(e.mean_u) == f.dim && length(e.links) == 2 * f.M ||
        throw(ArgumentError("CentroidVirialEnergy was built for a different dimension, bead count or capacity"))
    f.potential_gradient || throw(ArgumentError("the centroid virial estimator needs the gradient of the potential (has_gradient is false)"))
    !f.interacting || f.centroid_virial_gradient ||
        throw(ArgumentError("the centroid virial estimator needs a smooth primitive pair potential with pair_gradient (has_gradient is false), an anisotropic interaction with pair_value_and_gradient_vec (has_vector_gradient is false), or an exact pair propagator with pair_action_gradients (has_pair_action_gradients is false)"))
    check_virial_boundary(f)
    check_virial(f)
    check_force_continuity(f)
    return nothing
end

# Under coupled pair forces the squared total force on a particle jumps where a pair separation crosses L/2 unless the
# pair potential has vanished by then, and the integration by parts of the centroid virial has a boundary term (§9.1).
# Its weight is that of a pair at L/2, which only a box of PAIR_PROPAGATOR_BOX link widths makes negligible.
function check_force_continuity(f::SystemFacts)
    f.coupled_forces && f.interacting || return nothing
    L = min_periodic_length(f.cell)
    f.pair_cutoff < L / 2 && return nothing
    Lmin = PAIR_PROPAGATOR_BOX * sqrt(2 * f.λ * f.τ)
    L >= Lmin && return nothing
    action = String(nameof(f.action_type))
    throw(ArgumentError("the centroid virial estimator under " * action * " needs L ≥ 8√(2λτ) = $Lmin for an interaction that does not vanish before L/2 (its cutoff is $(f.pair_cutoff), L/2 = $(L / 2)): the squared force jumps where a pair separation crosses half the box, which leaves a boundary term (docs/derivations.md §9.1)"))
end

observe!(e::VirialEnergy, s::System) = (push!(e.acc, virial_energy(s)); nothing)
observe!(e::CentroidVirialEnergy, s::System) = (push!(e.acc, centroid_virial_energy(e, s)); nothing)

# ∂(τ·bead_potential)/∂τ at bead j of particle p: V for the primitive action, from the cache,
# and V + (τ²λ/4)|∇V|² for Takahashi-Imada, from one evaluation of V and ∇V. With coupled
# forces the bead holds V alone and `force_energy` adds the squared forces of the slices.
Base.@propagate_inbounds energy_potential(::Primitive, s::System, j::Int, p::Int, _) = s.pot[j, p]
function energy_potential(::TakahashiImada, s::System, j::Int, p::Int, grad)
    coupled_forces(s) && return s.pot[j, p]
    v = potential_and_gradient!(grad, s.potential, view(s.r, :, j, p))
    val = v + interaction_self_energy(s.interaction) + s.τ^2 * s.λ / 4 * sum_abs2(grad)
    return scale_endpoint(s.time, j, s.M, val)
end

# ∂(τ U_j)/∂τ for Chin (docs/derivations.md §23): c V + 3 d τ²λ|∇V|² with the weights of slice j.
# With coupled forces the bead holds c V alone and `force_energy` adds the squared forces.
function energy_potential(a::Chin, s::System, j::Int, p::Int, grad)
    coupled_forces(s) && return s.pot[j, p]
    c, d = slice_weights(a, j)
    v = potential_and_gradient!(grad, s.potential, view(s.r, :, j, p))
    val = c * (v + interaction_self_energy(s.interaction)) + 3d * s.τ^2 * s.λ * sum_abs2(grad)
    return scale_endpoint(s.time, j, s.M, val)
end

Base.@propagate_inbounds energy_potential(a::AbstractAction, s::System, j::Int, p::Int) =
    energy_potential(a, s, j, p, s.work.gradient)

# The bead term of the virial estimator (docs/derivations.md §9 and §17): V + x·∇V/2 for the
# primitive action, and V + (τ²λ/4)|g|² + x·g/2 + (τ²λ/12) x·Hg for Takahashi-Imada, with
# g = ∇V and H the Hessian of V at the bead.
Base.@propagate_inbounds virial_potential(::Primitive, s::System, j::Int, p::Int) =
    s.pot[j, p] + virial(s.potential, view(s.r, :, j, p)) / 2
function virial_potential(::TakahashiImada, s::System, j::Int, p::Int)
    coupled_forces(s) && return s.pot[j, p] + virial(s.potential, view(s.r, :, j, p)) / 2
    x, g, H = view(s.r, :, j, p), s.work.gradient, s.work.hessian
    v = potential_and_gradient!(g, s.potential, x)
    hessian!(H, s.potential, x)
    c = s.τ^2 * s.λ / 12
    G, xg, xHg = 0.0, 0.0, 0.0
    for a in eachindex(g, x)
        G += g[a]^2
        xg += x[a] * g[a]
        for b in eachindex(g)
            xHg += x[a] * H[a, b] * g[b]
        end
    end
    return v + interaction_self_energy(s.interaction) + 3c * G + xg / 2 + c * xHg
end

# The bead term of the virial estimator for Chin (docs/derivations.md §23): the thermodynamic
# term c V + 3 d τ²λ G plus x·∇U_j/2 = c x·g/2 + d τ²λ x·Hg, with g = ∇V, G = |g|² and H the Hessian.
function virial_potential(a::Chin, s::System, j::Int, p::Int)
    c, d = slice_weights(a, j)
    coupled_forces(s) && return s.pot[j, p] + c * virial(s.potential, view(s.r, :, j, p)) / 2
    x, g, H = view(s.r, :, j, p), s.work.gradient, s.work.hessian
    v = potential_and_gradient!(g, s.potential, x)
    hessian!(H, s.potential, x)
    G, xg, xHg = 0.0, 0.0, 0.0
    for i in eachindex(g, x)
        G += g[i]^2
        xg += x[i] * g[i]
        for k in eachindex(g)
            xHg += x[i] * H[i, k] * g[k]
        end
    end
    return c * (v + interaction_self_energy(s.interaction)) + 3d * s.τ^2 * s.λ * G + c * xg / 2 + d * s.τ^2 * s.λ * xHg
end

# Σ_j ∂(τ · d_j τ²λ Σ_p |F_p|²)/∂τ = Σ_j 3 d_j τ²λ Σ_p |F_p|², the force term of the
# thermodynamic energy with a pair potential; zero otherwise.
function force_energy(s::System)
    coupled_forces(s) || return 0.0
    total = 0.0
    if s.action isa Chin
        for j in 1:s.M
            total += 3 * endpoint_factor(s.time, j, s.M) * last(slice_weights(s.action, j)) * force_sum(s, j)
        end
        return s.τ^2 * s.λ * total
    end
    for j in 1:s.M
        total += endpoint_factor(s.time, j, s.M) * force_sum(s, j)
    end
    return s.τ^2 * s.λ / 4 * total
end

"""
Weight of slice `j` in a position observable: 1 for [`Primitive`](@ref) and
[`TakahashiImada`](@ref), and c_j (2/3 on odd slices, 4/3 on even) for [`Chin`](@ref).
"""
slice_position_weight(s::System, j::Int) = slice_position_weight(s.action, j)
slice_position_weight(::AbstractAction, ::Int) = 1.0
slice_position_weight(a::Chin, j::Int) = first(slice_weights(a, j))

"""
The beads of slice `j` as a position observable reads them, a `dim × capacity` array whose
columns 1..N are the present particles: the beads themselves for [`Primitive`](@ref),
x + (τ²λ/6)∇V(x) for [`TakahashiImada`](@ref), and x + (2 d_j / c_j) τ²λ ∇V(x) for
[`Chin`](@ref), wrapped into the box, at which a function of the positions is fourth order;
with a pair potential the gradient is the total force on the bead. The result of the shifted
forms is a buffer of the system, valid until the next call.
"""
Base.@propagate_inbounds observed_slice(s::System, j::Int) = observed_slice(s.action, s, j)
Base.@propagate_inbounds observed_slice(::Primitive, s::System, j::Int) = view(s.r, :, j, :)
@inline function shifted_slice(s::System, j::Int, shift::Float64)
    checkbounds(s.r, :, j, :)
    x̃, g = s.work.slice, s.work.gradient
    if coupled_forces(s)
        load_forces!(s, j)
        F = s.work.forces
        @inbounds for p in 1:nparticles(s), i in 1:s.dim # bounds: the check above; x̃ and F are dim × capacity
            x̃[i, p] = wrap(s.r[i, j, p] + shift * F[i, p], s.cell, i)
        end
        return x̃
    end
    @inbounds for p in 1:nparticles(s) # bounds: the check above and the System shape invariant
        potential_and_gradient!(g, s.potential, view(s.r, :, j, p))
        for i in 1:s.dim
            x̃[i, p] = wrap(s.r[i, j, p] + shift * g[i], s.cell, i)
        end
    end
    return x̃
end

@inline observed_slice(::TakahashiImada, s::System, j::Int) = shifted_slice(s, j, s.τ^2 * s.λ / 6)
@inline function observed_slice(a::Chin, s::System, j::Int)
    c, d = slice_weights(a, j)
    return shifted_slice(s, j, (2d / c) * s.τ^2 * s.λ)
end

# Single-slice fourth-order coordinate shift for diagonal observables on OpenTime
# (docs/derivations.md §31, §54; ADR 0155, ADR 0179): under Chin, odd slices sit between
# full fourth-order steps (unshifted) and even slices sit at step midpoints (shifted by
# (τ²λ/3) F), independent of α. Primitive and TakahashiImada reuse observed_slice.
@inline middle_observed_slice(s::System) = middle_observed_slice(s.action, s, middle_slice(s.M))
@inline middle_observed_slice(::Primitive, s::System, j::Int) = observed_slice(s, j)
@inline middle_observed_slice(::TakahashiImada, s::System, j::Int) = observed_slice(s, j)
@inline function middle_observed_slice(::Chin, s::System, j::Int)
    return isodd(j) ? view(s.r, :, j, :) : shifted_slice(s, j, s.τ^2 * s.λ / 3)
end

# The force term of the virial estimator with a pair potential (docs/derivations.md §17, §23):
# τ²λ Σ_j d_j [3 Σ_p |F_p|² + Q_j], with the scaling derivative Q_j of half the squared forces
# of slice j. Zero otherwise.
function force_virial(s::System)
    coupled_forces(s) || return 0.0
    total = 0.0
    if s.action isa Chin
        for j in 1:s.M
            total += last(slice_weights(s.action, j)) * (3 * load_forces!(s, j) + slice_force_scaling(s))
        end
        return s.τ^2 * s.λ * total
    end
    for j in 1:s.M
        total += 3 * load_forces!(s, j) + slice_force_scaling(s)
    end
    return s.τ^2 * s.λ / 12 * total
end

# Q of the slice that `load_forces!` has loaded.
function slice_force_scaling(s::System)
    x, F, present, H = s.work.trial, s.work.forces, s.work.present, s.work.hessian
    n, cell, dim = nparticles(s), s.cell, s.dim
    Q = 0.0
    # bounds: p, q ∈ 1:N ⊆ 1:capacity, a, b, d ∈ 1:dim, and the buffers are dim × capacity,
    # capacity and dim × dim by the System shape invariant
    @inbounds for p in 1:n
        present[p] || continue
        hessian!(H, s.potential, view(x, :, p))
        for a in 1:dim, b in 1:dim
            Q += x[a, p] * H[a, b] * F[b, p]
        end
    end
    Q = fold_interacting_pairs(s, Q) do acc, p, q
        # bounds: p, q ∈ 1:n ≤ capacity, d ∈ 1:dim on x, present, F by the System shape invariant, and dim = 3 for a
        # primitive anisotropic interaction (`check_bead_terms`)
        @inbounds begin
            (present[p] && present[q]) || return acc
            if has_primitive_anisotropic(s.interaction)
                # r·∇∇U(r)·(F_p - F_q) with the Hessian tensor
                rx, ry, rz = min_image(x[1, p] - x[1, q], cell, 1), min_image(x[2, p] - x[2, q], cell, 2), min_image(x[3, p] - x[3, q], cell, 3)
                H_pq = pair_hessian_vec(s.interaction, rx, ry, rz)
                return acc + hessian_form(H_pq, rx, ry, rz, F[1, p] - F[1, q], F[2, p] - F[2, q], F[3, p] - F[3, q])
            end
            rr, rF = 0.0, 0.0
            for d in 1:dim
                Δ = min_image(x[d, p] - x[d, q], cell, d)
                rr += Δ^2
                rF += Δ * (F[d, p] - F[d, q])
            end
            acc + pair_hessian(s.interaction, rr) * rF
        end
    end
    return Q
end

"""
`total` plus the τ-derivative of the pair action of every link of particle p against the link of
particle q on its slice. With bead terms the term of the bead pair that two consecutive links
share is evaluated once; the pair of beads that the link from slice M ends on belongs to the
next particles of the permutation and is evaluated with it.
"""
@inline function add_worldline_derivatives_dim(
        s::System, sx::AbstractVector{Float64}, sy::AbstractVector{Float64}, sz::AbstractVector{Float64},
        rr_buf::AbstractVector{Float64}, p::Int, q::Int, total::Float64, ::Val{D},
    ) where {D}
    U, r, cell, M = s.interaction, s.r, s.cell, s.M
    checkbounds(rr_buf, 1:M)
    checkbounds(sx, 1:M)
    D >= 2 && checkbounds(sy, 1:M)
    D >= 3 && checkbounds(sz, 1:M)
    checkbounds(r, 1:D, 1:M, p)
    checkbounds(r, 1:D, 1:M, q)
    R = interaction_range(U)
    R2 = R * R
    no_core = link_zero_beyond_range(U)
    # bounds: buffers and r indices checked above for j, j + 1 ∈ 1:M and p, q
    @inbounds for j in 1:(M - 1)
        no_core && (rr_buf[j] > R2 || rr_buf[j + 1] > R2) && continue
        link = worldline_link_geometry(U, sx, sy, sz, rr_buf, r, p, r, q, j, cell, Val(D))
        total += slice_pair_action_derivative(s, link, j)
    end
    return total
end

function add_worldline_derivatives(
        s::System, sx::AbstractVector{Float64}, sy::AbstractVector{Float64}, sz::AbstractVector{Float64},
        rr_buf::AbstractVector{Float64}, p::Int, q::Int, total::Float64,
    )
    s.dim == 3 && return add_worldline_derivatives_dim(s, sx, sy, sz, rr_buf, p, q, total, Val(3))
    s.dim == 2 && return add_worldline_derivatives_dim(s, sx, sy, sz, rr_buf, p, q, total, Val(2))
    return add_worldline_derivatives_dim(s, sx, sy, sz, rr_buf, p, q, total, Val(1))
end

function add_pair_derivatives(s::System, p::Int, q::Int, total::Float64)
    U, M, dim = s.interaction, s.M, s.dim
    rr_buf = s.work.pair_rr
    # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
    if has_bead_terms(U)
        if is_anisotropic(U)
            g = @inbounds bead_term_at(U, view(s.r, :, 1, p), view(s.r, :, 1, q), s.cell)
            @inbounds for j in 1:(M - 1)
                g′ = bead_term_at(U, view(s.r, :, j + 1, p), view(s.r, :, j + 1, q), s.cell)
                total += slice_bead_pair_action_derivative(s, g, g′, j)
                g = g′
            end
            is_open_time(s) && return total
            p′, q′ = @inbounds s.next[p], s.next[q]
            g′ = @inbounds bead_term_at(U, view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell)
            return total + slice_bead_pair_action_derivative(s, g, g′, M)
        end
        worldline_squared_distances!(rr_buf, s.r, p, s.r, q, s.cell, M)
        g = @inbounds bead_term(U, rr_buf[1])
        @inbounds for j in 1:(M - 1)
            g′ = bead_term(U, rr_buf[j + 1])
            total += slice_bead_pair_action_derivative(s, g, g′, j)
            g = g′
        end
        is_open_time(s) && return total
        p′, q′ = @inbounds s.next[p], s.next[q]
        g′ = @inbounds bead_term(U, squared_distance(view(s.r, :, 1, p′), view(s.r, :, 1, q′), s.cell))
        return total + slice_bead_pair_action_derivative(s, g, g′, M)
    end
    if dim <= 3
        sx, sy, sz = s.work.pair_sep
        worldline_separations!(sx, sy, sz, rr_buf, s.r, p, s.r, q, s.cell, M)
        total = add_worldline_derivatives(s, sx, sy, sz, rr_buf, p, q, total)
        is_open_time(s) && return total
        p′, q′ = @inbounds s.next[p], s.next[q]
        link = @inbounds link_geometry(
            U, view(s.r, :, M, p), view(s.r, :, 1, p′), view(s.r, :, M, q), view(s.r, :, 1, q′), NoShift(), s.cell,
        )
        return total + slice_pair_action_derivative(s, link, M)
    end
    M_links = link_count(s)
    @inbounds for j in 1:M_links
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        link = link_geometry(
            U, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
        )
        total += slice_pair_action_derivative(s, link, j)
    end
    return total
end

"""
    link_sums(bead, s) -> (kinetic, reach, extra)

One pass over the beads: `kinetic` is the sum over the links of the squared minimum-image
length, `reach` the longest link coordinate, from which `images_vanish` decides whether the
periodic images of the links matter, and `extra` the sum of `bead(j, p)` over the beads, taken
in the same loop (`no_bead` for none).
"""
@inline function link_sums(bead::F, s::System) where {F}
    kinetic, reach, extra = 0.0, 0.0, 0.0
    M_links = link_count(s)
    # bounds: p ∈ 1:N and j ∈ 1:M_links ≤ M under the System shape invariant
    @inbounds for p in 1:nparticles(s)
        for j in 1:M_links
            p′, j′ = successor(s, p, j)
            rr, far = squared_distance_and_reach(view(s.r, :, j′, p′), view(s.r, :, j, p), s.cell)
            kinetic += rr
            reach = ifelse(far > reach, far, reach) # as in squared_distance_and_reach
            extra += bead(j, p)
        end
        is_open_time(s) && (extra += bead(s.M, p))
    end
    return kinetic, reach, extra
end

no_bead(::Int, ::Int) = 0.0

function thermodynamic_energy(s::System)
    # bounds: here and below, p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
    # bounds: link_sums passes p ∈ 1:N and j ∈ 1:M
    kinetic, reach, pot = link_sums((j, p) -> @inbounds(energy_potential(s.action, s, j, p)), s)
    pot += force_energy(s)
    pair = fold_interacting_pairs(s, 0.0) do acc, p, q
        add_pair_derivatives(s, p, q, acc)
    end
    return assemble_thermodynamic_energy(s, kinetic, pot, pair, reach)
end

# The energy from the sums over the configuration: squared minimum-image links, potential and
# pair-action derivatives, with longest link coordinate `reach`.
@inline function assemble_thermodynamic_energy(s::System, kinetic::Float64, pot::Float64, pair::Float64, reach::Float64)
    # the links are longer than their minimum image when another image has weight
    images_vanish(reach, s.cell, 1 / (4 * s.λ * s.τ)) || (kinetic = link_image_sums(s)[1])
    M_links = link_count(s)
    n = nparticles(s)
    tail = 0.5 * n * (n - 1) * interaction_tail_energy(s.interaction)
    return s.dim * n / (2s.τ) - kinetic / (4 * s.λ * s.τ^2 * M_links) + pot / M_links - pair / M_links + tail
end

"""
Σ over the links of their image sums under the torus propagator (`link_image_moments`):
the mean squared length, for the thermodynamic energy, and the excess over the virial of the
links, for the virial energy, and the variance of the squared length, for the specific heat,
in a box that one link can cross.
"""
function link_image_sums(s::System)
    square, excess, spread = 0.0, 0.0, 0.0
    M_links = link_count(s)
    @inbounds for p in 1:nparticles(s), j in 1:M_links # bounds: p ∈ 1:N and j ∈ 1:M_links ≤ M under the System shape invariant
        p′, j′ = successor(s, p, j)
        rr, ex, sp = link_image_moments(view(s.r, :, j′, p′), view(s.r, :, j, p), s.cell, s.λ, s.τ)
        square += rr
        excess += ex
        spread += sp
    end
    return square, excess, spread
end

# `total` plus the virial of the pair (p, q) under the interaction `U` (that of `s` by default), one term at a time
add_pair_virials(s::System, p::Int, q::Int, total::Float64) = add_pair_virials(s, s.interaction, p, q, total)
add_pair_virials(s::System, U::AbstractInteraction, p::Int, q::Int, total::Float64) =
    fold_terms((acc, t) -> add_term_virials(s, t, p, q, acc), total, U)

@inline term_link_virial(U::AbstractInteraction, lnk::Tuple, τ::Float64, λ::Float64) =
    pair_action_virial(U, term_link(U, lnk)..., τ, λ)
@inline term_link_virial(U::AbstractInteraction, lnk::NTuple{11, Float64}, τ::Float64, λ::Float64) =
    is_anisotropic(U) ?
    pair_action_virial_vec(U, lnk[6], lnk[7], lnk[8], lnk[9], lnk[10], lnk[11], τ, λ) :
    pair_action_virial(U, term_link(U, lnk)..., τ, λ)

function add_term_virials(s::System, U::AbstractInteraction, p::Int, q::Int, total::Float64)
    if has_pair_action_virial(U)
        # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
        @inbounds for j in 1:s.M
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            lnk = link_geometry(
                U, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
            )
            total += term_link_virial(U, lnk, s.τ, s.λ)
        end
    elseif is_anisotropic(U)
        # V + r·∇V/2 of the periodic sum at the minimum-image separation (docs/derivations.md §30.4)
        @inbounds for j in 1:s.M # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant, and the coordinate 3 ≤ dim, since `check_bead_terms` requires dim = 3 of an anisotropic interaction when the System is built
            rx = min_image(s.r[1, j, p] - s.r[1, j, q], s.cell, 1)
            ry = min_image(s.r[2, j, p] - s.r[2, j, q], s.cell, 2)
            rz = min_image(s.r[3, j, p] - s.r[3, j, q], s.cell, 3)
            u, gx, gy, gz = pair_value_and_gradient_vec(U, rx, ry, rz)
            total += slice_position_weight(s, j) * (u + 0.5 * (rx * gx + ry * gy + rz * gz))
        end
    else
        # bounds: p, q ∈ 1:N and j ∈ 1:s.M under the System shape invariant
        @inbounds for j in 1:s.M
            total += slice_position_weight(s, j) * pair_virial(U, squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), s.cell))
        end
    end
    return total
end

function virial_energy(s::System)
    total, reach = 0.0, 0.0
    # bounds: here and below, p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
    @inbounds for p in 1:nparticles(s), j in 1:s.M
        total += virial_potential(s.action, s, j, p)
        p′, j′ = successor(s, p, j)
        _, far = squared_distance_and_reach(view(s.r, :, j′, p′), view(s.r, :, j, p), s.cell)
        reach = ifelse(far > reach, far, reach)
    end
    total = fold_interacting_pairs(s, total) do acc, p, q
        add_pair_virials(s, p, q, acc)
    end
    total += force_virial(s)
    # the virial of a link that another image can take falls short of its squared length
    excess = images_vanish(reach, s.cell, 1 / (4 * s.λ * s.τ)) ? 0.0 : link_image_sums(s)[2]
    n = nparticles(s)
    tail = 0.5 * n * (n - 1) * interaction_tail_energy(s.interaction)
    return total / s.M - excess / (4 * s.λ * s.τ^2 * s.M) + tail
end

# The bead term of the centroid virial estimator (docs/derivations.md §9.1 and §23.1) for the slice
# weights (c, d) of the action: c V + c δR·∇V/2 and, where the force term is a function of the bead alone,
# d τ²λ (3|g|² + δR·H g) with g = ∇V and H the Hessian. With coupled pair forces the force term is
# `centroid_force_virial`, and the bead holds the first part alone. (c, d) = (1, 0) is Primitive.
function centroid_virial_potential(a::AbstractAction, s::System, delta::AbstractArray{Float64, 3}, j::Int, p::Int)
    c, d = action_slice_weights(a, j)
    g = s.work.gradient
    x = view(s.r, :, j, p)
    v = potential_and_gradient!(g, s.potential, x)
    dg = 0.0
    @inbounds for k in 1:s.dim # bounds: delta is dim × M × capacity, g has length dim
        dg += delta[k, j, p] * g[k]
    end
    bead = c * (v + dg / 2)
    (d == 0.0 || coupled_forces(s)) && return bead
    H = s.work.hessian
    hessian!(H, s.potential, x)
    G, dHg = 0.0, 0.0
    @inbounds for k in 1:s.dim # bounds: delta is dim × M × capacity, g has length dim, H is dim × dim
        G += g[k]^2
        for l in 1:s.dim
            dHg += delta[k, j, p] * H[k, l] * g[l]
        end
    end
    return bead + d * s.τ^2 * s.λ * (3G + dHg)
end

# The force term of the centroid virial estimator with a pair potential under a fourth-order action:
# τ²λ Σ_j d_j [3 Σ_p |F_p|² + Q_j], with Q_j the scaling derivative along δR.
function centroid_force_virial(s::System, delta::AbstractArray{Float64, 3})
    coupled_forces(s) || return 0.0
    total = 0.0
    for j in 1:s.M
        _, d = action_slice_weights(s.action, j)
        d == 0.0 && continue
        total += d * (3 * load_forces!(s, j) + centroid_slice_force_scaling(s, delta, j))
    end
    return s.τ^2 * s.λ * total
end

# Q of slice j that `load_forces!` has loaded, using centroid displacements `delta[:, j, :]`.
function centroid_slice_force_scaling(s::System, delta::AbstractArray{Float64, 3}, j::Int)
    x, F, present, H = s.work.trial, s.work.forces, s.work.present, s.work.hessian
    n, cell, dim = nparticles(s), s.cell, s.dim
    checkbounds(delta, 1:dim, j, 1:n)
    Q = 0.0
    # bounds: delta checked above; s buffers follow the System shape invariant with p, q ∈ 1:n ≤ capacity, a, b, d ∈ 1:dim
    @inbounds for p in 1:n
        present[p] || continue
        hessian!(H, s.potential, view(x, :, p))
        for a in 1:dim, b in 1:dim
            Q += delta[a, j, p] * H[a, b] * F[b, p]
        end
    end
    Q = fold_interacting_pairs(s, Q) do acc, p, q
        # bounds: delta checked above; s buffers follow the System shape invariant with p, q ∈ 1:n ≤ capacity, d ∈ 1:dim,
        # and dim = 3 for a primitive anisotropic interaction (`check_bead_terms`)
        @inbounds begin
            (present[p] && present[q]) || return acc
            if has_primitive_anisotropic(s.interaction)
                # δR_pq·∇∇U(r)·(F_p - F_q) with the Hessian tensor
                H_pq = pair_hessian_vec(
                    s.interaction,
                    min_image(x[1, p] - x[1, q], cell, 1),
                    min_image(x[2, p] - x[2, q], cell, 2),
                    min_image(x[3, p] - x[3, q], cell, 3),
                )
                return acc + hessian_form(
                    H_pq, delta[1, j, p] - delta[1, j, q], delta[2, j, p] - delta[2, j, q], delta[3, j, p] - delta[3, j, q],
                    F[1, p] - F[1, q], F[2, p] - F[2, q], F[3, p] - F[3, q],
                )
            end
            rr, dRdF, dRr, dFr = 0.0, 0.0, 0.0, 0.0
            for d in 1:dim
                r_d = min_image(x[d, p] - x[d, q], cell, d)
                dR_d = delta[d, j, p] - delta[d, j, q]
                dF_d = F[d, p] - F[d, q]
                rr += r_d^2
                dRdF += dR_d * dF_d
                dRr += dR_d * r_d
                dFr += dF_d * r_d
            end
            g1 = pair_gradient(s.interaction, rr)
            g2 = pair_hessian(s.interaction, rr)
            acc + (rr > 0.0 ? g1 * dRdF + (g2 - g1) * (dRr * dFr / rr) : g1 * dRdF)
        end
    end
    return Q
end

Base.@propagate_inbounds @inline function centroid_pair_virial_bead(
        U::AbstractInteraction, r::AbstractArray{Float64, 3}, delta::AbstractArray{Float64, 3},
        p::Int, q::Int, j::Int, dim::Int, cell::Box, τ::Float64, λ::Float64,
    )
    if is_anisotropic(U)
        rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        ry = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        rz = min_image(r[3, j, p] - r[3, j, q], cell, 3)
        u, gx, gy, gz = pair_value_and_gradient_vec(U, rx, ry, rz)
        return u + 0.5 * (
            gx * (delta[1, j, p] - delta[1, j, q]) +
                gy * (delta[2, j, p] - delta[2, j, q]) +
                gz * (delta[3, j, p] - delta[3, j, q])
        )
    end
    if dim == 3
        rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        ry = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        rz = min_image(r[3, j, p] - r[3, j, q], cell, 3)
        rr = (rx * rx + ry * ry) + rz * rz
        dRr = (delta[1, j, p] - delta[1, j, q]) * rx +
            (delta[2, j, p] - delta[2, j, q]) * ry +
            (delta[3, j, p] - delta[3, j, q]) * rz
    elseif dim == 2
        rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        ry = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        rr = rx * rx + ry * ry
        dRr = (delta[1, j, p] - delta[1, j, q]) * rx +
            (delta[2, j, p] - delta[2, j, q]) * ry
    elseif dim == 1
        rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        rr = rx * rx
        dRr = (delta[1, j, p] - delta[1, j, q]) * rx
    else
        rr, dRr = 0.0, 0.0
        for d in 1:dim
            r_d = min_image(r[d, j, p] - r[d, j, q], cell, d)
            rr += r_d^2
            dRr += (delta[d, j, p] - delta[d, j, q]) * r_d
        end
    end
    u, g = pair_value_and_gradient(U, rr, τ, λ)
    return u + 0.5 * g * dRr
end

# The minimum-image separation of particles p and q at slice j, with zeros beyond `dim`.
Base.@propagate_inbounds @inline pair_separation(r::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, dim::Int, cell::Box) = (
    min_image(r[1, j, p] - r[1, j, q], cell, 1),
    dim >= 2 ? min_image(r[2, j, p] - r[2, j, q], cell, 2) : 0.0,
    dim >= 3 ? min_image(r[3, j, p] - r[3, j, q], cell, 3) : 0.0,
)

# `coefficients` gives (∂_τu, A, B, C) of the link; the parameter derivative of the term passes their derivatives
# (`pair_action_derivative_and_gradients_parameter_derivative`).
Base.@propagate_inbounds @inline function centroid_pair_virial_link(
        U::AbstractInteraction, r::AbstractArray{Float64, 3}, next::AbstractVector{Int},
        delta::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, M::Int, dim::Int,
        cell::Box, τ::Float64, λ::Float64, coefficients::F = pair_action_derivative_and_gradients,
    ) where {F}
    if j < M
        j′, p′, q′ = j + 1, p, q
    else
        j′, p′, q′ = 1, next[p], next[q]
    end
    v = pair_separation(r, p, q, j, dim, cell)
    v′ = pair_separation(r, p′, q′, j′, dim, cell)
    rr, rr′, dd = 0.0, 0.0, 0.0
    for d in 1:dim
        Δ = v′[d] - v[d]
        rr += v[d] * v[d]
        rr′ += v′[d] * v′[d]
        dd += Δ * Δ
    end
    R = interaction_range(U)
    isfinite(R) && (rr > R * R || rr′ > R * R) && return 0.0
    # Check if the relative link crosses the antipode (matching `joint_link` in `link_geometry`).
    possible = !isfinite(R)
    if !possible
        for d in 1:dim
            possible |= abs(r[d, j′, p′] - r[d, j, p]) + abs(r[d, j′, q′] - r[d, j, q]) >= cell.length[d] - 2 * R
        end
    end
    joint = false
    far′, far, DD = 0.0, 0.0, 0.0
    if possible
        for d in 1:dim
            r_d = v[d]
            rp_d = v′[d]
            D = relative_displacement(r[d, j′, p′] - r[d, j, p], r[d, j′, q′] - r[d, j, q], cell, d)
            joint |= abs(D - (rp_d - r_d)) > 0.5 * cell.length[d]
            far′ += (r_d + D)^2
            far += (rp_d - D)^2
            DD += D * D
        end
    end
    r_dot_dr, rp_dot_drp, rp_dot_dr, r_dot_drp = 0.0, 0.0, 0.0, 0.0
    if joint
        use_r = rr <= rr′
        rr_eff, rrp_eff, dd_eff = use_r ? (rr, far′, DD) : (far, rr′, DD)
        for d in 1:dim
            r_d = v[d]
            rp_d = v′[d]
            D = relative_displacement(r[d, j′, p′] - r[d, j, p], r[d, j′, q′] - r[d, j, q], cell, d)
            if use_r
                rp_d = r_d + D
            else
                r_d = rp_d - D
            end
            dr_d = delta[d, j, p] - delta[d, j, q]
            drp_d = delta[d, j′, p′] - delta[d, j′, q′]
            r_dot_dr += r_d * dr_d
            rp_dot_drp += rp_d * drp_d
            rp_dot_dr += rp_d * dr_d
            r_dot_drp += r_d * drp_d
        end
    else
        rr_eff, rrp_eff, dd_eff = rr, rr′, dd
        for d in 1:dim
            r_d = v[d]
            rp_d = v′[d]
            dr_d = delta[d, j, p] - delta[d, j, q]
            drp_d = delta[d, j′, p′] - delta[d, j′, q′]
            r_dot_dr += r_d * dr_d
            rp_dot_drp += rp_d * drp_d
            rp_dot_dr += rp_d * dr_d
            r_dot_drp += r_d * drp_d
        end
    end
    du_dτ, A, B, C = coefficients(U, rr_eff, rrp_eff, dd_eff, τ, λ)
    grad_dot = A * r_dot_dr + B * rp_dot_drp + C * (rp_dot_dr + r_dot_drp)
    return -du_dτ - grad_dot / (2 * τ)
end

# Centroid virial of an anisotropic exact pair propagator on link j → j + 1:
# -∂_τ u - (∇_r u ⋅ δr + ∇_{r′} u ⋅ δr′) / (2τ).
Base.@propagate_inbounds @inline function centroid_pair_virial_vec_link(
        U::AbstractInteraction, r::AbstractArray{Float64, 3}, next::AbstractVector{Int},
        delta::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, M::Int, dim::Int,
        cell::Box, τ::Float64, λ::Float64,
    )
    if j < M
        j′, p′, q′ = j + 1, p, q
    else
        j′, p′, q′ = 1, next[p], next[q]
    end
    rx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
    ry = min_image(r[2, j, p] - r[2, j, q], cell, 2)
    rz = dim >= 3 ? min_image(r[3, j, p] - r[3, j, q], cell, 3) : 0.0
    rx′ = min_image(r[1, j′, p′] - r[1, j′, q′], cell, 1)
    ry′ = min_image(r[2, j′, p′] - r[2, j′, q′], cell, 2)
    rz′ = dim >= 3 ? min_image(r[3, j′, p′] - r[3, j′, q′], cell, 3) : 0.0
    rr = (rx * rx + ry * ry) + rz * rz
    rr′ = (rx′ * rx′ + ry′ * ry′) + rz′ * rz′
    R = interaction_range(U)
    isfinite(R) && (rr > R * R || rr′ > R * R) && return 0.0
    # Handle antipode-crossing relative links identically to `joint_link`.
    possible = !isfinite(R)
    if !possible
        for d in 1:dim
            possible |= abs(r[d, j′, p′] - r[d, j, p]) + abs(r[d, j′, q′] - r[d, j, q]) >= cell.length[d] - 2 * R
        end
    end
    if possible
        Dx = relative_displacement(r[1, j′, p′] - r[1, j, p], r[1, j′, q′] - r[1, j, q], cell, 1)
        Dy = relative_displacement(r[2, j′, p′] - r[2, j, p], r[2, j′, q′] - r[2, j, q], cell, 2)
        Dz = dim >= 3 ? relative_displacement(r[3, j′, p′] - r[3, j, p], r[3, j′, q′] - r[3, j, q], cell, 3) : 0.0
        joint = abs(Dx - (rx′ - rx)) > cell.length[1] / 2 || abs(Dy - (ry′ - ry)) > cell.length[2] / 2 || (dim >= 3 && abs(Dz - (rz′ - rz)) > cell.length[3] / 2)
        if joint
            if rr <= rr′
                rx′, ry′, rz′ = rx + Dx, ry + Dy, rz + Dz
            else
                rx, ry, rz = rx′ - Dx, ry′ - Dy, rz′ - Dz
            end
        end
    end
    du_dτ, gx, gy, gz, gx′, gy′, gz′ = pair_action_derivative_and_gradients_vec(U, rx, ry, rz, rx′, ry′, rz′, τ, λ)
    grad_dot = gx * (delta[1, j, p] - delta[1, j, q]) + gy * (delta[2, j, p] - delta[2, j, q]) +
        gx′ * (delta[1, j′, p′] - delta[1, j′, q′]) + gy′ * (delta[2, j′, p′] - delta[2, j′, q′])
    if dim >= 3
        grad_dot += gz * (delta[3, j, p] - delta[3, j, q]) + gz′ * (delta[3, j′, p′] - delta[3, j′, q′])
    end
    return -du_dτ - grad_dot / (2.0 * τ)
end

# `wj` is the weight c_j of slice j in a bead term of the action (`slice_position_weight`); the link of an
# exact pair propagator carries none.
Base.@propagate_inbounds @inline function centroid_pair_virial_term(
        U::AbstractInteraction, r::AbstractArray{Float64, 3}, next::AbstractVector{Int},
        delta::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, M::Int, dim::Int,
        cell::Box, τ::Float64, λ::Float64, wj::Float64,
    )
    if has_pair_action_gradients(U)
        if is_anisotropic(U)
            return centroid_pair_virial_vec_link(U, r, next, delta, p, q, j, M, dim, cell, τ, λ)
        end
        return centroid_pair_virial_link(U, r, next, delta, p, q, j, M, dim, cell, τ, λ)
    end
    return wj * centroid_pair_virial_bead(U, r, delta, p, q, j, dim, cell, τ, λ)
end

# The centroid virial of the pair (p, q) on slice j under `U`, the terms of a sum each in its own form
# (docs/derivations.md §36): Σₖ over the terms, an exact propagator or a pair action with gradients on its link
# j → j + 1 read jointly, -∂τuₖ - (∇uₖ·δ)/(2τ), and a pair potential at bead j alone, read at the minimum image of the
# bead and weighted by cⱼ, cⱼ (Uₖ(rⱼ) + ½ ∇Uₖ(rⱼ)·δrⱼ). The host loop, the checkerboard fold and the workgroup kernel all
# call it: a fold that holds the pair at bead j (a cell search) holds every nonzero term, since a finite-range exact
# propagator vanishes when either end is beyond its range and a pair potential is read at bead j alone.
Base.@propagate_inbounds @inline centroid_pair_virial(
    U::AbstractInteraction, r::AbstractArray{Float64, 3}, next::AbstractVector{Int},
    delta::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, M::Int, dim::Int,
    cell::Box, τ::Float64, λ::Float64, wj::Float64,
) = sum_terms(t -> centroid_pair_virial_term(t, r, next, delta, p, q, j, M, dim, cell, τ, λ, wj), U)

# `total` plus the centroid virial of the pair (p, q) under the interaction `U` (that of `s` by default)
add_centroid_pair_virials(s::System, delta::AbstractArray{Float64, 3}, p::Int, q::Int, total::Float64) =
    add_centroid_pair_virials(s, s.interaction, delta, p, q, total)
function add_centroid_pair_virials(s::System, U::AbstractInteraction, delta::AbstractArray{Float64, 3}, p::Int, q::Int, total::Float64)
    # the axis loops of a pair unroll when the dimension is a constant
    s.dim == 3 && return add_centroid_pair_virials(s, U, delta, p, q, total, Val(3))
    s.dim == 2 && return add_centroid_pair_virials(s, U, delta, p, q, total, Val(2))
    return add_centroid_pair_virials(s, U, delta, p, q, total, Val(1))
end
function add_centroid_pair_virials(s::System, U::AbstractInteraction, delta::AbstractArray{Float64, 3}, p::Int, q::Int, total::Float64, ::Val{D}) where {D}
    M, dim, cell, τ, λ = s.M, D, s.cell, s.τ, s.λ
    checkbounds(delta, 1:dim, 1:M, 1:nparticles(s))
    # bounds: delta checked above; s.r and s.next follow the System shape invariant with p, q ∈ 1:N, j ∈ 1:M
    @inbounds for j in 1:M
        wj = slice_position_weight(s, j)
        total += centroid_pair_virial(U, s.r, s.next, delta, p, q, j, M, dim, cell, τ, λ, wj)
    end
    return total
end

# One coordinate of the link from bead (p, j) to its successor (p′, j′) as the centroid virial needs it: the mean and
# the variance of the unwrapped link Δ + nL over the images n that the weight of the link gives it
# (docs/derivations.md §9.1). Given the positions on the torus the images of different links are independent, and the
# estimator is linear in the unwrapped links except for the squared winding, so its conditional expectation takes the
# mean link in place of the minimum-image one and adds the variance to the squared winding. A link shorter than `g.radius`
# has no image that weighs: its mean is the minimum-image link and its variance zero. With `Val(false)` every link is
# taken at its minimum image, which is exact when the longest of them is shorter than `g.radius`.
Base.@propagate_inbounds link_mean_variance(::Val{false}, r, d::Int, p′::Int, j′::Int, p::Int, j::Int, g::LinkImages) =
    (min_image_axis(r[d, j′, p′] - r[d, j, p], g.fold, g.inverse), 0.0)
Base.@propagate_inbounds function link_mean_variance(::Val{true}, r, d::Int, p′::Int, j′::Int, p::Int, j::Int, g::LinkImages)
    Δ = min_image_axis(r[d, j′, p′] - r[d, j, p], g.fold, g.inverse)
    abs(Δ) < g.radius && return Δ, 0.0
    return image_link(g, Δ)
end

# the longest minimum-image link of the pass that takes every link at its minimum image
@inline note_reach(::Val{false}, reach::Float64, m::Float64) = ifelse(abs(m) > reach, abs(m), reach)
@inline note_reach(::Val{true}, reach::Float64, m::Float64) = reach

# the variance of the pass that takes every link at its minimum image is zero
@inline add_variance(::Val{false}, total::Float64, v::Float64) = total
@inline add_variance(::Val{true}, total::Float64, v::Float64) = total + v
@inline hold_variance!(::Val{false}, ring, i::Int, v::Float64) = nothing
@inline hold_variance!(::Val{true}, ring, i::Int, v::Float64) = (ring[i] = v; nothing)

# Single-pass O(N M) windowed centroid deviations δR_{p,j}^{(W)} = R_{p,j} - (1/W) Σ_{m=0}^{W-1} R_{p,j+m}
# and kinetic term dN/(2Wτ) - Σ_{p,j} (R_{p,j+W} - R_{p,j})·(R_{p,j+1} - R_{p,j})/(4λWτ²M)
# for a fixed window 1 ≤ W ≤ M along permutation cycles. Every link is taken at its minimum image when no link is
# long enough for another image to weigh, and at its mean over the images otherwise (`link_mean_variance`).
function centroid_window_kinetic!(e::CentroidVirialEnergy, s::System, W::Int)
    c = 1 / (4 * s.λ * s.τ)
    cell = s.cell
    g_min = LinkImages(min_periodic_length(cell), c)
    gs = (LinkImages(cell.length[1], c), LinkImages(cell.length[2], c), LinkImages(cell.length[3], c))
    if typical_links_vanish(g_min)
        kinetic, reach = window_kinetic!(e, s, W, Val(false), gs)
        reach < g_min.radius && return kinetic
    end
    return first(window_kinetic!(e, s, W, Val(true), gs))
end

function window_kinetic!(e::CentroidVirialEnergy, s::System, W::Int, mode, gs::NTuple{3, LinkImages})
    n = nparticles(s)
    n == 0 && return 0.0, 0.0
    dim, M, λ, τ = s.dim, s.M, s.λ, s.τ
    visited, delta = e.visited, e.delta
    checkbounds(delta, 1:dim, 1:M, 1:n)
    checkbounds(visited, 1:n)
    invW = inv(Float64(W))
    # bounds: e's buffers checked above; s's arrays follow the System shape invariant
    @inbounds for p in 1:n
        visited[p] = false
    end
    ring = e.links
    checkbounds(ring, 1:(2 * M))
    t2_sum = 0.0
    reach = 0.0
    @inbounds for p0 in 1:n
        visited[p0] && continue
        p = p0
        while true
            visited[p] = true
            p = s.next[p]
            p == p0 && break
        end
        for d in 1:dim
            gd = gs[d]
            u_tail = 0.0
            u_head = 0.0
            win_sum = 0.0
            ph, jh = p0, 1
            # The first W links, held until the tail reaches them. The head link of every later step is held
            # in the slot of the link that the tail has just used, so each link is evaluated once, bar the W
            # that the head meets again as it wraps round the cycle.
            for k in 1:W
                win_sum += u_head
                ph′, jh′ = successor(s, ph, jh)
                m, v = link_mean_variance(mode, s.r, d, ph′, jh′, ph, jh, gd)
                reach = note_reach(mode, reach, m)
                ring[k] = m
                hold_variance!(mode, ring, M + k, v)
                u_head += m
                ph, jh = ph′, jh′
            end
            pt, jt = p0, 1
            slot = 1
            while true
                pt′, jt′ = successor(s, pt, jt)
                v1, var1 = ring[slot], ring[M + slot]
                vW = u_head - u_tail
                # the window starts with this link, so the mean of vW v1 adds the variance of v1
                t2_sum = add_variance(mode, t2_sum + vW * v1, var1)
                delta[d, jt, pt] = u_tail - win_sum * invW
                win_sum += u_head - u_tail
                u_tail += v1
                ph′, jh′ = successor(s, ph, jh)
                m, v = link_mean_variance(mode, s.r, d, ph′, jh′, ph, jh, gd)
                reach = note_reach(mode, reach, m)
                ring[slot] = m
                hold_variance!(mode, ring, M + slot, v)
                u_head += m
                slot = slot == W ? 1 : slot + 1
                pt, jt = pt′, jt′
                ph, jh = ph′, jh′
                pt == p0 && jt == 1 && break
            end
        end
    end
    return dim * n / (2 * W * τ) - t2_sum / (4 * λ * W * τ^2 * M), reach
end

# Unwrap every permutation cycle of `s`, fill `e.delta` with the centroid deviations
# δR_{p,j} = u_{p,j} - ū_C (or δR_{p,j}^{(W)} when e.window > 0), and return the kinetic term.
function centroid_cycle_kinetic!(e::CentroidVirialEnergy, s::System)
    e.window > 0 && return centroid_window_kinetic!(e, s, e.window)
    c = 1 / (4 * s.λ * s.τ)
    cell = s.cell
    g_min = LinkImages(min_periodic_length(cell), c)
    gs = (LinkImages(cell.length[1], c), LinkImages(cell.length[2], c), LinkImages(cell.length[3], c))
    if typical_links_vanish(g_min)
        kinetic, reach = cycle_kinetic!(e, s, Val(false), gs)
        reach < g_min.radius && return kinetic
    end
    return first(cycle_kinetic!(e, s, Val(true), gs))
end

function cycle_kinetic!(e::CentroidVirialEnergy, s::System, mode, gs::NTuple{3, LinkImages})
    n = nparticles(s)
    n == 0 && return 0.0, 0.0
    dim, M, cell, β, λ = s.dim, s.M, s.cell, s.β, s.λ
    visited, delta, pos, mean_u = e.visited, e.delta, e.pos, e.mean_u
    checkbounds(delta, 1:dim, 1:M, 1:n)
    checkbounds(visited, 1:n)
    checkbounds(pos, 1:dim)
    checkbounds(mean_u, 1:dim)
    # bounds: e's buffers checked above; s's arrays follow the System shape invariant
    @inbounds for p in 1:n
        visited[p] = false
    end
    kinetic = 0.0
    reach = 0.0
    @inbounds for p0 in 1:n
        visited[p0] && continue
        for d in 1:dim
            pos[d] = 0.0
        end
        p = p0
        l = 0
        spread = 0.0
        while true
            visited[p] = true
            l += 1
            for j in 1:M
                for d in 1:dim
                    delta[d, j, p] = pos[d]
                end
                p′, j′ = successor(s, p, j)
                for d in 1:dim
                    m, v = link_mean_variance(mode, s.r, d, p′, j′, p, j, gs[d])
                    pos[d] += m
                    spread = add_variance(mode, spread, v)
                    reach = note_reach(mode, reach, m)
                end
            end
            p = s.next[p]
            p == p0 && break
        end
        # The total unwrapped displacement W_{C,d} L_d. Without images it is an integer multiple of L_d,
        # snapped to remove the drift of the sum. With images the links are means over them and the squared
        # winding has the variance of the images added: ⟨|W_C · L|²⟩ = |Σ mean links|² + Σ variances.
        w2 = spread
        for d in 1:dim
            if spread == 0.0
                Ld = cell.length[d]
                pos[d] = isfinite(Ld) ? Ld * round(pos[d] / Ld) : 0.0
            end
            w2 += pos[d]^2
            mean_u[d] = 0.0
        end
        kinetic += dim / (2 * β) - w2 / (4 * λ * β^2 * l)
        # Subtract linear winding drift (k / L_C) W_C L to form u_k, and accumulate its mean.
        L_C = l * M
        inv_LC = inv(Float64(L_C))
        k = 0
        p = p0
        while true
            for j in 1:M
                frac = k * inv_LC
                for d in 1:dim
                    u = delta[d, j, p] - frac * pos[d]
                    delta[d, j, p] = u
                    mean_u[d] += u
                end
                k += 1
            end
            p = s.next[p]
            p == p0 && break
        end
        for d in 1:dim
            mean_u[d] *= inv_LC
        end
        # Subtract cycle centroid ū_C to obtain δR_{p,j} = u_{p,j} - ū_C.
        p = p0
        while true
            for j in 1:M
                for d in 1:dim
                    delta[d, j, p] -= mean_u[d]
                end
            end
            p = s.next[p]
            p == p0 && break
        end
    end
    return kinetic, reach
end

function centroid_virial_energy(e::CentroidVirialEnergy, s::System)
    n = nparticles(s)
    n == 0 && return 0.0
    M = s.M
    delta = e.delta
    kinetic = centroid_cycle_kinetic!(e, s)
    pot = n * M * interaction_self_energy(s.interaction)
    if !(s.potential isa NoPotential)
        # bounds: p ∈ 1:n, j ∈ 1:M; delta checked in centroid_cycle_kinetic! and s arrays by System shape invariant
        @inbounds for p in 1:n, j in 1:M
            pot += centroid_virial_potential(s.action, s, delta, j, p)
        end
    end
    pot = fold_interacting_pairs(s, pot) do acc, p, q
        add_centroid_pair_virials(s, delta, p, q, acc)
    end
    pot += centroid_force_virial(s, delta)
    tail = 0.5 * n * (n - 1) * interaction_tail_energy(s.interaction)
    return kinetic + pot / M + tail
end

"""
    Density(s; nbins, window)

Histogram of bead positions on a regular grid of `nbins` per dimension over the box. Along an
[`Open`](@ref) axis the grid covers a window centred on the origin: `window` is its length, one number
for every open axis or a tuple with one per open axis, and by default twelve cloud sizes of one
particle ([`cloud_size`](@ref PathIntegralMonteCarlo.cloud_size)), six on either side. A bead outside
the window is in no bin, and [`outside_fraction`](@ref) reads the fraction of them. Under
the [`TakahashiImada`](@ref) action every bead is binned at x + (τ²λ/6)∇V(x). On
[`OpenTime`](@ref) (PIGS) systems only the middle slice `cld(M, 2)` is sampled (using the
single-slice fourth-order shift under [`Chin`](@ref), docs/derivations.md §31, §54).
`distribution(d)` returns the bin-centre axes and the number density, which integrates to N
times one minus the fraction outside the window, with its error.

The histogram holds `nbins^dim` points, and its error analysis keeps 64 block histograms of
that size (`HistogramAccumulator`), 512 bytes per point. The default `nbins` keeps the grid at
no more than 10⁴ points: 100 per axis in one and two dimensions, 21 in three (9261 points),
⌊10^(4/dim)⌋ in general, about 5 MB. An `nbins` given explicitly is used as given up to 10⁶
points, 512 MB: `nbins = 64` in three dimensions takes 134 MB, and a larger grid throws an
`ArgumentError`.
"""
struct Density{H <: HistogramAccumulator, A <: RatioAccumulator}
    nbins::Int
    window::Box
    M::Int
    acc::H     # nbins^dim points over one shared denominator, the samples
    outside::A # the beads outside the window over all beads
end

"""Default bins per axis of `Density`: at most 100, and at most 10⁴ points in `dim` dimensions."""
default_density_bins(dim::Int) = min(100, floor(Int, 1.0e4^(1 / dim)))

Density(s::System; kwargs...) = Density(SystemFacts(s); kwargs...)
@noinline function Density(f::SystemFacts; nbins::Integer = default_density_bins(f.dim), window = ())
    h = Density(Int(nbins), observation_window(f, window), f.M, HistogramAccumulator(grid_shape(nbins, f.dim)), RatioAccumulator())
    check_observable(h, f)
    return h
end

function check_observable(h::Density, f::SystemFacts)
    h.M == f.M && fits_window(h.window, f) ||
        throw(ArgumentError("Density was built for a different box, dimension or bead count"))
    return nothing
end

# The dimension is checked and the histogram index stays bounds-checked: `observe!` is public and
# may be called with a system other than the one the histogram was sized for.
function observe!(h::Density, s::System)
    # read once: N lives in a Ref, which the compiler reloads after every store to the
    # histogram unless it is a local
    N = nparticles(s)
    s.dim == h.window.dim || throw(BoundsError(h.window.length, s.dim))
    cell_vol = bin_volume(h.window, h.nbins)
    if is_open_time(s)
        outside = bin_slice!(h, middle_observed_slice(s), N, s.cell, 1 / cell_vol)
        push!(h.outside, outside * cell_vol, Float64(N))
        add_denominator!(h.acc, 1, 1.0)
        end_sample!(h.acc)
        return nothing
    end
    base = 1 / (h.M * cell_vol)
    outside = 0.0
    for j in 1:s.M
        weight = s.action isa Chin ? slice_position_weight(s, j) * base : base
        outside += bin_slice!(h, observed_slice(s, j), N, s.cell, weight)
    end
    push!(h.outside, outside * cell_vol, Float64(N))
    add_denominator!(h.acc, 1, 1.0)
    end_sample!(h.acc)
    return nothing
end

# Add the `N` beads `x` of one slice with the weight `weight` each, and return the weight of those outside the window.
@inline function bin_slice!(h::Density, x::AbstractMatrix{Float64}, N::Int, cell::Box, weight::Float64)
    outside = 0.0
    for p in 1:N
        bin = window_bin(x, p, h.window, cell, h.nbins)
        bin > 0 ? add_numerator!(h.acc, bin, weight) : (outside += weight)
    end
    return outside
end

# The box an observable of a system with the facts `f` takes its volume and its grid from: the cell, with each open
# axis cut to a window centred on the origin. `window` holds the lengths along the open axes, one number for all of
# them or a tuple with one each, and is empty for the default of 2 `OPEN_GRID_SIGMAS` cloud sizes. Its sides along
# the open axes are no periods: distances and wraps take the cell of the system.
function observation_window(f::SystemFacts, window)
    check_window(window, f.dim - n_periodic_axes(f.cell))
    is_all_periodic(f.cell) && return f.cell
    lengths = f.cell.length
    sides = ntuple(Val(3)) do d
        d > f.dim || isfinite(lengths[d]) ? lengths[d] : window_length(window, f, d, count(k -> !isfinite(lengths[k]), 1:d))
    end
    f.dim == 1 && return Box(Periodic(sides[1]))
    f.dim == 2 && return Box(Periodic(sides[1]), Periodic(sides[2]))
    return Box(Periodic(sides[1]), Periodic(sides[2]), Periodic(sides[3]))
end

# The length of the window along axis `d`, the `k`-th open one.
window_length(::Tuple{}, f::SystemFacts, d::Int, ::Int) = 2 * OPEN_GRID_SIGMAS * f.axis_cloud_sizes[d]
window_length(window::Real, ::SystemFacts, ::Int, ::Int) = Float64(window)
window_length(window::Tuple{Vararg{Real}}, ::SystemFacts, ::Int, k::Int) = map(Float64, window)[k]

check_window(::Tuple{}, ::Int) = nothing
function check_window(window::Real, open_axes::Int)
    open_axes > 0 || throw(ArgumentError("a window is the length along the open axes, and the cell has none"))
    return check_window_length(window)
end
function check_window(window::Tuple{Vararg{Real}}, open_axes::Int)
    length(window) == open_axes || throw(ArgumentError("a window needs one length per open axis, got $(length(window)) for $open_axes"))
    return foreach(check_window_length, window)
end
check_window_length(side::Real) =
    0 < side < Inf ? nothing : throw(ArgumentError("the length of a window must be positive and finite, got $side"))

# Whether `window` has the sides of the cell along the periodic axes of the system with the facts `f`.
fits_window(window::Box, f::SystemFacts) =
    window.dim == f.dim && all(d -> !isfinite(f.cell.length[d]) || window.length[d] == f.cell.length[d], 1:f.dim)

"""
    outside_fraction(o) -> (; mean, error, effective_samples, slow_excess, chains, plateau)

Fraction of the beads outside the window of a [`Density`](@ref), a `WindingSuperfluidFraction(s, Cells(nbins))` or a
`RegionDensityMatrix(s, moves, Cells(nbins))`, which the grid of `o` does not hold, over the closed configurations that
`o` has sampled, with its error. It is zero in a cell without an [`Open`](@ref) axis. Widen the `window` of `o` when it
is not small: a cloud that a repulsion spreads can be far wider than the default. Throws an `ArgumentError` with fewer
than two samples.
"""
function outside_fraction end
outside_fraction(h::Density) = estimate(h.outside)

Base.show(io::IO, h::Density) = show_grid(io, "Density", h.nbins, h.window, h.outside)

# An observable on a grid: its bins per axis, the sides they cover, and the beads it does not hold.
function show_grid(io::IO, name::String, nbins::Int, window::Box, outside::RatioAccumulator)
    print(io, name, "(", nbins, " bins per axis over ")
    for d in 1:window.dim
        d > 1 && print(io, " × ")
        print(io, window.length[d])
    end
    beads = pooled_levels(outside.denominator).total
    beads > 0 && print(io, ", ", pooled_levels(outside.numerator).total / beads, " of the beads outside")
    print(io, ")")
    return nothing
end

# Volume of one bin of the regular grid of `nbins` per coordinate over `cell`.
bin_volume(cell::Box, nbins::Int) =
    is_cubic(cell) ? (cell.length[1] / nbins)^cell.dim : volume(cell) / pow_dim(nbins, cell.dim)

"""
Linear index, in column-major order, of the bin of the regular grid of `nbins` per
coordinate over the cell `cell` that holds column `p` of the positions `x`. A position on
the upper face counts in the last bin, and one beyond a face in the edge bin.
"""
@inline function box_bin(x::AbstractMatrix{Float64}, p::Int, cell::Box, nbins::Int)
    index, stride = 1, 1
    for d in 1:cell.dim
        Δ = cell.length[d] / nbins
        i = clamped_floor((x[d, p] + cell.length[d] / 2) / Δ, 0, nbins - 1)
        index += i * stride
        stride *= nbins
    end
    return index
end

# `box_bin` over the `window` of an observable, and 0 for a position beyond it along an open axis of `cell`.
@inline function window_bin(x::AbstractMatrix{Float64}, p::Int, window::Box, cell::Box, nbins::Int)
    for d in 1:cell.dim
        isfinite(cell.length[d]) || abs(x[d, p]) <= window.length[d] / 2 || return 0
    end
    return box_bin(x, p, window, nbins)
end

"""Centres of the `nbins` bins of a box coordinate, from -L/2 to L/2."""
function box_bin_centres(L::Float64, nbins::Int)
    Δ = L / nbins
    return range(-L / 2 + Δ / 2; step = Δ, length = nbins)
end

"""
    Cells(nbins)

The regular grid of `nbins` cells per axis over the box, `nbins^dim` cells in all, which along an
[`Open`](@ref) axis covers the `window` of the observable that takes it: the
regions of a [`RegionDensityMatrix`](@ref) that resolve the one-body density matrix ρ(x, x′)
in position, and the grid of the local profile of a [`WindingSuperfluidFraction`](@ref). Cell
k is bin k of a [`Density`](@ref) with the same `nbins`, in column-major order. Throws an
`ArgumentError` unless `nbins` ≥ 1; the observable checks that the grid fits its memory
bound.
"""
struct Cells
    nbins::Int
    function Cells(nbins::Integer)
        nbins >= 1 || throw(ArgumentError("a grid of cells needs nbins ≥ 1, got $nbins"))
        return new(Int(nbins))
    end
end

"""
    OscillatorBasis(; length, nmax)

Cartesian product of three-dimensional harmonic-oscillator orbitals with quantum numbers
`0:nmax` on each axis. `length` is the oscillator length in the units of the system. The
orbitals are restricted to the finite simulation box; their overlap matrix is computed when
the basis is passed to [`RegionDensityMatrix`](@ref), which uses a generalized eigenproblem.
Throws an `ArgumentError` unless `length` is positive and finite and `nmax` is non-negative.
"""
struct OscillatorBasis{Q <: AbstractVector{NTuple{3, Int}}, V <: AbstractVector{Float64}}
    oscillator_length::Float64
    nmax::Int
    quantum_numbers::Q
    normalization::V
end
derived_fields(::Type{<:OscillatorBasis}) = (:normalization,)

function OscillatorBasis(; length::Real, nmax::Integer)
    a = Float64(length)
    isfinite(a) && a > 0 || throw(ArgumentError("oscillator length must be positive and finite, got $length"))
    0 <= nmax <= 10 || throw(ArgumentError("nmax must be between 0 and 10, got $nmax"))
    n = Int(nmax)
    quantum_numbers = [(nx, ny, nz) for nz in 0:n for ny in 0:n for nx in 0:n]
    normalization = [1 / sqrt(2.0^j * factorial(j) * sqrt(π) * a) for j in 0:n]
    return OscillatorBasis(a, n, quantum_numbers, normalization)
end

"""Centres of the `nbins` bins of a distance from 0 to `rmax`."""
function radial_bin_centres(rmax::Float64, nbins::Int)
    Δ = rmax / nbins
    return range(Δ / 2; step = Δ, length = nbins)
end

"""
    distribution(o) -> (; axis, mean, error, slow_excess, chains, plateau)

The histogram or profile an observable has accumulated: the axis of its points (bin
centres, times, lengths), the normalised value at each point, and the standard error of each
value, corrected for autocorrelation by batch means over 32 to 63 blocks of the run
(`HistogramAccumulator`), with the tests of the whole histogram that `estimate` of a
`HistogramAccumulator` states: `slow_excess`, `chains` and `plateau` are scalars, and the
error of each point is at least the scatter of its chain means when 4 or more chains are pooled. A value that is a ratio of two averages, a histogram normalised by
its total or a profile by a density, has the error of the ratio, covariance included. The
errors of different points are correlated through the shared configurations and the
normalisation. Destructuring into two names reads the axis and the values. Throws an
`ArgumentError` with fewer than two samples. The scalar summary of an observable, with its
error, is [`estimate`](@ref).
"""
function distribution end

"""
    covariance(o; points)

Covariance matrix of selected points of `distribution(o)`, in the order of `points`. The
matrix includes correlations from shared configurations, histogram normalisation and any
pointwise denominators. Select only points needed for a fit because storage grows
quadratically with their number.
"""
function covariance end

"""
    distribution(d::Density) -> (; axis, mean, error, slow_excess, chains, plateau, axes)

Bin centres along the first coordinate (`axis`), per-axis bin centres (`axes`, one range per
dimension), and the number density on the `nbins^dim` grid as a vector in column-major order,
with its error, so that `reshape(mean, ntuple(_ -> length(axis), dim))` is `n[i₁, …, i_dim]`.
It is normalised so that its integral over the grid is the particle number, less the part
[`outside_fraction`](@ref) gives.
"""
function distribution(h::Density)
    (; mean, error, slow_excess, chains, plateau) = estimate(h.acc)
    axes = [box_bin_centres(h.window.length[d], h.nbins) for d in 1:h.window.dim]
    return (; axis = axes[1], mean, error, slow_excess, chains, plateau, axes)
end

"""
    PairDistance(s; nbins = 100, rmax = L / 2)

Histogram of minimum-image pair distances over all slices and pairs, and the mean square
pair distance ⟨|rₚ - r_q|²⟩ per pair. Under the [`TakahashiImada`](@ref) action every bead is
read at x + (τ²λ/6)∇V(x). On [`OpenTime`](@ref) (PIGS) systems only the middle slice
`cld(M, 2)` is sampled (using the single-slice fourth-order shift under [`Chin`](@ref),
docs/derivations.md §31, §54). `estimate(g)` returns the mean square distance with its error;
`distribution(g)` returns bin centres and the normalised distance distribution with its
error. In the [`GrandCanonical`](@ref) ensemble both are averages per pair over the ensemble,
⟨Σ_pairs |rₚ - r_q|²⟩/⟨N(N - 1)/2⟩ for the estimate, so a configuration counts with its
number of pairs. The histogram counts the pairs closer than `rmax` through the cell list
under the same conditions as [`PairCorrelation`](@ref), with counts equal to those of the scan
over all pairs, and the mean square distance is summed over all pairs in O(N log N) per slice.
The system must be able to hold two particles.
"""
struct PairDistance{H <: HistogramAccumulator, A}
    rmax::Float64
    profile::H   # nbins points over one shared denominator, the pairs counted
    acc::A
end

# Default radial histogram cutoff: L/2 on periodic and mixed cells, or CLOUD_MARGIN cloud sizes on all-open cells.
@inline function default_rmax(f::SystemFacts)
    halfL = min_periodic_half(f.cell)
    return isfinite(halfL) ? halfL : CLOUD_MARGIN * f.cloud_size
end

# The accumulator type depends on the ensemble, so the method of the System passes the accumulator.
PairDistance(s::System; kwargs...) = PairDistance(SystemFacts(s), per_particle_accumulator(s.ensemble); kwargs...)
@noinline function PairDistance(f::SystemFacts, acc; nbins::Integer = 100, rmax::Real = default_rmax(f))
    nbins >= 1 || throw(ArgumentError("nbins must be positive"))
    0 < rmax < Inf || throw(ArgumentError("rmax must be positive and finite, got $rmax"))
    g = PairDistance(Float64(rmax), HistogramAccumulator(Int(nbins)), acc)
    check_observable(g, f)
    return g
end

function check_observable(g::PairDistance, f::SystemFacts)
    f.capacity >= 2 || throw(ArgumentError("pair correlations need at least two particles"))
    fits_ensemble(g.acc, f) || throw(ArgumentError("PairDistance was built for a different ensemble"))
    return nothing
end

function observe!(g::PairDistance, s::System)
    nbins = npoints(g.profile)
    Δ = g.rmax / nbins
    rr_max = g.rmax * g.rmax * (1 + 1.0e-9)
    total, counted = 0.0, 0.0
    n = nparticles(s)
    # the histogram of one pair at squared distance rr and slice weight w; the folds are inlined so that the closure,
    # which holds the histogram, is not copied to memory for the call
    bin! = function (counted, rr, w)
        i = floor(Int, sqrt(rr) / Δ) + 1
        if i <= nbins
            add_numerator!(g.profile, i, w / Δ)
            counted += w
        end
        return counted
    end
    if is_open_time(s)
        x = middle_observed_slice(s)
        total = sum_pair_squared_distances!(s.work.pair_rr, x, n, s.cell)
        counted = @inline fold_slice_pairs(bin!, x, n, s.cell, s.work.pair_rr, rr_max, 1.0, 0.0)
        add_denominator!(g.profile, 1, counted)
        end_sample!(g.profile)
        push_ratio!(g.acc, total, Float64(n * (n - 1) ÷ 2))
        return nothing
    end
    use_cells = pair_histogram_uses_cells(g.rmax, s)
    for j in 1:s.M
        x = observed_slice(s, j)
        w = slice_position_weight(s, j)
        total += w * sum_pair_squared_distances!(s.work.pair_rr, x, n, s.cell)
        use_cells || (counted = @inline fold_slice_pairs(bin!, x, n, s.cell, s.work.pair_rr, rr_max, w, counted))
    end
    use_cells && (counted = @inline fold_cell_pairs(bin!, s, g.rmax, rr_max, counted))
    add_denominator!(g.profile, 1, counted)
    end_sample!(g.profile)
    push_ratio!(g.acc, total, Float64(s.M * n * (n - 1) ÷ 2))
    return nothing
end

estimate(g::PairDistance) = estimate(g.acc)

"""
    distribution(g::PairDistance) -> (; axis, mean, error, slow_excess, chains, plateau)

Bin centres r and the probability density P(r) of the pair distance (per pair and slice),
conditioned on a distance below `rmax`, with its error: pairs farther apart are not counted.
It is the histogram summed over the samples divided by its sum, ⟨histogram⟩/⟨pairs below
rmax⟩, so in the [`GrandCanonical`](@ref) ensemble each configuration counts with its number
of pairs. On the torus distances reach L√dim/2, so the default `rmax = L/2` cuts off the
corners of the box. Throws an `ArgumentError` when no pair was ever closer than `rmax`.
"""
function distribution(g::PairDistance)
    (; mean, error, slow_excess, chains, plateau) = estimate(g.profile)
    return (; axis = radial_bin_centres(g.rmax, npoints(g.profile)), mean, error, slow_excess, chains, plateau)
end

# Spherical shell volume V_shell(i) = ω_d ((i Δ)^d - ((i - 1) Δ)^d) for bin i of width Δ.
@inline function radial_shell_volume(dim::Int, Δ::Float64, i::Int)
    if dim == 1
        return 2.0 * Δ
    elseif dim == 2
        return Float64(π) * Δ * Δ * (2 * i - 1)
    elseif dim == 3
        return (4.0 * Float64(π) / 3.0) * Δ * Δ * Δ * (3 * i * i - 3 * i + 1)
    else
        r_hi = i * Δ
        r_lo = (i - 1) * Δ
        return unit_ball_volume(dim) * (r_hi^dim - r_lo^dim)
    end
end

"""
    PairCorrelation(s; nbins = 100, rmax = L / 2)

Radial distribution function g(r) over minimum-image pair distances r < `rmax` (with
`rmax ≤ L / 2`), normalised so that an uncorrelated uniform gas has g(r) = 1:
g(rᵢ) = (2 L^d / V_shell(i)) ⟨nᵢ⟩ / ⟨N(N - 1)⟩, where nᵢ is the number of unordered pairs
per slice in radial shell i of width Δ = rmax / nbins and volume V_shell(i). Under the
[`TakahashiImada`](@ref) action every bead is read at x + (τ²λ/6)∇V(x). On [`OpenTime`](@ref)
(PIGS) systems only the middle slice `cld(M, 2)` is sampled (using the single-slice
fourth-order shift under [`Chin`](@ref), docs/derivations.md §31, §54). When the system's
cell list is ready under the [`Primitive`](@ref) action and the search neighborhood
for `rmax` is cheaper to read than the scan (the cost decision of the cell list), pairs are collected through the cell list, in
O(N) per slice, with bit-identical histogram counts to the O(N²) scan. `distribution(g)` returns bin centres and
g(r) with its error. The system must be able to hold two particles.
"""
struct PairCorrelation{H <: HistogramAccumulator}
    rmax::Float64
    cell::Box
    profile::H   # nbins points over one shared denominator: M * N * (N - 1)
end

PairCorrelation(s::System; kwargs...) = PairCorrelation(SystemFacts(s); kwargs...)
@noinline function PairCorrelation(f::SystemFacts; nbins::Integer = 100, rmax::Real = min_periodic_half(f.cell))
    refuse_open_axes("PairCorrelation", f)
    nbins >= 1 || throw(ArgumentError("nbins must be positive"))
    0 < rmax <= min_periodic_half(f.cell) || throw(ArgumentError("rmax must satisfy 0 < rmax <= L / 2, got $rmax"))
    g = PairCorrelation(Float64(rmax), f.cell, HistogramAccumulator(Int(nbins)))
    check_observable(g, f)
    return g
end

function check_observable(g::PairCorrelation, f::SystemFacts)
    f.capacity >= 2 || throw(ArgumentError("pair correlations need at least two particles"))
    g.cell == f.cell ||
        throw(ArgumentError("PairCorrelation was built for a different box or dimension"))
    return nothing
end

# Whether the cell list serves a histogram of the bead pairs closer than `rmax` (ADR 0123): the
# beads are read as stored (Primitive) and, for most worldlines, the cost decision of `cell_window` at
# their centre bead takes the cells. The histogram is a sweep over all worldlines in one of two loop
# orders (by worldline, or by slice), so the decision of the sweep is the majority of the decisions of
# its queries, read on at most 64 worldlines spread evenly over the labels (the decision changes the
# speed, not the histogram); inside the worldline sweep a worldline whose decision is the scan lists all
# later ones.
function pair_histogram_uses_cells(rmax::Float64, s::System)
    n = nparticles(s)
    if !(n >= 2 && cells_ready(s) && s.action isa Primitive)
        count_queries!(s.cells, QueryKind.Pairs, 0, max(n - 1, 0))
        return false
    end
    jc = centre_slice(s)
    stride = cld(n - 1, 64)
    ncells = nsampled = 0
    for p in 1:stride:(n - 1)
        # bounds: p ∈ 1:n ⊆ 1:capacity
        reach = rmax * (1 + 1.0e-9) + @inbounds(s.radius[p])
        ncells += window_choice(s, view(s.r, :, jc, p), reach, QueryKind.Pairs)[1] > 0
        nsampled += 1
    end
    uses = 2 * ncells >= nsampled
    # the sweep by slice answers all n - 1 queries by the scan; the sweep by worldline counts its own
    uses || count_queries!(s.cells, QueryKind.Pairs, 0, n - 1)
    return uses
end

# Fold `f(acc, rr, w)` over the pairs p < q of the beads `x` of one slice, in the order of p
# then q, whose squared minimum-image distance rr is at most `rr_max`; `w` is the slice weight.
function fold_slice_pairs(
        f::F, x::AbstractMatrix{Float64}, n::Int, cell::Box,
        rr_buf::AbstractVector{Float64}, rr_max::Float64, w::Float64, init,
    ) where {F}
    acc = init
    # bounds: p, q ∈ 1:n under the System shape invariant
    @inbounds for p in 1:(n - 1)
        matrix_squared_distances!(rr_buf, x, p, cell, n)
        for q in (p + 1):n
            rr = rr_buf[q]
            rr <= rr_max || continue
            acc = @inline f(acc, rr, w)
        end
    end
    return acc
end

# Fold `f(acc, rr, 1.0)` over every pair of beads on a common slice of different worldlines
# with squared distance at most `rr_max` ≤ (1 + 10⁻⁹)² rmax², visiting only the worldlines the
# cell list lists within reach (`collect_pairs_within_cells!`). Needs `pair_histogram_uses_cells`.
# The pairs are those of `fold_slice_pairs` with the slice weight 1 (Primitive), ordered by
# worldline pair first.
function fold_cell_pairs(f::F, s::System, rmax::Float64, rr_max::Float64, init) where {F}
    near = s.work.near
    rr_buf = s.work.pair_rr
    n, M = nparticles(s), s.M
    jc = centre_slice(s)
    rmax_pad = rmax * (1 + 1.0e-9)
    acc = init
    # bounds: p, q ∈ 1:n, j ∈ 1:M, and near[1:n_cand] ⊆ 1:n
    @inbounds for p in 1:(n - 1)
        kp = query_window(s, view(s.r, :, jc, p), rmax_pad + s.radius[p], QueryKind.Pairs)
        n_cand = if kp[1] > 0
            collect_pairs_within_cells!(s, p, rmax, kp)
        else
            for q in (p + 1):n
                near[q - p] = q
            end
            n - p
        end
        for idx in 1:n_cand
            q = near[idx]
            worldline_squared_distances!(rr_buf, s.r, p, s.r, q, s.cell, M)
            for j in 1:M
                rr = rr_buf[j]
                rr <= rr_max || continue
                acc = @inline f(acc, rr, 1.0)
            end
        end
    end
    return acc
end

@inline function bead_squared_distance(
        r::AbstractArray{Float64, 3}, p::Int, q::Int, j::Int, cell::Box, dim::Int,
    )
    # bounds: p, q ∈ 1:N, j ∈ 1:M, d ∈ 1:dim under the System shape invariant
    @inbounds if dim == 3
        dx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        dy = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        dz = min_image(r[3, j, p] - r[3, j, q], cell, 3)
        return (dx * dx + dy * dy) + dz * dz
    elseif dim == 2
        dx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        dy = min_image(r[2, j, p] - r[2, j, q], cell, 2)
        return dx * dx + dy * dy
    elseif dim == 1
        dx = min_image(r[1, j, p] - r[1, j, q], cell, 1)
        return dx * dx
    else
        rr = 0.0
        for d in 1:dim
            dx = min_image(r[d, j, p] - r[d, j, q], cell, d)
            rr += dx * dx
        end
        return rr
    end
end

@inline function matrix_pair_squared_distance(
        x::AbstractMatrix{Float64}, p::Int, q::Int, cell::Box, dim::Int,
    )
    # bounds: p, q ∈ 1:N, d ∈ 1:dim under the System shape invariant
    @inbounds if dim == 3
        dx = min_image(x[1, p] - x[1, q], cell, 1)
        dy = min_image(x[2, p] - x[2, q], cell, 2)
        dz = min_image(x[3, p] - x[3, q], cell, 3)
        return (dx * dx + dy * dy) + dz * dz
    elseif dim == 2
        dx = min_image(x[1, p] - x[1, q], cell, 1)
        dy = min_image(x[2, p] - x[2, q], cell, 2)
        return dx * dx + dy * dy
    elseif dim == 1
        dx = min_image(x[1, p] - x[1, q], cell, 1)
        return dx * dx
    else
        rr = 0.0
        for d in 1:dim
            dx = min_image(x[d, p] - x[d, q], cell, d)
            rr += dx * dx
        end
        return rr
    end
end

function observe!(g::PairCorrelation, s::System)
    nbins = npoints(g.profile)
    Δ = g.rmax / nbins
    rr_max = nextfloat(g.rmax * g.rmax)
    n, dim = nparticles(s), s.dim
    twoV = 2.0 * volume(s.cell)
    # the histogram of one pair at squared distance rr and slice weight w; the accumulator of
    # the fold is not needed. The folds are inlined so that the closure, which holds the histogram, is not copied to
    # memory for the call (174 pointers of its projections, 300 ns a sample).
    bin! = function (acc, rr, w)
        i = floor(Int, sqrt(rr) / Δ) + 1
        i <= nbins && add_numerator!(g.profile, i, w * twoV / radial_shell_volume(dim, Δ, i))
        return acc
    end
    if is_open_time(s)
        @inline fold_slice_pairs(bin!, middle_observed_slice(s), n, s.cell, s.work.pair_rr, rr_max, 1.0, 0.0)
        add_denominator!(g.profile, 1, Float64(n * (n - 1)))
        end_sample!(g.profile)
        return nothing
    end
    if pair_histogram_uses_cells(g.rmax, s)
        @inline fold_cell_pairs(bin!, s, g.rmax, rr_max, 0.0)
    else
        for j in 1:s.M
            @inline fold_slice_pairs(bin!, observed_slice(s, j), n, s.cell, s.work.pair_rr, rr_max, slice_position_weight(s, j), 0.0)
        end
    end
    add_denominator!(g.profile, 1, Float64(s.M * n * (n - 1)))
    end_sample!(g.profile)
    return nothing
end

"""
    distribution(g::PairCorrelation) -> (; axis, mean, error, slow_excess, chains, plateau)

Bin centres r and the radial distribution function g(r) (normalised to 1 for an uncorrelated
uniform gas) with its error. Throws an `ArgumentError` when the total pair denominator is
zero (for example, in a grand-canonical run that never visited N ≥ 2).
"""
function distribution(g::PairCorrelation)
    (; mean, error, slow_excess, chains, plateau) = estimate(g.profile)
    return (; axis = radial_bin_centres(g.rmax, npoints(g.profile)), mean, error, slow_excess, chains, plateau)
end

"""
    PermutationCycles(s)

Distribution of permutation cycle lengths. `estimate(c)` returns the fraction of particles
in exchange cycles (length ≥ 2) with its error; `distribution(c)` returns the lengths
1..N and the fraction of particles in cycles of each length, with its error. In the
[`GrandCanonical`](@ref) ensemble the lengths run to the capacity and both are fractions of
the mean particle number, ⟨particles in cycles of length k⟩/⟨N⟩, so a configuration counts
with its number of particles.
"""
struct PermutationCycles{H <: HistogramAccumulator, A, B <: AbstractArray{Bool}}
    profile::H   # N (capacity) points over one shared denominator, N per sample
    acc::A
    visited::B
end
derived_fields(::Type{<:PermutationCycles}) = (:visited,)

PermutationCycles(s::System) = PermutationCycles(SystemFacts(s), per_particle_accumulator(s.ensemble))
@noinline function PermutationCycles(f::SystemFacts, acc)
    c = PermutationCycles(HistogramAccumulator(f.capacity), acc, fill(false, f.capacity))
    check_observable(c, f)
    return c
end

function check_observable(c::PermutationCycles, f::SystemFacts)
    refuse_open_time_observable("PermutationCycles", f)
    length(c.visited) == npoints(c.profile) == f.capacity && fits_ensemble(c.acc, f) ||
        throw(ArgumentError("PermutationCycles was built for a different particle number or ensemble"))
    return nothing
end

function observe!(c::PermutationCycles, s::System)
    fill!(c.visited, false)
    exchanged = 0
    for p in 1:nparticles(s)
        c.visited[p] && continue
        len = 0
        q = p
        while !c.visited[q]
            c.visited[q] = true
            len += 1
            q = s.next[q]
        end
        add_numerator!(c.profile, len, Float64(len))
        len >= 2 && (exchanged += len)
    end
    add_denominator!(c.profile, 1, Float64(nparticles(s)))
    end_sample!(c.profile)
    push_ratio!(c.acc, Float64(exchanged), Float64(nparticles(s)))
    return nothing
end

estimate(c::PermutationCycles) = estimate(c.acc)

"""
    distribution(c::PermutationCycles) -> (; axis, mean, error, slow_excess, chains, plateau)

The cycle lengths 1..N (1..capacity in the [`GrandCanonical`](@ref) ensemble) and the
fraction of particles in permutation cycles of each length, the counts summed over the
samples divided by their sum, with its error. Throws an `ArgumentError` when no sample held
a particle.
"""
function distribution(c::PermutationCycles)
    (; mean, error, slow_excess, chains, plateau) = estimate(c.profile)
    return (; axis = 1:npoints(c.profile), mean, error, slow_excess, chains, plateau)
end

"""
Sum of the minimum-image displacements of every link, per coordinate, written to `total`
(`dim` entries); returns the largest coordinate of a link displacement in absolute value.
For a closed configuration each sum is L times an integer, the winding of the path that
takes the nearest image of every link: the links of a permutation cycle return to their
first bead.
"""
function winding_sum!(total::AbstractVector{Float64}, s::System)
    checkbounds(total, 1:s.dim)
    fill!(total, 0.0)
    reach = 0.0
    # bounds: p ∈ 1:N and j ∈ 1:M under the System shape invariant, and d ∈ 1:dim, checked above
    @inbounds for p in 1:nparticles(s), j in 1:s.M
        p′, j′ = successor(s, p, j)
        for d in 1:s.dim
            isfinite(s.cell.length[d]) || continue
            Δ = min_image(s.r[d, j′, p′] - s.r[d, j, p], s.cell, d)
            total[d] += Δ
            reach = ifelse(abs(Δ) > reach, abs(Δ), reach)
        end
    end
    return reach
end

"""
Conditional mean and mean square (E[W | X], E[W² | X]) of the winding number along one
coordinate given the configuration, from its nearest-image winding W⁰ = `nearest` and the
sums over the links of the image shift ⟨X_l⟩ - Δ_l and of the image variance Var(X_l). The
displacement X_l = Δ_l + n_lL of each link is independent of the others given the beads, so
W = Σ_l X_l / L has the mean W⁰ + Σ_l (⟨X_l⟩ - Δ_l)/L and the variance Σ_l Var(X_l)/L², and
E[W² | X] is the mean squared plus the variance.
"""
@inline function winding_moments(nearest::Int, shift::Float64, variance::Float64, L::Float64)
    mean = nearest + shift / L
    return mean, mean^2 + variance / L^2
end

"""
Mean square of the winding number along coordinate `d` given the configuration, whose
nearest-image winding is `nearest`, with the image moments of every link
(`image_moments`, `winding_moments`). The conditional mean winding and the moments of each
link go to `sink` (`record_mean!`, `record_link!`).
"""
function coordinate_mean_square_winding(sink, s::System, d::Int, nearest::Int)
    checkbounds(s.r, d, :, :)
    c = 1 / (4 * s.λ * s.τ)
    L = s.cell.length[d]
    shift, variance = 0.0, 0.0
    @inbounds for p in 1:nparticles(s), j in 1:s.M # bounds: d checked above; p ∈ 1:N and j ∈ 1:M under the System shape invariant
        p′, j′ = successor(s, p, j)
        Δ = min_image(s.r[d, j′, p′] - s.r[d, j, p], L)
        first, second, _ = image_moments(Δ, L, c)
        shift += first - Δ
        variance += second - first^2
        record_link!(sink, d, link_index(s, p, j), first, second - first^2)
    end
    mean, square = winding_moments(nearest, shift, variance, L)
    record_mean!(sink, d, mean)
    return square
end

"""
⟨Σ_a W_a²⟩ given the configuration (or ⟨W_axis²⟩ when `axis > 0`), with the images of every link
summed over, from the link displacement sums `total` and the longest link coordinate `reach` that
`winding_sum!` returns. It is the squared nearest-image winding when no link has weight in another
image. The conditional mean winding along each coordinate, and the moments of each link where they
are computed, go to `sink`: `GlobalWinding()` keeps nothing.
"""
function mean_square_winding(sink, total::AbstractVector{Float64}, s::System, reach::Float64, axis::Int = 0)
    checkbounds(total, 1:s.dim)
    squared = 0.0
    for d in winding_axes(axis, s.cell)
        squared += axis_mean_square_winding(sink, total, s, reach, d)
    end
    return squared
end

# The periodic coordinates that a winding estimator with the given `axis` sums over: all of them for `axis == 0`.
@inline function winding_axes(axis::Int, cell::Box)
    axis == 0 || return Iterators.take((axis, 0, 0), 1)
    n = n_periodic_axes(cell)
    return Iterators.take((nth_periodic_axis(cell, 1), nth_periodic_axis(cell, 2), nth_periodic_axis(cell, 3)), n)
end

# ⟨W_d²⟩ given the configuration, the term of coordinate `d` in `mean_square_winding`.
function axis_mean_square_winding(sink, total::AbstractVector{Float64}, s::System, reach::Float64, d::Int)
    Ld = s.cell.length[d]
    nearest = round(Int, total[d] / Ld)
    images_vanish(reach, Ld, 1 / (4 * s.λ * s.τ)) || return coordinate_mean_square_winding(sink, s, d, nearest)
    record_mean!(sink, d, Float64(nearest))
    return Float64(nearest^2)
end

"""
⟨Σ_a L_a² W_a²⟩ given the configuration (or L_axis² ⟨W_axis²⟩ when `axis > 0`), with the images of
every link summed over. On a cubic cell the common L² multiplies the sum of `mean_square_winding`.
"""
function mean_square_weighted_winding(sink, total::AbstractVector{Float64}, s::System, reach::Float64, axis::Int = 0)
    is_cubic(s.cell) && return s.cell.length[1]^2 * mean_square_winding(sink, total, s, reach, axis)
    checkbounds(total, 1:s.dim)
    weighted = 0.0
    for d in winding_axes(axis, s.cell)
        weighted += s.cell.length[d]^2 * axis_mean_square_winding(sink, total, s, reach, d)
    end
    return weighted
end

function check_winding_axis(f::SystemFacts, axis::Int)
    0 <= axis <= f.dim || throw(ArgumentError("axis must lie in 0:$(f.dim), got $axis"))
    has_periodic_axis(f.cell) || throw(ArgumentError("winding observables require at least one periodic axis, got $(f.cell)"))
    axis == 0 || is_periodic(f.cell, axis) || throw(ArgumentError("axis $axis is not periodic in $(f.cell)"))
    return nothing
end

"""
Index of the link that leaves bead `j` of particle `p` in the per-link buffers of the local
winding profile: (p - 1)M + j, in the order in which `coordinate_mean_square_winding` runs
over the links.
"""
@inline link_index(s::System, p::Int, j::Int) = (p - 1) * s.M + j

"""
    WindingNumber(s; wmax = 8, axis = 0)

Winding number W of the paths around the periodic box: the number of times the worldlines,
followed through the permutation, go round it in each coordinate. With `axis = 0` (the default),
`estimate(w)` returns the mean square winding ⟨W²⟩ = ⟨Σ_a W_a²⟩ summed over all periodic
coordinates, and `distribution(w)` returns the windings -wmax..wmax averaged over those
coordinates. With `axis ∈ 1:dim` (a periodic axis of `cell(s)`), `estimate(w)` returns
⟨W_axis²⟩ and `distribution(w)` returns the winding distribution along that single axis.

The configuration stores wrapped positions, and a link may have gone to any periodic image
of its end point. Each sample is therefore the average over those images given the beads.
Unless one time step can carry a particle half way across the box, only the nearest image
has weight and the sample is the integer winding of the stored path. `wmax` bounds the
windings that `distribution` reports and nothing else: `estimate` does not depend on it,
and the distribution within -wmax..wmax is exact for every wmax.
"""
struct WindingNumber{H <: HistogramAccumulator, V <: AbstractArray{Float64}, A <: BinningAccumulator}
    wmax::Int
    axis::Int   # 0 for all periodic axes, or 1..dim for one axis
    profile::H  # 2 wmax + 1 points, windings -wmax..wmax; one shared denominator
    total::V    # dim: link displacement sums of the current sample
    work::V     # 2 N M reach + 1: distribution of W - W⁰ along one coordinate
    scratch::V  # as work
    acc::A
end
derived_fields(::Type{<:WindingNumber}) = (:total, :work, :scratch)

"""
Length of the buffers that hold the distribution of W - W⁰ given the beads: each of the N M
links of one coordinate moves it by at most the image reach of the box, so it lies within
± N M reach.
"""
function winding_span(f::SystemFacts, axis::Int = 0)
    L = axis == 0 ? min_periodic_length(f.cell) : f.cell.length[axis]
    return 2 * f.capacity * f.M * image_reach(L, 1 / (4 * f.λ * f.τ)) + 1
end

WindingNumber(s::System; kwargs...) = WindingNumber(SystemFacts(s); kwargs...)
@noinline function WindingNumber(f::SystemFacts; wmax::Integer = 8, axis::Integer = 0)
    wmax >= 0 || throw(ArgumentError("wmax must be non-negative"))
    ax = Int(axis)
    check_winding_axis(f, ax)
    span = winding_span(f, ax)
    w = WindingNumber(Int(wmax), ax, HistogramAccumulator(2 * Int(wmax) + 1), zeros(f.dim), zeros(span), zeros(span), BinningAccumulator())
    check_observable(w, f)
    return w
end

function check_observable(w::WindingNumber, f::SystemFacts)
    refuse_open_time_observable("WindingNumber", f)
    check_winding_axis(f, w.axis)
    length(w.total) == f.dim && length(w.work) >= winding_span(f, w.axis) ||
        throw(ArgumentError("WindingNumber was built for a different dimension, particle number, bead count or box"))
    return nothing
end

observe!(w::WindingNumber, s::System) = record_winding!(w, s, winding_sum!(w.total, s))

# Record the sample whose link displacement sums are in `w.total`, with longest link `reach`.
function record_winding!(w::WindingNumber, s::System, reach::Float64)
    push!(w.acc, mean_square_winding(GlobalWinding(), w.total, s, reach, w.axis))
    c = 1 / (4 * s.λ * s.τ)
    counted = 0.0
    for d in winding_axes(w.axis, s.cell)
        Ld = s.cell.length[d]
        nearest = round(Int, w.total[d] / Ld)
        if !images_vanish(reach, Ld, c)
            counted += count_windings!(w, s, d, nearest)
        elseif abs(nearest) <= w.wmax
            add_numerator!(w.profile, nearest + w.wmax + 1, 1.0)
            counted += 1
        end
    end
    add_denominator!(w.profile, 1, counted)
    end_sample!(w.profile)
    return nothing
end

"""
Add to the histogram the distribution of the winding along coordinate `d` given the
configuration: a unit weight at the nearest-image winding, convolved with the image
distribution of every link. The convolution is held on W - W⁰, whose range grows by at
most the image reach per link and so never leaves the buffers (`winding_span`): no weight
is dropped on the way, and the windings outside -wmax..wmax are left out only at the end.
The range carried is trimmed of exact zeros at each link (`spread_over_images!`), so its
length follows the spread of the distribution, not the N M reach the buffers allow. Returns
the weight added, that of the windings within -wmax..wmax.
"""
function count_windings!(w::WindingNumber, s::System, d::Int, nearest::Int)
    checkbounds(s.r, d, :, :)
    c = 1 / (4 * s.λ * s.τ)
    L = s.cell.length[d]
    reach = image_reach(L, c)
    centre = nparticles(s) * s.M * reach + 1   # index of W - W⁰ = 0
    from, to = w.work, w.scratch
    from[centre] = 1.0
    lo, hi = centre, centre
    @inbounds for p in 1:nparticles(s), j in 1:s.M # bounds: d checked above; p ∈ 1:N and j ∈ 1:M under the System shape invariant
        p′, j′ = successor(s, p, j)
        Δ = min_image(s.r[d, j′, p′] - s.r[d, j, p], L)
        images_vanish(abs(Δ), L, c) && continue
        lo, hi = spread_over_images!(to, from, lo, hi, Δ, L, c, reach)
        from, to = to, from
    end
    added = 0.0
    for (i, W) in enumerate((-w.wmax):w.wmax)
        k = centre + W - nearest
        if lo <= k <= hi
            add_numerator!(w.profile, i, from[k])
            added += from[k]
        end
    end
    return added
end

estimate(w::WindingNumber) = estimate(w.acc)

"""
    distribution(w::WindingNumber) -> (; axis, mean, error, slow_excess, chains, plateau)

The windings -wmax..wmax and the probability of each along the selected coordinate (when
`axis > 0`) or averaged over all coordinates (when `axis = 0`), conditioned on |W| ≤ wmax,
with its error: larger windings are not counted. Throws an `ArgumentError` when no winding
within -wmax..wmax was ever sampled.
"""
function distribution(w::WindingNumber)
    (; mean, error, slow_excess, chains, plateau) = estimate(w.profile)
    return (; axis = (-w.wmax):w.wmax, mean, error, slow_excess, chains, plateau)
end

"""
    WindingSuperfluidFraction(s; axis = 0)
    WindingSuperfluidFraction(s, cells::Cells; axis = 0)

Superfluid fraction of a system in a periodic box from the winding-number estimator of
Pollock and Ceperley, with each axis `a` weighted by its own period `L_a`:

    ρ_{s,a}/ρ = L_a² ⟨W_a²⟩ / (2 λ β N),

with W_a the winding number along axis `a` ([`WindingNumber`](@ref)), each sample averaged over
the periodic images of the links. With `axis = 0` (the default), `estimate(f)` returns the
average over all `d` periodic axes, `(1/d) Σ_a L_a² ⟨W_a²⟩ / (2 λ β N)`. With `axis ∈ 1:dim`,
it returns the single-axis component `ρ_{s,axis}/ρ`. It is the response to a slow motion of the
box walls, the fraction of the mass that does not follow them, and applies to systems that are
uniform or periodic along the periodic axes: free or interacting bosons, bosons in an
[`OpticalLattice`](@ref), and a slab or a tube confined along its [`Open`](@ref) axes. A cloud confined
along every axis takes [`RotationalSuperfluidFraction`](@ref); here an `ArgumentError` is thrown when
the potential confines along a periodic axis that is read
([`is_confining`](@ref PathIntegralMonteCarlo.is_confining)) or no axis is periodic, since the paths never wind.

In an optical lattice the walls carry the lattice with them, so the estimator measures the
superfluid stiffness of the bosons in the lattice in units of the free mass, ρ_s/ρ = m/m*
for ideal bosons in the lowest band: it is below one even at zero temperature, as the
lattice suppresses the flow between its wells. With `axis = 0` it is the trace over the d box
axes divided by d of the superfluid tensor; pass `axis` to read a single diagonal component.
The lattice must have a whole number of periods in the box, or the potential has a seam at the
box edge that the paths must cross to wind.

`estimate(f)` returns the fraction with its error. In a finite box it is positive at every
temperature, also for ideal bosons. In the [`GrandCanonical`](@ref) ensemble it is the ratio
of ensemble averages over ⟨N⟩, the superfluid density over the mean density.

`WindingSuperfluidFraction(s; axis = 0)` accumulates the global fraction only, and `distribution`
has no method for it (a `MethodError`). `WindingSuperfluidFraction(s, Cells(nbins); axis = 0)`
also accumulates the local superfluid fraction ρ_s(r)/ρ(r) on the regular grid of
[`Cells`](@ref), `nbins` per coordinate over the box, the grid of `Density(s; nbins)`, which
`distribution(f)` returns. Along an [`Open`](@ref) axis the grid covers the `window` of
[`Density`](@ref), a keyword here as there, and a link outside it counts in the global fraction alone
([`outside_fraction`](@ref)). Its error analysis
keeps 64 block histograms of the local weight and 64 of the density, 1024 bytes per point of
the `nbins^dim` grid: `nbins = 21` in three dimensions takes 9.5 MB, `nbins = 100` 1 GB, and a
grid of more than 10⁶ points throws an `ArgumentError`. The local
superfluid density is the winding analogue of the local area estimator of Draeger and
Ceperley for droplets (docs/derivations.md §14), the correlation of the total winding with
the displacements of the links that leave the beads at r,

    ρ_s(r) = (1/(2 n_axes λ β)) ⟨Σ_a L_a W_a Σ_links X_{l,a} δ(r - r_l)⟩,

with X_l the displacement of link l and r_l its first bead, each sample taking L_a W_a X_{l,a}
averaged over the periodic images of the links given the beads, and ρ(r) is the density of
the same beads. Each sample splits its Σ_a L_a² ⟨W_a²⟩/(2 n_axes λ β) over the links exactly, so
the profile weighted by the density averages to the global fraction, configuration by
configuration. A link is binned at its first bead, as [`Density`](@ref) reads it; locally the
fraction can be negative, and only that weighted average is the response to moving walls. Under
the [`TakahashiImada`](@ref) action the beads are binned at the shifted positions that `Density`
reads. A one-particle cosine-lattice reference shows fourth-order convergence of the global
fraction but only second-order convergence of the local profile.
"""
struct WindingSuperfluidFraction{P, V <: AbstractArray{Float64}, A}
    axis::Int                     # 0 for average over all periodic axes, or 1..dim for one axis
    total::V                      # dim: link displacement sums of the current sample
    profile::P                    # `GlobalWinding`, or the `LocalWinding` histograms
    acc::A                        # of the samples (Σ L_a² E[W_a² | X], 2 n_axes λ β N), see `push_ratio!`
end
derived_fields(::Type{<:WindingSuperfluidFraction}) = (:total,)

"""
What `WindingSuperfluidFraction(s)` accumulates besides the global estimate: nothing. As the
sink of `mean_square_winding` it keeps nothing.
"""
struct GlobalWinding end

"""
What `WindingSuperfluidFraction(s, Cells(nbins))` accumulates besides the global estimate: the
histograms of the local superfluid weight and of the bead density on the grid of `Density`,
and the moments and bins of every link of the current sample, so that the image sums of a
link are evaluated once for the global and the local estimate.
"""
struct LocalWinding{H <: HistogramAccumulator, A <: RatioAccumulator, F1 <: AbstractArray{Float64}, F2 <: AbstractArray{Float64}, Z <: AbstractArray{Int}}
    nbins::Int
    window::Box
    profile::H # nbins^dim points: local superfluid weight over beads per slice, per bin
    outside::A # the beads outside the window over all beads
    mean::F1         # dim: E[W | X] of the current sample
    first::F2        # dim × capacity M: ⟨X_l⟩ of each link of the current sample
    spread::F1       # capacity M: Σ_a Var(X_la) of each link of the current sample
    bin::Z              # capacity M: the bin of the first bead of each link, 0 outside the window
end
derived_fields(::Type{<:LocalWinding}) = (:mean, :first, :spread, :bin)

@noinline function LocalWinding(f::SystemFacts, cells::Cells, window)
    bins, links = grid_points(cells.nbins, f.dim), f.capacity * f.M
    return LocalWinding(
        cells.nbins, observation_window(f, window), HistogramAccumulator(grid_shape(cells.nbins, f.dim); denominators = bins), RatioAccumulator(),
        zeros(f.dim), zeros(f.dim, links), zeros(links), zeros(Int, links),
    )
end

WindingSuperfluidFraction(s::System; axis::Integer = 0) =
    WindingSuperfluidFraction(SystemFacts(s), per_particle_accumulator(s.ensemble); axis)
WindingSuperfluidFraction(s::System, cells::Cells; axis::Integer = 0, window = ()) =
    WindingSuperfluidFraction(SystemFacts(s), cells, per_particle_accumulator(s.ensemble); axis, window)
WindingSuperfluidFraction(f::SystemFacts, acc; axis::Integer = 0) =
    winding_superfluid_fraction(f, GlobalWinding(), acc, Int(axis))
WindingSuperfluidFraction(f::SystemFacts, cells::Cells, acc; axis::Integer = 0, window = ()) =
    winding_superfluid_fraction(f, LocalWinding(f, cells, window), acc, Int(axis))

@noinline function winding_superfluid_fraction(facts::SystemFacts, profile, acc, axis::Int = 0)
    f = WindingSuperfluidFraction(axis, zeros(facts.dim), profile, acc)
    check_observable(f, facts)
    return f
end

function check_observable(f::WindingSuperfluidFraction, facts::SystemFacts)
    refuse_open_time_observable("WindingSuperfluidFraction", facts)
    check_winding_axis(facts, f.axis)
    for d in winding_axes(f.axis, facts.cell)
        facts.confining_axes[d] && throw(ArgumentError("the winding estimator needs paths free along periodic axis $d (is_confining is true on axis $d)"))
    end
    length(f.total) == facts.dim && fits(f.profile, facts) && fits_ensemble(f.acc, facts) ||
        throw(ArgumentError("WindingSuperfluidFraction was built for a different dimension, particle number, bead count, box or ensemble"))
    return nothing
end
fits(::GlobalWinding, ::SystemFacts) = true
fits(h::LocalWinding, f::SystemFacts) =
    fits_window(h.window, f) && npoints(h.profile) == h.nbins^f.dim && size(h.first) == (f.dim, f.capacity * f.M)

observe!(f::WindingSuperfluidFraction{GlobalWinding}, s::System) = record_winding!(f, s, winding_sum!(f.total, s))

function record_winding!(f::WindingSuperfluidFraction{GlobalWinding}, s::System, reach::Float64)
    weighted = mean_square_weighted_winding(GlobalWinding(), f.total, s, reach, f.axis)
    naxes = length(winding_axes(f.axis, s.cell))
    push_ratio!(f.acc, weighted, 2 * naxes * s.λ * s.β * nparticles(s))
    return nothing
end

# The global sample is that of `WindingSuperfluidFraction(s)`, bit for bit: the same function,
# `mean_square_weighted_winding`, which also leaves μ = E[W | X] and, where links have image weight,
# the moments of every link in the profile. The local weight of link l is
# Σ_a (L_a μ_a ⟨X_la⟩ + Var(X_la)) = Σ_a L_a E[W_a X_la | X], whose sum over the links is
# Σ_a L_a² E[W_a² | X]. When no link has image weight it is Σ_a L_a W_a⁰ Δ_la, zero for every link
# unless the path winds.
function observe!(f::WindingSuperfluidFraction{<:LocalWinding}, s::System)
    h, N = f.profile, nparticles(s)
    links = N * s.M
    checkbounds(h.mean, 1:s.dim)
    checkbounds(h.first, 1:s.dim, 1:links)
    checkbounds(h.spread, 1:links)
    checkbounds(h.bin, 1:links)
    reach = winding_sum!(f.total, s)
    bin_links!(h, s)
    fill!(h.spread, 0.0)
    cell = s.cell
    c = 1 / (4 * s.λ * s.τ)
    ds = winding_axes(f.axis, cell)
    naxes = length(ds)
    push_ratio!(f.acc, mean_square_weighted_winding(h, f.total, s, reach, f.axis), 2 * naxes * s.λ * s.β * N)
    any_weight = false
    for d in ds
        if images_vanish(reach, cell.length[d], c)
            if h.mean[d] != 0.0
                any_weight = true
                # bounds: d ∈ 1:dim and link_index(s, p, j) ∈ 1:N M, checked above; p ∈ 1:N and
                # j ∈ 1:M under the System shape invariant
                @inbounds for p in 1:N, j in 1:s.M
                    p′, j′ = successor(s, p, j)
                    h.first[d, link_index(s, p, j)] = min_image(s.r[d, j′, p′] - s.r[d, j, p], cell, d)
                end
            end
        else
            any_weight = true
        end
    end
    any_weight || (end_sample!(h.profile); return nothing)
    scale = 1 / (2 * naxes * s.λ * s.β)
    # The links of the present particles only: the buffers hold the capacity, and the entries
    # beyond N M are stale. The histogram stays bounds-checked: it is only sized for the
    # system by the keyword constructor. bounds: l ∈ 1:N M and d ∈ 1:dim, checked above
    for l in 1:links
        bin = @inbounds h.bin[l]
        bin > 0 || continue
        weight = @inbounds h.spread[l]
        for d in ds
            md = @inbounds h.mean[d]
            md == 0.0 || (weight += cell.length[d] * (md * (@inbounds h.first[d, l])))
        end
        add_numerator!(h.profile, bin, weight * scale)
    end
    end_sample!(h.profile)
    return nothing
end

# What `mean_square_winding` leaves in the sink it is given: nothing for the global form, the
# conditional mean winding and the moments of every link for the profile.
record_mean!(::GlobalWinding, ::Int, ::Float64) = nothing
record_link!(::GlobalWinding, ::Int, ::Int, ::Float64, ::Float64) = nothing
record_mean!(h::LocalWinding, d::Int, mean::Float64) = (h.mean[d] = mean; nothing)
function record_link!(h::LocalWinding, d::Int, l::Int, first::Float64, variance::Float64)
    h.first[d, l] = first
    h.spread[l] += variance
    return nothing
end

"""
Write the bin of the first bead of every link, 0 outside the window, and add each bead to the density histogram.
Under the [`TakahashiImada`](@ref) action the beads are binned where [`Density`](@ref) reads
them.
"""
function bin_links!(h::LocalWinding, s::System)
    N = nparticles(s)
    checkbounds(h.bin, 1:(N * s.M))
    outside = 0.0
    for j in 1:s.M
        x = observed_slice(s, j)
        weight = slice_position_weight(s, j) / s.M
        for p in 1:N
            i = window_bin(x, p, h.window, s.cell, h.nbins)
            @inbounds h.bin[link_index(s, p, j)] = i   # bounds: p ∈ 1:N, j ∈ 1:M, checked above
            i > 0 ? add_denominator!(h.profile, i, weight) : (outside += weight) # bounds-checked: sized by the constructor
        end
    end
    push!(h.outside, outside, Float64(N))
    return nothing
end

estimate(f::WindingSuperfluidFraction) = estimate(f.acc)
outside_fraction(f::WindingSuperfluidFraction{<:LocalWinding}) = estimate(f.profile.outside)
Base.show(io::IO, f::WindingSuperfluidFraction{<:LocalWinding}) =
    show_grid(io, "WindingSuperfluidFraction", f.profile.nbins, f.profile.window, f.profile.outside)

"""
    distribution(f::WindingSuperfluidFraction) -> (; axis, mean, error, slow_excess, chains, plateau, axes)

For `WindingSuperfluidFraction(s, Cells(nbins))`: bin centres along the first coordinate (`axis`),
per-axis bin centres (`axes`, one range per dimension), and the local superfluid fraction
ρ_s(r)/ρ(r) on the `nbins^dim` grid as a vector in column-major order, as for [`Density`](@ref),
with the error of each bin, that of the ratio of its superfluid weight to its density; zero in a
bin no bead has reached. Multiplied by the density of `Density(s; nbins)` on the same grid and
integrated over the box it gives N times `estimate(f)`, ⟨N⟩ times it in the [`GrandCanonical`](@ref)
ensemble. `WindingSuperfluidFraction(s)` accumulates no profile, and this function has no method
for it.
"""
function distribution(f::WindingSuperfluidFraction{<:LocalWinding})
    h = f.profile
    (; mean, error, slow_excess, chains, plateau) = estimate(h.profile)
    axes = [box_bin_centres(h.window.length[d], h.nbins) for d in 1:h.window.dim]
    return (; axis = axes[1], mean, error, slow_excess, chains, plateau, axes)
end

"""
    SuperfluidTensor(s)

Full `dim × dim` winding superfluid tensor of a system on a [`Box`](@ref) (docs/derivations.md §51):

    ρ_s^{αβ} / ρ = L_α L_β ⟨W_α W_β⟩ / (2 λ β N),

for periodic axes `α, β ∈ 1:dim`, and identically `0.0` whenever `α` or `β` is an [`Open`](@ref)
axis. Given a stored configuration, link images along distinct coordinates are conditionally
independent under the free torus propagator, so each sample records
`L_α² E[W_α² | X]` on the diagonal and `L_α L_β E[W_α | X] E[W_β | X]` off the diagonal, with
denominator `2 λ β N`.

On any periodic axis, the diagonal entry agrees with `WindingSuperfluidFraction(s; axis = α)`,
and on an all-periodic cell the trace divided by `dim` agrees with `WindingSuperfluidFraction(s)`.
All [`Box`](@ref) geometries (cubic, rectangular, slab, tube, and fully open) are supported; on
an all-open box every entry is `0.0`. Throws an `ArgumentError` if the potential confines along
any periodic axis (`is_confining(V, d)` is true on a periodic axis `d`), or on an [`OpenTime`](@ref)
system, whose paths do not close.

`estimate(t)` returns `(; mean, error, slow_excess, chains, plateau)` with `mean` and `error`
as `dim × dim` matrices. In the [`Canonical`](@ref) ensemble (`N` fixed) it reads the batch-means
ratio over all samples; in the [`GrandCanonical`](@ref) ensemble it evaluates the delete-one-block
jackknife of the ratio `⟨L_α L_β W_α W_β⟩ / ⟨2 λ β N⟩`, capturing numerator-denominator covariance
and removing `O(1/k)` ratio bias. `covariance(t; points)` returns the batch-means covariance
matrix between selected linear indices of the `dim × dim` tensor.
"""
struct SuperfluidTensor{H <: HistogramAccumulator, V <: AbstractArray{Float64}}
    dim::Int
    cell::Box
    canonical::Bool
    total::V    # dim: link displacement sums of the current sample
    mean::V     # dim: conditional mean winding E[W_d | X] of the current sample
    acc::H      # (dim, dim) points with 1 shared denominator = 2 λ β N
end
derived_fields(::Type{<:SuperfluidTensor}) = (:total, :mean)

SuperfluidTensor(s::System) = SuperfluidTensor(SystemFacts(s))
@noinline function SuperfluidTensor(f::SystemFacts)
    t = SuperfluidTensor(
        f.dim, f.cell, f.canonical,
        zeros(f.dim), zeros(f.dim),
        HistogramAccumulator((f.dim, f.dim); denominators = 1),
    )
    check_observable(t, f)
    return t
end

function check_observable(t::SuperfluidTensor, f::SystemFacts)
    refuse_open_time_observable("SuperfluidTensor", f)
    for d in 1:(f.dim)
        is_periodic(f.cell, d) && f.confining_axes[d] &&
            throw(ArgumentError("the winding superfluid tensor needs paths free along periodic axis $d (is_confining is true on axis $d)"))
    end
    t.dim == f.dim && t.cell == f.cell && t.canonical == f.canonical &&
        length(t.total) == f.dim && length(t.mean) == f.dim &&
        npoints(t.acc) == f.dim * f.dim ||
        throw(ArgumentError("SuperfluidTensor was built for a different dimension, box or ensemble"))
    return nothing
end

record_mean!(t::SuperfluidTensor, d::Int, mean::Float64) = (t.mean[d] = mean; nothing)
record_link!(::SuperfluidTensor, ::Int, ::Int, ::Float64, ::Float64) = nothing

function observe!(t::SuperfluidTensor, s::System)
    dim, cell = t.dim, s.cell
    checkbounds(t.total, 1:dim)
    checkbounds(t.mean, 1:dim)
    if has_periodic_axis(cell)
        reach = winding_sum!(t.total, s)
        for α in winding_axes(0, cell)
            square = axis_mean_square_winding(t, t.total, s, reach, α) # records t.mean[α]
            add_numerator!(t.acc, α + (α - 1) * dim, cell.length[α]^2 * square)
        end
        for β in winding_axes(0, cell), α in winding_axes(0, cell)
            α == β && continue
            product = @inbounds t.mean[α] * t.mean[β] # bounds: checked above, periodic axes lie in 1:dim
            add_numerator!(t.acc, α + (β - 1) * dim, cell.length[α] * cell.length[β] * product)
        end
    end
    add_denominator!(t.acc, 1, 2 * s.λ * s.β * nparticles(s))
    end_sample!(t.acc)
    return nothing
end

function estimate(t::SuperfluidTensor)
    if !t.canonical
        return jackknife(R -> reshape(copy(R), t.dim, t.dim), t.acc)
    end
    r = estimate(t.acc)
    return (;
        mean = reshape(r.mean, t.dim, t.dim),
        error = reshape(r.error, t.dim, t.dim),
        r.slow_excess,
        r.chains,
        r.plateau,
    )
end

covariance(t::SuperfluidTensor; points) = covariance(t.acc; points)

"""
    RotationalSuperfluidFraction(s; nbins = 50, rmax = L / 2)

Superfluid fraction of a confined system from its response to a slow rotation, the
non-classical rotational inertia ρ_s/ρ = 1 - I/I_cl, for the rotation about the axis through
the origin normal to the plane of the first two coordinates. I = (1/β) ∂² ln Z/∂ω² at ω = 0
is the moment of inertia of the path integral whose links turn with angular velocity ω, and
I_cl = m⟨Σ r⊥²⟩ the classical one, with r⊥ the distance from the axis and m = 1/2λ. With
the area A = ½ Σ_links r⊥ × Δr⊥ swept by the paths (Sindzingre, Klein and Ceperley) it is

    ρ_s/ρ = ⟨Σ_links |Δr⊥|²/(4λM) + A²/(λ²β)⟩ / ⟨Σ_beads r⊥²/(2λM)⟩,

the curvature of ln Z at the bead count M of the system, not only in the limit τ → 0: the
first term vanishes as τ → 0 and is what makes it exact at finite M. It applies to a system
held by a confining potential, trapped bosons or a droplet; a trapped system has a positive
fraction at low temperature even without exchange. It is exact only when the box is far
larger than the cloud: no bead may come near a box edge, where the trap has a seam and the
stored coordinates are wrapped, and no link may have weight in another periodic image. The
constructor throws an `ArgumentError` unless the potential confines along the first two axes
([`is_confining`](@ref PathIntegralMonteCarlo.is_confining)), `dim ≥ 2`, and their half side L/2 is at least six
thermal cloud sizes of one particle ([`cloud_size`](@ref PathIntegralMonteCarlo.cloud_size), which the
potential must implement), and the potential is invariant under rotation about the origin
([`is_rotation_invariant`](@ref PathIntegralMonteCarlo.is_rotation_invariant)). That bound is necessary, not
sufficient: a repulsive interaction widens the cloud, and the box must then be chosen larger
by the user. A system in a periodic box takes [`WindingSuperfluidFraction`](@ref).

`estimate(f)` returns the fraction, a ratio of two averages, with its error.
`distribution(f)` returns the local fraction ρ_s(r)/ρ(r) at the centres of `nbins` bins of
r⊥ up to `rmax`: each link adds |Δr⊥|²/(4λM) + A a/(λ²β), with a its own share of the area,
to the numerator of the bin of its first bead, and each bead its r⊥²/(2λM) to the
denominator. The profile, weighted by the denominator, averages to the global fraction when
no bead lies beyond `rmax`; locally it can be negative, and only that average is the
response to a rotation. Its error analysis keeps 64 block histograms of the numerators and
64 of the denominators, 1024 bytes per bin; more than 10⁶ bins throw an `ArgumentError`.
"""
struct RotationalSuperfluidFraction{H <: HistogramAccumulator, A <: RatioAccumulator}
    rmax::Float64
    profile::H # nbins points: local numerator over local denominator, per bin
    acc::A
end

RotationalSuperfluidFraction(s::System; kwargs...) = RotationalSuperfluidFraction(SystemFacts(s); kwargs...)
@noinline function RotationalSuperfluidFraction(facts::SystemFacts; nbins::Integer = 50, rmax::Real = default_rmax(facts))
    nbins >= 1 || throw(ArgumentError("nbins must be positive"))
    0 < rmax < Inf || throw(ArgumentError("rmax must be positive and finite, got $rmax"))
    f = RotationalSuperfluidFraction(Float64(rmax), HistogramAccumulator(Int(nbins); denominators = Int(nbins)), RatioAccumulator())
    check_observable(f, facts)
    return f
end

function check_observable(::RotationalSuperfluidFraction, f::SystemFacts)
    refuse_open_time_observable("RotationalSuperfluidFraction", f)
    check_cloud_in_box(f, "area estimator", min(f.dim, 2))   # the area lies in the plane of the first two axes
    f.dim >= 2 || throw(ArgumentError("a rotation needs at least two dimensions"))
    f.rotation_invariant || throw(ArgumentError("the area estimator needs a potential invariant under rotation about the origin"))
    return nothing
end

"""
In-plane coordinates of bead `j` of particle `p` and the minimum-image in-plane displacement
of the link that leaves it.
"""
@inline function plane_link(s::System, p::Int, j::Int)
    p′, j′ = successor(s, p, j)
    x, y = s.r[1, j, p], s.r[2, j, p]
    return x, y, min_image(s.r[1, j′, p′] - x, s.cell, 1), min_image(s.r[2, j′, p′] - y, s.cell, 2)
end

function rotational_superfluid_sample(s::System)
    checkbounds(s.r, 1:2, :, :)
    if s.action isa Chin
        links, area, radii, shift_diff = 0.0, 0.0, 0.0, 0.0
        for j in 1:s.M
            x̃ = observed_slice(s, j)
            c = slice_position_weight(s, j)
            @inbounds for p in 1:nparticles(s) # bounds: coordinates 1:2 checked above; p ∈ 1:N and j ∈ 1:M under the System shape invariant
                x, y, Δx, Δy = plane_link(s, p, j)
                r̃² = x̃[1, p]^2 + x̃[2, p]^2
                links += Δx^2 + Δy^2
                area += x * Δy - y * Δx
                radii += c * r̃²
                shift_diff += c * r̃² - (x^2 + y^2)
            end
        end
        area /= 2
        return links / (4 * s.λ * s.M) + shift_diff / (2 * s.λ * s.M) + area^2 / (s.λ^2 * s.β), radii / (2 * s.λ * s.M), area
    end
    links, area, radii = 0.0, 0.0, 0.0
    @inbounds for p in 1:nparticles(s), j in 1:s.M # bounds: coordinates 1:2 checked above; p ∈ 1:N and j ∈ 1:M under the System shape invariant
        x, y, Δx, Δy = plane_link(s, p, j)
        links += Δx^2 + Δy^2
        area += x * Δy - y * Δx
        radii += x^2 + y^2
    end
    area /= 2
    return links / (4 * s.λ * s.M) + area^2 / (s.λ^2 * s.β), radii / (2 * s.λ * s.M), area
end

function observe!(f::RotationalSuperfluidFraction, s::System)
    num, den, area = rotational_superfluid_sample(s)
    push!(f.acc, num, den)
    # The profile checks its own indices.
    nbins = npoints(f.profile)
    width = f.rmax / nbins
    if s.action isa Chin
        for j in 1:s.M
            x̃ = observed_slice(s, j)
            c = slice_position_weight(s, j)
            for p in 1:nparticles(s)
                x, y, Δx, Δy = plane_link(s, p, j)
                r̃² = x̃[1, p]^2 + x̃[2, p]^2
                i = floor(Int, sqrt(r̃²) / width) + 1
                i <= nbins || continue
                add_numerator!(
                    f.profile, i,
                    (Δx^2 + Δy^2) / (4 * s.λ * s.M) + (c * r̃² - (x^2 + y^2)) / (2 * s.λ * s.M) + area * (x * Δy - y * Δx) / (2 * s.λ^2 * s.β),
                )
                add_denominator!(f.profile, i, c * r̃² / (2 * s.λ * s.M))
            end
        end
    else
        for p in 1:nparticles(s), j in 1:s.M
            x, y, Δx, Δy = plane_link(s, p, j)
            r² = x^2 + y^2
            i = floor(Int, sqrt(r²) / width) + 1
            i <= nbins || continue
            add_numerator!(f.profile, i, (Δx^2 + Δy^2) / (4 * s.λ * s.M) + area * (x * Δy - y * Δx) / (2 * s.λ^2 * s.β))
            add_denominator!(f.profile, i, r² / (2 * s.λ * s.M))
        end
    end
    end_sample!(f.profile)
    return nothing
end

estimate(f::RotationalSuperfluidFraction) = estimate(f.acc)

"""
    distribution(f::RotationalSuperfluidFraction) -> (; axis, mean, error, slow_excess, chains, plateau)

Centres of the bins of the distance r⊥ from the rotation axis and the local superfluid
fraction ρ_s(r)/ρ(r) in each, with the error of that ratio; zero in a bin no bead has
reached.
"""
function distribution(f::RotationalSuperfluidFraction)
    (; mean, error, slow_excess, chains, plateau) = estimate(f.profile)
    return (; axis = radial_bin_centres(f.rmax, npoints(f.profile)), mean, error, slow_excess, chains, plateau)
end

"""
    ParticleNumber(s)

Number of particles N of each configuration, which varies in the [`GrandCanonical`](@ref)
ensemble. `estimate(n)` returns ⟨N⟩ with its error, and `distribution(n)` the particle numbers
0..capacity and the probability of each, from which a run that reaches the capacity, where
the sampled ensemble is cut off, can be seen. In the [`Canonical`](@ref) ensemble N is fixed
and the estimate has no error.
"""
struct ParticleNumber{H <: HistogramAccumulator, A <: BinningAccumulator}
    profile::H # capacity + 1 points, N = 0..capacity, over one shared denominator, the samples
    acc::A
end

ParticleNumber(s::System) = ParticleNumber(SystemFacts(s))
@noinline function ParticleNumber(f::SystemFacts)
    n = ParticleNumber(HistogramAccumulator(f.capacity + 1), BinningAccumulator())
    check_observable(n, f)
    return n
end

function check_observable(n::ParticleNumber, f::SystemFacts)
    refuse_open_time_observable("ParticleNumber", f)
    npoints(n.profile) == f.capacity + 1 || throw(ArgumentError("ParticleNumber was built for a different capacity"))
    return nothing
end

function observe!(n::ParticleNumber, s::System)
    add_numerator!(n.profile, nparticles(s) + 1, 1.0)
    add_denominator!(n.profile, 1, 1.0)
    end_sample!(n.profile)
    push!(n.acc, Float64(nparticles(s)))
    return nothing
end

estimate(n::ParticleNumber) = estimate(n.acc)

"""
    distribution(n::ParticleNumber) -> (; axis, mean, error, slow_excess, chains, plateau)

The particle numbers 0..capacity and the fraction of the samples with each, with its error.
"""
function distribution(n::ParticleNumber)
    (; mean, error, slow_excess, chains, plateau) = estimate(n.profile)
    return (; axis = 0:(npoints(n.profile) - 1), mean, error, slow_excess, chains, plateau)
end

"""
Normalised weights of the log weight T x over the points, and the log-likelihood of the
probabilities `q`.
"""
function discrete_gaussian_model(T::Matrix{Float64}, q::Vector{Float64}, x::Vector{Float64})
    logw = T * x
    top = maximum(logw)
    weights = exp.(logw .- top)
    Z = sum(weights)
    return weights ./ Z, sum(q .* logw) - top - log(Z)
end

"""
Maximum-likelihood discrete Gaussian P(n) ∝ e^{-a(n - ν)²} on the integers `axis`, normalised
over `axis` alone, for the point probabilities `p`; returns `(; a, ν)`. Without `shifted` the
centre is ν = 0 and only `a` is fitted. P is an exponential family with the statistics
(-n², n) and natural parameters (a, 2aν), whose log-likelihood on the finite `axis` is concave
for every real a, so Newton's method with backtracking on it finds the maximum, where the
model's ⟨n²⟩ (and ⟨n⟩) equal the data's. Throws an `ArgumentError` when no fit with a > 0
exists: the data lie on two points or fewer (one without `shifted`), where the maximum is at
a = ∞; the data are as wide as the uniform distribution or wider, where it lies at a ≤ 0; or
the iteration does not converge, as for data on the extreme points of `axis` alone.
"""
function fit_discrete_gaussian(axis::AbstractVector{<:Integer}, p::AbstractVector{Float64}; shifted::Bool)
    free = shifted ? 2 : 1
    count(>(0), p) > free ||
        throw(ArgumentError("the maximum-likelihood discrete Gaussian does not exist when the distribution lies on $free points or fewer"))
    q = p ./ sum(p)
    n0 = shifted ? round(Int, sum(q .* axis)) : 0
    t = Float64.(axis .- n0)
    # the statistics (-t², t) of the log weight -a t² + η t, with η held at zero when not shifted
    T = hcat(-(t .^ 2), t)[:, 1:free]
    data = T' * q
    mean_t = sum(q .* t)
    a0 = 1 / (2 * max(sum(q .* t .^ 2) - mean_t^2, 0.1))
    x = [a0, 2a0 * mean_t][1:free]
    w, ℓ = discrete_gaussian_model(T, q, x)
    converged = false
    for _ in 1:500
        modelled = T' * w
        grad = data - modelled
        gmax = maximum(abs, grad)
        if gmax < 1.0e-8
            converged = true
            break
        end
        step = (T' * (w .* T) - modelled * modelled') \ grad
        α, moved = 1.0, false
        # Near the maximum Δℓ = O(‖grad‖²) can fall below floating-point rounding of ℓ while
        # grad is still above 1e-8; accept a step that stays on the flat top and lowers grad.
        ℓtol = 1.0e-12 * max(1.0, abs(ℓ))
        while α > 1.0e-12
            trial = x + α * step
            trial == x && break
            wt, ℓt = discrete_gaussian_model(T, q, trial)
            if ℓt > ℓ || (ℓt >= ℓ - ℓtol && maximum(abs, data - T' * wt) < gmax)
                x, w, ℓ, moved = trial, wt, ℓt, true
                break
            end
            α /= 2
        end
        # a step that no longer raises the log-likelihood in floating point has reached its resolution
        if !moved
            converged = gmax < 1.0e-6
            break
        end
    end
    converged || throw(ArgumentError("the maximum-likelihood discrete Gaussian did not converge: the distribution has no fit with a > 0"))
    x[1] > 0 || throw(ArgumentError("the distribution is as wide as the uniform one or wider, so it has no discrete Gaussian fit"))
    return (; a = x[1], ν = shifted ? n0 + x[2] / (2x[1]) : 0.0)
end

"""Probabilities `p` with the points of `support` raised to at least 10⁻⁹ and the others zero."""
supported(p::Vector{Float64}, support::BitVector) = ifelse.(support, max.(p, 1.0e-9), 0.0)

"""
    luttinger_parameter(n::ParticleNumber, w::WindingNumber) -> (; mean, error, slow_excess, chains, plateau)

Luttinger parameter K of a one-dimensional gas on a ring, from the distributions of the
particle number N and of the winding number W that `distribution(n)` and `distribution(w)`
return. At low temperature the zero modes of a Luttinger liquid of length L at inverse
temperature β are the discrete Gaussians P(N) ∝ e^{-a(N - ν)²} and P(W) ∝ e^{-bW²} on the
integers, with a = πβv/(2KL), b = πL/(2Kβv) and v the sound velocity, so that
K = π/(2√(ab)) without v (docs/derivations.md §22). The function fits a, ν and b by maximum
likelihood, each normalised over the range of its histogram, 0..capacity for N and
-wmax..wmax for W, and returns K with the error of the delete-one-block jackknife over the
32 to 63 blocks that the error analysis keeps (docs/derivations.md §16), the bias-corrected
mean included. Both observables should have measured the same samples, and the error then
holds the correlation of N and W. Unlike π√(⟨W²⟩⟨δN²⟩), which is K only when both
distributions are wide, it holds when either is narrow: for hard points (a Tonks gas, K = 1)
at β = 1.7, L = 3, μ = 4.5, where ⟨δN²⟩ = 0.13, that product is 0.84 for the exact
distributions (test/scenarios/luttinger_tonks.jl).

A particle number or winding of the full histogram that a deleted block lacks enters the fit
of that block with the probability 10⁻⁹, so that a rare value in one block widens the error
and does not stop the call.

The form holds when the temperature is low against the Fermi energy of the gas and the ring is
long against the thermal length: the dispersion is then linear and only the zero modes
matter. The error of the fit is a statistical one; the systematic error of the form itself
is not included. The winding along one coordinate is read, so `w` must belong to a
one-dimensional system. Throws an `ArgumentError` when the system has more than one
coordinate, when the histograms differ in block length or in the number of complete blocks, as
they do when one observable has seen more samples than the other (a difference of less than
a block is not detected), when `n` lies on fewer than three particle numbers, as it does in
the [`Canonical`](@ref) ensemble, where N does not fluctuate and a is not defined, when `w`
lies on a single winding, and when a fit with a > 0 does not exist, as for a histogram as
wide as the uniform one.
"""
function luttinger_parameter(n::ParticleNumber, w::WindingNumber)
    length(w.total) == 1 || throw(ArgumentError("the Luttinger parameter needs a one-dimensional system, WindingNumber has $(length(w.total)) coordinates"))
    N, W = collect(0:(npoints(n.profile) - 1)), collect((-w.wmax):w.wmax)
    supportN, supportW = distribution(n).mean .> 0, distribution(w).mean .> 0
    return jackknife(n.profile, w.profile) do pN, pW
        a = fit_discrete_gaussian(N, supported(pN, supportN); shifted = true).a
        b = fit_discrete_gaussian(W, supported(pW, supportW); shifted = false).a
        return π / (2 * sqrt(a * b))
    end
end

"""
    Compressibility(s)

Isothermal compressibility from the fluctuations of the particle number in the
[`GrandCanonical`](@ref) ensemble,

    κ_T = β V ⟨δN²⟩ / ⟨N⟩²,    ⟨δN²⟩ = ⟨N²⟩ - ⟨N⟩²,

with V the product of the periodic sides of the box; it is (V/⟨N⟩²) ∂⟨N⟩/∂μ at fixed β and V. For a
uniform system in the periodic box it is the compressibility of the fluid, in a slab that per area of the
slab and in a tube that per length, and in a cell without a periodic side V = 1. A trapped system has no
volume of its own, so there κ_T⟨N⟩²/V = β⟨δN²⟩ = ∂⟨N⟩/∂μ is the quantity to read. Throws an
`ArgumentError` in the [`Canonical`](@ref) ensemble, where N does not fluctuate.

`estimate(k)` returns κ_T with its error, from the blocked variance of the series
∂κ_T/∂⟨N²⟩ N² + ∂κ_T/∂⟨N⟩ N to first order in the errors of the two means (delta method), as for
the ratio of [`RatioAccumulator`](@ref).

The particle number moves only through insert and remove, and a worldline inside an exchange
cycle cannot be removed, so N mixes slowly near condensation: its autocorrelation time grows
with βμ, with the dimension and with the volume. The blocked error is reliable only when the
run spans about 10³ of those times. A shorter run that stays near the capacity reports a κ_T
that is too small together with an error that is too small; ideal bosons in a 2D trap at
β = 12 with ⟨N⟩ = 6.6 of 8 gave errors seven times too small after 4·10⁵ steps. Independent
replicas show it: compare their spread with the blocked error.
"""
struct Compressibility{A <: RatioAccumulator}
    βV::Float64               # β times the product of the periodic sides, the factor of the variance in κ_T
    moments::A # the joint series N² and N
end

Compressibility(s::System) = Compressibility(SystemFacts(s))
@noinline function Compressibility(f::SystemFacts)
    k = Compressibility(f.β * periodic_volume(f.cell), RatioAccumulator())
    check_observable(k, f)
    return k
end

function check_observable(k::Compressibility, f::SystemFacts)
    refuse_open_time_observable("Compressibility", f)
    f.canonical && throw(ArgumentError("the compressibility needs the grand-canonical ensemble, where N fluctuates"))
    k.βV == f.β * periodic_volume(f.cell) || throw(ArgumentError("Compressibility was built for a different box or temperature"))
    return nothing
end

function observe!(k::Compressibility, s::System)
    N = Float64(nparticles(s))
    push!(k.moments, N^2, N)
    return nothing
end

# a = ⟨N²⟩ and b = ⟨N⟩; the coefficients are ∂κ/∂⟨N²⟩ and ∂κ/∂⟨N⟩.
function compressibility_terms(k::Compressibility)
    return function (a, b)
        b != 0 || throw(ArgumentError("the mean of the denominator is zero"))
        return (k.βV * (a - b^2) / b^2, k.βV / b^2, -2 * k.βV * a / b^3, 1.0)
    end
end
estimate(k::Compressibility) = delta_method(compressibility_terms(k), k.moments)
replica_error(k::Compressibility) = delta_replica_error(compressibility_terms(k), k.moments)

# ---------------------------------------------------------------------------------------------
# N-resolved canonical free energies and canonical projection of closed-sector observables
# (docs/derivations.md §45, ADR 0168).

"""
    has_observable_sample(obs) -> Bool

Whether closed-sector scalar observable `obs` implements
[`observable_sample`](@ref PathIntegralMonteCarlo.observable_sample) for use with
[`CanonicalProjection`](@ref). Default `false`.
"""
has_observable_sample(::Any) = false
has_observable_sample(::ThermodynamicEnergy) = true
has_observable_sample(::VirialEnergy) = true
has_observable_sample(::CentroidVirialEnergy) = true
has_observable_sample(::ParticleNumber) = true
has_observable_sample(::PairDistance) = true
has_observable_sample(::PermutationCycles) = true
has_observable_sample(::WindingNumber) = true
has_observable_sample(::WindingSuperfluidFraction) = true
has_observable_sample(::RotationalSuperfluidFraction) = true

"""
    observable_sample(obs, s::System) -> Tuple{Float64, Float64}

Configuration sample `(A, B)` of a closed-sector scalar observable `obs` whose expectation
value is `⟨A⟩ / ⟨B⟩` (with `B = 1.0` for a direct average). Used by
[`CanonicalProjection`](@ref) to accumulate conditional expectations `⟨O⟩_N = ⟨A ⋅ 1_{N_cur = N}⟩ / ⟨B ⋅ 1_{N_cur = N}⟩`
from a [`GrandCanonical`](@ref) chain. User-defined closed-sector scalar observables can
extend [`has_observable_sample`](@ref PathIntegralMonteCarlo.has_observable_sample) and this
function. Implementations must leave `s` unmodified; [`CanonicalProjection`](@ref) isolates
non-built-in observables across replicas and batched chains so mutable scratch fields on `obs`
do not alias or race.
"""
function observable_sample end

# Zero-byte isbits dispatch tokens for the built-in observables whose `observable_sample` and
# `observable_sample_and_derivative` depend only on the observable type (never reading or
# mutating any field). Using these tokens in batched KernelEx / GPU wrappers avoids allocating
# and transferring unused histograms, projection accumulators, and LocalWinding link buffers.
@enumx StatelessSampleKind begin
    ThermodynamicEnergy
    VirialEnergy
    ParticleNumber
    PairDistance
    PermutationCycles
    WindingNumber
    WindingSuperfluidFraction
    RotationalSuperfluidFraction
end

abstract type StatelessSampleToken end

struct StatelessSample{K} <: StatelessSampleToken end

# The winding observables also read the axis they were built for.
struct WindingSample{K} <: StatelessSampleToken
    axis::Int
end

stateless_sample_token(o) = o
stateless_sample_token(::ThermodynamicEnergy) = StatelessSample{StatelessSampleKind.ThermodynamicEnergy}()
stateless_sample_token(::VirialEnergy) = StatelessSample{StatelessSampleKind.VirialEnergy}()
stateless_sample_token(::ParticleNumber) = StatelessSample{StatelessSampleKind.ParticleNumber}()
stateless_sample_token(::PairDistance) = StatelessSample{StatelessSampleKind.PairDistance}()
stateless_sample_token(::PermutationCycles) = StatelessSample{StatelessSampleKind.PermutationCycles}()
stateless_sample_token(w::WindingNumber) = WindingSample{StatelessSampleKind.WindingNumber}(w.axis)
stateless_sample_token(f::WindingSuperfluidFraction) = WindingSample{StatelessSampleKind.WindingSuperfluidFraction}(f.axis)
stateless_sample_token(::RotationalSuperfluidFraction) = StatelessSample{StatelessSampleKind.RotationalSuperfluidFraction}()

observable_sample(::StatelessSample{StatelessSampleKind.ThermodynamicEnergy}, s::System) = (thermodynamic_energy(s), 1.0)
observable_sample(::StatelessSample{StatelessSampleKind.VirialEnergy}, s::System) = (virial_energy(s), 1.0)
observable_sample(e::CentroidVirialEnergy, s::System) = (centroid_virial_energy(e, s), 1.0)
observable_sample(::StatelessSample{StatelessSampleKind.ParticleNumber}, s::System) = (Float64(nparticles(s)), 1.0)

function observable_sample(::StatelessSample{StatelessSampleKind.PairDistance}, s::System)
    n, M = nparticles(s), s.M
    denom = Float64(M * n * (n - 1) ÷ 2)
    n >= 2 || return (0.0, denom)
    total = 0.0
    for j in 1:M
        x = observed_slice(s, j)
        w = slice_position_weight(s, j)
        total += w * sum_pair_squared_distances!(s.work.pair_rr, x, n, s.cell)
    end
    return (total, denom)
end

function observable_sample(::StatelessSample{StatelessSampleKind.PermutationCycles}, s::System)
    n = nparticles(s)
    exchanged = 0
    @inbounds for p in 1:n # bounds: p ∈ 1:n ≤ capacity under the System shape invariant
        exchanged += ifelse(s.next[p] != p, 1, 0)
    end
    return (Float64(exchanged), Float64(n))
end

function observable_sample(o::WindingSample{StatelessSampleKind.WindingNumber}, s::System)
    total = s.work.gradient
    reach = winding_sum!(total, s)
    return (mean_square_winding(GlobalWinding(), total, s, reach, o.axis), 1.0)
end

function observable_sample(o::WindingSample{StatelessSampleKind.WindingSuperfluidFraction}, s::System)
    total = s.work.gradient
    reach = winding_sum!(total, s)
    weighted = mean_square_weighted_winding(GlobalWinding(), total, s, reach, o.axis)
    naxes = length(winding_axes(o.axis, s.cell))
    return (weighted, 2 * naxes * s.λ * s.β * nparticles(s))
end

function observable_sample(::StatelessSample{StatelessSampleKind.RotationalSuperfluidFraction}, s::System)
    num, den, _ = rotational_superfluid_sample(s)
    return (num, den)
end

observable_sample(o::ThermodynamicEnergy, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::VirialEnergy, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::ParticleNumber, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::PairDistance, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::PermutationCycles, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::WindingNumber, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::WindingSuperfluidFraction, s::System) = observable_sample(stateless_sample_token(o), s)
observable_sample(o::RotationalSuperfluidFraction, s::System) = observable_sample(stateless_sample_token(o), s)

"""
    CanonicalFreeEnergy(s)

N-resolved canonical free energies and addition chemical potentials from the grand-canonical
particle-number distribution `P_μ(N) = Z_N exp(β μ N) / Ξ(μ)` (docs/derivations.md §45).
Throws an `ArgumentError` in the [`Canonical`](@ref) ensemble, where `N` does not fluctuate.

Samples are accumulated in a block-binned [`HistogramAccumulator`](@ref PathIntegralMonteCarlo.HistogramAccumulator)
over `N = 0..capacity` so that autocorrelation, bin-to-bin covariance and `O(1/k)` logarithmic
bias are handled jointly by delete-one-block jackknife:

- [`distribution`](@ref)`(o)` returns `P_μ(N)` over `0..capacity` with block errors.
- [`free_energy`](@ref)`(o; reference = 0)` and `free_energy(o, N; reference = 0)` return
  `F(N) - F(reference) = μ (N - reference) - (1 / β) ln(P_μ(N) / P_μ(reference))` (equal to
  the exact canonical free energy `F(N) = -(1 / β) ln Z_N` when `reference = 0`, since `Z_0 = 1`).
- [`chemical_potential`](@ref)`(o)` and `chemical_potential(o, N)` return the addition chemical
  potential `μ(N) = F(N) - F(N - 1) = μ - (1 / β) ln(P_μ(N) / P_μ(N - 1))`.
- [`covariance`](@ref)`(o; points)` returns the autocorrelation-corrected block covariance
  matrix of `P_μ(N)`.

Records the temperature `β` and chemical potential `μ` of `s` at construction and verifies both
when [`measure!`](@ref) starts or when two instances are combined with [`pool!`](@ref PathIntegralMonteCarlo.pool!).
If [`tune_chemical_potential!`](@ref) changes `μ`, build `CanonicalFreeEnergy(s)` afterwards.
"""
struct CanonicalFreeEnergy{H <: HistogramAccumulator}
    β::Float64
    μ::Float64
    profile::H
end

CanonicalFreeEnergy(s::System) = CanonicalFreeEnergy(SystemFacts(s))
@noinline function CanonicalFreeEnergy(f::SystemFacts)
    f.canonical && throw(ArgumentError("CanonicalFreeEnergy needs the grand-canonical ensemble, where N fluctuates"))
    return CanonicalFreeEnergy(f.β, f.μ, HistogramAccumulator(f.capacity + 1))
end

function check_observable(o::CanonicalFreeEnergy, f::SystemFacts)
    f.canonical && throw(ArgumentError("CanonicalFreeEnergy needs the grand-canonical ensemble, where N fluctuates"))
    npoints(o.profile) == f.capacity + 1 || throw(ArgumentError("CanonicalFreeEnergy was built for a different capacity"))
    o.β == f.β && o.μ == f.μ ||
        throw(ArgumentError("CanonicalFreeEnergy was built for a different temperature or chemical potential"))
    return nothing
end

function observe!(o::CanonicalFreeEnergy, s::System)
    add_numerator!(o.profile, nparticles(s) + 1, 1.0)
    add_denominator!(o.profile, 1, 1.0)
    end_sample!(o.profile)
    return nothing
end

"""
    distribution(o::CanonicalFreeEnergy) -> (; axis, mean, error, slow_excess, chains, plateau)

The particle numbers `0..capacity` and the grand-canonical probabilities `P_μ(N)` with their
autocorrelation-corrected errors.
"""
function distribution(o::CanonicalFreeEnergy)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    return (; axis = 0:(npoints(o.profile) - 1), mean, error, slow_excess, chains, plateau)
end

function check_free_energy_index(o::CanonicalFreeEnergy, n::Int)
    cap = npoints(o.profile) - 1
    0 <= n <= cap || throw(ArgumentError("particle number N = $n lies outside 0:$cap"))
    k = complete_blocks(o.profile)
    k >= 2 || throw(ArgumentError("the jackknife needs two complete blocks, have $k"))
    jackknife_count_supported(o.profile, n + 1) || throw(
        ArgumentError(
            "particle number N = $n has insufficient samples for jackknife (must appear in at least two complete blocks and, for pooled replicas, at least two chains)",
        ),
    )
    return nothing
end

"""
    free_energy(o::CanonicalFreeEnergy; reference = 0) -> (; axis, mean, error, slow_excess, chains, plateau)
    free_energy(o::CanonicalFreeEnergy, N; reference = 0) -> (; mean, error, slow_excess, chains, plateau)

Canonical free energy difference

    F(N) - F(reference) = μ (N - reference) - (1 / β) ln(P_μ(N) / P_μ(reference))

from the grand-canonical particle-number distribution `P_μ(N)` of `o` (docs/derivations.md §45).
When `reference = 0` (the default), `F(0) = -(1 / β) ln Z_0 = 0`, so the result is the exact
canonical free energy `F(N) = -(1 / β) ln Z_N`.

The two-argument form returns the scalar delete-one-block jackknife estimate at `N`. The
one-argument form returns a vector estimate over `axis`, the particle numbers in `0..capacity`
that appear in at least two complete blocks (and at least two chains for 4 or more pooled
replicas), removing the `O(1/k)` logarithmic bias and accounting for both autocorrelation and
the covariance between `P_μ(N)` and `P_μ(reference)`. Throws an `ArgumentError` if fewer than
two complete blocks are present or if `N` or `reference` lies outside `0..capacity` or lacks
jackknife support.
"""
function free_energy(o::CanonicalFreeEnergy, N::Integer; reference::Integer = 0)
    n, n0 = Int(N), Int(reference)
    check_free_energy_index(o, n)
    check_free_energy_index(o, n0)
    β, μ = o.β, o.μ
    return jackknife(o.profile) do R
        return μ * (n - n0) - log(R[n + 1] / R[n0 + 1]) / β
    end
end

function free_energy(o::CanonicalFreeEnergy; reference::Integer = 0)
    n0 = Int(reference)
    check_free_energy_index(o, n0)
    cap = npoints(o.profile) - 1
    axis = [n for n in 0:cap if jackknife_count_supported(o.profile, n + 1)]
    β, μ = o.β, o.μ
    res = jackknife(o.profile) do R
        p0 = R[n0 + 1]
        return [μ * (n - n0) - log(R[n + 1] / p0) / β for n in axis]
    end
    return (; axis, res.mean, res.error, res.slow_excess, res.chains, res.plateau)
end

"""
    chemical_potential(o::CanonicalFreeEnergy) -> (; axis, mean, error, slow_excess, chains, plateau)
    chemical_potential(o::CanonicalFreeEnergy, N) -> (; mean, error, slow_excess, chains, plateau)

Addition chemical potential

    μ(N) = F(N) - F(N - 1) = μ - (1 / β) ln(P_μ(N) / P_μ(N - 1))

for `N ≥ 1`, estimated by delete-one-block jackknife from the grand-canonical particle-number
histogram of `o` (docs/derivations.md §45). The two-argument form evaluates `μ(N)` at a single
`N ∈ 1..capacity`; the one-argument form evaluates `μ(N)` over `axis`, every `N ∈ 1..capacity`
for which both `N` and `N - 1` have jackknife support. Throws an `ArgumentError` when fewer
than two complete blocks exist, when `N` is outside `1..capacity`, or when no adjacent pair
`(N - 1, N)` has jackknife support.
"""
function chemical_potential(o::CanonicalFreeEnergy, N::Integer)
    n = Int(N)
    cap = npoints(o.profile) - 1
    1 <= n <= cap || throw(ArgumentError("addition chemical potential requires N in 1:$cap, got $n"))
    return free_energy(o, n; reference = n - 1)
end

function chemical_potential(o::CanonicalFreeEnergy)
    k = complete_blocks(o.profile)
    k >= 2 || throw(ArgumentError("the jackknife needs two complete blocks, have $k"))
    cap = npoints(o.profile) - 1
    axis = Int[]
    prev = jackknife_count_supported(o.profile, 1)
    for n in 1:cap
        cur = jackknife_count_supported(o.profile, n + 1)
        prev && cur && push!(axis, n)
        prev = cur
    end
    isempty(axis) && throw(
        ArgumentError(
            "no adjacent particle-number pair (N - 1, N) has sufficient samples for jackknife",
        ),
    )
    β, μ = o.β, o.μ
    res = jackknife(o.profile) do R
        return [μ - log(R[n + 1] / R[n]) / β for n in axis]
    end
    return (; axis, res.mean, res.error, res.slow_excess, res.chains, res.plateau)
end

"""
    CanonicalProjection(s, observable)

Canonical expectation `⟨O⟩_N` at every particle number `N ∈ 0..capacity` projected from a
[`GrandCanonical`](@ref) chain (docs/derivations.md §45):

    ⟨O⟩_N = ⟨A ⋅ 1_{N_cur = N}⟩_μ / ⟨B ⋅ 1_{N_cur = N}⟩_μ,

where `(A, B)` is the configuration sample of the closed-sector scalar `observable`
([`observable_sample`](@ref PathIntegralMonteCarlo.observable_sample), with `B = 1` for direct
estimators such as [`ThermodynamicEnergy`](@ref), [`VirialEnergy`](@ref),
[`CentroidVirialEnergy`](@ref), [`ParticleNumber`](@ref), [`WindingNumber`](@ref) and
[`FreeEnergyDerivative`](@ref), and the `N`-dependent or fluctuating denominator for
[`PairDistance`](@ref), [`PermutationCycles`](@ref), [`WindingSuperfluidFraction`](@ref) and
[`RotationalSuperfluidFraction`](@ref)). Throws an `ArgumentError` in the [`Canonical`](@ref)
ensemble or if `observable` is incompatible with `s` or does not implement
[`has_observable_sample`](@ref PathIntegralMonteCarlo.has_observable_sample).

Samples are accumulated in a [`HistogramAccumulator`](@ref PathIntegralMonteCarlo.HistogramAccumulator)
with one denominator per particle number:

- [`distribution`](@ref)`(o)` returns `(; axis, mean, error, slow_excess, chains, plateau)`
  over `axis = 0..capacity` using the batch-means delta method (unvisited bins and bins whose
  denominator vanishes report `mean = 0`, `error = 0`).
- [`estimate`](@ref)`(o, N)` returns `(; mean, error, slow_excess, chains, plateau)` at a single
  particle number `N` via delete-one-block jackknife, removing the `O(1/k)` ratio bias.
- [`covariance`](@ref)`(o; points)` returns the autocorrelation-corrected block covariance
  matrix across particle numbers.

[`CentroidVirialEnergy`](@ref) and user-defined observables receive isolated copies at
construction, per replica, and per batched chain so `observable` may be measured alongside
`CanonicalProjection(s, observable)` in the same [`measure!`](@ref) call without aliasing
or data races.
"""
struct CanonicalProjection{H <: HistogramAccumulator, O}
    profile::H
    observable::O
end
setup_fields(::Type{<:CanonicalProjection}) = (:observable,)

function check_projection_target(observable, f::SystemFacts)
    f.canonical && throw(ArgumentError("CanonicalProjection needs the grand-canonical ensemble, where N fluctuates"))
    has_observable_sample(observable) || throw(
        ArgumentError(
            "CanonicalProjection does not support observable $(typeof(observable)); implement PathIntegralMonteCarlo.has_observable_sample and PathIntegralMonteCarlo.observable_sample",
        ),
    )
    check_observable(observable, f)
    return nothing
end

CanonicalProjection(s::System, observable) = CanonicalProjection(SystemFacts(s), observable)
@noinline function CanonicalProjection(f::SystemFacts, observable)
    check_projection_target(observable, f)
    return CanonicalProjection(
        HistogramAccumulator(f.capacity + 1; denominators = f.capacity + 1),
        fresh_wrapped_observable(observable, ()),
    )
end

function check_observable(o::CanonicalProjection, f::SystemFacts)
    check_projection_target(o.observable, f)
    npoints(o.profile) == f.capacity + 1 || throw(ArgumentError("CanonicalProjection was built for a different capacity"))
    return nothing
end

function observe!(o::CanonicalProjection, s::System)
    n = nparticles(s)
    a, b = observable_sample(o.observable, s)
    add_numerator!(o.profile, n + 1, a)
    add_denominator!(o.profile, n + 1, b)
    end_sample!(o.profile)
    return nothing
end

"""
    distribution(o::CanonicalProjection) -> (; axis, mean, error, slow_excess, chains, plateau)

The particle numbers `0..capacity` and the canonical projected expectations `⟨O⟩_N` with their
autocorrelation-corrected batch-means delta-method errors.
"""
function distribution(o::CanonicalProjection)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    return (; axis = 0:(npoints(o.profile) - 1), mean, error, slow_excess, chains, plateau)
end

"""
    estimate(o::CanonicalProjection, N) -> (; mean, error, slow_excess, chains, plateau)

Delete-one-block jackknife estimate of the canonical expectation `⟨O⟩_N` at fixed particle
number `N ∈ 0..capacity`. Throws an `ArgumentError` if `N` lies outside `0..capacity`, if fewer
than two complete blocks exist, or if bin `N` lacks a nonzero denominator in every
leave-one-block-out (and, for 4 or more pooled chains, leave-one-chain-out) replicate.
"""
function estimate(o::CanonicalProjection, N::Integer)
    n = Int(N)
    cap = npoints(o.profile) - 1
    0 <= n <= cap || throw(ArgumentError("particle number N = $n lies outside 0:$cap"))
    k = complete_blocks(o.profile)
    k >= 2 || throw(ArgumentError("the jackknife needs two complete blocks, have $k"))
    idx = n + 1
    jackknife_denom_supported(o.profile, idx) || throw(
        ArgumentError(
            "particle number N = $n has insufficient denominator support for jackknife (must have nonzero denominator in at least two complete blocks and, for pooled replicas, at least two chains)",
        ),
    )
    return jackknife(R -> R[idx], o.profile)
end

# G-sector estimators (docs/derivations.md §12.7). They take a sample at every scheduled step
# in either sector: a closed configuration adds one to their count of Z samples, an open one
# adds its worm with the weight 1/(C M), C the constant of the extended weight (§12). The
# ratio of the two is normalised against the Z sector, whatever the sector weight.

"""
The G-sector estimators: its subtypes, built with the moves whose [`OpenClose`](@ref) defines
the G sector and held in their field `worm`. Internal, as the rest of the G-sector interface
(docs/architecture/decisions/0040-no-public-g-sector-interface.md).
"""
abstract type GSectorEstimator end

"""
Whether observable `o` takes the samples that [`measure!`](@ref) schedules in `sector`. An
observable of closed configurations takes those of `Sector.Z` only; the G-sector estimators,
the subtypes of `GSectorEstimator`, take both.
"""
observes(o, sector::Sector.T) = sector == Sector.Z
observes(::GSectorEstimator, ::Sector.T) = true

"""
The facts of a move tuple that the G-sector estimators check, read once so that the checks of
the observables are not specialised on the type of the moves: whether the tuple holds an
[`OpenClose`](@ref), and the `worm_identity` of that move.
"""
struct WormFacts
    present::Bool
    id::UInt
end
WormFacts(::Tuple{}) = WormFacts(false, UInt(0))
WormFacts(moves::Tuple{OpenClose, Vararg}) = WormFacts(true, worm_identity(first(moves)))
WormFacts(moves::Tuple) = WormFacts(Base.tail(moves))

# The `objectid` of the sector weights of `worm`, an array that each OpenClose owns. Of a
# mutable array it is the address, so it identifies the move without boxing it.
worm_identity(worm::OpenClose) = objectid(worm.weights)

"""
Throw an `ArgumentError` unless observable `o` fits `s` and the moves it is measured with, read
through their `WormFacts`. Only the G-sector estimators depend on the moves.
"""
check_observable(o, f::SystemFacts, ::WormFacts) = check_observable(o, f)
function check_observable(o::GSectorEstimator, f::SystemFacts, w::WormFacts)
    check_observable(o, f)
    return check_worm(o.worm, f, w)
end

no_worm_error() = ArgumentError("a G-sector estimator needs the moves to hold an OpenClose, which defines the G sector")

"""The [`OpenClose`](@ref) of a move tuple, which defines the G sector; throws when it holds none."""
worm_move(::Tuple{}) = throw(no_worm_error())
worm_move(moves::Tuple{OpenClose, Vararg}) = first(moves)
worm_move(moves::Tuple) = worm_move(Base.tail(moves))

"""
Throw an `ArgumentError` unless `worm`, the [`OpenClose`](@ref) a G-sector estimator was
built with, is the one among the moves with `WormFacts` `w`, and a worm open in `s` has its
largest gap. Otherwise the estimator would divide by the constant C of another extended
ensemble than the one sampled.
"""
function check_worm(worm::OpenClose, f::SystemFacts, w::WormFacts)
    w.present || throw(no_worm_error())
    w.id == worm_identity(worm) ||
        throw(ArgumentError("the G-sector estimator was built with another OpenClose than the one among the moves"))
    f.sector == Sector.G && f.worm_limit != largest_gap(worm, f) &&
        throw(ArgumentError("the open worm has the largest gap $(f.worm_limit) and the OpenClose of the estimator $(largest_gap(worm, f)); bring the system to Sector.Z with the moves that opened it (to_sector!)"))
    return nothing
end

"""Weight 1/(C M) of one G sample of `s`, with C the constant of the G sector of `worm`."""
worm_sample_weight(worm::OpenClose, s::System) = 1 / (sector_constant(worm, s) * s.M)

"""
Candidates of the two ends of an open worm, over which the G-sector estimators average
(docs/derivations.md §12.7, §52): column 1 of `heads` and `tails` is the stored end (replaced
in place by the closed equal-time endpoint for `close_equal_time_ends!`), the further columns
are regrown, `a` and `b` hold their weights, `scratch` holds temporary log half-weights for
Rao-Blackwellized reweighting, and `step` holds one trial endpoint during single-link closure.
"""
struct EndCandidates{F2 <: AbstractArray{Float64}, F1 <: AbstractArray{Float64}}
    heads::F2   # dim × (regrowths + 1)
    tails::F2   # dim × (regrowths + 1)
    a::F1       # regrowths + 1: weights of the head candidates
    b::F1       # regrowths + 1: weights of the tail candidates
    scratch::F1 # regrowths + 1: temporary log half-weights
    step::F1    # dim: scratch coordinate for single-link equal-time closure
end

EndCandidates(dim::Int, regrowths::Int) = EndCandidates(
    zeros(dim, regrowths + 1), zeros(dim, regrowths + 1),
    ones(regrowths + 1), ones(regrowths + 1),
    zeros(regrowths + 1), zeros(dim),
)

@inline is_free_system(s::System) = s.potential isa NoPotential && !interacting(s.interaction)

@inline function sum_weights(w::AbstractVector{Float64}, n::Int)
    total = 0.0
    for i in 1:n
        total += w[i]
    end
    return total
end

"""
    AbstractMomenta

The set of momenta k = 2πn/L at which [`GreensFunction`](@ref) and [`DensityITCF`](@ref)
sample: [`MomentumShells`](@ref) or [`MomentumGrid`](@ref). The set is closed.
"""
abstract type AbstractMomenta end

"""
    MomentumShells()

The momenta of a [`GreensFunction`](@ref) or [`DensityITCF`](@ref) averaged over each shell
of equal |k| of the ball |k| ≤ 2π nmax/L, L the longest side of the cell, one value per shell,
with the axis |k|, k_a = 2πn_a/L_a. The default, and the right choice for an isotropic system,
where the vectors of a shell are equivalent and their mean has the smaller error.
"""
struct MomentumShells <: AbstractMomenta end

"""
    MomentumGrid()

Every momentum vector of the cube |n_a| ≤ nmax of a [`GreensFunction`](@ref) or
[`DensityITCF`](@ref), one value per vector, with the axes 2πm/L_a, m = -nmax..nmax, of the
components a. It is the choice for a lattice or any potential that breaks the rotations of the
box, where vectors of one shell, such as (1, 0) and (0, 1) of a rectangular cell or (5, 0)
and (4, 3) of a square one, are inequivalent.
"""
struct MomentumGrid <: AbstractMomenta end

"""
    GreensFunction(s, moves, momenta = MomentumShells(); nmax = 0, regrowths = 4)

Matsubara Green's function of the plane waves of the box, G(k, t) = ⟨a_k†(t) a_k(0)⟩ with
a_k = L^(-d/2) ∫e^{-ik·x} ψ(x) dx, for the momenta k = 2πn/L of the torus with integer
vectors n, at the imaginary times t = gτ for g = 0..m̄, with m̄ the largest gap of the
[`OpenClose`](@ref) among `moves`. With `momenta` = [`MomentumShells`](@ref)(), the default,
it is averaged over each shell of equal |k| of the ball |k| ≤ 2π `nmax`/L, L the longest side;
with [`MomentumGrid`](@ref)() it is resolved at every vector of the cube |n_a| ≤ `nmax`. The
default `nmax = 0` is the uniform mode k = 0 alone in either. A particle is removed at time 0
and restored at t, and the other N - 1 particles propagate in between; it is -G(k, -t) in the
convention G(k, t) = -⟨T a_k(t) a_k†(0)⟩. The estimator is even in k sample by sample, so the
grid is symmetric under n → -n.

**Exact equal-time column and symmetric-Trotter endpoints.** Column 1 (`t = 0`) is the exact
finite-M equal-time momentum distribution G_M(k, 0) = ⟨a_k† a_k⟩ = n_k of the discrete-time
density operator e^{-β H_M} (T^M for [`Primitive`](@ref) and [`TakahashiImada`](@ref), and
the fourth-order odd-slice operator G_Chin^(M/2) for [`Chin`](@ref), docs/derivations.md §52),
obtained from gap-1 worms by closing the single missing link and reweighting the split slice
to symmetric half-weights without any O(τ) hole-time offset. Columns 2..(m̄ + 1) (`t = gτ`,
g = 1..m̄) measure the symmetric-Trotter Green's function G_M^sym(k, gτ) with half-weighted
endpoints D_N^{1/2} D_{N-1}^{1/2}, removing the O(τ) full-endpoint-weight bias at every lag
and joining smoothly onto `t = 0`. For ideal bosons on a free torus, G(k, 0) = n_k and
G(k, gτ) = e^{λ k² g τ} n_k exactly at every M ≥ 3.

**End regrowth.** Given the rest of the configuration, the head depends only on the bead
before it and the tail only on the bead after it. At each sample the estimator draws
`regrowths` further positions of each end from the free link ρ₀(τ) out of that neighbour and
applies Rao-Blackwellized symmetric half-weight reweighting across all `regrowths + 1`
candidates (docs/derivations.md §12.7, §52). At gap M - 1, where the links of the two ends
share a slice and couple through a pair interaction or a one-particle cycle, the stored ends
alone are reweighted. For a free system (`NoPotential` and `NoInteraction`), the uniform
mode `nmax = 0` takes no draws and equals row 1 of `nmax > 0` to 10⁻¹² relative (to the bit
at `regrowths = 0`). With an interaction but no external potential and no coupled forces, that
mode draws at gap 1 alone, for the column t = 0. All draws take the decoupled observer stream
of the chain and position, so measuring `GreensFunction` never alters the Markov chain. For a pair potential with an
unbounded attraction (`PathIntegralMonteCarlo.has_unbounded_attraction`) under a fourth-order
action, the variance of the end weights is formally infinite, here and in the estimators of the
equal-time density matrix, so rare samples can exceed the reported error (docs/derivations.md §52.3).

In the grand-canonical ensemble ([`GrandCanonical`](@ref)) the same ratio is the average
Σₙ P(n) Gₙ(k, t) of the canonical Green's functions over the distribution P(n) of the
particle number, each propagated with the Hamiltonian H; the Green's function propagated with
H - μN is e^{-μt} times it (docs/derivations.md §12.8).

`nmax` is at most `largest_nmax(dim)`, the largest cut-off whose cube of integer vectors
|n_a| ≤ nmax holds no more than 10⁴ of them: 4999 in one dimension, 49 in two, 10 in three.
Each row (shell or grid vector) and time (`m̄ + 1` times) is a point of the error analysis
(`HistogramAccumulator`), bounded to 10⁶ points; the constructor throws an `ArgumentError`
naming `nmax` and m̄ otherwise.

Throws an `ArgumentError` for an `nmax` outside 0..`largest_nmax(dim)` or a negative
`regrowths`. `moves` must be the tuple the estimator is measured with, and `measure!` throws
an `ArgumentError` otherwise. `distribution(G)` returns the momentum axis and the times
t = 0, τ, …, m̄ τ as its axes, and G(k, t) with its errors as matrices, one row per shell or
grid vector and one column per time.
"""
struct GreensFunction{
        S <: AbstractMomenta, W <: OpenClose,
        ZM <: AbstractArray{Int}, ZV <: AbstractArray{Int}, FK <: AbstractArray{Float64},
        E <: EndCandidates, CW <: AbstractArray{ComplexF64}, FT <: AbstractArray{Float64}, H <: HistogramAccumulator,
    } <: GSectorEstimator
    momenta::S                      # 0-byte tag recording what the rows of `distribution` are
    worm::W
    τ::Float64
    cell::Box
    volume::Float64                 # L^d
    vectors::ZM                     # d × vectors: the integer vectors n sampled
    row::ZV                         # vectors: the row of each, its shell or itself
    multiplicity::ZV                # rows: number of vectors in the row
    k::FK                           # the momentum axis: |k| per shell, or the k_a of one grid axis
    ends::E                         # candidates of the head and the tail and their weights
    head_waves::CW                  # (2nmax + 1) × d × candidates buffer: e^{2πi m x_a/L} of the head candidates, m = -nmax..nmax
    tail_waves::CW                  # the same for the tail candidates
    terms::FT                       # rows buffer: Σ over the row of the regrown cos(k·Δ)
    profile::H                      # rows × (m̄ + 1) points, row fastest: columns g = 0..m̄
end
derived_fields(::Type{<:GreensFunction}) = (:worm, :volume, :row, :multiplicity, :k, :ends, :head_waves, :tail_waves, :terms)

"""
Largest momentum cut-off `nmax` of [`GreensFunction`](@ref) in `d` dimensions: the cube of
integer vectors with |n_a| ≤ nmax, which the shells are enumerated from and which bounds the
vectors of a sample, holds at most 10⁴ of them, (2nmax + 1)^d ≤ 10⁴.
"""
largest_nmax(d::Int) = (floor(Int, 1.0e4^(1 / d)) - 1) ÷ 2

GreensFunction(s::System, moves::Tuple, momenta::AbstractMomenta = MomentumShells(); kwargs...) =
    GreensFunction(SystemFacts(s), moves, momenta; kwargs...)
@noinline function GreensFunction(f::SystemFacts, moves::Tuple, momenta::AbstractMomenta; nmax::Integer = 0, regrowths::Integer = 4)
    refuse_open_axes("GreensFunction", f)
    0 <= nmax <= largest_nmax(f.dim) ||
        throw(ArgumentError("nmax must lie in 0..$(largest_nmax(f.dim)) in $(f.dim) dimensions, got $nmax"))
    regrowths >= 0 || throw(ArgumentError("regrowths must be non-negative, got $regrowths"))
    n = Int(nmax)
    worm = worm_move(moves)
    vectors, row, multiplicity, k = momentum_rows(f.cell, n, momenta)
    rows, times = length(multiplicity), largest_gap(worm, f) + 1
    rows * times <= MAX_POINTS || throw(
        ArgumentError(
            "GreensFunction at nmax = $n has $rows rows of momenta at each of $times times, more than the $MAX_POINTS points " *
                "of its histogram; lower nmax or the largest gap of the OpenClose"
        ),
    )
    candidates = Int(regrowths) + 1
    o = GreensFunction(
        momenta, worm, f.τ, f.cell, volume(f.cell), vectors, row, multiplicity, k, EndCandidates(f.dim, candidates - 1),
        zeros(ComplexF64, 2n + 1, f.dim, candidates), zeros(ComplexF64, 2n + 1, f.dim, candidates), zeros(rows),
        HistogramAccumulator((rows, times)),
    )
    check_observable(o, f)
    return o
end

"""
The integer vectors n of `cell.dim` components that `momenta` samples as the columns of a matrix,
the row of each, the number of vectors per row, and the momentum axis on `cell`.
The cube |n_a| ≤ `nmax` is enumerated with the first component fastest. Shells keep the ball
|k| ≤ 2π `nmax`/L of the longest side L, which the cube holds whole, and give each shell of equal
|k| = √(Σ (2π n_a / L_a)²) a row, in order of increasing |k|, with the axis |k|; the grid keeps the cube and gives each vector its own row,
with the axis k_1 = 2πm/L_1, m = -nmax..nmax.
"""
function momentum_rows(cell::Box, nmax::Int, ::MomentumShells)
    d = cell.dim
    side = 2nmax + 1
    # |k|² in units of (2π/L)² of the longest side L: an integer on a cubic cell
    L = max_periodic_length(cell)
    norm2(index::Int) = sum(abs2(cube_component(index, a, nmax) * (L / cell.length[a])) for a in 1:d)
    # norms that agree to rounding belong to one shell
    inside = [index for index in 0:(side^d - 1) if norm2(index) <= nmax^2 * (1 + 1.0e-12)]
    vectors = [cube_component(index, a, nmax) for a in 1:d, index in inside]
    norms = norm2.(inside)
    shells = Float64[]
    row = Vector{Int}(undef, length(inside))
    for v in sortperm(norms)
        (isempty(shells) || norms[v] > shells[end] * (1 + 1.0e-12)) && push!(shells, norms[v])
        row[v] = length(shells)
    end
    multiplicity = Int[count(==(i), row) for i in eachindex(shells)]
    return vectors, row, multiplicity, 2π .* sqrt.(shells) ./ L
end

function momentum_rows(cell::Box, nmax::Int, ::MomentumGrid)
    d = cell.dim
    vectors = [cube_component(index, a, nmax) for a in 1:d, index in 0:((2nmax + 1)^d - 1)]
    return vectors, collect(axes(vectors, 2)), ones(Int, size(vectors, 2)), grid_momenta(cell, nmax, 1)
end

# The momenta 2πm/L_a, m = -nmax..nmax, of component `a` on `cell`.
grid_momenta(cell::Box, nmax::Int, a::Int) = [2π * m / cell.length[a] for m in (-nmax):nmax]

# The `axes` of the momenta in `distribution`: the |k| of the shells, or the momenta of each component.
momentum_axes(::MomentumShells, ::Box, k::AbstractVector{Float64}) = [collect(k)]
momentum_axes(::MomentumGrid, cell::Box, k::AbstractVector{Float64}) = [grid_momenta(cell, length(k) ÷ 2, a) for a in 1:cell.dim]

"""Component `a` of the vector of the cube |n_a| ≤ `nmax` at the 0-based `index`, the first component fastest."""
cube_component(index::Int, a::Int, nmax::Int) = mod(div(index, (2nmax + 1)^(a - 1)), 2nmax + 1) - nmax

function check_observable(o::GreensFunction, f::SystemFacts)
    refuse_open_time_observable("GreensFunction", f)
    o.τ == f.τ && o.cell == f.cell && size(o.vectors, 1) == f.dim &&
        npoints(o.profile) == length(o.multiplicity) * (largest_gap(o.worm, f) + 1) ||
        throw(ArgumentError("GreensFunction was built for a different time step, box, dimension or largest gap"))
    return nothing
end

# The gap indexes the profile bounds-checked: `observe!` is public and may be called with a
# worm that another OpenClose opened. Column 1 holds t = 0 (closed from gap 1), and columns
# 2..(m̄ + 1) hold t = gτ for gaps g = 1..m̄ with symmetric half-weighted endpoints (§52).
function observe!(o::GreensFunction, s::System)
    if worm_open(s)
        weight = worm_sample_weight(o.worm, s) / o.volume
        g = worm_gap(s)
        if length(o.terms) == 1 && has_constant_end_weights(s)
            row_terms!(weigh_stored_ends!, o, s)
        else
            row_terms!(regrow_ends_symmetric!, o, s)
        end
        offset = g * length(o.terms)
        for i in eachindex(o.terms)
            add_numerator!(o.profile, offset + i, weight * (o.terms[i] / o.multiplicity[i]))
        end
        if g == 1
            row_terms!(close_equal_time_ends!, o, s)
            for i in eachindex(o.terms)
                add_numerator!(o.profile, i, weight * (o.terms[i] / o.multiplicity[i]))
            end
        end
    else
        add_denominator!(o.profile, 1, 1.0)
    end
    end_sample!(o.profile)
    return nothing
end

"""
Fill `o.terms` with the sum over each row, a shell or a grid vector, of cos(k·(h - t))
averaged over the end candidates with weights `o.ends.a` and `o.ends.b`. Over the candidates,
Σᵢⱼ aᵢ bⱼ cos(k·(xᵢ - yⱼ)) = Re[(Σᵢ aᵢ e^{ik·xᵢ})(Σⱼ bⱼ e^{ik·yⱼ})*].
"""
function accumulate_plane_waves!(o::GreensFunction, n::Int)
    plane_waves!(o.head_waves, o.ends.heads, n, o.cell)
    plane_waves!(o.tail_waves, o.ends.tails, n, o.cell)
    nmax = (size(o.head_waves, 1) - 1) ÷ 2
    fill!(o.terms, 0.0)
    for v in axes(o.vectors, 2)
        head, tail = zero(ComplexF64), zero(ComplexF64)
        for i in 1:n
            zh, zt = complex(o.ends.a[i]), complex(o.ends.b[i])
            for a in axes(o.vectors, 1)
                m = o.vectors[a, v] + nmax + 1
                zh *= o.head_waves[m, a, i]
                zt *= o.tail_waves[m, a, i]
            end
            head += zh
            tail += zt
        end
        o.terms[o.row[v]] += real(head * conj(tail))
    end
    return o.terms
end

"""
Fill `o.terms` for the open worm of `s` with the ends that `weigh_ends!` gives: `regrow_ends_symmetric!`
at the time of the gap, `close_equal_time_ends!` at t = 0. The uniform mode alone is the sum of the
weights, which is one for a free system, whose ends are then not read.
"""
function row_terms!(weigh_ends!::F, o::GreensFunction, s::System) where {F}
    uniform = length(o.terms) == 1
    uniform && is_free_system(s) && (o.terms[1] = 1.0; return nothing)
    n = weigh_ends!(o.ends, s)
    if uniform
        o.terms[1] = sum_weights(o.ends.a, n) * sum_weights(o.ends.b, n)
    else
        accumulate_plane_waves!(o, n)
    end
    return nothing
end

"""
Fill `waves[m + nmax + 1, a, i]` with e^{2πi m x_a/L_a} for m = -nmax..nmax, the components a of
the first `n` columns x of `x`, by powers of one complex exponential per component.
"""
function plane_waves!(waves::AbstractArray{ComplexF64, 3}, x::AbstractMatrix{Float64}, n::Int, cell::Box)
    nmax = (size(waves, 1) - 1) ÷ 2
    for i in 1:n, a in axes(x, 1)
        z = cispi(2 * x[a, i] / cell.length[a])
        w = one(ComplexF64)
        waves[nmax + 1, a, i] = w
        for m in 1:nmax
            w *= z
            waves[nmax + 1 + m, a, i] = w
            waves[nmax + 1 - m, a, i] = conj(w)
        end
    end
    return waves
end

"""
    distribution(G::GreensFunction) -> (; axis = (k, t), mean, error, slow_excess, chains, plateau, axes)

The momentum axis k and the imaginary times t = gτ for g = 0..m̄ as the axes, and the
Green's function with the error of each value as matrices, one row per momentum and one
column per time, of the same type for both sets of momenta. Column 1 (`t = 0`) is the exact
finite-M equal-time momentum distribution G_M(k, 0) = n_k. With [`MomentumShells`](@ref) the
rows are the shells and k their |k|, so `mean[i, g + 1]` is G(|k_i|, gτ). With
[`MomentumGrid`](@ref) k holds the 2nmax + 1 values 2πm/L_1 of the first
component, `axes[a]` those of component a, 2πm/L_a, and the rows are the (2nmax + 1)^d vectors in
column-major order, so that `reshape(mean, ntuple(_ -> length(k), d)..., :)[i₁, …, i_d, g + 1]`
is G((axes[1][i₁], …, axes[d][i_d]), gτ). Each value is a ratio of the G-sector sum to the count of
closed samples. Throws an `ArgumentError` before the first sample of a closed configuration,
which the normalisation needs.
"""
function distribution(o::GreensFunction)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    rows = length(o.multiplicity)
    times = npoints(o.profile) ÷ rows
    t = range(0.0; step = o.τ, length = times)
    return (; axis = (copy(o.k), t), mean = reshape(mean, rows, times), error = reshape(error, rows, times), slow_excess, chains, plateau, axes = momentum_axes(o.momenta, o.cell, o.k))
end

"""
    DensityITCF(s, momenta = MomentumShells(); nmax = 1)

Density imaginary-time correlation function (ITCF) F(q, t) = ⟨ρ(q, t) ρ(-q, 0)⟩ / ⟨N⟩ of a
closed configuration (Z sector), with Fourier density modes ρ_j(q) = Σ_{p=1}^N e^{-i q·r_{p,j}},
for the reciprocal-lattice wavevectors q = 2πn/L of the box and imaginary-time lags
t = kτ for k = 0, 1, …, ⌊M/2⌋ (using time-translation and time-reversal symmetry
F(q, t) = F(q, β - t); docs/derivations.md §31).

With `momenta` = [`MomentumShells`](@ref)(), the default, F(q, t) is averaged over each shell
of equal |q| of the ball |q| ≤ 2π `nmax`/L, L the longest side; with [`MomentumGrid`](@ref)() it is resolved at every
vector of the cube |n_a| ≤ `nmax`. At t = 0, F(q, 0) = S(q) is the static structure factor,
and at q = 0, F(0, t) = ⟨N²⟩/⟨N⟩ (equal to N in [`Canonical`](@ref)). Under the
[`TakahashiImada`](@ref) action every bead is read at x + (τ²λ/6)F(x). Under the
[`Chin`](@ref) action odd slices are read unshifted and even slices at x + (τ²λ/3)F(x),
which makes every lag (even and odd) fourth order for every α ∈ [0, 1] (docs/derivations.md §31).

In the [`GrandCanonical`](@ref) ensemble the shared denominator of the
[`HistogramAccumulator`](@ref) is M N per Z-sector sample, giving
F(q, kτ) = ⟨(1/M) Σ_j Re[ρ_j(q) ρ*_{j+k}(q)]⟩ / ⟨N⟩ with ratio-estimator blocked errors;
in [`Canonical`](@ref) this reduces identically to (1/N) ⟨(1/M) Σ_j Re[ρ_j(q) ρ*_{j+k}(q)]⟩.

`nmax` must lie in 0..`largest_nmax(dim)` and the total number of points
(rows × (⌊M/2⌋ + 1)) must not exceed 10⁶; otherwise the constructor throws an
`ArgumentError`. `distribution(F)` returns the momentum axis and the lags t = kτ as its
axes, and F(q, kτ) with its errors as matrices, one row per shell or grid vector and one
column per lag.
"""
struct DensityITCF{
        S <: AbstractMomenta,
        ZM <: AbstractArray{Int}, ZV <: AbstractArray{Int}, FK <: AbstractArray{Float64},
        CW <: AbstractArray{ComplexF64}, CR <: AbstractArray{ComplexF64}, FT <: AbstractArray{Float64},
        H <: HistogramAccumulator,
    }
    momenta::S                      # 0-byte tag recording what the rows of `distribution` are
    M::Int                          # number of time slices
    τ::Float64                      # imaginary time step β / M
    cell::Box                       # simulation cell
    vectors::ZM                     # d × V: integer wavevectors n sampled
    row::ZV                         # V: row index (shell or grid vector) of each wavevector
    multiplicity::ZV                # rows: number of wavevectors in each row
    q::FK                           # momentum axis: |q| per shell, or q_a of one grid axis
    waves::CW                       # (2nmax + 1) × d buffer: e^{-2πi m x_a / L} for one bead
    rho::CR                         # V × M buffer: Fourier density modes ρ_j(q)
    terms::FT                       # rows buffer: row sums of Re[ρ_j(q) ρ*_{j+k}(q)]
    profile::H                      # rows × lags points (row fastest), shared denominator M * N
end
derived_fields(::Type{<:DensityITCF}) = (:row, :multiplicity, :q, :waves, :rho, :terms)

DensityITCF(s::System, momenta::AbstractMomenta = MomentumShells(); kwargs...) = DensityITCF(SystemFacts(s), momenta; kwargs...)
@noinline function DensityITCF(f::SystemFacts, momenta::AbstractMomenta; nmax::Integer = 1)
    refuse_open_axes("DensityITCF", f)
    0 <= nmax <= largest_nmax(f.dim) ||
        throw(ArgumentError("nmax must lie in 0..$(largest_nmax(f.dim)) in $(f.dim) dimensions, got $nmax"))
    n = Int(nmax)
    vectors, row, multiplicity, q = momentum_rows(f.cell, n, momenta)
    rows = length(multiplicity)
    lags = f.M ÷ 2 + 1
    rows * lags <= MAX_POINTS || throw(
        ArgumentError(
            "DensityITCF at nmax = $n has $rows rows of momenta at each of $lags time lags, more than the $MAX_POINTS points " *
                "of its histogram; lower nmax or M"
        ),
    )
    o = DensityITCF(
        momenta, f.M, f.τ, f.cell, vectors, row, multiplicity, q,
        zeros(ComplexF64, 2n + 1, f.dim),
        zeros(ComplexF64, size(vectors, 2), f.M),
        zeros(rows),
        HistogramAccumulator((rows, lags)),
    )
    check_observable(o, f)
    return o
end

function check_observable(o::DensityITCF, f::SystemFacts)
    refuse_open_time_observable("DensityITCF", f)
    o.M == f.M && o.τ == f.τ && o.cell == f.cell && size(o.vectors, 1) == f.dim &&
        npoints(o.profile) == length(o.multiplicity) * (f.M ÷ 2 + 1) ||
        throw(ArgumentError("DensityITCF was built for a different bead count, time step, box or dimension"))
    return nothing
end

# Fill `waves[m + nmax + 1, a]` with e^{-2πi m x_a / L_a} for m = -nmax..nmax and a = 1..d.
@inline function bead_plane_waves!(waves::AbstractMatrix{ComplexF64}, x::AbstractMatrix{Float64}, p::Int, cell::Box, d::Int, nmax::Int)
    checkbounds(waves, 1:(2 * nmax + 1), 1:d)
    checkbounds(x, 1:d, p)
    # bounds: waves and x indices checked at function entry above
    @inbounds for a in 1:d
        z = cispi(-2.0 * x[a, p] * cell.inverse[a])
        w = one(ComplexF64)
        waves[nmax + 1, a] = w
        for m in 1:nmax
            w *= z
            waves[nmax + 1 + m, a] = w
            waves[nmax + 1 - m, a] = conj(w)
        end
    end
    return waves
end

# Accumulate Fourier density modes ρ_j(q) for one time slice `j` from bead coordinates `x`.
@inline function accumulate_itcf_slice!(
        rho::AbstractMatrix{ComplexF64}, waves::AbstractMatrix{ComplexF64}, vectors::AbstractMatrix{Int},
        x::AbstractMatrix{Float64}, n::Int, j::Int, cell::Box, d::Int, V::Int, nmax::Int,
    )
    checkbounds(rho, 1:V, j)
    checkbounds(vectors, 1:d, 1:V)
    checkbounds(waves, 1:(2 * nmax + 1), 1:d)
    checkbounds(x, 1:d, 1:n)
    # bounds: all array dimensions checked above; vectors entries lie in -nmax:nmax by construction in momentum_rows
    @inbounds begin
        for v in 1:V
            rho[v, j] = zero(ComplexF64)
        end
        for p in 1:n
            bead_plane_waves!(waves, x, p, cell, d, nmax)
            for v in 1:V
                z = waves[vectors[1, v] + nmax + 1, 1]
                for a in 2:d
                    z *= waves[vectors[a, v] + nmax + 1, a]
                end
                rho[v, j] += z
            end
        end
    end
    return nothing
end

function observe!(o::DensityITCF, s::System)
    M = o.M
    d = size(o.vectors, 1)
    V = size(o.vectors, 2)
    rows = length(o.multiplicity)
    lags = M ÷ 2 + 1
    nmax = (size(o.waves, 1) - 1) ÷ 2
    s.M == M && s.dim == d ||
        throw(ArgumentError("DensityITCF was built for a different bead count or dimension"))
    n = nparticles(s)
    if n > 0
        waves = o.waves
        rho = o.rho
        vectors = o.vectors
        row = o.row
        terms = o.terms
        cell = o.cell
        if s.action isa Chin
            # Operator similarity shift (docs/derivations.md §31, ADR 0155): odd slices sit
            # between full fourth-order Chin steps (unshifted), even slices at the midpoint
            # (shifted by (τ²λ/3) F), giving O(τ⁴) accuracy at all lags for every α ∈ [0, 1].
            shift = s.τ^2 * s.λ / 3
            for j in 1:M
                if isodd(j)
                    accumulate_itcf_slice!(rho, waves, vectors, view(s.r, :, j, :), n, j, cell, d, V, nmax)
                else
                    accumulate_itcf_slice!(rho, waves, vectors, shifted_slice(s, j, shift), n, j, cell, d, V, nmax)
                end
            end
        else
            for j in 1:M
                accumulate_itcf_slice!(rho, waves, vectors, observed_slice(s, j), n, j, cell, d, V, nmax)
            end
        end
        # bounds: k ∈ 0:(lags - 1), j, j2 ∈ 1:M, v ∈ 1:V, row[v] ∈ 1:rows, i ∈ 1:rows by construction
        @inbounds for k in 0:(lags - 1)
            for i in 1:rows
                terms[i] = 0.0
            end
            for j in 1:(M - k)
                j2 = j + k
                for v in 1:V
                    z1 = rho[v, j]
                    z2 = rho[v, j2]
                    terms[row[v]] += real(z1) * real(z2) + imag(z1) * imag(z2)
                end
            end
            for j in (M - k + 1):M
                j2 = j + k - M
                for v in 1:V
                    z1 = rho[v, j]
                    z2 = rho[v, j2]
                    terms[row[v]] += real(z1) * real(z2) + imag(z1) * imag(z2)
                end
            end
            offset = k * rows
            for i in 1:rows
                add_numerator!(o.profile, offset + i, terms[i] / o.multiplicity[i])
            end
        end
        add_denominator!(o.profile, 1, Float64(M * n))
    end
    end_sample!(o.profile)
    return nothing
end

"""
    distribution(F::DensityITCF) -> (; axis = (q, t), mean, error, slow_excess, chains, plateau, axes)

The momentum axis q and the imaginary-time lags t = kτ for k = 0..⌊M/2⌋ as the axes, and
the density imaginary-time correlation function F(q, kτ) with the error of each value as
matrices, one row per momentum and one column per lag. With [`MomentumShells`](@ref) the
rows are the shells and q their |q|, so `mean[i, k + 1]` is F(|q_i|, kτ). With
[`MomentumGrid`](@ref) q holds the 2nmax + 1 values 2πm/L_1 of the first component, `axes[a]`
those of component a, 2πm/L_a, and the rows are the (2nmax + 1)^d vectors in column-major order, so that
`reshape(mean, ntuple(_ -> length(q), d)..., :)[i₁, …, i_d, k + 1]` is
F((axes[1][i₁], …, axes[d][i_d]), kτ). Throws an `ArgumentError` when the total denominator M N is zero
(for example, before two samples or in a grand-canonical run that only visited N = 0).
"""
function distribution(o::DensityITCF)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    rows = length(o.multiplicity)
    lags = o.M ÷ 2 + 1
    t = range(0.0; step = o.τ, length = lags)
    return (; axis = (copy(o.q), t), mean = reshape(mean, rows, lags), error = reshape(error, rows, lags), slow_excess, chains, plateau, axes = momentum_axes(o.momenta, o.cell, o.q))
end

"""Volume of the unit ball in `d` dimensions."""
function unit_ball_volume(d::Int)
    v = isodd(d) ? 2.0 : 1.0
    k = isodd(d) ? 3 : 2
    while k <= d
        v *= 2π / k
        k += 2
    end
    return v
end

"""
    OneBodyDensityMatrix(s, moves; nbins = 50, rmax = L / 2, regrowths = 4)

Equal-time one-body density matrix in units of the density,
n(r) = ⟨∫ ρ₁(x + r, x) dx⟩ / ⟨N⟩, averaged over the directions of r, at the centres of
`nbins` bins of the distance r up to `rmax`. Here
ρ₁(x, y) = Tr[ψ†(y) ψ(x) e^{-β H_M}] / Z_M is the exact finite-M equal-time one-body density
matrix of the discrete-time density operator e^{-β H_M} (T^M for [`Primitive`](@ref) and
[`TakahashiImada`](@ref), and the fourth-order odd-slice operator G_Chin^(M/2) for
[`Chin`](@ref), docs/derivations.md §52), with zero O(τ) hole-time offset and symmetric
half-weighted endpoints.

It is estimated from worms with a gap of one link by closing the single missing link onto an
equal-time split slice (always an odd slice under `Chin`) and reweighting the existing end on
that slice to its symmetric half-weight, normalised against the Z sector through the constant
C of the [`OpenClose`](@ref) among `moves` and the particle number of the closed samples
(docs/derivations.md §12.7, §52). In the grand-canonical ensemble,
n(r) = Σₙ P(n) n nₙ(r) / ⟨N⟩ is the ratio of ensemble averages (docs/derivations.md §12.8).
For free bosons on a torus, n(r) equals the exact continuum equal-time density matrix with
n(0) = 1 at every M ≥ 3; in general n(0) = 1 holds identically at every finite M.

**End regrowth.** At each gap-one sample the estimator draws `regrowths` further candidates
for each stored end from its adjacent free link ρ₀(τ), applies Rao-Blackwellized weights, and
closes one link per candidate (docs/derivations.md §52). `regrowths = 0` keeps only the
stored ends before drawing the closing step. All draws take the decoupled observer stream of
the chain and position, so measuring `OneBodyDensityMatrix` never alters the Markov chain.

On a torus the integral of n(r) over the box equals L^d times the condensate fraction
([`CondensateFraction`](@ref)); in a large system n(r) approaches that fraction at long range.
Throws an `ArgumentError` unless 0 < `rmax` ≤ L/2, the radius of the largest ball that the
minimum-image cell holds, `nbins` ≥ 1, and `regrowths` ≥ 0. `moves` must be the tuple the
estimator is measured with. `distribution(n)` returns the bin centres and n(r) with its error.
"""
struct OneBodyDensityMatrix{W <: OpenClose, E <: EndCandidates, H <: HistogramAccumulator} <: GSectorEstimator
    worm::W
    cell::Box
    rmax::Float64
    ends::E             # candidates of the head and the tail and their weights
    profile::H          # nbins points: Σ over the candidate pairs (i, j) in the bin of aᵢbⱼ/(C M shell) of the equal-time closed gap-1 samples, over N of the Z samples
end
derived_fields(::Type{<:OneBodyDensityMatrix}) = (:worm, :ends)

OneBodyDensityMatrix(s::System, moves::Tuple; kwargs...) = OneBodyDensityMatrix(SystemFacts(s), moves; kwargs...)
@noinline function OneBodyDensityMatrix(f::SystemFacts, moves::Tuple; nbins::Integer = 50, rmax::Real = default_rmax(f), regrowths::Integer = 4)
    nbins >= 1 || throw(ArgumentError("nbins must be positive"))
    0 < rmax < Inf && rmax <= min_periodic_half(f.cell) || throw(ArgumentError("rmax must be finite and lie in (0, L/2], the radius the minimum-image cell holds, got $rmax"))
    regrowths >= 0 || throw(ArgumentError("regrowths must be non-negative, got $regrowths"))
    o = OneBodyDensityMatrix(worm_move(moves), f.cell, Float64(rmax), EndCandidates(f.dim, Int(regrowths)), HistogramAccumulator(Int(nbins)))
    check_observable(o, f)
    return o
end

function check_observable(o::OneBodyDensityMatrix, f::SystemFacts)
    refuse_open_time_observable("OneBodyDensityMatrix", f)
    o.cell == f.cell || throw(ArgumentError("OneBodyDensityMatrix was built for a different box or dimension"))
    return nothing
end

function observe!(o::OneBodyDensityMatrix, s::System)
    if !worm_open(s)
        add_denominator!(o.profile, 1, Float64(nparticles(s)))
    elseif worm_gap(s) == 1
        c = o.ends
        n = close_equal_time_ends!(c, s)
        nbins = npoints(o.profile)
        Δ = o.rmax / nbins
        weight = worm_sample_weight(o.worm, s)
        ball = unit_ball_volume(s.dim) * Δ^s.dim
        for i in 1:n, j in 1:n
            r = sqrt(squared_distance(view(c.heads, :, i), view(c.tails, :, j), s.cell))
            k = floor(Int, r / Δ) + 1
            k <= nbins || continue
            shell = ball * (k^s.dim - (k - 1)^s.dim)
            add_numerator!(o.profile, k, weight * (c.a[i] * c.b[j]) / shell)
        end
    end
    end_sample!(o.profile)
    return nothing
end

"""
Fill the candidates `c` for the open worm of `s` at its current gap g ≥ 1 with symmetric
half-weighted endpoint weights `c.a` and `c.b`, converting the full endpoint weights of the
extended G-sector target to the symmetric-Trotter Green's function G_M^sym(x, y; gτ)
(docs/derivations.md §52), and return how many of each end count. Column 1 is the stored end;
when head and tail are independent given the rest of the configuration, columns 2.. are regrown
from the adjacent free links ρ₀(τ). They are independent unless their present links lie on the
same slice, at the gap M - 1, and either couple through the pair action or are one link.
"""
function regrow_ends_symmetric!(c::EndCandidates, s::System)
    before, t = bead_before(s, worm_head(s)), worm_tail(s)
    independent = before.slice != t.slice || (!interacting(s.interaction) && before.particle != t.particle)
    return weigh_ends_symmetric!(c, s, independent ? size(c.heads, 2) : 1)
end

"""
`regrow_ends_symmetric!` with the stored ends alone, which draws nothing and sums no pairs. It
gives the uniform mode the same value where `has_constant_end_weights`.
"""
weigh_stored_ends!(c::EndCandidates, s::System) = weigh_ends_symmetric!(c, s, 1)

"""
Whether the weight of a bead does not depend on its position, so that the sum of the symmetric
weights of an end is one constant for any candidates: no external potential and no coupled forces.
"""
@inline has_constant_end_weights(s::System) = s.potential isa NoPotential && !coupled_forces(s)

"""The first `n` candidates of each end and their symmetric weights, for `regrow_ends_symmetric!`."""
function weigh_ends_symmetric!(c::EndCandidates, s::System, n::Int)
    h, t = worm_head(s), worm_tail(s)
    before, after = bead_before(s, h), bead_after(s, t)
    draw_ends!(c, s, h, t, before, after, n)
    weigh_heads!(c, s, h, before, n, 0.5, 0.5 * end_force_weight_absent(s, h.particle, h.slice))
    reweight_log_weights!(c.a, c.scratch, n)
    weigh_tails!(c, s, t, after, n, 0.5, 0.5 * end_force_weight_absent(s, t.particle, t.slice))
    reweight_log_weights!(c.b, c.scratch, n)
    return n
end

"""
Close the single missing link of a gap-1 worm onto an equal-time split slice, fill `c` with
candidate pairs `(c.heads[:, i], c.tails[:, j])` and factorised weights `(c.a[i], c.b[j])`
whose weighted sum is an exact unbiased estimator of the finite-M equal-time density matrix
ρ₁^(M)(x, y) = Tr[ψ†(y) ψ(x) e^{-β H_M}] / Z_M (docs/derivations.md §52), and return how many
of each end count. The two ends are always independent here, because M ≥ 3.

When `iseven(h.slice)`, closes forwards onto `t.slice`; when `isodd(h.slice)`, closes
backwards onto `h.slice`. Under [`Chin`](@ref) (even M), both branches place the equal-time
split on an odd slice, sampling the exact fourth-order operator G_Chin^(kM/2) on every gap-1
sample without discarding slices.
"""
function close_equal_time_ends!(c::EndCandidates, s::System)
    h, t = worm_head(s), worm_tail(s)
    before, after = bead_before(s, h), bead_after(s, t)
    n = size(c.heads, 2)
    draw_ends!(c, s, h, t, before, after, n)
    # the end on the split slice takes its half weight, the other keeps its full one
    forward = iseven(h.slice)
    weigh_heads!(c, s, h, before, n, forward ? 1.0 : 0.5, 0.0)
    forward && close_link!(c.heads, c.scratch, c.step, s, h, t, forward)
    reweight_log_weights!(c.a, c.scratch, n)
    weigh_tails!(c, s, t, after, n, forward ? 0.5 : 1.0, 0.0)
    forward || close_link!(c.tails, c.scratch, c.step, s, h, h, forward)
    reweight_log_weights!(c.b, c.scratch, n)
    return n
end

"""The bead that the present link of the worm head `h` leaves."""
@inline bead_before(s::System, h) =
    h.slice > 1 ? (particle = h.particle, slice = h.slice - 1) : (particle = predecessor(s, h.particle), slice = s.M)
"""The bead that the present link of the worm tail `t` reaches."""
@inline function bead_after(s::System, t)
    particle, slice = successor(s, t.particle, t.slice)
    return (; particle, slice)
end

"""
Fill columns 1..`n` of the candidates: the stored ends `h` and `t` in column 1, and in the others
draws from the free link ρ₀(τ) out of the bead `before` the head and the bead `after` the tail.
"""
function draw_ends!(c::EndCandidates, s::System, h, t, before, after, n::Int)
    for d in 1:s.dim
        c.heads[d, 1] = s.r[d, h.slice, h.particle]
        c.tails[d, 1] = s.r[d, t.slice, t.particle]
    end
    σ = sqrt(2 * s.λ * s.τ)
    for i in 2:n, d in 1:s.dim
        c.heads[d, i] = wrap(s.r[d, before.slice, before.particle] + σ * normal(s.rng), s.cell, d)
        c.tails[d, i] = wrap(s.r[d, after.slice, after.particle] + σ * normal(s.rng), s.cell, d)
    end
    return nothing
end

"""
The log weights D + u of the first `n` head candidates in `c.a` and `share` D + `offset` + u in
`c.scratch`, for `reweight_log_weights!`, with D the log weight of the bead (`end_bead_weight`), of
which `share` stays, and u the pair action of its present link (docs/derivations.md §52). The pair
action of a single candidate cancels.
"""
function weigh_heads!(c::EndCandidates, s::System, h, before, n::Int, share::Float64, offset::Float64)
    from = view(s.r, :, before.slice, before.particle)
    for i in 1:n
        x = view(c.heads, :, i)
        bead = end_bead_weight(s, x, h.particle, h.slice)
        pair = n == 1 ? 0.0 : end_pair_action(s, from, x, before.particle, before.slice)
        c.a[i] = bead + pair
        c.scratch[i] = share * bead + offset + pair
    end
    return nothing
end

"""The log weights of the first `n` tail candidates in `c.b` and `c.scratch`, as `weigh_heads!`."""
function weigh_tails!(c::EndCandidates, s::System, t, after, n::Int, share::Float64, offset::Float64)
    to = view(s.r, :, after.slice, after.particle)
    for i in 1:n
        x = view(c.tails, :, i)
        bead = end_bead_weight(s, x, t.particle, t.slice)
        pair = n == 1 ? 0.0 : end_pair_action(s, x, to, t.particle, t.slice)
        c.b[i] = bead + pair
        c.scratch[i] = share * bead + offset + pair
    end
    return nothing
end

"""
Draw across the missing link, which leaves the head `h`, from every candidate in the columns of
`x` to an end on the slice of the bead `split`, `forward` from a head candidate or backwards from
a tail one. The new end replaces the candidate, and its log weight in `log_w` takes the half weight
of the new end, the pair action of the link, and the tail correction of its pairs of links. The sum
is of logs because a candidate in an attractive core has a vanishing weight and a diverging link.
"""
function close_link!(x::AbstractMatrix{Float64}, log_w::AbstractVector{Float64}, step::AbstractVector{Float64}, s::System, h, split, forward::Bool)
    σ = sqrt(2 * s.λ * s.τ)
    tail_delta = tail_action_delta(s, -1, nparticles(s) - 1)
    for i in axes(x, 2)
        from = view(x, :, i)
        for d in 1:s.dim
            step[d] = wrap(from[d] + σ * normal(s.rng), s.cell, d)
        end
        pair = forward ? end_pair_action(s, from, step, h.particle, h.slice) : end_pair_action(s, step, from, h.particle, h.slice)
        log_w[i] += 0.5 * end_bead_weight(s, step, split.particle, split.slice) + pair + tail_delta
        for d in 1:s.dim
            x[d, i] = step[d]
        end
    end
    return nothing
end

"""
Log weight of the beads of slice `j` as a function of the position `x` of particle `p` on it: the
potential term of that bead and, where the forces are coupled, the force term of the slice.
"""
end_bead_weight(s::System, x::AbstractVector{Float64}, p::Int, j::Int) =
    -s.τ * bead_potential(s, x, j) + end_force_weight(s, x, p, j)

"""
Pair action of a single link from `a` on slice `j` to `a′` on slice `j + 1` owned by `owner`,
against every other present link on slice `j`.
"""
function end_pair_action(s::System, a::AbstractVector{Float64}, a′::AbstractVector{Float64}, owner::Int, j::Int)
    interacting(s.interaction) || return 0.0
    logw = 0.0
    for q in 1:nparticles(s)
        (q == owner || !link_present(s, q, j)) && continue
        q′, j′ = successor(s, q, j)
        logw += pair_link(s, a, a′, view(s.r, :, j, q), view(s.r, :, j′, q′), j)
    end
    return logw
end

"""
The force term of the action, -`force_weight` Σ_q |F_q|², of slice `j` when particle `p` is
placed at `x`. Zero unless forces are coupled (`coupled_forces`) and `force_weight(s, j) > 0`.
"""
function end_force_weight(s::System, x::AbstractVector{Float64}, p::Int, j::Int)
    coupled_forces(s) || return 0.0
    w = force_weight(s, j)
    w == 0.0 && return 0.0
    total = load_forces!(s, j)
    total += move_bead!(s, p, x, true)
    return -w * total
end

"""
The (N - 1)-particle force term -`force_weight` Σ_{q ≠ p} |F_q|² of slice `j` with particle
`p` absent. Used by `regrow_ends_symmetric!` to convert a G-sector endpoint slice to the
symmetric operator D_N^{1/2} D_{N-1}^{1/2} when forces are coupled.
"""
function end_force_weight_absent(s::System, p::Int, j::Int)
    coupled_forces(s) || return 0.0
    w = force_weight(s, j)
    w == 0.0 && return 0.0
    total = load_forces!(s, j)
    total += move_bead!(s, p, view(s.work.trial, :, p), false)
    return -w * total
end

"""
Replace the first `n` log weights `w` by exp(`log_num[i]`)/Σₗ exp(`w[l]`), each exponential taken
relative to the largest of its kind. That of `w` is finite; where every `log_num` is -Inf, as for
closing links that all end in a hard core, the weights are zero.
"""
function reweight_log_weights!(w::AbstractVector{Float64}, log_num::AbstractVector{Float64}, n::Int)
    top, top_num = -Inf, -Inf
    for i in 1:n
        top = max(top, w[i])
        top_num = max(top_num, log_num[i])
    end
    if top_num == -Inf
        for i in 1:n
            w[i] = 0.0
        end
        return nothing
    end
    total = 0.0
    for i in 1:n
        total += exp(w[i] - top)
    end
    scale = exp(top_num - top) / total
    for i in 1:n
        w[i] = exp(log_num[i] - top_num) * scale
    end
    return nothing
end

"""
    distribution(n::OneBodyDensityMatrix) -> (; axis, mean, error, slow_excess, chains, plateau)

Bin centres of the head-tail distance and the one-body density matrix n(r) in units of the
density, averaged over each bin, with the error of each value, a ratio of the G-sector sum to
the particle number summed over the closed samples. Throws an `ArgumentError` before the
first sample of a closed configuration with particles, which the normalisation needs.
"""
function distribution(o::OneBodyDensityMatrix)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    return (; axis = radial_bin_centres(o.rmax, npoints(o.profile)), mean, error, slow_excess, chains, plateau)
end

"""
    Shell(centre; rmax, rmin = 0)

The spherical shell rmin ≤ |x - centre| < rmax of minimum-image distances around `centre`, a
region of a [`RegionDensityMatrix`](@ref): a ball for `rmin = 0`, an annulus such as a ring of
a lattice in two dimensions, a pair of intervals in one. Its dimension is that of `centre`.
Throws an `ArgumentError` unless 0 ≤ `rmin` < `rmax` and `centre` is not empty and finite;
the `RegionDensityMatrix` checks that the shell fits the box. Two shells are equal when their
centres and radii are.
"""
struct Shell{V <: AbstractVector{Float64}} <: AbstractSpatialRegion
    centre::V
    rmin::Float64
    rmax::Float64
end

function Shell(centre::AbstractVector{<:Real}; rmax::Real, rmin::Real = 0.0)
    isempty(centre) && throw(ArgumentError("the centre of a shell needs at least one coordinate"))
    all(isfinite, centre) || throw(ArgumentError("every coordinate of the centre of a shell must be finite"))
    0 <= rmin < rmax && isfinite(rmax) || throw(ArgumentError("a shell needs 0 ≤ rmin < rmax < Inf, got rmin = $rmin, rmax = $rmax"))
    return Shell(collect(Float64, centre), Float64(rmin), Float64(rmax))
end

# Shells are values: two with the same centre and radii are the same region.
Base.:(==)(a::Shell, b::Shell) = a.centre == b.centre && a.rmin == b.rmin && a.rmax == b.rmax
Base.hash(a::Shell, h::UInt) = hash(a.rmax, hash(a.rmin, hash(a.centre, hash(Shell, h))))

"""
    RegionDensityMatrix(s, moves; regrowths = 4)
    RegionDensityMatrix(s, moves, regions; regrowths = 4)
    RegionDensityMatrix(s, moves, cells::Cells; regrowths = 4, window)

One-body density matrix per particle at equal time in an orthonormal indicator basis or a
finite-box harmonic-oscillator basis:

    ρ_kl/⟨N⟩ = ⟨∫_{A_k} ∫_{A_l} ρ₁(x, y) dx dy⟩ / (√(|A_k| |A_l|) ⟨N⟩),

where ρ₁(x, y) = Tr[ψ†(y) ψ(x) e^{-β H_M}] / Z_M is the exact finite-M equal-time one-body
density matrix of the discrete-time density operator e^{-β H_M} (T^M for [`Primitive`](@ref)
and [`TakahashiImada`](@ref), and the fourth-order odd-slice operator G_Chin^(M/2) for
[`Chin`](@ref), docs/derivations.md §52). `regions` is either a grid of [`Cells`](@ref)
over the box, which resolves ρ(x, x′) in position (its average over a pair of cells is
ρ_kl/√(|A_k| |A_l|)), or a vector of disjoint [`Shell`](@ref)s, such as the sites and the
rings of a lattice. Along an [`Open`](@ref) axis the cells cover the `window` of [`Density`](@ref), a
keyword here as there; an end outside it is in no cell, so the trace lacks the
[`outside_fraction`](@ref) of the beads. An [`OscillatorBasis`](@ref) instead projects onto the Cartesian product
of oscillator states in three dimensions; its finite-box overlap matrix enters the
generalized eigenproblem. The element of two regions measures their phase coherence:
ρ_kl/√(ρ_kk ρ_ll) lies in [-1, 1] and vanishes for regions without a common phase. The
largest eigenvalue of the matrix is the Penrose-Onsager condensate fraction within the span
of the regions, which [`natural_orbital`](@ref) reads with its error and its orbital. Because
ρ₁^(M) is exact at equal time with symmetric half-weighted endpoints, a complete grid of
cells has a trace of at most 1 that tends to 1 as the cells shrink, and its largest eigenvalue is
bounded above by the exact finite-M Penrose-Onsager fraction at every M. It applies in
a trap or a lattice, where the uniform mode of [`CondensateFraction`](@ref) is not the
condensate; on a torus without a potential both are the occupation of the zero-momentum mode
per particle.

It is estimated from worms with a gap of one link by closing the single missing link onto an
equal-time split slice (always an odd slice under `Chin`), normalised against the Z sector
through the constant C of the [`OpenClose`](@ref) among `moves` and by the particle number of
the closed samples (docs/derivations.md §12.7, §52), so in the grand-canonical ensemble
ρ_kl/⟨N⟩ is the ratio of the ensemble averages Σₙ P(n) ρₙ,kl / Σₙ P(n) n. A sample adds to
the element of the regions of its head and its tail, symmetrised, because ρ₁^(M) is symmetric
in x and y. For each gap-one sample, `regrowths` further positions of each end are drawn from
the adjacent free link with Rao-Blackwellized symmetric weights before closing the missing
link, as in [`OneBodyDensityMatrix`](@ref). The default is four; zero keeps only the stored
ends before drawing the closing step.

The matrix holds K(K + 1)/2 points for K basis functions, 512 bytes each for the error analysis of
`HistogramAccumulator`. The default grid keeps it at no more than 10⁴ points, about 5 MB:
140 cells in one dimension, 11 per axis in two, 5 in three. An explicit grid or set of
shells is used as given up to 10⁶ points, 512 MB, about 1413 regions: `Cells(37)` in two
dimensions; more throw an `ArgumentError`. Throws an `ArgumentError` unless every shell has the
dimension of `s`, has rmax ≤ L/2, so that it does not overlap its own image, and is disjoint
from the others. `regrowths` must be non-negative. `moves` must be the tuple the estimator is
measured with. `distribution(ρ)` returns the matrix with its errors.
"""
struct RegionDensityMatrix{R, W <: OpenClose, FS <: AbstractArray{Float64}, E <: EndCandidates, H <: HistogramAccumulator, A <: RatioAccumulator} <: GSectorEstimator
    worm::W
    window::Box
    regions::R                     # Cells, Vector{Shell}, or PreparedOscillator
    scale::FS                      # K: 1/√|A_k|, the normalisation of the indicator functions
    ends::E                        # candidates of the head and tail for end regrowth
    matrix::H                      # K(K + 1)/2 points, the packed upper triangle, over N of the Z samples
    outside::A                     # Cells: the beads outside the window over all beads, of the Z samples
end
derived_fields(::Type{<:RegionDensityMatrix}) = (:worm, :scale, :ends)

"""Default cells per axis of `RegionDensityMatrix`: the most for which K(K + 1)/2 ≤ 10⁴, K = nbins^dim."""
function default_cell_count(dim::Int)
    nbins = 1
    while (nbins + 1)^dim * ((nbins + 1)^dim + 1) ÷ 2 <= 10_000
        nbins += 1
    end
    return nbins
end

RegionDensityMatrix(s::System, moves::Tuple; regrowths::Integer = 4, window = ()) =
    RegionDensityMatrix(s, moves, Cells(default_cell_count(s.dim)); regrowths, window)
RegionDensityMatrix(s::System, moves::Tuple, regions::Cells; regrowths::Integer = 4, window = ()) =
    RegionDensityMatrix(SystemFacts(s), moves, regions; regrowths, window)
RegionDensityMatrix(s::System, moves::Tuple, regions::AbstractVector{<:Shell}; regrowths::Integer = 4) =
    RegionDensityMatrix(SystemFacts(s), moves, regions; regrowths)
RegionDensityMatrix(s::System, moves::Tuple, basis::OscillatorBasis; regrowths::Integer = 4) = RegionDensityMatrix(SystemFacts(s), moves, basis; regrowths)
RegionDensityMatrix(f::SystemFacts, moves::Tuple, regions::Cells; regrowths::Integer = 4, window = ()) =
    region_density_matrix(f, moves, regions, regrowths, window)
RegionDensityMatrix(f::SystemFacts, moves::Tuple, regions::AbstractVector{<:Shell}; regrowths::Integer = 4) =
    region_density_matrix(f, moves, Shell{Vector{Float64}}[Shell(a.centre; a.rmin, a.rmax) for a in regions], regrowths, ())
RegionDensityMatrix(f::SystemFacts, moves::Tuple, basis::OscillatorBasis; regrowths::Integer = 4) =
    region_density_matrix(f, moves, PreparedOscillator(basis, f), regrowths, ())

@noinline function region_density_matrix(f::SystemFacts, moves::Tuple, regions, regrowths::Integer, window)
    regrowths >= 0 || throw(ArgumentError("regrowths must be non-negative, got $regrowths"))
    check_regions(regions, f)
    K = region_count(regions, f.dim)
    K * (K + 1) ÷ 2 <= MAX_POINTS ||
        throw(ArgumentError("$K regions make a matrix of $(K * (K + 1) ÷ 2) points, beyond the $MAX_POINTS a histogram holds"))
    box = observation_window(f, window)
    o = RegionDensityMatrix(
        worm_move(moves), box, regions, region_scale(regions, K, box), EndCandidates(f.dim, Int(regrowths)),
        HistogramAccumulator(K * (K + 1) ÷ 2), RatioAccumulator(),
    )
    check_observable(o, f)
    return o
end

# The oscillator basis prepared for one RegionDensityMatrix: the Gram matrix of its functions
# restricted to the box, and the buffers of their values at the ends.
struct PreparedOscillator{B <: OscillatorBasis, O <: AbstractArray{Float64}, A <: AbstractArray{Float64}, V <: AbstractArray{Float64}}
    basis::B
    overlap::O                    # K × K: ∫ φ_k φ_l over the box
    axis::A                       # (nmax + 1) × 3: the one-dimensional functions at one end
    values::V                     # K: the basis functions at one end
    head::V                       # K: Σᵢ aᵢ φ(headᵢ) over the head candidates
    tail::V                       # K: Σⱼ bⱼ φ(tailⱼ) over the tail candidates
end
derived_fields(::Type{<:PreparedOscillator}) = (:overlap, :axis, :values, :head, :tail)

@noinline function PreparedOscillator(basis::OscillatorBasis, f::SystemFacts)
    f.dim == 3 || throw(ArgumentError("OscillatorBasis requires a three-dimensional system"))
    K, n = length(basis.quantum_numbers), basis.nmax
    column = zeros(n + 1)
    # The functions are normalised on the line, so on an open axis the 1D overlap is the identity
    # matrix; on a periodic axis, entries are at most 1 and an absolute tolerance ends the
    # refinement of the entries that vanish by parity, which a relative one alone never reaches.
    function gram1d(L::Float64)
        isfinite(L) || return Matrix{Float64}(I, n + 1, n + 1)
        return [quadgk(x -> (axis_values!(column, basis, x); column[i] * column[j]), -L / 2, L / 2; rtol = 1.0e-12, atol = 1.0e-14)[1] for i in 1:(n + 1), j in 1:(n + 1)]
    end
    S1 = gram1d(f.cell.length[1])
    S2 = f.cell.length[2] == f.cell.length[1] ? S1 : gram1d(f.cell.length[2])
    S3 = f.cell.length[3] == f.cell.length[1] ? S1 : (f.cell.length[3] == f.cell.length[2] ? S2 : gram1d(f.cell.length[3]))
    q = basis.quantum_numbers
    S = [S1[q[i][1] + 1, q[j][1] + 1] * S2[q[i][2] + 1, q[j][2] + 1] * S3[q[i][3] + 1, q[j][3] + 1] for i in 1:K, j in 1:K]
    λmin, λmax = extrema(eigvals(Symmetric(S)))
    λmin > 1.0e-12 * λmax || throw(ArgumentError("oscillator basis is numerically singular in this box"))
    return PreparedOscillator(basis, S, zeros(n + 1, 3), zeros(K), zeros(K), zeros(K))
end

# The one-dimensional oscillator functions of quantum numbers 0..nmax at x, by the Hermite
# recursion H_n = 2z H_{n-1} - 2(n - 1) H_{n-2}.
function axis_values!(v::AbstractVector{Float64}, basis::OscillatorBasis, x::Float64)
    z = x / basis.oscillator_length
    g = exp(-z^2 / 2)
    h₀, h₁ = 1.0, 2z
    v[1] = basis.normalization[1] * g
    basis.nmax >= 1 && (v[2] = basis.normalization[2] * h₁ * g)
    for n in 2:basis.nmax
        h₀, h₁ = h₁, 2z * h₁ - 2(n - 1) * h₀
        v[n + 1] = basis.normalization[n + 1] * h₁ * g
    end
    return v
end

# The K basis functions at the point x, products of the one-dimensional ones.
function oscillator_values!(p::PreparedOscillator, x::AbstractVector{Float64})
    for d in 1:3
        axis_values!(view(p.axis, :, d), p.basis, x[d])
    end
    for (i, (nx, ny, nz)) in enumerate(p.basis.quantum_numbers)
        p.values[i] = p.axis[nx + 1, 1] * p.axis[ny + 1, 2] * p.axis[nz + 1, 3]
    end
    return p.values
end

region_scale(regions, K::Int, window::Box) = [1 / sqrt(region_volume(regions, k, window)) for k in 1:K]
region_scale(::PreparedOscillator, K::Int, ::Box) = ones(K)

region_count(c::Cells, dim::Int) = grid_points(c.nbins, dim)
region_count(shells::AbstractVector{<:Shell}, ::Int) = length(shells)
region_count(p::PreparedOscillator, ::Int) = length(p.basis.quantum_numbers)

region_volume(c::Cells, ::Int, window::Box) = bin_volume(window, c.nbins)
region_volume(shells::AbstractVector{<:Shell}, k::Int, window::Box) =
    unit_ball_volume(window.dim) * (shells[k].rmax^window.dim - shells[k].rmin^window.dim)

check_regions(::Cells, ::SystemFacts) = nothing
check_regions(::PreparedOscillator, ::SystemFacts) = nothing

"""
Throw an `ArgumentError` unless the shells are a non-empty set of disjoint regions of the box
of the system with facts `f`: of its dimension, each within the minimum-image cell of its centre (rmax ≤ L/2), and
each pair either apart (centres at least the sum of their outer radii apart) or one inside
the hole of the other.
"""
function check_regions(shells::AbstractVector{<:Shell}, f::SystemFacts)
    isempty(shells) && throw(ArgumentError("a RegionDensityMatrix needs at least one region"))
    halfL = min_periodic_half(f.cell)
    for (k, a) in enumerate(shells)
        length(a.centre) == f.dim || throw(ArgumentError("shell $k has $(length(a.centre)) coordinates, the system $(f.dim)"))
        a.rmax <= halfL || throw(ArgumentError("shell $k has rmax = $(a.rmax) beyond L/2 = $halfL, where it would overlap its own image"))
        for l in 1:(k - 1)
            b = shells[l]
            d = sqrt(squared_distance(a.centre, b.centre, f.cell))
            d >= a.rmax + b.rmax || d + a.rmax <= b.rmin || d + b.rmax <= a.rmin ||
                throw(ArgumentError("shells $l and $k overlap; the regions must be disjoint"))
        end
    end
    return nothing
end

"""
Region of the bead in column `p` of the positions `x` of one slice of a system in `cell`: its cell of the
grid over `window`, or the shell that holds it, and 0 when none does.
"""
region_of(c::Cells, x::AbstractMatrix{Float64}, p::Int, window::Box, cell::Box) = window_bin(x, p, window, cell, c.nbins)
function region_of(shells::AbstractVector{<:Shell}, x::AbstractMatrix{Float64}, p::Int, ::Box, cell::Box)
    bead = view(x, :, p)
    for k in eachindex(shells)
        r² = squared_distance(bead, shells[k].centre, cell)
        shells[k].rmin^2 <= r² < shells[k].rmax^2 && return k
    end
    return 0
end

function check_observable(o::RegionDensityMatrix, f::SystemFacts)
    refuse_open_time_observable("RegionDensityMatrix", f)
    fits_window(o.window, f) || throw(ArgumentError("RegionDensityMatrix was built for a different box or dimension"))
    return nothing
end

"""Index of element (k, l), k ≤ l, of a symmetric matrix packed by its upper triangle in column-major order."""
packed_index(k::Int, l::Int) = k + l * (l - 1) ÷ 2

# A worm of one link with its head in region k and its tail in region l adds
# [φ_k(h) φ_l(t) + φ_l(h) φ_k(t)]/2 to element (k, l), the symmetrised product of the indicator
# functions, so a pair of distinct regions takes half the weight. The region indexes `scale`
# and the matrix bounds-checked: `observe!` is public and may be called with another system.
function observe!(o::RegionDensityMatrix, s::System)
    if !worm_open(s)
        add_denominator!(o.matrix, 1, Float64(nparticles(s)))
        count_outside!(o, o.regions, s)
    elseif worm_gap(s) == 1
        n = close_equal_time_ends!(o.ends, s)
        add_ends!(o, o.regions, n, worm_sample_weight(o.worm, s), s.cell)
    end
    end_sample!(o.matrix)
    return nothing
end

# The beads that the grid does not hold, at the slices where the equal-time density matrix is exact: all of them, and
# the odd ones under `Chin`.
count_outside!(::RegionDensityMatrix, ::Any, ::System) = nothing
function count_outside!(o::RegionDensityMatrix, c::Cells, s::System)
    N, outside = nparticles(s), 0
    slices = 1:(s.action isa Chin ? 2 : 1):s.M
    if !is_all_periodic(s.cell)
        for j in slices, p in 1:N
            outside += region_of(c, view(s.r, :, j, :), p, o.window, s.cell) == 0
        end
    end
    push!(o.outside, outside / length(slices), Float64(N))
    return nothing
end

# The n candidate pairs of the ends, each with its weights aᵢbⱼ, added to the elements of the
# regions that hold them.
function add_ends!(o::RegionDensityMatrix, regions, n::Int, weight::Float64, cell::Box)
    c = o.ends
    for i in 1:n
        k = region_of(regions, c.heads, i, o.window, cell)
        k > 0 || continue
        for j in 1:n
            l = region_of(regions, c.tails, j, o.window, cell)
            l > 0 || continue
            pair_weight = weight * c.a[i] * c.b[j] * o.scale[k] * o.scale[l]
            add_numerator!(o.matrix, packed_index(min(k, l), max(k, l)), k == l ? pair_weight : pair_weight / 2)
        end
    end
    return nothing
end

# A smooth basis adds to every element: the sum over the candidate pairs factorises into
# H_k = Σᵢ aᵢ φ_k(headᵢ) and T_l = Σⱼ bⱼ φ_l(tailⱼ), symmetrised.
function add_ends!(o::RegionDensityMatrix, p::PreparedOscillator, n::Int, weight::Float64, ::Box)
    c = o.ends
    fill!(p.head, 0.0)
    fill!(p.tail, 0.0)
    for i in 1:n
        φ = oscillator_values!(p, view(c.heads, :, i))
        for k in eachindex(p.head, φ)
            p.head[k] += c.a[i] * φ[k]
        end
        φ = oscillator_values!(p, view(c.tails, :, i))
        for k in eachindex(p.tail, φ)
            p.tail[k] += c.b[i] * φ[k]
        end
    end
    for l in eachindex(p.head), k in 1:l
        add_numerator!(o.matrix, packed_index(k, l), weight * (p.head[k] * p.tail[l] + p.head[l] * p.tail[k]) / 2)
    end
    return nothing
end

"""The symmetric K × K matrix of the vector `v` packed by `packed_index`."""
function unpacked(v::AbstractVector{Float64}, K::Int)
    A = zeros(K, K)
    for l in 1:K, k in 1:l
        A[k, l] = A[l, k] = v[packed_index(k, l)]
    end
    return A
end

region_axis(c::Cells, window::Box) = box_bin_centres(window.length[1], c.nbins)
region_axis(shells::AbstractVector{<:Shell}, ::Box) = [Shell(a.centre; a.rmin, a.rmax) for a in shells]
region_axis(p::PreparedOscillator, ::Box) = copy(p.basis.quantum_numbers)
region_axes(c::Cells, window::Box) = [box_bin_centres(window.length[d], c.nbins) for d in 1:window.dim]
region_axes(regions, window::Box) = [region_axis(regions, window)]

"""
    distribution(ρ::RegionDensityMatrix) -> (; axis, mean, error, slow_excess, chains, plateau, overlap, axes)

The one-body density matrix per particle ρ_kl/⟨N⟩ in a symmetric K × K matrix, with the error
of each element, a ratio of the G-sector sum to the particle number summed over the closed
samples. `axis` holds the cell centres along the first coordinate, a copy of the vector of
[`Shell`](@ref)s, or the oscillator quantum numbers; `axes` holds the cell centres along every
coordinate, or `axis` alone for the other bases; `overlap` is the Gram matrix of the basis
(identity for cells and shells). Throws an `ArgumentError` before the first sample of a closed configuration with particles.
"""
function distribution(o::RegionDensityMatrix)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.matrix)
    K = length(o.scale)
    return (; axis = region_axis(o.regions, o.window), mean = unpacked(mean, K), error = unpacked(error, K), slow_excess, chains, plateau, overlap = basis_overlap(o.regions, K), axes = region_axes(o.regions, o.window))
end

outside_fraction(o::RegionDensityMatrix{<:Cells}) = estimate(o.outside)
Base.show(io::IO, o::RegionDensityMatrix{<:Cells}) = show_grid(io, "RegionDensityMatrix", o.regions.nbins, o.window, o.outside)

# Indicator functions are orthonormal; the oscillator functions restricted to the box have the
# Gram matrix S, and their occupations solve A v = λ S v.
basis_overlap(regions, K::Int) = Matrix{Float64}(I, K, K)
basis_overlap(p::PreparedOscillator, ::Int) = copy(p.overlap)
density_eigenvalues(regions, A::Matrix{Float64}) = eigvals(Symmetric(A))
density_eigenvalues(p::PreparedOscillator, A::Matrix{Float64}) = eigvals(Symmetric(A), Symmetric(p.overlap))
density_eigensystem(regions, A::Matrix{Float64}) = eigen(Symmetric(A))
density_eigensystem(p::PreparedOscillator, A::Matrix{Float64}) = eigen(Symmetric(A), Symmetric(p.overlap))

"""
    natural_orbital(ρ::RegionDensityMatrix) -> (; fraction, error, orbital)

The largest eigenvalue of the matrix ρ_kl/⟨N⟩ of `distribution(ρ)`, with its standard error,
and the natural orbital that it occupies. The returned vector gives its coefficients in the
basis, normalised with the overlap matrix (Euclidean normalisation for cells and shells), and
is signed to a positive sum. The eigenvalue is per particle, not divided by
the trace of the matrix. Because `RegionDensityMatrix` samples the exact finite-M equal-time
density matrix ρ₁^(M)/⟨N⟩ (docs/derivations.md §52), the eigenvalue is bounded above by the
exact finite-M Penrose-Onsager fraction, at most 1, at every M and
converges to it from below as the regions refine. For ideal bosons on a torus without a
potential it is the occupation of the zero-momentum mode at every M. The fraction and its error come from the
delete-one-block jackknife over the 32 to 63 blocks that the error analysis of the run keeps
(docs/derivations.md §16), which also removes the bias of order 1/n by which the largest
eigenvalue of a noisy matrix exceeds that of its mean. The error is calibrated once a block
is much longer than the autocorrelation time and the largest eigenvalue is separated from the
next by more than its error. Without a condensate, when several eigenvalues are equal within
their errors (an insulator with one orbital per site), the largest is the maximum of nearly
equal values, which is not a smooth function of the matrix, and neither the bias correction
nor the error holds; the fraction then only says that no orbital is macroscopically
occupied. The orbital is that of the matrix of all samples. Throws an `ArgumentError` before
two complete blocks, before the first sample of a closed configuration with particles, and
when every closed sample with particles lies in one block, so that leaving it out leaves no
normalisation.
"""
function natural_orbital(o::RegionDensityMatrix)
    K = length(o.scale)
    fraction, error = jackknife(ratios -> last(density_eigenvalues(o.regions, unpacked(ratios, K))), o.matrix)
    orbital = density_eigensystem(o.regions, unpacked(estimate(o.matrix).mean, K)).vectors[:, K]
    sum(orbital) < 0 && (orbital .*= -1)
    return (; fraction, error, orbital)
end

"""
    occupations(ρ::RegionDensityMatrix) -> (; mean, error, slow_excess, chains, plateau)

All eigenvalues of the matrix returned by `distribution(ρ)`, in descending order, and their
delete-one-block jackknife errors. Each eigenvalue is bias-corrected by its jackknife. Errors
are reliable when the eigenvalue is separated from its neighbours by more than their errors;
degenerate occupations are not smooth functions of the matrix and their errors are not
calibrated. Throws an `ArgumentError` under the same conditions as [`natural_orbital`](@ref).
"""
function occupations(o::RegionDensityMatrix)
    K = length(o.scale)
    return jackknife(ratios -> reverse(density_eigenvalues(o.regions, unpacked(ratios, K))), o.matrix)
end

"""
    coherence(ρ::RegionDensityMatrix, k, l) -> (; mean, error, slow_excess, chains, plateau)

The phase coherence ρₖₗ/√(ρₖₖρₗₗ) between regions `k` and `l`, and its delete-one-block
jackknife error. Region indices must be between one and the number of regions; equal indices
have coherence one, exact: zero error, and `plateau` true. For distinct regions, throws an `ArgumentError` if either
diagonal element is not positive, in the full estimate or in any delete-one-block estimate.
"""
function coherence(o::RegionDensityMatrix, k::Integer, l::Integer)
    K = length(o.scale)
    1 <= k <= K && 1 <= l <= K || throw(ArgumentError("region indices must be between 1 and $K, got ($k, $l)"))
    k == l && return (; mean = 1.0, error = 0.0, slow_excess = 0.0, chains = 0, plateau = true)
    result = jackknife(o.matrix) do ratios
        ρ = unpacked(ratios, K)
        product = ρ[k, k] * ρ[l, l]
        product > 0 || throw(ArgumentError("coherence is undefined unless both diagonal elements are positive"))
        return ρ[k, l] / sqrt(product)
    end
    return result
end

"""
    CondensateFraction(s, moves; regrowths = 4)

Equal-time condensate fraction of a system in a periodic box, the occupation of the
zero-momentum mode per particle, ⟨n₀⟩/⟨N⟩ = G_M(0, 0)/⟨N⟩ with G_M the equal-time
[`GreensFunction`](@ref) of the discrete-time density operator e^{-β H_M}
(docs/derivations.md §52), free of any O(τ) hole-time offset. In the grand-canonical ensemble
both averages run over the particle number, Σₙ P(n) Gₙ(0, 0) / Σₙ P(n) n
(docs/derivations.md §12.8). On a finite torus the occupation of the zero-momentum mode is
the integral of the one-body density matrix over the box, and in the thermodynamic limit it
is the long-range limit of n(r) ([`OneBodyDensityMatrix`](@ref)).

For a free system (`NoPotential` and `NoInteraction`), the closing link weight is identically
one and the estimator takes no random draws. With a periodic potential or pair interaction,
each gap-1 sample closes the missing link onto an equal-time split slice (always an odd slice
under [`Chin`](@ref)) with `regrowths` extra end candidates, matching row 1 column 1 of
[`GreensFunction`](@ref) divided by ⟨N⟩.

A confined system has no zero-momentum mode to condense into, and the constructor throws an `ArgumentError`
for a potential that confines along any axis ([`is_confining`](@ref PathIntegralMonteCarlo.is_confining)); its condensate fraction
is the Penrose-Onsager fraction of [`natural_orbital`](@ref) of a
[`RegionDensityMatrix`](@ref). `regrowths` must be non-negative. `moves` must be the tuple
the estimator is measured with. `estimate(f)` returns the fraction, a ratio of two averages
over the samples of both sectors, with its autocorrelation-corrected error.
"""
struct CondensateFraction{W <: OpenClose, E <: EndCandidates, A <: RatioAccumulator} <: GSectorEstimator
    worm::W
    ends::E             # candidates of the head and the tail and their weights
    acc::A
end
derived_fields(::Type{<:CondensateFraction}) = (:worm, :ends)

CondensateFraction(s::System, moves::Tuple; kwargs...) = CondensateFraction(SystemFacts(s), moves; kwargs...)
@noinline function CondensateFraction(facts::SystemFacts, moves::Tuple; regrowths::Integer = 4)
    regrowths >= 0 || throw(ArgumentError("regrowths must be non-negative, got $regrowths"))
    f = CondensateFraction(worm_move(moves), EndCandidates(facts.dim, Int(regrowths)), RatioAccumulator())
    check_observable(f, facts)
    return f
end

function check_observable(o::CondensateFraction, f::SystemFacts)
    refuse_open_time_observable("CondensateFraction", f)
    any(f.confining_axes) && throw(ArgumentError("a confined system has no zero-momentum mode to condense into; its condensate fraction is the Penrose-Onsager fraction, natural_orbital of a RegionDensityMatrix"))
    size(o.ends.heads, 1) == f.dim || throw(ArgumentError("CondensateFraction was built for a different dimension"))
    return nothing
end

function observe!(f::CondensateFraction, s::System)
    if worm_open(s)
        a = 0.0
        if worm_gap(s) == 1
            w = worm_sample_weight(f.worm, s) / volume(s.cell)
            if is_free_system(s)
                a = w
            else
                n = close_equal_time_ends!(f.ends, s)
                a = w * sum_weights(f.ends.a, n) * sum_weights(f.ends.b, n)
            end
        end
        push!(f.acc, a, 0.0)
    else
        push!(f.acc, 0.0, Float64(nparticles(s)))
    end
    return nothing
end

estimate(f::CondensateFraction) = estimate(f.acc)

"""
    StructureFactor(s, momenta = MomentumShells(); nmax = 4)

Static structure factor of the particles at the wavevectors q = 2πn/L of the torus with
integer vectors n, S(q) = ⟨|ρ_q|²⟩/⟨N⟩ with ρ_q = Σᵢ e^{iq·rᵢ} the density mode of one time
slice, averaged over the M slices, and its connected part S_c(q) = (⟨|ρ_q|²⟩ - |⟨ρ_q⟩|²)/⟨N⟩
(docs/derivations.md §21). S_c is S without the Bragg peaks of a state that breaks the
translations of the box, such as a lattice or a trap; for a uniform system ⟨ρ_q⟩ = 0 at q ≠ 0
and the two agree. At q = 0, S = ⟨N²⟩/⟨N⟩ and S_c = (⟨N²⟩ - ⟨N⟩²)/⟨N⟩, which vanishes in the
[`Canonical`](@ref) ensemble. With `momenta` = [`MomentumShells`](@ref)(), the default, it is
averaged over each shell of equal |q| of the ball |q| ≤ 2π `nmax`/L, L the longest side; with [`MomentumGrid`](@ref)()
it is resolved at every vector of the cube |n_a| ≤ `nmax`. The cost of a sample is
O(N M) per wavevector. Under [`TakahashiImada`](@ref) every bead is read at x + (τ²λ/6)∇V(x),
as for [`Density`](@ref). Both averages are ratios of means over the samples, so in the
[`GrandCanonical`](@ref) ensemble a configuration counts with its number of particles
(docs/derivations.md §12.9). Throws an `ArgumentError` unless 0 ≤ `nmax` ≤ the largest cut-off
that the histogram of the wavevectors holds.

The samples are those of the closed configurations of [`measure!`](@ref).
`distribution(S)` returns the axis and the two functions with their errors.
"""
struct StructureFactor{
        S <: AbstractMomenta,
        ZM <: AbstractArray{Int}, ZV <: AbstractArray{Int}, FK <: AbstractArray{Float64},
        CV <: AbstractArray{ComplexF64}, CW <: AbstractArray{ComplexF64}, H <: HistogramAccumulator,
    }
    momenta::S                      # 0-byte tag recording what the rows of `distribution` are
    cell::Box
    M::Int
    vectors::ZM                     # d × vectors: the integer vectors n sampled
    row::ZV                         # vectors: the row of each, its shell or itself
    multiplicity::ZV                # rows: number of vectors in the row
    q::FK                           # the wavevector axis: |q| per shell, or the q_a of one grid axis
    partner::ZV                     # vectors: the index of -n, the vector itself for n = 0
    modes::CV                       # vectors buffer: ρ_q of the slice
    waves::CW                       # (2nmax + 1) × d × capacity buffer: e^{2πi m x_a/L} of the slice, m = -nmax..nmax
    profile::H                      # 3 vectors + 1 points, each over its own denominator: |ρ_q|²/M over N, Re ρ_q/M and Im ρ_q/M over 1, then N over 1
end
derived_fields(::Type{<:StructureFactor}) = (:row, :multiplicity, :q, :partner, :modes, :waves)

StructureFactor(s::System, momenta::AbstractMomenta = MomentumShells(); kwargs...) = StructureFactor(SystemFacts(s), momenta; kwargs...)
@noinline function StructureFactor(f::SystemFacts, momenta::AbstractMomenta; nmax::Integer = 4)
    refuse_open_axes("StructureFactor", f)
    0 <= nmax <= largest_nmax(f.dim) ||
        throw(ArgumentError("nmax must lie in 0..$(largest_nmax(f.dim)) in $(f.dim) dimensions, got $nmax"))
    n = Int(nmax)
    vectors, row, multiplicity, q = momentum_rows(f.cell, n, momenta)
    points = 3 * size(vectors, 2) + 1
    index = Dict(vectors[:, v] => v for v in axes(vectors, 2))
    partner = [index[-vectors[:, v]] for v in axes(vectors, 2)]
    points <= MAX_POINTS || throw(
        ArgumentError(
            "StructureFactor at nmax = $n has $points points, more than the $MAX_POINTS of its histogram; lower nmax"
        ),
    )
    o = StructureFactor(
        momenta, f.cell, f.M, vectors, row, multiplicity, q, partner, zeros(ComplexF64, size(vectors, 2)), zeros(ComplexF64, 2n + 1, f.dim, f.capacity),
        HistogramAccumulator(points; denominators = points),
    )
    check_observable(o, f)
    return o
end

function check_observable(o::StructureFactor, f::SystemFacts)
    refuse_open_time_observable("StructureFactor", f)
    o.cell == f.cell && o.M == f.M && size(o.vectors, 1) == f.dim && size(o.waves, 3) == f.capacity ||
        throw(ArgumentError("StructureFactor was built for a different box, bead count, dimension or capacity"))
    return nothing
end

"""ρ_q of vector `v` on the slice whose plane waves `o.waves` hold: Σᵢ Πₐ e^{2πi nₐ xₐᵢ/L}, the first `N` particles."""
function density_mode(o::StructureFactor, v::Int, N::Int, nmax::Int)
    ρ = zero(ComplexF64)
    for i in 1:N
        z = one(ComplexF64)
        for a in axes(o.vectors, 1)
            z *= o.waves[o.vectors[a, v] + nmax + 1, a, i]
        end
        ρ += z
    end
    return ρ
end

# The histogram indices stay bounds-checked: `observe!` is public and may be called with a
# system other than the one the observable was sized for.
function observe!(o::StructureFactor, s::System)
    N = nparticles(s)
    V = size(o.vectors, 2)
    nmax = (size(o.waves, 1) - 1) ÷ 2
    for j in 1:s.M
        plane_waves!(o.waves, observed_slice(s, j), N, o.cell)
        w = slice_position_weight(s, j)
        for v in 1:V
            # ρ_{-q} = conj(ρ_q), so the vector of the larger index takes it from its partner
            ρ = o.partner[v] < v ? conj(o.modes[o.partner[v]]) : density_mode(o, v, N, nmax)
            o.modes[v] = ρ
            if s.action isa Chin
                add_numerator!(o.profile, v, w * abs2(ρ) / o.M)
                add_numerator!(o.profile, V + v, w * real(ρ) / o.M)
                add_numerator!(o.profile, 2V + v, w * imag(ρ) / o.M)
            else
                add_numerator!(o.profile, v, abs2(ρ) / o.M)
                add_numerator!(o.profile, V + v, real(ρ) / o.M)
                add_numerator!(o.profile, 2V + v, imag(ρ) / o.M)
            end
        end
    end
    add_numerator!(o.profile, 3V + 1, Float64(N))
    for v in 1:V
        add_denominator!(o.profile, v, Float64(N))
        add_denominator!(o.profile, V + v, 1.0)
        add_denominator!(o.profile, 2V + v, 1.0)
    end
    add_denominator!(o.profile, 3V + 1, 1.0)
    end_sample!(o.profile)
    return nothing
end

"""
The mean over each row of S and S_c from the point ratios `R` of the histogram of a
[`StructureFactor`](@ref): S rows first, then S_c rows. With R_v = ⟨|ρ|²⟩/⟨N⟩,
⟨Re ρ⟩ and ⟨Im ρ⟩ of vector v and ⟨N⟩ last, S_c = R_v - (⟨Re ρ⟩² + ⟨Im ρ⟩²)/⟨N⟩.
"""
function structure_factors(o::StructureFactor, R::Vector{Float64})
    V, rows = size(o.vectors, 2), length(o.multiplicity)
    S, Sc = zeros(rows), zeros(rows)
    for v in 1:V
        S[o.row[v]] += R[v] / o.multiplicity[o.row[v]]
        Sc[o.row[v]] += (R[v] - (R[V + v]^2 + R[2V + v]^2) / R[3V + 1]) / o.multiplicity[o.row[v]]
    end
    return vcat(S, Sc)
end

"""
    distribution(S::StructureFactor) -> (; axis, mean, error, slow_excess, chains, plateau, connected, connected_error, axes)

The wavevector axis q and the structure factor S(q) and its connected part S_c(q) with their
errors, one value per row. With [`MomentumShells`](@ref) the rows are the shells and q their
|q|. With [`MomentumGrid`](@ref) q holds the 2nmax + 1 values 2πm/L_1 of the first
component, `axes[a]` those of component a, 2πm/L_a, and the rows are the (2nmax + 1)^d vectors in
column-major order, so that `reshape(mean, ntuple(_ -> length(q), d)...)[i₁, …, i_d]` is
S((axes[1][i₁], …, axes[d][i_d])). S_c is a nonlinear function of the means, so the values are the
delete-one-block jackknife of the histogram of the observable, bias-corrected to order 1/n
(`PathIntegralMonteCarlo.jackknife`), with its errors. Throws an `ArgumentError` before two complete
blocks of samples.
"""
function distribution(o::StructureFactor)
    rows = length(o.multiplicity)
    r = jackknife(R -> structure_factors(o, R), o.profile)
    return (;
        axis = copy(o.q), mean = r.mean[1:rows], error = r.error[1:rows],
        r.slow_excess, r.chains, r.plateau, connected = r.mean[(rows + 1):end], connected_error = r.error[(rows + 1):end],
        axes = momentum_axes(o.momenta, o.cell, o.q),
    )
end

"""
    sample_count(o)

Number of samples accumulated by observable `o`, not the effective number of independent
samples. A sample counts when `observe!` records it; a scheduled sample skipped by
`measure!` because an observable does not observe the current sector does not count. A
G-sector estimator counts samples from both sectors, including samples that add zero to its
numerator or denominator. By default the length of the accumulator `o.acc`.
"""
sample_count(o) = length(o.acc)

sample_count(g::PairCorrelation) = length(g.profile)
sample_count(n::ParticleNumber) = length(n.profile)
sample_count(k::Compressibility) = length(k.moments)
sample_count(o::CanonicalFreeEnergy) = length(o.profile)
sample_count(o::CanonicalProjection) = length(o.profile)
sample_count(o::GreensFunction) = length(o.profile)
sample_count(o::DensityITCF) = length(o.profile)
sample_count(o::OneBodyDensityMatrix) = length(o.profile)
sample_count(o::RegionDensityMatrix) = length(o.matrix)
sample_count(o::StructureFactor) = length(o.profile)

# the error of the scalar that `estimate` returns, from the spread of the pooled replicas
replica_error(o::ThermodynamicEnergy) = replica_error(o.acc)
replica_error(o::VirialEnergy) = replica_error(o.acc)
replica_error(o::CentroidVirialEnergy) = replica_error(o.acc)
replica_error(o::PairDistance) = replica_error(o.acc)
replica_error(o::PermutationCycles) = replica_error(o.acc)
replica_error(o::WindingNumber) = replica_error(o.acc)
replica_error(o::WindingSuperfluidFraction) = replica_error(o.acc)
replica_error(o::RotationalSuperfluidFraction) = replica_error(o.acc)
replica_error(o::ParticleNumber) = replica_error(o.acc)
replica_error(o::CondensateFraction) = replica_error(o.acc)

covariance(o::Density; points) = covariance(o.acc; points)
covariance(o::PairDistance; points) = covariance(o.profile; points)
covariance(o::PairCorrelation; points) = covariance(o.profile; points)
covariance(o::PermutationCycles; points) = covariance(o.profile; points)
covariance(o::WindingNumber; points) = covariance(o.profile; points)
covariance(o::WindingSuperfluidFraction{<:LocalWinding}; points) = covariance(o.profile.profile; points)
covariance(o::RotationalSuperfluidFraction; points) = covariance(o.profile; points)
covariance(o::ParticleNumber; points) = covariance(o.profile; points)
covariance(o::CanonicalFreeEnergy; points) = covariance(o.profile; points)
covariance(o::CanonicalProjection; points) = covariance(o.profile; points)
covariance(o::GreensFunction; points) = covariance(o.profile; points)
covariance(o::DensityITCF; points) = covariance(o.profile; points)
covariance(o::OneBodyDensityMatrix; points) = covariance(o.profile; points)
# the matrix is stored as its upper triangle: point (k, l) of the K × K matrix is entry
# packed_index(min(k, l), max(k, l)) of the accumulator
function covariance(o::RegionDensityMatrix; points)
    K = length(o.scale)
    entries = CartesianIndices((K, K))
    stored = [packed_index(minmax(Tuple(entries[p])...)...) for p in points]
    return covariance(o.matrix; points = stored)
end

# ---------------------------------------------------------------------------------------
# Pressure and specific heat (docs/derivations.md §35). Both are derivatives of ln Z_M at
# fixed M of the discretised action that is sampled: the volume derivative and the second
# derivative with respect to β.
# ---------------------------------------------------------------------------------------

"""
    Pressure(s)

Pressure of a periodic box, P = (1/β) ∂ ln Z_M/∂V at fixed M and N, for the discretised action
that the chain samples (docs/derivations.md §35). Scaling every coordinate with the box side L
gives

    P = [dNM - Σ_links ⟨X²⟩/(2λτ) - S_scale] / (d β L^d),

with the sums over all N M links and the beads of every slice, and S_scale = L ∂_L S_int the
scaling derivative of the interaction action under (x, L) → (s x, s L) at s = 1. ⟨X²⟩ is the
squared length of a link averaged over its periodic images with the weight of the free
propagator on the torus (the minimum-image distance squared unless one time step can carry a
particle half way across the box, as in [`ThermodynamicEnergy`](@ref)). Each term of an
interaction (or [`InteractionSum`](@ref)) contributes independently:

- an isotropic primitive pair potential adds `τ Σ_j c_j Σ_{p<q} r_pq·∇U(r_pq)` with c_j the
  slice weight of the action (1 for [`Primitive`](@ref) and [`TakahashiImada`](@ref), 2/3 or
  4/3 for [`Chin`](@ref)) and r_pq the minimum image;
- a homogeneous periodic Ewald interaction ([`EwaldCoulombInteraction`](@ref), degree k = -1,
  or coreless [`EwaldDipolarInteraction`](@ref), degree k = -3) adds `τ k Σ_j c_j Σ_{p<q} V(r_pq)`
  plus `k β N v_self`;
- an exact pair propagator adds `-Σ_links (r·∇_r u + r′·∇_{r′} u)` from
  [`pair_action_gradients`](@ref PathIntegralMonteCarlo.pair_action_gradients) (or
  `2τ (∂_τ u + pair_action_virial)`);
- with coupled forces, [`TakahashiImada`](@ref) and [`Chin`](@ref) add the scaling derivative
  of the squared total force, `(τ³λ/6) Σ_j Q_j` and `2τ³λ Σ_j d_j Q_j`, with
  `Q_j = Σ_p F_p·(L ∂_L F_p)` of slice j (using [`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian)
  for isotropic potentials and `(k - 1) ∇V` for homogeneous Ewald terms).

The estimator is exact at finite M for every permutation sector, with no assumption of a large box.

Throws an `ArgumentError` unless the ensemble is [`Canonical`](@ref), the external potential
is [`NoPotential`](@ref) (the volume derivative of a potential that is fixed in space or
periodic in the box depends on how it scales, which is not defined here), and every term of the
interaction has a continuous volume derivative with no unhandled surface term: a tabulated
propagator whose action jumps at `rmax` (`virial_boundary_jump > 1e-3`), a [`ContactInteraction`](@ref)
whose hard core moves with `a/√(2λτ) > 0.02`, an [`EwaldDipolarInteraction`](@ref) with `rcore > 0`
(whose weight jumps at the core), a primitive potential without [`pair_gradient`](@ref PathIntegralMonteCarlo.pair_gradient)
(`CutoffMode.Hard`), or a pair potential under [`TakahashiImada`](@ref)/[`Chin`](@ref) without
[`pair_hessian`](@ref PathIntegralMonteCarlo.pair_hessian) are refused. `estimate(p)` returns the
mean and its autocorrelation-corrected error. The variance grows with M like that of
[`ThermodynamicEnergy`](@ref).
"""
struct Pressure{A <: BinningAccumulator}
    acc::A
end

Pressure(s::System) = Pressure(SystemFacts(s))
@noinline function Pressure(f::SystemFacts)
    p = Pressure(BinningAccumulator())
    check_observable(p, f)
    return p
end

estimate(p::Pressure) = estimate(p.acc)
replica_error(p::Pressure) = replica_error(p.acc)

# Refusals of interactions whose scaling with the cell has no estimator, or leaves a surface term
# that no configuration carries. The analytical tail accounts for the cutoff of tail-corrected terms.
function check_pressure_interaction(name::String, f::SystemFacts)
    check_virial_boundary(f, f.pressure_virial_boundary_jump)
    f.box_moving_core_bounded || throw(
        ArgumentError(
            "$name of $(f.interaction_type) moves its hard core under box scaling, on which the weight jumps, " *
                "and leaves out the surface term of that motion, which no configuration carries: at a/√(2λτ) above $MOVING_CORE_LIMIT " *
                "the term exceeds 10⁻⁶ of the estimator (docs/derivations.md §33, §35); use a smaller scattering length or a larger time step",
        ),
    )
    f.cell_scaling ||
        throw(ArgumentError("$name is not supported for anisotropic interaction $(f.interaction_type): with a hard core the weight jumps at the core, leaving a surface term that no configuration carries, and an anisotropic potential without known box scaling has no cell derivative"))
    f.pair_action_scaling ||
        throw(ArgumentError("$name needs pair_action_gradients or pair_action_virial for exact pair propagator $(f.interaction_type)"))
    f.pressure_potential_gradient ||
        throw(ArgumentError("$name needs a primitive pair potential with pair_gradient (has_gradient is false)"))
    f.coupled_forces && !f.pressure_force_hessian &&
        throw(ArgumentError("$name under $(nameof(f.action_type)) with a pair potential needs pair_hessian (has_hessian is false)"))
    return nothing
end

function check_observable(::Pressure, f::SystemFacts)
    refuse_open_time_observable("Pressure", f)
    f.canonical || throw(ArgumentError("the pressure estimator needs the canonical ensemble"))
    f.no_potential ||
        throw(ArgumentError("the pressure estimator needs a box without an external potential (NoPotential): the volume derivative of a fixed or periodic potential depends on how it scales"))
    f.interacting || return nothing
    check_pressure_interaction("the pressure estimator", f)
    return nothing
end

observe!(p::Pressure, s::System) = (push!(p.acc, pressure(s)); nothing)

# Σ_links of the image-averaged squared link length and the variance of that length over the
# images, as in `thermodynamic_energy`; the variance is zero when no other image has weight.
function image_averaged_links(s::System)
    kinetic, reach, _ = link_sums(no_bead, s)
    images_vanish(reach, s.cell, 1 / (4 * s.λ * s.τ)) && return kinetic, 0.0
    square, _, spread = link_image_sums(s)
    return square, spread
end

# Contribution of pair (p, q) to L ∂_L S_pair, summed over every term of `s.interaction` in its
# own convention (docs/derivations.md §35, §36).
@inline add_pair_scaling(s::System, p::Int, q::Int, total::Float64) =
    fold_terms((acc, t) -> add_term_scaling(s, t, p, q, acc), total, s.interaction)

@inline term_link_scaling(t::AbstractInteraction, lnk::Tuple, τ::Float64, λ::Float64) =
    pair_action_scaling(t, term_link(t, lnk)..., τ, λ)
@inline term_link_scaling(t::AbstractInteraction, lnk::NTuple{11, Float64}, τ::Float64, λ::Float64) =
    is_anisotropic(t) ?
    pair_action_scaling_vec(t, lnk[6], lnk[7], lnk[8], lnk[9], lnk[10], lnk[11], τ, λ) :
    pair_action_scaling(t, term_link(t, lnk)..., τ, λ)

function add_term_scaling(s::System, t::AbstractInteraction, p::Int, q::Int, total::Float64)
    interacting(t) || return total
    if is_exact_propagator(t)
        # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
        @inbounds for j in 1:s.M
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            lnk = link_geometry(
                t, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
            )
            total -= term_link_scaling(t, lnk, s.τ, s.λ)
        end
        return total
    elseif is_anisotropic(t)
        # V(sr; sL) = s^k V(r; L) => L ∂_L (τ c_j V) = τ c_j k V(r; L)
        deg = cell_scaling_degree(t)
        # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; dim == 3 for anisotropic terms
        @inbounds for j in 1:s.M
            rx = min_image(s.r[1, j, p] - s.r[1, j, q], s.cell, 1)
            ry = min_image(s.r[2, j, p] - s.r[2, j, q], s.cell, 2)
            rz = min_image(s.r[3, j, p] - s.r[3, j, q], s.cell, 3)
            total += s.τ * slice_position_weight(s, j) * deg * bead_term_vec(t, rx, ry, rz)
        end
        return total
    end
    # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
    @inbounds for j in 1:s.M
        rr = squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), s.cell)
        total += s.τ * slice_position_weight(s, j) * rr * pair_gradient(t, rr)
    end
    return total
end

# Contribution of pair (p, q) on the loaded slice to Q_j^cell = Σ_p F_p ⋅ (L ∂_L F_p) for one
# potential term `t` of a mixed anisotropic sum: (k - 1) ∇V_t ⋅ (F_p - F_q) for a homogeneous
# Ewald term of degree k, and U″(r) r ⋅ (F_p - F_q) for an isotropic pair potential.
@inline function term_cell_force_scaling(
        t::AbstractInteraction, x::AbstractMatrix{Float64}, F::AbstractMatrix{Float64},
        p::Int, q::Int, cell::Box, dim::Int,
    )
    is_exact_propagator(t) && return 0.0
    if is_anisotropic(t)
        # bounds: p, q ∈ 1:N ≤ capacity and dim == 3 for anisotropic terms
        @inbounds begin
            rx = min_image(x[1, p] - x[1, q], cell, 1)
            ry = min_image(x[2, p] - x[2, q], cell, 2)
            rz = min_image(x[3, p] - x[3, q], cell, 3)
            _, gx, gy, gz = pair_value_and_gradient_vec(t, rx, ry, rz)
            return (cell_scaling_degree(t) - 1.0) * (gx * (F[1, p] - F[1, q]) + gy * (F[2, p] - F[2, q]) + gz * (F[3, p] - F[3, q]))
        end
    end
    rr, rF = 0.0, 0.0
    # bounds: p, q ∈ 1:N ≤ capacity, d ∈ 1:dim by System shape invariant
    @inbounds for d in 1:dim
        Δ = min_image(x[d, p] - x[d, q], cell, d)
        rr += Δ^2
        rF += Δ * (F[d, p] - F[d, q])
    end
    return pair_hessian(t, rr) * rF
end

# Q_j^cell = Σ_p F_p ⋅ (L ∂_L F_p) of slice `j` for `Pressure` (`NoPotential`, coupled forces).
function slice_cell_force_scaling(s::System, j::Int)
    U = s.interaction
    if !is_anisotropic(U)
        load_forces!(s, j)
        return slice_force_scaling(s)
    end
    if !summed(U)
        # A single homogeneous Ewald potential in NoPotential has F_p(sX; sL) = s^(k - 1) F_p(X; L).
        return (cell_scaling_degree(U) - 1.0) * force_sum(s, j)
    end
    load_forces!(s, j)
    x, F, present = s.work.trial, s.work.forces, s.work.present
    cell, dim = s.cell, s.dim
    return fold_interacting_pairs(s, 0.0) do acc, p, q
        # bounds: p, q ∈ 1:N ≤ capacity on present by System shape invariant
        @inbounds (present[p] && present[q]) || return acc
        acc + sum_terms(t -> term_cell_force_scaling(t, x, F, p, q, cell, dim), U)
    end
end

# L ∂_L of τ Σ_j d_j τ²λ Σ_p |F_p|² (the force term of the action): 2τ³λ Σ_j d_j Q_j^cell,
# with d_j = 1/12 for Takahashi-Imada. Zero unless the forces are coupled.
function force_scaling(s::System)
    coupled_forces(s) || return 0.0
    total = 0.0
    if s.action isa Chin
        for j in 1:s.M
            total += last(slice_weights(s.action, j)) * slice_cell_force_scaling(s, j)
        end
        return 2 * s.τ^3 * s.λ * total
    end
    for j in 1:s.M
        total += slice_cell_force_scaling(s, j)
    end
    return s.τ^3 * s.λ / 6 * total
end

function pressure(s::System)
    pairs = fold_interacting_pairs(s, 0.0) do acc, p, q
        add_pair_scaling(s, p, q, acc)
    end
    n = nparticles(s)
    self_scale = s.β * n * sum_terms(self_energy_scaling, s.interaction)
    tail_scale = s.β * (0.5 * n * (n - 1)) * interaction_tail_virial(s.interaction)
    scaling = pairs + self_scale + tail_scale + force_scaling(s)
    return (s.dim * n * s.M - first(image_averaged_links(s)) / (2 * s.λ * s.τ) - scaling) / (s.dim * s.β * volume(s.cell))
end

"""
    SpecificHeat(s)

Heat capacity C = -β² ∂E/∂β at fixed M, N and box (or trap), for the discretised action that the
chain samples (docs/derivations.md §35). With ε the sample of [`ThermodynamicEnergy`](@ref),
E = ⟨ε⟩ and ∂E/∂β = ⟨∂ε/∂β⟩ - (⟨ε²⟩ - ⟨ε⟩²), so

    C = β² (⟨ε²⟩ - ⟨ε⟩² - ⟨∂ε/∂β⟩),

    ∂ε/∂β = (1/M) [ -dN/(2τ²) + Σ_links ⟨X²⟩/(2λτ³M) - Σ_links Var(X²)/(16λ²τ⁴M)
                    + (1/M) Σ_beads ∂²_τ(τW) - (1/M) Σ_links ∂²_τ u_pair ],

with ⟨X²⟩ and Var(X²) the mean and variance of the squared length of a link over its periodic
images under the free torus propagator (the minimum-image distance squared and zero unless
one time step can carry a particle half way across the box), ∂²_τ(τW) zero for
[`Primitive`](@ref), (τλ/2)|∇V|² for [`TakahashiImada`](@ref) and 6 d_j τλ |∇V|² for
[`Chin`](@ref) (the squared total force on every particle of a slice with a pair potential),
and ∂²_τ u_pair the second τ derivative [`pair_action_second_derivative`](@ref PathIntegralMonteCarlo.pair_action_second_derivative)
of every exact pair-propagator term (identically zero for primitive pair potentials, including
anisotropic Ewald sums). The estimator is exact at finite M, for every permutation sector, in
traps and in periodic boxes.

C is a nonlinear function of the means ⟨ε² - ∂ε/∂β⟩ and ⟨ε⟩, so `estimate(c)` takes its error
from the linearised series by the delta method of [`RatioAccumulator`](@ref), blocked for
autocorrelation. The estimator is biased low by β² Var(⟨ε⟩) = β² σ_ε²/n_eff, with σ_ε² the variance
of ε, that is by the fraction (β² σ_ε²/C)/n_eff of C. The ratio β² σ_ε²/C is large when the
energy fluctuates much more than the heat capacity (a large M), so the bias is negligible
against the error only once n_eff exceeds the square of that ratio. The variance of the
fluctuation term grows with M, like that of [`ThermodynamicEnergy`](@ref), so the error bar of C
is larger than that of E at equal length.

Throws an `ArgumentError` unless the ensemble is [`Canonical`](@ref) and every term of the
interaction is either a primitive pair potential (linear in τ) or an exact pair propagator
declaring [`has_pair_action_second_derivative`](@ref PathIntegralMonteCarlo.has_pair_action_second_derivative).
"""
struct SpecificHeat{A <: RatioAccumulator}
    β::Float64
    moments::A # the joint series ε² - ∂ε/∂β and ε
end

SpecificHeat(s::System) = SpecificHeat(SystemFacts(s))
@noinline function SpecificHeat(f::SystemFacts)
    c = SpecificHeat(f.β, RatioAccumulator())
    check_observable(c, f)
    return c
end

function check_observable(c::SpecificHeat, f::SystemFacts)
    refuse_open_time_observable("SpecificHeat", f)
    f.canonical || throw(ArgumentError("the specific heat needs the canonical ensemble"))
    c.β == f.β || throw(ArgumentError("SpecificHeat was built for a different temperature"))
    f.interacting || return nothing
    f.pair_action_second_derivative ||
        throw(ArgumentError("the specific heat needs pair_action_second_derivative (has_pair_action_second_derivative is false) for exact pair propagator $(f.interaction_type), or a primitive pair potential"))
    return nothing
end

# a = ⟨ε² - ∂ε/∂β⟩ and b = ⟨ε⟩; the coefficients are ∂C/∂a and ∂C/∂b.
specific_heat_terms(c::SpecificHeat) = (a, b) -> (c.β^2 * (a - b^2), c.β^2, -2 * c.β^2 * b, 1.0)
estimate(c::SpecificHeat) = delta_method(specific_heat_terms(c), c.moments)
sample_count(c::SpecificHeat) = length(c.moments)
replica_error(c::SpecificHeat) = delta_replica_error(specific_heat_terms(c), c.moments)

function observe!(c::SpecificHeat, s::System)
    ε = thermodynamic_energy(s)
    push!(c.moments, ε^2 - energy_curvature(s), ε)
    return nothing
end

# ∂²_τ(τW) of the bead (j, p) for the action with no force coupling: 0 for Primitive,
# (τλ/2)|∇V|² for Takahashi-Imada and 6 d_j τλ |∇V|² for Chin.
energy_curvature_potential(::Primitive, s::System, j::Int, p::Int) = 0.0
function energy_curvature_potential(::TakahashiImada, s::System, j::Int, p::Int)
    potential_and_gradient!(s.work.gradient, s.potential, view(s.r, :, j, p))
    return s.τ * s.λ / 2 * sum_abs2(s.work.gradient)
end
function energy_curvature_potential(a::Chin, s::System, j::Int, p::Int)
    potential_and_gradient!(s.work.gradient, s.potential, view(s.r, :, j, p))
    return 6 * last(slice_weights(a, j)) * s.τ * s.λ * sum_abs2(s.work.gradient)
end

# Σ_j ∂²_τ of the force term of the action with coupled forces: (τλ/2) Σ_j |F|² for
# Takahashi-Imada and 6 τλ Σ_j d_j |F|² for Chin.
function force_curvature(s::System)
    coupled_forces(s) || return 0.0
    total = 0.0
    if s.action isa Chin
        for j in 1:s.M
            total += last(slice_weights(s.action, j)) * force_sum(s, j)
        end
        return 6 * s.τ * s.λ * total
    end
    for j in 1:s.M
        total += force_sum(s, j)
    end
    return s.τ * s.λ / 2 * total
end

@inline term_link_second_derivative(t::AbstractInteraction, lnk::Tuple, τ::Float64, λ::Float64) =
    pair_action_second_derivative(t, term_link(t, lnk)..., τ, λ)
@inline term_link_second_derivative(t::AbstractInteraction, lnk::NTuple{11, Float64}, τ::Float64, λ::Float64) =
    is_anisotropic(t) ?
    pair_action_second_derivative_vec(t, lnk[6], lnk[7], lnk[8], lnk[9], lnk[10], lnk[11], τ, λ) :
    pair_action_second_derivative(t, term_link(t, lnk)..., τ, λ)

# Σ_links ∂²_τ u_pair over exact pair-propagator terms of `s.interaction` (primitive pair
# potentials are linear in τ and contribute 0, skipped at compile time).
function add_term_second_derivatives(s::System, t::AbstractInteraction, p::Int, q::Int, total::Float64)
    (is_exact_propagator(t) && interacting(t)) || return total
    # bounds: p, q ∈ 1:N and j ∈ 1:M under the System shape invariant
    @inbounds for j in 1:s.M
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        lnk = link_geometry(
            t, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), s.cell,
        )
        total += term_link_second_derivative(t, lnk, s.τ, s.λ)
    end
    return total
end

function pair_curvature(s::System)
    (is_exact_propagator(s.interaction) && interacting(s.interaction)) || return 0.0
    return fold_interacting_pairs(s, 0.0) do acc, p, q
        fold_terms((a, t) -> add_term_second_derivatives(s, t, p, q, a), acc, s.interaction)
    end
end

# ∂ε/∂β of the thermodynamic energy at fixed configuration and M.
function energy_curvature(s::System)
    kinetic, spread = image_averaged_links(s)
    pot = 0.0
    # bounds: p ∈ 1:N and j ∈ 1:M under the System shape invariant
    coupled_forces(s) || @inbounds for p in 1:nparticles(s), j in 1:s.M
        pot += energy_curvature_potential(s.action, s, j, p)
    end
    pot += force_curvature(s)
    pair = pair_curvature(s)
    τ, λ, M = s.τ, s.λ, s.M
    return (-s.dim * nparticles(s) / (2τ^2) + kinetic / (2λ * τ^3 * M) - spread / (16λ^2 * τ^4 * M) + (pot - pair) / M) / M
end

# ---------------------------------------------------------------------------------------------
# Path Integral Ground State (PIGS) observables: MixedEnergy, PotentialEnergy, and
# projection_convergence (docs/derivations.md §54, ADR 0179).

"""
    MixedEnergy(s)

Mixed ground-state energy estimator for [`OpenTime`](@ref) (PIGS) systems
(docs/derivations.md §54): averages the local energy `E_L(R) = -λ (∇² ψ_T / ψ_T) + V(R)`
over the two path ends `j = 1` and `j = M`,

    E_mixed = (E_L(R_1) + E_L(R_M)) / 2.

Its expectation value equals `⟨ψ_T | H G_τ^(M - 1) | ψ_T⟩ / ⟨ψ_T | G_τ^(M - 1) | ψ_T⟩`
at any finite bead count `M` and projection time `β = (M - 1) τ`. When `ψ_T` is an exact
eigenstate of `H`, `E_L(R)` is constant and `MixedEnergy` has zero variance. Requires an
[`OpenTime`](@ref) system with a smooth pointwise pair potential (no exact pair propagator
or hard core). `estimate(e)` returns the mean and its autocorrelation-corrected error.
"""
struct MixedEnergy{A <: BinningAccumulator}
    acc::A
end

MixedEnergy(s::System) = MixedEnergy(SystemFacts(s))
@noinline function MixedEnergy(f::SystemFacts)
    e = MixedEnergy(BinningAccumulator())
    check_observable(e, f)
    return e
end

function check_pointwise_pair_potential(f::SystemFacts, caller::String)
    f.interacting && f.exact_propagator &&
        throw(ArgumentError("$caller requires a pointwise pair potential, not exact pair propagator $(f.interaction_type)"))
    f.has_hard_core &&
        throw(ArgumentError("$caller requires a smooth pair potential without a hard core"))
    return nothing
end

function check_observable(::MixedEnergy, f::SystemFacts)
    f.open_time || throw(ArgumentError("MixedEnergy requires an OpenTime system"))
    check_pointwise_pair_potential(f, "MixedEnergy")
    if f.trial_boundary == TrialBoundary.JastrowCutoffTooLarge
        throw(
            ArgumentError(
                "MixedEnergy with JastrowTrial on a periodic box requires rcut <= L/2 (L/2 = $(min_periodic_half(f.cell))) " *
                    "so that the pair factor is C^1-smooth across periodic boundaries",
            ),
        )
    elseif f.trial_boundary == TrialBoundary.GaussianReachesBoundary
        throw(
            ArgumentError(
                "MixedEnergy with GaussianTrial on a periodic box requires α (L/2)^2 >= $(0.5 * CLOUD_MARGIN^2) " *
                    "or a confining potential with L/2 >= $CLOUD_MARGIN cloud sizes (L/2 = $(min_periodic_half(f.cell))) " *
                    "so that the trial wavefunction vanishes at the periodic faces",
            ),
        )
    end
    return nothing
end

observe!(e::MixedEnergy, s::System) = (push!(e.acc, 0.5 * (local_energy_slice(s, 1) + local_energy_slice(s, s.M))); nothing)
estimate(e::MixedEnergy) = estimate(e.acc)
replica_error(e::MixedEnergy) = replica_error(e.acc)

"""
    PotentialEnergy(s)

Diagonal potential energy estimator `V(R) = Σ_p V_ext(r_p) + Σ_{p<q} U(r_p - r_q) + N v_self`.
On [`OpenTime`](@ref) (PIGS) systems it samples the middle time slice `cld(M, 2)` (at
projection time `β / 2` from both ends for odd `M`, using the shifted slice for
[`TakahashiImada`](@ref) and [`Chin`](@ref)). On [`PeriodicTime`](@ref) systems it averages
over all `M` slices with the action's slice position weights. Requires a smooth pointwise
pair potential (no exact pair propagator or hard core).
"""
struct PotentialEnergy{A <: BinningAccumulator}
    acc::A
end

PotentialEnergy(s::System) = PotentialEnergy(SystemFacts(s))
@noinline function PotentialEnergy(f::SystemFacts)
    e = PotentialEnergy(BinningAccumulator())
    check_observable(e, f)
    return e
end

function check_observable(::PotentialEnergy, f::SystemFacts)
    return check_pointwise_pair_potential(f, "PotentialEnergy")
end

function observe!(e::PotentialEnergy, s::System)
    n = nparticles(s)
    if is_open_time(s)
        x = view(middle_observed_slice(s), :, 1:n)
        push!(e.acc, slice_potential_energy(s.potential, s.interaction, x, s.cell, s.τ, s.λ))
        return nothing
    end
    total = 0.0
    for j in 1:s.M
        x = view(observed_slice(s, j), :, 1:n)
        total += slice_position_weight(s, j) * slice_potential_energy(s.potential, s.interaction, x, s.cell, s.τ, s.λ)
    end
    push!(e.acc, total / s.M)
    return nothing
end

estimate(e::PotentialEnergy) = estimate(e.acc)
replica_error(e::PotentialEnergy) = replica_error(e.acc)

"""
    projection_convergence(betas, observables; sigma = 2.0) -> (; converged, betas, means, errors, difference, error, pull, plateau)

Check convergence in the PIGS projection time `β` across two or more runs at strictly
increasing `betas` (typically at fixed time step `τ`). Evaluates [`estimate`](@ref) on each
entry of `observables` and tests whether the two largest projection times both have finite
means, positive finite errors, a binning `plateau`, and agree within `sigma` combined standard
errors:

    |μ(β_n) - μ(β_{n - 1})| <= sigma * sqrt(σ(β_n)^2 + σ(β_{n - 1})^2).

Returns a named tuple with the boolean `converged`, the validated `betas`, `means` and
`errors` vectors, the last-step `difference`, its combined standard `error`, its `pull`
(`difference / error`), and whether every observable reached its binning `plateau`.
Throws an `ArgumentError` unless `betas` is strictly increasing, positive, finite, and of
the same length `>= 2` as `observables`, and `sigma` is positive and finite.
"""
function projection_convergence(betas::AbstractVector{<:Real}, observables; sigma::Real = 2.0)
    n = length(betas)
    n >= 2 || throw(ArgumentError("projection_convergence needs at least two projection times, got $n"))
    length(observables) == n ||
        throw(ArgumentError("betas (length $n) and observables (length $(length(observables))) must have the same length"))
    z = Float64(sigma)
    0.0 < z < Inf || throw(ArgumentError("sigma must be positive and finite, got $sigma"))
    bs = Vector{Float64}(undef, n)
    for i in 1:n
        b = Float64(betas[i])
        0.0 < b < Inf || throw(ArgumentError("projection times must be positive and finite, got $b"))
        i > 1 && !(b > bs[i - 1]) && throw(ArgumentError("projection times must be strictly increasing, got $b after $(bs[i - 1])"))
        bs[i] = b
    end
    means = Vector{Float64}(undef, n)
    errors = Vector{Float64}(undef, n)
    plateau = true
    last_plateau = true
    for i in 1:n
        est = estimate(observables[i])
        means[i] = Float64(est.mean)
        errors[i] = Float64(est.error)
        p = Bool(est.plateau)
        plateau &= p
        if i >= n - 1
            last_plateau &= p
        end
    end
    difference = means[n] - means[n - 1]
    err = hypot(errors[n], errors[n - 1])
    errors_valid = isfinite(means[n]) && isfinite(means[n - 1]) &&
        0.0 < errors[n] < Inf && 0.0 < errors[n - 1] < Inf && isfinite(err) && err > 0.0
    pull = errors_valid ? difference / err : (difference == 0.0 ? 0.0 : copysign(Inf, difference))
    converged = last_plateau && errors_valid && abs(difference) <= z * err
    return (; converged, betas = bs, means, errors, difference, error = err, pull, plateau)
end

# ---------------------------------------------------------------------------------------
# Local spatial energy and pressure profiles through `Cells` (docs/derivations.md §51).
# ---------------------------------------------------------------------------------------

# Add `w` in equal shares to the cells `bins`.
@inline function deposit!(h::HistogramAccumulator, bins::NTuple{K, Int}, w::Float64) where {K}
    w == 0.0 && return nothing
    for b in bins
        add_numerator!(h, b, w / K)
    end
    return nothing
end

"""
    LocalEnergyProfile(s, cells::Cells; window)

Local energy density profile `e(r)` on a regular [`Cells`](@ref) grid of `nbins` cells per
axis (`nbins^dim` cells in column-major order), decomposing [`ThermodynamicEnergy`](@ref)
spatially across beads and links (docs/derivations.md §51):

- kinetic link energy `(d/(2τ) - ⟨|X|²⟩/(4λτ²))/M`, split equally between the two endpoint
  beads of each link;
- external potential, self-energy, and fourth-order gradient/force terms
  (`c_j (V + v_self)/M + 3 d_j τ²λ |F_{p,j}|²/M`) at each bead `(p, j)`;
- pair interaction energy `-∂_τ u_pair/M`, split symmetrically between the two beads on slice `j`
  for bead-separable primitive pair potentials and in quarters across the four endpoint beads of
  each pair link for exact pair propagators and mixed sums;
- the homogeneous tail energy of `CutoffMode.TailCorrected`, `(N - 1)/2` pair tails per
  particle, spread evenly over its beads.

Beads are binned at their observed slice positions (`observed_slice`, matching [`Density`](@ref)),
over the box `[-L_d/2, L_d/2)` on [`Periodic`](@ref) axes and over the `window` of [`Density`](@ref) on
[`Open`](@ref) axes, where a bead outside it counts in the edge cell. On every single configuration, the volume-weighted sum
over all cells equals `ThermodynamicEnergy` identically to machine precision:

    Σ_k e_k ΔV = E_th,

for every action ([`Primitive`](@ref), [`TakahashiImada`](@ref), [`Chin`](@ref)), potential,
interaction, ensemble, and [`Box`](@ref). [`OpenTime`](@ref) systems are refused.

`estimate(e)` returns the global energy `E_th` with its autocorrelation-corrected error;
`distribution(e)` returns `(; axes, mean, error, slow_excess, chains, plateau)` with
`mean` the local energy density `e(r)` in column-major order; `covariance(e; points)` returns
the batch-means covariance between selected cells.
"""
struct LocalEnergyProfile{H <: HistogramAccumulator, A <: BinningAccumulator, Z <: AbstractArray{Int}}
    nbins::Int
    window::Box
    M::Int
    bin::Z      # M × capacity: cell index of bead (j, p) for the current sample
    profile::H  # nbins^dim points, 1 shared denominator (samples): local energy density e(r)
    acc::A      # global total energy E = Σ_k e_k ΔV
end
derived_fields(::Type{<:LocalEnergyProfile}) = (:bin,)

LocalEnergyProfile(s::System, cells::Cells; window = ()) = LocalEnergyProfile(SystemFacts(s), cells; window)
@noinline function LocalEnergyProfile(f::SystemFacts, cells::Cells; window = ())
    e = LocalEnergyProfile(
        cells.nbins, observation_window(f, window), f.M,
        zeros(Int, f.M, f.capacity),
        HistogramAccumulator(grid_shape(cells.nbins, f.dim)),
        BinningAccumulator(),
    )
    check_observable(e, f)
    return e
end

function check_observable(e::LocalEnergyProfile, f::SystemFacts)
    refuse_open_time_observable("LocalEnergyProfile", f)
    e.M == f.M && fits_window(e.window, f) &&
        size(e.bin, 1) == f.M && size(e.bin, 2) >= f.capacity &&
        npoints(e.profile) == pow_dim(e.nbins, f.dim) ||
        throw(ArgumentError("LocalEnergyProfile was built for a different box, dimension, bead count or capacity"))
    return nothing
end

# Accumulate local pair energy of pair `(p, q)` into `e.profile` and return `total` plus the pair's energy.
function add_local_pair_energy!(e::LocalEnergyProfile, s::System, p::Int, q::Int, inv_vol::Float64, total::Float64)
    U, M, cell = s.interaction, s.M, s.cell
    inv_M = inv(Float64(M))
    if has_bead_terms(U)
        chin_coupled = s.action isa Chin && coupled_forces(s)
        # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; e.bin checked in observe!
        @inbounds for j in 1:M
            g = if is_anisotropic(U)
                bead_term_at(U, view(s.r, :, j, p), view(s.r, :, j, q), cell)
            else
                bead_term(U, squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), cell))
            end
            c = chin_coupled ? first(slice_weights(s.action, j)) : 1.0
            ep = -c * bead_pair_action_derivative(U, g, g, s.τ) * inv_M
            deposit!(e.profile, (e.bin[j, p], e.bin[j, q]), ep * inv_vol)
            total += ep
        end
        return total
    end
    # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; e.bin checked in observe!
    @inbounds for j in 1:M
        p′, j′ = successor(s, p, j)
        q′, _ = successor(s, q, j)
        link = link_geometry(
            U, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), cell,
        )
        ep = -slice_pair_action_derivative(s, link, j) * inv_M
        deposit!(e.profile, (e.bin[j, p], e.bin[j, q], e.bin[j′, p′], e.bin[j′, q′]), ep * inv_vol)
        total += ep
    end
    return total
end

function observe!(e::LocalEnergyProfile, s::System)
    N = nparticles(s)
    M, dim, cell, τ, λ = s.M, s.dim, s.cell, s.τ, s.λ
    checkbounds(e.bin, 1:M, 1:N)
    inv_vol = inv(volume(e.window) / pow_dim(e.nbins, dim))
    inv_M = inv(Float64(M))
    tail = 0.5 * (N - 1) * interaction_tail_energy(s.interaction) # of one particle, uniform over its beads
    total = 0.0
    # Pass 1: bin observed beads and add external potential, self-energy, tail and fourth-order force terms.
    for j in 1:M
        x = observed_slice(s, j)
        force_coeff = coupled_forces(s) ? (3 * last(action_slice_weights(s.action, j)) * τ^2 * λ * inv_M) : 0.0
        for p in 1:N
            b = box_bin(x, p, e.window, e.nbins)
            @inbounds e.bin[j, p] = b # bounds: checked above
            ep = ((@inbounds energy_potential(s.action, s, j, p)) + tail) * inv_M # bounds: j ∈ 1:M, p ∈ 1:N under System shape invariant
            if force_coeff != 0.0
                F = s.work.forces
                f2 = 0.0
                @inbounds for d in 1:dim # bounds: work.forces is dim × capacity by System shape invariant
                    f2 += F[d, p]^2
                end
                ep += force_coeff * f2
            end
            deposit!(e.profile, (b,), ep * inv_vol)
            total += ep
        end
    end
    # Pass 2: link kinetic energy, split equally between the two endpoints of each link.
    c_img = 1 / (4 * λ * τ)
    kin_const = dim / (2 * τ)
    kin_scale = inv(4 * λ * τ^2)
    @inbounds for p in 1:N, j in 1:M # bounds: p ∈ 1:N, j ∈ 1:M under System shape invariant; e.bin checked above
        p′, j′ = successor(s, p, j)
        rr, far = squared_distance_and_reach(view(s.r, :, j′, p′), view(s.r, :, j, p), cell)
        images_vanish(far, cell, c_img) || (rr = link_image_moments(view(s.r, :, j′, p′), view(s.r, :, j, p), cell, λ, τ)[1])
        ek = (kin_const - rr * kin_scale) * inv_M
        deposit!(e.profile, (e.bin[j, p], e.bin[j′, p′]), ek * inv_vol)
        total += ek
    end
    # Pass 3: pair interaction energy.
    total = fold_interacting_pairs(s, total) do acc, p, q
        add_local_pair_energy!(e, s, p, q, inv_vol, acc)
    end
    add_denominator!(e.profile, 1, 1.0)
    end_sample!(e.profile)
    push!(e.acc, total)
    return nothing
end

estimate(e::LocalEnergyProfile) = estimate(e.acc)
replica_error(e::LocalEnergyProfile) = replica_error(e.acc)
covariance(e::LocalEnergyProfile; points) = covariance(e.profile; points)

"""
    distribution(e::LocalEnergyProfile) -> (; axes, mean, error, slow_excess, chains, plateau)

Bin centres per axis (`axes`, one range per dimension), and the local energy density `e(r)` on the `nbins^dim` grid in column-major order,
with its error. The volume-weighted sum `sum(mean) * prod(step.(axes))` equals `estimate(e).mean`.
"""
function distribution(e::LocalEnergyProfile)
    (; mean, error, slow_excess, chains, plateau) = estimate(e.profile)
    axes = [box_bin_centres(e.window.length[d], e.nbins) for d in 1:e.window.dim]
    return (; axes, mean, error, slow_excess, chains, plateau)
end

"""
    LocalPressureProfile(s, cells::Cells; window)

Local internal pressure profile `P(r)` on a regular [`Cells`](@ref) grid of `nbins` cells per
axis (`nbins^dim` cells in column-major order), decomposing the finite-M virial pressure
estimator spatially across beads and links (docs/derivations.md §51):

- ideal kinetic pressure `(d - ⟨|X|²⟩/(2λτ)) / (d β)` per link, split equally between the two
  endpoint beads;
- pair virial and exact-propagator scaling terms `-S_pair,scale / (d β)`, split symmetrically
  between the interacting beads (in halves for primitive pair potentials and homogeneous Ewald
  terms, in quarters across the four link endpoints for exact pair propagators);
- homogeneous self-energy scaling `-k v_self / (d M)` and the tail virial of
  `CutoffMode.TailCorrected` per bead;
- coupled fourth-order pair-force scaling `-2 d_j τ²λ Q_{j,pair} / (d M)` under
  [`TakahashiImada`](@ref) and [`Chin`](@ref), split equally between the interacting pair `(p, q)`.

Beads are binned at their observed slice positions (`observed_slice`, matching [`Density`](@ref)),
over the box `[-L_d/2, L_d/2)` on [`Periodic`](@ref) axes and over the `window` of [`Density`](@ref) on
[`Open`](@ref) axes, where a bead outside it counts in the edge cell. On every single configuration:

- on any all-periodic cell with [`NoPotential`](@ref), the volume-weighted average
  `sum(mean) * ΔV / volume(cell)` equals global [`Pressure`](@ref) identically to machine
  precision;
- in a trap that confines along every axis, with an interaction that does not depend on the
  cell (no Ewald sum and no tail correction), the spatial integral
  `Σ_k P_k ΔV` satisfies the exact finite-M hydrostatic virial identity
  `⟨Σ_k P_k ΔV⟩ = (1/(d M)) ⟨Σ_{j,p} (c_j x_{p,j}·∇V + 2 d_j τ²λ x_{p,j}·H_V F_{p,j})⟩`.

Works for every action ([`Primitive`](@ref), [`TakahashiImada`](@ref), [`Chin`](@ref)), external
potential, ensemble ([`Canonical`](@ref) and [`GrandCanonical`](@ref)), and [`Box`](@ref). Refuses
[`OpenTime`](@ref) systems and
interactions whose scaling derivative has an uncaptured core or cutoff jump, under the same
interaction rules as [`Pressure`](@ref).

`estimate(p)` returns the grid-averaged pressure `(1/V_grid) Σ_k P_k ΔV` with its
autocorrelation-corrected error; `distribution(p)` returns
`(; axes, mean, error, slow_excess, chains, plateau)` with `mean` the local pressure
`P(r)` in column-major order; `covariance(p; points)` returns the batch-means covariance
between selected cells.
"""
struct LocalPressureProfile{H <: HistogramAccumulator, A <: BinningAccumulator, Z <: AbstractArray{Int}}
    nbins::Int
    window::Box
    M::Int
    bin::Z      # M × capacity: cell index of bead (j, p) for the current sample
    profile::H  # nbins^dim points, 1 shared denominator (samples): local pressure P(r)
    acc::A      # grid-averaged pressure P = (1/V) Σ_k P_k ΔV over the volume V of the window
end
derived_fields(::Type{<:LocalPressureProfile}) = (:bin,)

LocalPressureProfile(s::System, cells::Cells; window = ()) = LocalPressureProfile(SystemFacts(s), cells; window)
@noinline function LocalPressureProfile(f::SystemFacts, cells::Cells; window = ())
    p = LocalPressureProfile(
        cells.nbins, observation_window(f, window), f.M,
        zeros(Int, f.M, f.capacity),
        HistogramAccumulator(grid_shape(cells.nbins, f.dim)),
        BinningAccumulator(),
    )
    check_observable(p, f)
    return p
end

function check_observable(p::LocalPressureProfile, f::SystemFacts)
    refuse_open_time_observable("LocalPressureProfile", f)
    p.M == f.M && fits_window(p.window, f) &&
        size(p.bin, 1) == f.M && size(p.bin, 2) >= f.capacity &&
        npoints(p.profile) == pow_dim(p.nbins, f.dim) ||
        throw(ArgumentError("LocalPressureProfile was built for a different box, dimension, bead count or capacity"))
    f.interacting && check_pressure_interaction("the local pressure estimator", f)
    return nothing
end

# Accumulate local pair pressure-volume `-S_pair,scale / (d β)` of one interaction term `t` for pair `(p, q)`.
function add_local_term_pressure!(
        pr::LocalPressureProfile, s::System, t::AbstractInteraction, p::Int, q::Int,
        inv_dβ::Float64, inv_vol::Float64, total::Float64,
    )
    interacting(t) || return total
    M, cell, τ, λ = s.M, s.cell, s.τ, s.λ
    if is_exact_propagator(t)
        # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; pr.bin checked in observe!
        @inbounds for j in 1:M
            p′, j′ = successor(s, p, j)
            q′, _ = successor(s, q, j)
            lnk = link_geometry(
                t, view(s.r, :, j, p), view(s.r, :, j′, p′), view(s.r, :, j, q), view(s.r, :, j′, q′), NoShift(), cell,
            )
            w = term_link_scaling(t, lnk, τ, λ) * inv_dβ
            deposit!(pr.profile, (pr.bin[j, p], pr.bin[j, q], pr.bin[j′, p′], pr.bin[j′, q′]), w * inv_vol)
            total += w
        end
        return total
    elseif is_anisotropic(t)
        deg = cell_scaling_degree(t)
        # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; dim == 3 for anisotropic terms; pr.bin checked in observe!
        @inbounds for j in 1:M
            rx = min_image(s.r[1, j, p] - s.r[1, j, q], cell, 1)
            ry = min_image(s.r[2, j, p] - s.r[2, j, q], cell, 2)
            rz = min_image(s.r[3, j, p] - s.r[3, j, q], cell, 3)
            w = -(τ * slice_position_weight(s, j) * deg * bead_term_vec(t, rx, ry, rz)) * inv_dβ
            deposit!(pr.profile, (pr.bin[j, p], pr.bin[j, q]), w * inv_vol)
            total += w
        end
        return total
    end
    # bounds: p, q ∈ 1:N, j ∈ 1:M under System shape invariant; pr.bin checked in observe!
    @inbounds for j in 1:M
        rr = squared_distance(view(s.r, :, j, p), view(s.r, :, j, q), cell)
        w = -(τ * slice_position_weight(s, j) * rr * pair_gradient(t, rr)) * inv_dβ
        deposit!(pr.profile, (pr.bin[j, p], pr.bin[j, q]), w * inv_vol)
        total += w
    end
    return total
end

@inline function add_local_pair_pressure!(
        pr::LocalPressureProfile, s::System, p::Int, q::Int, inv_dβ::Float64, inv_vol::Float64, total::Float64,
    )
    return fold_terms((acc, t) -> add_local_term_pressure!(pr, s, t, p, q, inv_dβ, inv_vol, acc), total, s.interaction)
end

function observe!(pr::LocalPressureProfile, s::System)
    N = nparticles(s)
    M, dim, cell, τ, λ, β = s.M, s.dim, s.cell, s.τ, s.λ, s.β
    checkbounds(pr.bin, 1:M, 1:N)
    inv_dβ = inv(dim * β)
    inv_vol = inv(volume(pr.window) / pow_dim(pr.nbins, dim))
    inv_dM = inv(Float64(dim * M))
    self_per_bead = -sum_terms(self_energy_scaling, s.interaction) * inv_dM
    tail_per_bead = -0.5 * (N - 1) * interaction_tail_virial(s.interaction) * inv_dM
    total_pv = 0.0
    # Pass 1: bin observed beads, add homogeneous self-energy scaling, the tail virial and coupled fourth-order pair-force scaling.
    for j in 1:M
        x = observed_slice(s, j)
        per_bead = slice_position_weight(s, j) * self_per_bead + tail_per_bead
        for p in 1:N
            b = box_bin(x, p, pr.window, pr.nbins)
            @inbounds pr.bin[j, p] = b # bounds: checked above
            deposit!(pr.profile, (b,), per_bead * inv_vol)
            total_pv += per_bead
        end
        if coupled_forces(s)
            d_j = last(action_slice_weights(s.action, j))
            if d_j != 0.0
                coeff = -2 * d_j * τ^2 * λ * inv_dM
                xs, F, present = s.work.trial, s.work.forces, s.work.present
                total_pv = fold_interacting_pairs(s, total_pv) do acc, p, q
                    # bounds: p, q ∈ 1:N ≤ capacity on present and pr.bin checked above
                    @inbounds (present[p] && present[q]) || return acc
                    q_pq = sum_terms(t -> term_cell_force_scaling(t, xs, F, p, q, cell, dim), s.interaction)
                    w = coeff * q_pq
                    bins = @inbounds (pr.bin[j, p], pr.bin[j, q]) # bounds: checked above
                    deposit!(pr.profile, bins, w * inv_vol)
                    return acc + w
                end
            end
        end
    end
    # Pass 2: ideal kinetic pressure-volume, split equally between link endpoints.
    c_img = 1 / (4 * λ * τ)
    kin_scale = inv(2 * λ * τ)
    @inbounds for p in 1:N, j in 1:M # bounds: p ∈ 1:N, j ∈ 1:M under System shape invariant; pr.bin checked above
        p′, j′ = successor(s, p, j)
        rr, far = squared_distance_and_reach(view(s.r, :, j′, p′), view(s.r, :, j, p), cell)
        images_vanish(far, cell, c_img) || (rr = link_image_moments(view(s.r, :, j′, p′), view(s.r, :, j, p), cell, λ, τ)[1])
        pv_kin = (dim - rr * kin_scale) * inv_dβ
        deposit!(pr.profile, (pr.bin[j, p], pr.bin[j′, p′]), pv_kin * inv_vol)
        total_pv += pv_kin
    end
    # Pass 3: pair virial / scaling pressure-volume.
    total_pv = fold_interacting_pairs(s, total_pv) do acc, p, q
        add_local_pair_pressure!(pr, s, p, q, inv_dβ, inv_vol, acc)
    end
    add_denominator!(pr.profile, 1, 1.0)
    end_sample!(pr.profile)
    push!(pr.acc, total_pv / volume(pr.window))
    return nothing
end

estimate(p::LocalPressureProfile) = estimate(p.acc)
replica_error(p::LocalPressureProfile) = replica_error(p.acc)
covariance(p::LocalPressureProfile; points) = covariance(p.profile; points)

"""
    distribution(p::LocalPressureProfile) -> (; axes, mean, error, slow_excess, chains, plateau)

Bin centres per axis (`axes`, one range per dimension), and the local internal pressure `P(r)` on the `nbins^dim` grid in column-major
order, with its error. On an all-periodic cell with [`NoPotential`](@ref), the volume-weighted
average `sum(mean) * prod(step.(axes)) / volume(cell(s))` equals `estimate(p).mean` and global
[`Pressure`](@ref).
"""
function distribution(p::LocalPressureProfile)
    (; mean, error, slow_excess, chains, plateau) = estimate(p.profile)
    axes = [box_bin_centres(p.window.length[d], p.nbins) for d in 1:p.window.dim]
    return (; axes, mean, error, slow_excess, chains, plateau)
end

# ---------------------------------------------------------------------------------------
# Structural order beyond pairs (docs/derivations.md §48, ADR 0173):
# 2D m-fold bond-orientational order (`BondOrientationalOrder`) and 3D Steinhardt
# bond-orientational order (`SteinhardtOrder`).
# ---------------------------------------------------------------------------------------

# Compute Re/Im of (c + i s)^m by binary exponentiation for a unit vector (c, s) and m >= 1.
@inline function complex_unit_power(c::Float64, s::Float64, m::Int)
    rr, ri = 1.0, 0.0
    br, bi = c, s
    k = m
    while k > 0
        if isodd(k)
            nr = rr * br - ri * bi
            ni = rr * bi + ri * br
            rr, ri = nr, ni
        end
        k >>= 1
        if k > 0
            nr = br * br - bi * bi
            ni = 2.0 * br * bi
            br, bi = nr, ni
        end
    end
    return rr, ri
end

"""
    BondOrientationalOrder(s; rmax, order = 6, nbins = 50, rmax_corr = L / 2)

Two-dimensional `order`-fold bond-orientational order parameter `ψ_m` (`m = order`, default 6
for triangular or hexagonal solids, 4 for square solids) and its radial correlation function
`g_m(r)` (docs/derivations.md §48).

On each time slice `j = 1..M` (read at the shifted positions and with the slice weight of the
action, so fourth-order actions remain fourth order; on [`OpenTime`](@ref) (PIGS) systems only
on the middle slice `cld(M, 2)`), every particle `p` has local order

    ψ_m(p, j) = (1 / n_p) Σ_{q ∈ N(p)} e^{i m θ_{pq}},

summed over its neighbours `q != p` within minimum-image distance `0 < r_{pq} <= rmax` (and
`0` when `n_p == 0`), where `e^{i m θ_{pq}} = ((Δx + i Δy) / r_{pq})^m` is evaluated by
exact binary exponentiation without trigonometric functions. The global order magnitude on
slice `j` is `|Ψ_m(j)| = |(1 / N) Σ_p ψ_m(p, j)|`, and the mean local order is
`(1 / N) Σ_p |ψ_m(p, j)|`: a particle without neighbours counts with `ψ_m = 0`, here and in
`g_m(r)`, and both are `0` for `N = 0`. In a disordered fluid `|Ψ_m|` does not vanish at
finite `N` but has a floor of about `1 / √N`, so compare system sizes before reading a small
value as order. The neighbour cutoff `rmax` has no default, since it defines the observable: put
it at the first minimum of the pair correlation function.

`estimate(o)` returns the autocorrelation-corrected estimate of `⟨|Ψ_m|⟩` (`mean`, `error`,
`effective_samples`, `slow_excess`, `chains`, `plateau`) together with `squared`,
`squared_error` for `⟨|Ψ_m|²⟩` and `local_mean`, `local_error` for the average local
`⟨|ψ_m|⟩`. `distribution(o)` returns the radial bond-orientational correlation function

    g_m(r) = ⟨Re[ψ_m*(p) ψ_m(q)] δ(r - r_{pq})⟩ / ⟨δ(r - r_{pq})⟩

at the centres of `nbins` radial bins on `[0, rmax_corr]`, with per-bin blocked ratio errors.
A bin no pair reached has no value: its mean, error and covariances are `NaN`. `covariance(o; points)` returns the covariance
matrix of selected bins of `g_m(r)`.

Observes closed (`Sector.Z`) configurations in both [`Canonical`](@ref) and
[`GrandCanonical`](@ref) ensembles. Throws an `ArgumentError` unless `s` is two-dimensional
with capacity at least 2, `order >= 1`, `nbins >= 1`, and both `rmax` and `rmax_corr` are
positive, finite, and at most half the shortest periodic axis of the cell. Without a periodic
axis `rmax_corr` defaults to six cloud sizes of the potential instead of `L / 2`.
"""
struct BondOrientationalOrder{A <: BinningAccumulator, H <: HistogramAccumulator, F1 <: AbstractArray{Float64}, Z1 <: AbstractArray{Int}}
    order::Int
    rmax::Float64
    rmax_corr::Float64
    cell::Box
    acc::A              # global |Ψ_m|
    acc_squared::A      # global |Ψ_m|²
    acc_local::A        # mean local |ψ_m|
    profile::H          # nbins points, per-bin denominator: Re[ψ_m*(p) ψ_m(q)] over pair count
    re::F1              # capacity: Re(ψ_m(p)) of the current slice
    im::F1              # capacity: Im(ψ_m(p)) of the current slice
    deg::Z1             # capacity: coordination number n_p of the current slice
end
derived_fields(::Type{<:BondOrientationalOrder}) = (:re, :im, :deg)

BondOrientationalOrder(s::System; kwargs...) = BondOrientationalOrder(SystemFacts(s); kwargs...)
@noinline function BondOrientationalOrder(
        f::SystemFacts;
        rmax::Real,
        order::Integer = 6,
        nbins::Integer = 50,
        rmax_corr::Real = default_rmax(f),
    )
    f.dim == 2 || throw(ArgumentError("BondOrientationalOrder requires a two-dimensional system, got dim = $(f.dim)"))
    f.capacity >= 2 || throw(ArgumentError("BondOrientationalOrder needs at least two particles"))
    order >= 1 || throw(ArgumentError("order must be a positive integer, got $order"))
    nbins >= 1 || throw(ArgumentError("nbins must be positive, got $nbins"))
    halfL = min_periodic_half(f.cell)
    rmax_f = Float64(rmax)
    isfinite(rmax_f) && 0.0 < rmax_f <= halfL ||
        throw(ArgumentError("rmax must satisfy 0 < rmax <= $halfL, got $rmax"))
    rmax_corr_f = Float64(rmax_corr)
    isfinite(rmax_corr_f) && 0.0 < rmax_corr_f <= halfL ||
        throw(ArgumentError("rmax_corr must satisfy 0 < rmax_corr <= $halfL, got $rmax_corr"))
    nb = Int(nbins)
    cap = f.capacity
    o = BondOrientationalOrder(
        Int(order), rmax_f, rmax_corr_f, f.cell,
        BinningAccumulator(), BinningAccumulator(), BinningAccumulator(),
        HistogramAccumulator(nb; denominators = nb),
        zeros(cap), zeros(cap), zeros(Int, cap),
    )
    check_observable(o, f)
    return o
end

function check_observable(o::BondOrientationalOrder, f::SystemFacts)
    f.dim == 2 || throw(ArgumentError("BondOrientationalOrder requires a two-dimensional system, got dim = $(f.dim)"))
    f.capacity >= 2 || throw(ArgumentError("BondOrientationalOrder needs at least two particles"))
    o.cell == f.cell && length(o.re) >= f.capacity && length(o.im) >= f.capacity && length(o.deg) >= f.capacity ||
        throw(ArgumentError("BondOrientationalOrder was built for a different box or capacity"))
    return nothing
end

# |Ψ_m|, |Ψ_m|² and the mean local |ψ_m| of the `n` positions `x` of one slice, whose pairs enter g_m(r) with weight `w`.
function bond_order_slice!(o::BondOrientationalOrder, x::AbstractMatrix{Float64}, n::Int, w::Float64)
    re, im, deg = o.re, o.im, o.deg
    checkbounds(re, 1:n)
    checkbounds(im, 1:n)
    checkbounds(deg, 1:n)
    checkbounds(x, 1:2, 1:n)
    m = o.order
    even_m = iseven(m)
    rr_max = o.rmax * o.rmax
    nbins = npoints(o.profile)
    Δ = o.rmax_corr / nbins
    rr_corr_max = nextfloat(o.rmax_corr * o.rmax_corr)
    fx, fy = o.cell.fold[1], o.cell.fold[2]
    invx, invy = o.cell.inverse[1], o.cell.inverse[2]
    magnitude, magnitude_sq, local_mean = 0.0, 0.0, 0.0
    # bounds: re, im, deg checked for 1:n above; x checked for 1:2, 1:n above
    @inbounds begin
        for p in 1:n
            re[p] = 0.0
            im[p] = 0.0
            deg[p] = 0
        end
        for p in 1:(n - 1)
            px, py = x[1, p], x[2, p]
            for q in (p + 1):n
                dx = min_image_axis(x[1, q] - px, fx, invx)
                dy = min_image_axis(x[2, q] - py, fy, invy)
                rr = dx * dx + dy * dy
                if 0.0 < rr <= rr_max
                    invr = 1.0 / sqrt(rr)
                    cm, sm = complex_unit_power(dx * invr, dy * invr, m)
                    re[p] += cm
                    im[p] += sm
                    deg[p] += 1
                    if even_m
                        re[q] += cm
                        im[q] += sm
                    else
                        re[q] -= cm
                        im[q] -= sm
                    end
                    deg[q] += 1
                end
            end
        end
        sum_re, sum_im, sum_loc = 0.0, 0.0, 0.0
        for p in 1:n
            d = deg[p]
            d > 0 || continue
            invd = 1.0 / d
            pr = re[p] * invd
            pi = im[p] * invd
            re[p] = pr
            im[p] = pi
            sum_re += pr
            sum_im += pi
            sum_loc += sqrt(pr * pr + pi * pi)
        end
        if n > 0
            magnitude_sq = (sum_re * sum_re + sum_im * sum_im) / n^2
            magnitude = sqrt(magnitude_sq)
            local_mean = sum_loc / n
        end
    end
    # Radial bond-orientational correlation g_m(r); histogram indices remain bounds-checked.
    for p in 1:(n - 1)
        px, py = @inbounds x[1, p], x[2, p] # bounds: x checked for 1:2, 1:n above
        pr, pi = @inbounds re[p], im[p] # bounds: re, im checked for 1:n above
        for q in (p + 1):n
            dx = min_image_axis(@inbounds(x[1, q]) - px, fx, invx) # bounds: x checked above
            dy = min_image_axis(@inbounds(x[2, q]) - py, fy, invy) # bounds: x checked above
            rr = dx * dx + dy * dy
            rr <= rr_corr_max || continue
            i = floor(Int, sqrt(rr) / Δ) + 1
            i <= nbins || continue
            corr = pr * (@inbounds re[q]) + pi * (@inbounds im[q]) # bounds: re, im checked above
            add_numerator!(o.profile, i, w * corr)
            add_denominator!(o.profile, i, w)
        end
    end
    return magnitude, magnitude_sq, local_mean
end

function observe!(o::BondOrientationalOrder, s::System)
    n = nparticles(s)
    magnitude, magnitude_sq, local_mean = 0.0, 0.0, 0.0
    if is_open_time(s)
        magnitude, magnitude_sq, local_mean = bond_order_slice!(o, middle_observed_slice(s), n, 1.0)
    else
        for j in 1:s.M
            w = slice_position_weight(s, j)
            slice_magnitude, slice_sq, slice_local = bond_order_slice!(o, observed_slice(s, j), n, w)
            magnitude += w * slice_magnitude / s.M
            magnitude_sq += w * slice_sq / s.M
            local_mean += w * slice_local / s.M
        end
    end
    push!(o.acc, magnitude)
    push!(o.acc_squared, magnitude_sq)
    push!(o.acc_local, local_mean)
    end_sample!(o.profile)
    return nothing
end

function estimate(o::BondOrientationalOrder)
    g = estimate(o.acc)
    sq = estimate(o.acc_squared)
    loc = estimate(o.acc_local)
    return (; g..., squared = sq.mean, squared_error = sq.error, local_mean = loc.mean, local_error = loc.error)
end

"""
    distribution(o::BondOrientationalOrder) -> (; axes, mean, error, slow_excess, chains, plateau)

The bin centres `r` on `[0, rmax_corr]` as the one entry of `axes`, and the radial
bond-orientational correlation function
`g_m(r) = ⟨Re[ψ_m*(p) ψ_m(q)] δ(r - r_{pq})⟩ / ⟨δ(r - r_{pq})⟩` with its blocked ratio error.
Mean and error are `NaN` in a bin no pair reached, where `g_m` has no value.
"""
function distribution(o::BondOrientationalOrder)
    (; mean, error, slow_excess, chains, plateau) = estimate(o.profile)
    for i in eachindex(mean, error)
        is_empty_bin(o, i) || continue
        mean[i] = NaN
        error[i] = NaN
    end
    return (; axes = [radial_bin_centres(o.rmax_corr, npoints(o.profile))], mean, error, slow_excess, chains, plateau)
end

replica_error(o::BondOrientationalOrder) = replica_error(o.acc)
function covariance(o::BondOrientationalOrder; points)
    C = covariance(o.profile; points)
    for (k, i) in enumerate(points)
        is_empty_bin(o, i) || continue
        C[k, :] .= NaN
        C[:, k] .= NaN
    end
    return C
end

# Whether no pair fell into bin `i` of g_m(r), whose ratio then has no value.
is_empty_bin(o::BondOrientationalOrder, i::Int) = iszero(sum(view(o.profile.denominators, i, :)))

# Racah-normalized spherical harmonic coefficients √((l - m)! / (l + m)!) * P_l^{(m)} factors
# for l = 4 and l = 6 (docs/derivations.md §48): Ỹ_{lm} = √(4π / (2l + 1)) Y_{lm} satisfies
# |Ỹ_{l0}|² + 2 Σ_{m=1}^l |Ỹ_{lm}|² = 1 identically on the unit sphere.
const STEINHARDT_C41 = -sqrt(5.0) / 4.0
const STEINHARDT_C42 = sqrt(10.0) / 8.0
const STEINHARDT_C43 = -sqrt(35.0) / 4.0
const STEINHARDT_C44 = sqrt(70.0) / 16.0

const STEINHARDT_C61 = -sqrt(42.0) / 16.0
const STEINHARDT_C62 = sqrt(105.0) / 32.0
const STEINHARDT_C63 = -sqrt(105.0) / 16.0
const STEINHARDT_C64 = 3.0 * sqrt(14.0) / 32.0
const STEINHARDT_C65 = -3.0 * sqrt(77.0) / 16.0
const STEINHARDT_C66 = sqrt(231.0) / 32.0

"""
    SteinhardtOrder(s; rmax, l = 6)

Three-dimensional Steinhardt bond-orientational order parameters `Q_l` (global) and `q_l`
(mean local) for angular momentum `l = 4` or `l = 6` (docs/derivations.md §48).

On each time slice `j = 1..M` (read at the shifted positions and with the slice weight of the
action, so fourth-order actions remain fourth order; on [`OpenTime`](@ref) (PIGS) systems only
on the middle slice `cld(M, 2)`), every unordered neighbour pair `p < q`
within minimum-image distance `0 < r_{pq} <= rmax` contributes the exact Cartesian polynomial
spherical harmonics `Ỹ_{lm}(r̂_{pq}) = √(4π / (2l + 1)) Y_{lm}(r̂_{pq})` for `m = 0..l`
without trigonometric functions or external dependencies. Because `l` is even,
`Ỹ_{lm}(-r̂) = Ỹ_{lm}(r̂)`, so each bond enters both endpoints and the global bond average
`Q̄_{lm}` equally:

    Q_l = √( |Q̄_{l0}|² + 2 Σ_{m=1}^l |Q̄_{lm}|² ),
    q_l(p) = √( |q_{l0}(p)|² + 2 Σ_{m=1}^l |q_{lm}(p)|² ),

where `Q̄_{lm}` is the average over all bonds of the slice, as defined by Steinhardt, Nelson and
Ronchetti, and `Q_l = 0` without bonds. The mean local order `q̄_l = (1 / N) Σ_p q_l(p)`
averages over all `N` particles, one without neighbours counting with `q_l = 0`. In a
disordered fluid `Q_l` does not vanish but has a floor of about one over the square root of the
number of bonds. The neighbour cutoff `rmax` has no default, since it defines the observable: put
it at the first minimum of the pair correlation function.

`estimate(o)` returns the autocorrelation-corrected estimate of `⟨Q_l⟩` (`mean`, `error`,
`effective_samples`, `slow_excess`, `chains`, `plateau`) together with `local_mean` and
`local_error` for the average local `⟨q̄_l⟩`.

Observes closed (`Sector.Z`) configurations in both [`Canonical`](@ref) and
[`GrandCanonical`](@ref) ensembles. Throws an `ArgumentError` unless `s` is three-dimensional
with capacity at least 2, `l` is 4 or 6, and `rmax` is positive, finite, and at most half
the shortest periodic axis of the cell.
"""
struct SteinhardtOrder{A <: BinningAccumulator, F2 <: AbstractArray{Float64}, Z1 <: AbstractArray{Int}}
    l::Int
    rmax::Float64
    cell::Box
    acc::A              # global Q_l
    acc_local::A        # mean local q_l
    qlm_re::F2          # (l + 1) × capacity: Re(q_{lm}(p)) for m = 0..l
    qlm_im::F2          # (l + 1) × capacity: Im(q_{lm}(p)) for m = 0..l
    deg::Z1             # capacity: coordination number n_p of the current slice
end
derived_fields(::Type{<:SteinhardtOrder}) = (:qlm_re, :qlm_im, :deg)

SteinhardtOrder(s::System; kwargs...) = SteinhardtOrder(SystemFacts(s); kwargs...)
@noinline function SteinhardtOrder(f::SystemFacts; rmax::Real, l::Integer = 6)
    f.dim == 3 || throw(ArgumentError("SteinhardtOrder requires a three-dimensional system, got dim = $(f.dim)"))
    f.capacity >= 2 || throw(ArgumentError("SteinhardtOrder needs at least two particles"))
    l == 4 || l == 6 || throw(ArgumentError("SteinhardtOrder supports l = 4 or l = 6, got l = $l"))
    halfL = min_periodic_half(f.cell)
    rmax_f = Float64(rmax)
    isfinite(rmax_f) && 0.0 < rmax_f <= halfL ||
        throw(ArgumentError("rmax must satisfy 0 < rmax <= $halfL, got $rmax"))
    li = Int(l)
    cap = f.capacity
    o = SteinhardtOrder(
        li, rmax_f, f.cell,
        BinningAccumulator(), BinningAccumulator(),
        zeros(li + 1, cap), zeros(li + 1, cap), zeros(Int, cap),
    )
    check_observable(o, f)
    return o
end

function check_observable(o::SteinhardtOrder, f::SystemFacts)
    f.dim == 3 || throw(ArgumentError("SteinhardtOrder requires a three-dimensional system, got dim = $(f.dim)"))
    f.capacity >= 2 || throw(ArgumentError("SteinhardtOrder needs at least two particles"))
    o.cell == f.cell && size(o.qlm_re, 1) == o.l + 1 && size(o.qlm_im, 1) == o.l + 1 &&
        size(o.qlm_re, 2) >= f.capacity && size(o.qlm_im, 2) >= f.capacity && length(o.deg) >= f.capacity ||
        throw(ArgumentError("SteinhardtOrder was built for a different box or capacity"))
    return nothing
end

# Ỹ_{lm} of the unit vector (ux, uy, uz) for l = 4 and l = 6: the real and the imaginary parts for m = 0..l.
@inline function steinhardt_harmonics_4(ux::Float64, uy::Float64, uz::Float64)
    z2 = uz * uz
    p2r, p2i = ux * ux - uy * uy, 2.0 * ux * uy
    p3r, p3i = p2r * ux - p2i * uy, p2r * uy + p2i * ux
    p4r, p4i = p2r * p2r - p2i * p2i, 2.0 * p2r * p2i
    a0 = 0.125 * ((35.0 * z2 - 30.0) * z2 + 3.0)
    a1 = STEINHARDT_C41 * uz * (7.0 * z2 - 3.0)
    a2 = STEINHARDT_C42 * (7.0 * z2 - 1.0)
    a3 = STEINHARDT_C43 * uz
    a4 = STEINHARDT_C44
    return (a0, a1 * ux, a2 * p2r, a3 * p3r, a4 * p4r), (0.0, a1 * uy, a2 * p2i, a3 * p3i, a4 * p4i)
end
@inline function steinhardt_harmonics_6(ux::Float64, uy::Float64, uz::Float64)
    z2 = uz * uz
    p2r, p2i = ux * ux - uy * uy, 2.0 * ux * uy
    p3r, p3i = p2r * ux - p2i * uy, p2r * uy + p2i * ux
    p4r, p4i = p2r * p2r - p2i * p2i, 2.0 * p2r * p2i
    p5r, p5i = p4r * ux - p4i * uy, p4r * uy + p4i * ux
    p6r, p6i = p3r * p3r - p3i * p3i, 2.0 * p3r * p3i
    a0 = 0.0625 * (((231.0 * z2 - 315.0) * z2 + 105.0) * z2 - 5.0)
    a1 = STEINHARDT_C61 * uz * ((33.0 * z2 - 30.0) * z2 + 5.0)
    a2 = STEINHARDT_C62 * ((33.0 * z2 - 18.0) * z2 + 1.0)
    a3 = STEINHARDT_C63 * uz * (11.0 * z2 - 3.0)
    a4 = STEINHARDT_C64 * (11.0 * z2 - 1.0)
    a5 = STEINHARDT_C65 * uz
    a6 = STEINHARDT_C66
    return (a0, a1 * ux, a2 * p2r, a3 * p3r, a4 * p4r, a5 * p5r, a6 * p6r),
        (0.0, a1 * uy, a2 * p2i, a3 * p3i, a4 * p4i, a5 * p5i, a6 * p6i)
end

# Q_l and the mean local q_l of the `n` positions `x` of one slice.
function steinhardt_slice!(o::SteinhardtOrder, x::AbstractMatrix{Float64}, n::Int)
    o.l == 4 && return steinhardt_slice!(steinhardt_harmonics_4, o, x, n)
    return steinhardt_slice!(steinhardt_harmonics_6, o, x, n)
end
function steinhardt_slice!(harmonics::F, o::SteinhardtOrder, x::AbstractMatrix{Float64}, n::Int) where {F}
    qlm_re, qlm_im, deg, cell = o.qlm_re, o.qlm_im, o.deg, o.cell
    global_re, global_im = map(part -> zero.(part), harmonics(0.0, 0.0, 1.0))
    components = eachindex(global_re)
    checkbounds(qlm_re, components, 1:n)
    checkbounds(qlm_im, components, 1:n)
    checkbounds(deg, 1:n)
    checkbounds(x, 1:3, 1:n)
    rr_max = o.rmax * o.rmax
    fx, fy, fz = cell.fold[1], cell.fold[2], cell.fold[3]
    invx, invy, invz = cell.inverse[1], cell.inverse[2], cell.inverse[3]
    npairs = 0
    local_sum = 0.0
    # bounds: qlm_re, qlm_im (components, 1:n), deg (1:n) and x (1:3, 1:n) checked above
    @inbounds begin
        for p in 1:n
            deg[p] = 0
            for m in components
                qlm_re[m, p] = 0.0
                qlm_im[m, p] = 0.0
            end
        end
        for p in 1:(n - 1)
            px, py, pz = x[1, p], x[2, p], x[3, p]
            for q in (p + 1):n
                dx = min_image_axis(x[1, q] - px, fx, invx)
                dy = min_image_axis(x[2, q] - py, fy, invy)
                dz = min_image_axis(x[3, q] - pz, fz, invz)
                rr = (dx * dx + dy * dy) + dz * dz
                0.0 < rr <= rr_max || continue
                invr = 1.0 / sqrt(rr)
                bond_re, bond_im = harmonics(dx * invr, dy * invr, dz * invr)
                for m in components
                    qlm_re[m, p] += bond_re[m]
                    qlm_im[m, p] += bond_im[m]
                    qlm_re[m, q] += bond_re[m]
                    qlm_im[m, q] += bond_im[m]
                end
                global_re = global_re .+ bond_re
                global_im = global_im .+ bond_im
                deg[p] += 1
                deg[q] += 1
                npairs += 1
            end
        end
        npairs == 0 && return 0.0, 0.0
        for p in 1:n
            deg[p] > 0 || continue
            square = qlm_re[1, p]^2
            for m in 2:length(components)
                square += 2.0 * (qlm_re[m, p]^2 + qlm_im[m, p]^2)
            end
            local_sum += sqrt(square) / deg[p]
        end
    end
    square = 2.0 * (sum(abs2, global_re) + sum(abs2, global_im)) - global_re[1]^2
    return sqrt(square) / npairs, local_sum / n
end

function observe!(o::SteinhardtOrder, s::System)
    n = nparticles(s)
    global_order, local_order = 0.0, 0.0
    if is_open_time(s)
        global_order, local_order = steinhardt_slice!(o, middle_observed_slice(s), n)
    else
        for j in 1:s.M
            w = slice_position_weight(s, j)
            slice_global, slice_local = steinhardt_slice!(o, observed_slice(s, j), n)
            global_order += w * slice_global / s.M
            local_order += w * slice_local / s.M
        end
    end
    push!(o.acc, global_order)
    push!(o.acc_local, local_order)
    return nothing
end

function estimate(o::SteinhardtOrder)
    g = estimate(o.acc)
    loc = estimate(o.acc_local)
    return (; g..., local_mean = loc.mean, local_error = loc.error)
end

replica_error(o::SteinhardtOrder) = replica_error(o.acc)

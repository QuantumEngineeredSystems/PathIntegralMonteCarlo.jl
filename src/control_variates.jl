# Minimum-variance control-variate energy estimator (docs/derivations.md §44,
# docs/architecture/decisions/0167-control-variate-energy.md).
#
# Combines K >= 2 scalar energy estimators E_1, ..., E_K that share the exact same finite-M
# expectation value <E_1> = ... = <E_K> = E into E_cv = sum_k w_k E_k with sum_k w_k = 1.
# Equivalently, E_cv = E_1 + sum_{i=1}^{K-1} w_{i+1} (E_{i+1} - E_1), where each difference
# C_i = E_{i+1} - E_1 is an exact zero-mean control variate at finite M.
#
# Weights may be fixed explicitly at construction or learned during thermalisation via
# `calibrate!` from the batch-means covariance matrix of the K estimators. Weights are
# strictly frozen during measurement (`observe!` and `measure!` never modify them, and
# `calibrate!` refuses an observable that already holds measurement samples), guaranteeing
# exact finite-M unbiasedness.

const CV_EIGEN_RTOL = 1.0e-12
const WEIGHT_SUM_TOL = 1.0e-10

"""
    is_energy_estimator(o) -> Bool

Whether `o` is a scalar energy estimator that implements [`energy_sample`](@ref PathIntegralMonteCarlo.energy_sample)
and shares the exact finite-`M` expectation value of [`ThermodynamicEnergy`](@ref), so that it
can be combined inside [`ControlVariateEnergy`](@ref). True for [`ThermodynamicEnergy`](@ref),
[`VirialEnergy`](@ref), and [`CentroidVirialEnergy`](@ref); false by default.
"""
is_energy_estimator(::Any) = false
is_energy_estimator(::ThermodynamicEnergy) = true
is_energy_estimator(::VirialEnergy) = true
is_energy_estimator(::CentroidVirialEnergy) = true

"""
    energy_sample(o, s::System) -> Float64

Evaluate one configuration sample of energy estimator `o` on `s` without modifying any
accumulator. Called by [`ControlVariateEnergy`](@ref) for each component estimator. User-defined
energy estimators with the same finite-`M` mean can participate in `ControlVariateEnergy` by
declaring [`is_energy_estimator`](@ref PathIntegralMonteCarlo.is_energy_estimator)`(o) = true`
and implementing this method.
"""
function energy_sample end

energy_sample(::ThermodynamicEnergy, s::System) = thermodynamic_energy(s)
energy_sample(::VirialEnergy, s::System) = virial_energy(s)
energy_sample(e::CentroidVirialEnergy, s::System) = centroid_virial_energy(e, s)

# Independent scratch copies of component estimators so wrapping `(Et, Ec)` never aliases
# observables measured alongside `ControlVariateEnergy` in the same `measure!` call.
own_energy_estimator(::ThermodynamicEnergy, ::SystemFacts) = ThermodynamicEnergy(BinningAccumulator())
own_energy_estimator(::VirialEnergy, ::SystemFacts) = VirialEnergy(BinningAccumulator())
own_energy_estimator(e::CentroidVirialEnergy, f::SystemFacts) = CentroidVirialEnergy(f; window = e.window)
own_energy_estimator(e, ::SystemFacts) = e

own_estimators(::Tuple{}, ::SystemFacts) = ()
own_estimators(estimators::Tuple, f::SystemFacts) =
    (own_energy_estimator(first(estimators), f), own_estimators(Base.tail(estimators), f)...)

check_estimator_types(::Tuple{}) = nothing
function check_estimator_types(estimators::Tuple)
    e = first(estimators)
    is_energy_estimator(e) ||
        throw(ArgumentError("ControlVariateEnergy requires energy estimators declaring PathIntegralMonteCarlo.is_energy_estimator, got $(typeof(e))"))
    return check_estimator_types(Base.tail(estimators))
end

check_estimators(::Tuple{}, ::SystemFacts) = nothing
function check_estimators(estimators::Tuple, f::SystemFacts)
    check_observable(first(estimators), f)
    return check_estimators(Base.tail(estimators), f)
end

same_energy_estimator(::ThermodynamicEnergy, ::ThermodynamicEnergy) = true
same_energy_estimator(::VirialEnergy, ::VirialEnergy) = true
same_energy_estimator(a::CentroidVirialEnergy, b::CentroidVirialEnergy) = a.window == b.window
same_energy_estimator(a::T, b::T) where {T} = isbitstype(T) ? (a == b) : true
same_energy_estimator(::Any, ::Any) = false

same_estimator_tuple(::Tuple{}, ::Tuple{}) = true
same_estimator_tuple(::Tuple{}, ::Tuple) = false
same_estimator_tuple(::Tuple, ::Tuple{}) = false
same_estimator_tuple(a::Tuple, b::Tuple) =
    same_energy_estimator(first(a), first(b)) && same_estimator_tuple(Base.tail(a), Base.tail(b))

function check_control_variate_weights(w::Vector{Float64})
    all(isfinite, w) || throw(ArgumentError("ControlVariateEnergy weights must be finite"))
    s = sum(w)
    roundoff = 8.0 * eps(Float64) * sum(abs, w)
    tol = min(1.0e-6, max(WEIGHT_SUM_TOL, roundoff))
    abs(s - 1.0) <= tol ||
        throw(ArgumentError("ControlVariateEnergy weights must sum to 1, got $s"))
    return s, roundoff
end

function validate_control_variate_weights!(w::Vector{Float64})
    s, roundoff = check_control_variate_weights(w)
    if abs(s - 1.0) > roundoff
        w ./= s
    end
    return w
end

initial_weights(::Tuple{}, K::Int) = fill(1.0 / K, K)
function initial_weights(weights::Tuple, K::Int)
    length(weights) == K ||
        throw(ArgumentError("ControlVariateEnergy weights length $(length(weights)) does not match estimator count $K"))
    w = Vector{Float64}(undef, K)
    fill_weights!(w, weights, 1)
    return validate_control_variate_weights!(w)
end
function initial_weights(weights::AbstractVector{<:Real}, K::Int)
    length(weights) == K ||
        throw(ArgumentError("ControlVariateEnergy weights length $(length(weights)) does not match estimator count $K"))
    w = Float64[Float64(x) for x in weights]
    return validate_control_variate_weights!(w)
end
initial_weights(weights, ::Int) =
    throw(ArgumentError("ControlVariateEnergy weights must be a tuple or vector of real numbers, got $(typeof(weights))"))

fill_weights!(::Vector{Float64}, ::Tuple{}, ::Int) = nothing
function fill_weights!(w::Vector{Float64}, weights::Tuple, k::Int)
    x = first(weights)
    x isa Real || throw(ArgumentError("ControlVariateEnergy weights must be real numbers, got $(typeof(x))"))
    w[k] = Float64(x)
    return fill_weights!(w, Base.tail(weights), k + 1)
end

"""
    ControlVariateEnergy(s; weights = ())
    ControlVariateEnergy(s, estimators::Tuple; weights = ())

Minimum-variance linear combination of `K >= 2` equal-mean finite-`M` energy estimators
`E_1, ..., E_K`:

    E_cv = sum_{k=1}^K w_k E_k = E_1 + sum_{i=1}^{K-1} w_{i+1} (E_{i+1} - E_1),    sum_k w_k = 1.

Because every pairwise difference `E_{i+1} - E_1` has exact zero expectation value at finite
`M`, `E_cv` has the exact same finite-`M` expectation value as each component estimator for any
fixed weights summing to 1 (docs/derivations.md §44).

The one-argument constructor wraps `(ThermodynamicEnergy(s), CentroidVirialEnergy(s))`, which
works in both periodic boxes and traps. Pass an explicit tuple of compatible energy estimators
(such as `(ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s))` in a trap, or
several windowed [`CentroidVirialEnergy`](@ref) estimators) to combine a custom set. Built-in
component estimators receive independent scratch copies so they may be measured alongside
`ControlVariateEnergy` in the same [`measure!`](@ref) call without aliasing.

By default weights start uniform (`1/K`) and may be set explicitly via `weights` (a tuple or
vector of `K` finite real numbers summing to 1) or learned during thermalisation via
[`calibrate!`](@ref). Weights are strictly frozen during [`measure!`](@ref) and [`observe!`](@ref
PathIntegralMonteCarlo.observe!), preserving exact finite-`M` unbiasedness.

`estimate(e)` returns the combined estimate and autocorrelation-corrected error from its
[`BinningAccumulator`](@ref PathIntegralMonteCarlo.BinningAccumulator); [`control_variate_weights`](@ref)
reads the frozen weights, [`component_estimates`](@ref) reads each component estimator's
estimate, and [`variance_reduction`](@ref) reports the variance-reduction factor relative to
each component. Throws an `ArgumentError` if fewer than two estimators are given, any
estimator is not a compatible energy estimator for `s`, or `weights` are invalid.
"""
struct ControlVariateEnergy{E <: Tuple, A <: BinningAccumulator, C <: Tuple}
    estimators::E
    weights::Vector{Float64}
    acc::A
    components::C
end

ControlVariateEnergy(s::System; weights = ()) = ControlVariateEnergy(SystemFacts(s); weights)
@noinline function ControlVariateEnergy(f::SystemFacts; weights = ())
    owned = (ThermodynamicEnergy(f), CentroidVirialEnergy(f))
    w = initial_weights(weights, 2)
    return ControlVariateEnergy(owned, w, BinningAccumulator(), (BinningAccumulator(), BinningAccumulator()))
end
ControlVariateEnergy(s::System, estimators::Tuple; weights = ()) =
    ControlVariateEnergy(SystemFacts(s), estimators; weights)

@noinline function ControlVariateEnergy(f::SystemFacts, estimators::Tuple; weights = ())
    K = length(estimators)
    K >= 2 || throw(ArgumentError("ControlVariateEnergy needs at least two energy estimators, got $K"))
    check_estimator_types(estimators)
    check_estimators(estimators, f)
    w = initial_weights(weights, K)
    owned = own_estimators(estimators, f)
    components = map(_ -> BinningAccumulator(), owned)
    return ControlVariateEnergy(owned, w, BinningAccumulator(), components)
end

function check_observable(e::ControlVariateEnergy, f::SystemFacts)
    check_estimators(e.estimators, f)
    return nothing
end

# Evaluate in control-variate difference form E_1 + sum_{k=2}^K w_k (E_k - E_1), which enforces
# sum_k w_k = 1 algebraically without rounding drift from sum(w) - 1.
@inline observe_differences!(::Tuple{}, ::Tuple{}, ::Vector{Float64}, ::System, ::Int, ::Float64, acc::Float64) = acc
@inline function observe_differences!(
        estimators::Tuple, components::Tuple, weights::Vector{Float64}, s::System, k::Int, e1::Float64, acc::Float64,
    )
    val = energy_sample(first(estimators), s)
    push!(first(components), val)
    return observe_differences!(
        Base.tail(estimators), Base.tail(components), weights, s, k + 1, e1, acc + weights[k] * (val - e1),
    )
end

function observe!(e::ControlVariateEnergy, s::System)
    e1 = energy_sample(first(e.estimators), s)
    push!(first(e.components), e1)
    combined = observe_differences!(Base.tail(e.estimators), Base.tail(e.components), e.weights, s, 2, e1, e1)
    push!(e.acc, combined)
    return nothing
end

estimate(e::ControlVariateEnergy) = estimate(e.acc)
sample_count(e::ControlVariateEnergy) = length(e.acc)
replica_error(e::ControlVariateEnergy) = replica_error(e.acc)

"""
    control_variate_weights(e::ControlVariateEnergy) -> NTuple{K, Float64}

Return the current frozen affine weights `(w_1, ..., w_K)` (summing to 1) of `e`.
"""
control_variate_weights(e::ControlVariateEnergy{E}) where {E <: Tuple} =
    ntuple(k -> e.weights[k], Val(fieldcount(E)))

"""
    component_estimates(e::ControlVariateEnergy) -> NTuple{K, NamedTuple}

Return the autocorrelation-corrected [`estimate`](@ref) of each component energy estimator
recorded alongside `e`, in the same order as the estimators wrapped by `e`. Throws an
`ArgumentError` if fewer than two samples have been recorded.
"""
component_estimates(e::ControlVariateEnergy) = map(estimate, e.components)

function variance_ratio(component_error::Float64, combined_error::Float64)
    combined_error == 0.0 && return component_error == 0.0 ? 1.0 : Inf
    return (component_error / combined_error)^2
end

"""
    variance_reduction(e::ControlVariateEnergy) -> (; best, worst, components)

Variance-reduction factors `SE(E_k)^2 / SE(E_cv)^2` of the combined estimator relative to each
component estimator `E_k`, computed from the autocorrelation-corrected standard errors of
[`estimate`](@ref)`(e)` and [`component_estimates`](@ref)`(e)`.

- `components`: `K`-tuple of ratios `SE(E_k)^2 / SE(E_cv)^2` in component order.
- `best`: `minimum(components)`, the variance reduction over the best single component estimator
  (values above 1 indicate that the combination outperforms every individual component).
- `worst`: `maximum(components)`, the variance reduction over the noisiest component estimator.

Throws an `ArgumentError` if fewer than two samples have been recorded.
"""
function variance_reduction(e::ControlVariateEnergy)
    combined = estimate(e.acc)
    comps = component_estimates(e)
    ratios = map(c -> variance_ratio(c.error, combined.error), comps)
    return (; best = minimum(ratios), worst = maximum(ratios), components = ratios)
end

"""
    optimal_control_variate_weights(Σ::Matrix{Float64}) -> Vector{Float64}

Compute minimum-variance affine weights `w` (`sum(w) == 1`) minimising `w' * Σ * w` for a
symmetric positive semidefinite `K × K` covariance matrix `Σ` (`K >= 2`; docs/derivations.md §44).

When `Σ` is strictly positive definite, returns `Σ^-1 1 / (1' Σ^-1 1)`. If `Σ` has zero
eigenvalues (`<= 1e-12 * λ_max`):
- When `1` has a nonzero projection onto the nullspace of `Σ` (a zero-variance combination
  exists), returns the minimum-norm zero-variance solution `P_0 1 / (1' P_0 1)`.
- Otherwise (redundant or collinear estimators), returns the minimum-norm pseudoinverse
  solution `Σ^+ 1 / (1' Σ^+ 1)`.
- When `λ_max <= 0` (all estimators constant), returns uniform weights `1/K`.

Throws an `ArgumentError` if `Σ` is not square of size at least 2, contains non-finite values,
is not symmetric within relative tolerance `1e-12`, or is not positive semidefinite.
"""
function optimal_control_variate_weights(Σ::Matrix{Float64})
    K = size(Σ, 1)
    K == size(Σ, 2) && K >= 2 ||
        throw(ArgumentError("covariance matrix must be square of size at least 2, got $(size(Σ))"))
    all(isfinite, Σ) || throw(ArgumentError("covariance matrix contains non-finite entries"))
    scale = maximum(abs, Σ)
    scale == 0.0 && return fill(1.0 / K, K)

    # Rescale by the largest entry magnitude so symmetry checks, eigen, and eigenvalue
    # reciprocals stay O(1) across the full Float64 dynamic range (avoiding overflow on
    # huge or subnormal matrices).
    S = Matrix{Float64}(undef, K, K)
    for j in 1:K
        S[j, j] = Σ[j, j] / scale
        for i in 1:(j - 1)
            a = Σ[i, j] / scale
            b = Σ[j, i] / scale
            abs(a - b) <= CV_EIGEN_RTOL ||
                throw(ArgumentError("covariance matrix must be symmetric"))
            S[i, j] = S[j, i] = 0.5 * (a + b)
        end
    end
    F = eigen(Symmetric(S))
    vals, vecs = F.values, F.vectors
    λmin, λmax = minimum(vals), maximum(vals)
    λmax > 0.0 && λmin / λmax >= -CV_EIGEN_RTOL ||
        throw(ArgumentError("covariance matrix must be positive semidefinite"))

    # Check whether 1 projects onto the nullspace of Σ (exact zero-variance linear combination).
    null_w = zeros(Float64, K)
    null_norm = 0.0
    for i in 1:K
        vals[i] / λmax <= CV_EIGEN_RTOL || continue
        dot1 = 0.0
        for j in 1:K
            dot1 += vecs[j, i]
        end
        null_norm += dot1 * dot1
        for j in 1:K
            null_w[j] += dot1 * vecs[j, i]
        end
    end
    if null_norm > CV_EIGEN_RTOL * K
        null_w ./= null_norm
        null_w ./= sum(null_w)
        return null_w
    end

    # Minimum-norm solution on the range of Σ using normalised eigenvalues r = λ_i / λmax ∈ (1e-12, 1].
    u = zeros(Float64, K)
    denom = 0.0
    for i in 1:K
        r = vals[i] / λmax
        r > CV_EIGEN_RTOL || continue
        dot1 = 0.0
        for j in 1:K
            dot1 += vecs[j, i]
        end
        coeff = dot1 / r
        denom += dot1 * coeff
        for j in 1:K
            u[j] += coeff * vecs[j, i]
        end
    end
    denom > 0.0 || return fill(1.0 / K, K)
    u ./= denom
    u ./= sum(u)
    return u
end

# ---------------------------------------------------------------------------------------------
# Thermalisation calibration pass (weights learned before measurement and frozen thereafter)

struct ControlVariateCalibration{E <: Tuple, H <: HistogramAccumulator}
    estimators::E
    samples::H
end

check_observable(c::ControlVariateCalibration, f::SystemFacts) = check_estimators(c.estimators, f)

@inline observe_calibration_components!(::Tuple{}, ::HistogramAccumulator, ::System, ::Int) = nothing
@inline function observe_calibration_components!(estimators::Tuple, hist::HistogramAccumulator, s::System, k::Int)
    add_numerator!(hist, k, energy_sample(first(estimators), s))
    return observe_calibration_components!(Base.tail(estimators), hist, s, k + 1)
end

function observe!(c::ControlVariateCalibration, s::System)
    observe_calibration_components!(c.estimators, c.samples, s, 1)
    add_denominator!(c.samples, 1, 1.0)
    end_sample!(c.samples)
    return nothing
end

sample_count(c::ControlVariateCalibration) = length(c.samples)

function new_calibration(e::ControlVariateEnergy)
    sample_count(e) == 0 ||
        throw(ArgumentError("cannot calibrate ControlVariateEnergy after measurement samples have been recorded; calibrate during thermalisation before measure!"))
    return ControlVariateCalibration(e.estimators, HistogramAccumulator(length(e.weights)))
end

function finish_calibration!(e::ControlVariateEnergy, cal::ControlVariateCalibration)
    K = length(e.weights)
    observations = columns_in_use(cal.samples)
    observations > K ||
        throw(ArgumentError("calibrate! needs at least $(K + 1) block observations for $K energy estimators, have $observations"))
    Σ = covariance(cal.samples; points = 1:K)
    copyto!(e.weights, optimal_control_variate_weights(Σ))
    return control_variate_weights(e)
end

"""
    calibrate!(e::ControlVariateEnergy, s::System, moves::Tuple; steps, every = sampling_interval(s))
    calibrate!(e::ControlVariateEnergy, r::Replicas; steps, every = 10, executor = ThreadedEx())

Estimate minimum-variance affine weights for `e` from a thermalisation calibration pass of
`steps` moves sampled every `every` moves, store them in `e`, and return
[`control_variate_weights`](@ref)`(e)`.

Calibration samples are accumulated in a temporary `K`-channel [`HistogramAccumulator`](@ref
PathIntegralMonteCarlo.HistogramAccumulator) whose batch-means [`covariance`](@ref) matrix `Σ`
captures both instantaneous and autocorrelated cross-covariances across the component energy
estimators (docs/derivations.md §44). Optimal weights are computed by
[`optimal_control_variate_weights`](@ref PathIntegralMonteCarlo.optimal_control_variate_weights)`(Σ)`.
All calibration samples are discarded: `sample_count(e)` remains `0`, and weights are strictly
frozen throughout every subsequent [`measure!`](@ref) call.

Run `calibrate!` after [`thermalise!`](@ref) (so the covariance matrix reflects the stationary
distribution and any [`OpenClose`](@ref) sector weight is settled) and before [`measure!`](@ref).
Throws an `ArgumentError` if `e` already holds measurement samples (`sample_count(e) > 0`),
if fewer than `K + 1` closed-sector block observations are collected (the minimum needed for a
full-rank `K × K` sample covariance matrix), or if the moves or system are incompatible with `e`.
"""
function calibrate!(e::ControlVariateEnergy, s::System, moves::Tuple; steps::Integer, every::Integer = sampling_interval(s))
    cal = new_calibration(e)
    measure!(s, moves, (cal,); steps, every)
    return finish_calibration!(e, cal)
end

function calibrate!(
        e::ControlVariateEnergy, r::Replicas;
        steps::Integer, every::Integer = 10, executor::AbstractExecutor = ThreadedEx(),
    )
    cal = new_calibration(e)
    measure!(r, (cal,); steps, every, executor)
    return finish_calibration!(e, cal)
end

# ---------------------------------------------------------------------------------------------
# Replicas, pooling, and chain management

function same_control_variate(dest::ControlVariateEnergy, src::ControlVariateEnergy)
    same_estimator_tuple(dest.estimators, src.estimators) ||
        throw(ArgumentError("cannot pool $(typeof(dest)) with $(typeof(src))"))
    dest.weights == src.weights ||
        throw(ArgumentError("cannot pool ControlVariateEnergy observables with different weights"))
    return nothing
end

function check_pool(dest::ControlVariateEnergy, src::ControlVariateEnergy)
    same_control_variate(dest, src)
    check_pool(dest.acc, src.acc)
    check_pool(dest.components, src.components)
    return nothing
end

function add_pool!(dest::ControlVariateEnergy, src::ControlVariateEnergy)
    add_pool!(dest.acc, src.acc)
    add_pool!(dest.components, src.components)
    return dest
end

function load_chains!(dest::ControlVariateEnergy, src::ControlVariateEnergy, streams)
    same_control_variate(dest, src)
    load_chains!(dest.acc, src.acc, streams)
    load_chains!(dest.components, src.components, streams)
    return nothing
end

function store_chains!(dest::ControlVariateEnergy, src::ControlVariateEnergy)
    same_control_variate(dest, src)
    store_chains!(dest.acc, src.acc)
    store_chains!(dest.components, src.components)
    return nothing
end

function select_stream!(e::ControlVariateEnergy, key::Int128)
    select_stream!(e.acc, key)
    select_stream!(e.components, key)
    return nothing
end

load_chains!(dest::ControlVariateCalibration, src::ControlVariateCalibration, streams) =
    load_chains!(dest.samples, src.samples, streams)
store_chains!(dest::ControlVariateCalibration, src::ControlVariateCalibration) =
    store_chains!(dest.samples, src.samples)
select_stream!(c::ControlVariateCalibration, key::Int128) = select_stream!(c.samples, key)

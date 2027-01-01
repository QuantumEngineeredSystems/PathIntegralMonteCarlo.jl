# The Monte Carlo driver: move selection, observable scheduling and the public entry points.
# It depends on moves.jl and observables.jl and nothing depends on it.

# How a step is reached: a system of its own crosses the compilation boundaries of `advance!` and
# `step!`, and the chains of a batch inline their bodies (`Inlined`).
abstract type StepCall end
struct AcrossBoundary <: StepCall end
struct Inlined <: StepCall end
@inline take_step!(::AcrossBoundary, s::System, moves::Tuple, cumulative::Tuple, tune::Bool) =
    advance!(s, moves, cumulative, tune)
# The chains of a batch, whose arrays are views, inline both bodies at these call sites: crossing the
# two boundaries costs the loop of the chains about 2 % of its steps on `KernelEx(HostLoop())`
# (docs/architecture/decisions/0145-precompile-workload-and-compilation-boundaries.md).
@inline take_step!(::Inlined, s::System, moves::Tuple, cumulative::Tuple, tune::Bool) =
    @inline advance!(s, moves, cumulative, tune, Inlined())
@inline take_move!(::AcrossBoundary, move::AbstractMove, s::System, tune::Bool, ctx::Lanes) = step!(move, s, tune, ctx)
@inline take_move!(::Inlined, move::AbstractMove, s::System, tune::Bool, ctx::Lanes) = @inline step!(move, s, tune, ctx)

# A compilation boundary per move: the step of one move is compiled once per system and shared by
# every tuple that holds that move, so that a tuple of moves costs a chain of calls.
@noinline function step!(move::AbstractMove, s::System, tune::Bool, ctx::Lanes)
    is_applicable(move, sector(s)) || return nothing
    accepted = attempt!(move, s, ctx)
    once(ctx) do
        record!(move.stats, accepted)
        tune && tune!(move, s)
    end
    return nothing
end

@inline select_and_step!(::Tuple{}, ::Tuple{}, u::Float64, s::System, tune::Bool, ::Lanes, call::StepCall = AcrossBoundary()) = nothing
@inline function select_and_step!(moves::Tuple, cumulative::Tuple, u::Float64, s::System, tune::Bool, ctx::Lanes, call::StepCall = AcrossBoundary())
    if u <= first(cumulative) || length(moves) == 1
        take_move!(call, first(moves), s, tune, ctx)
    else
        select_and_step!(Base.tail(moves), Base.tail(cumulative), u, s, tune, ctx, call)
    end
    return nothing
end

weight(move::AbstractMove) = move.weight

# The running sums of the weights of `moves`, the table from which `sweep!` picks a move in proportion
# to its weight.
function cumulative_weights(moves::Tuple)
    isempty(moves) && throw(ArgumentError("need at least one move"))
    # each OpenClose defines the G-sector constant C; two would define two targets
    count(m -> m isa OpenClose, moves) <= 1 || throw(ArgumentError("at most one OpenClose move per tuple"))
    c = accumulate(+, map(weight, moves))
    return map(x -> x / last(c), c)
end

# Whether a move acts in the current sector; otherwise every step of the run would be skipped.
acts(::Tuple{}, ::Sector.T) = false
acts(moves::Tuple, current::Sector.T) = is_applicable(first(moves), current) || acts(Base.tail(moves), current)

function check_sector(current::Sector.T, moves::Tuple)
    acts(moves, current) || throw(ArgumentError("no move acts in the current sector; an open worm needs a move other than Permute, a closed configuration a move other than AdvanceRecede and Swap"))
    return nothing
end

# A grand-canonical system thermalised without OpenClose would keep its initial N, so its
# ensemble would never be reached. `measure!` accepts any moves: a move alone is one
# component of the mixture, which leaves the ensemble invariant.
function check_ensemble(f::SystemFacts, moves::Tuple)
    f.canonical || any(m -> m isa OpenClose, moves) ||
        throw(ArgumentError("a grand-canonical system is thermalised with OpenClose, which inserts and removes worldlines; without it N would stay at its initial value"))
    return nothing
end

can_observe(o) = hasmethod(observe!, Tuple{typeof(o), System})

# Unrolled over the tuple by index, as `observe_all!` is.
@generated function check_all(observables::Tuple, f::SystemFacts, w::WormFacts)
    calls = (
        quote
            can_observe(observables[$i]) ||
                throw(ArgumentError("an observable has no method observe!(o, s::System) and cannot be measured"))
            check_observable(observables[$i], f, w)
        end for i in 1:fieldcount(observables)
    )
    return :($(calls...); nothing)
end

settle_all!(::Tuple{}) = nothing
function settle_all!(moves::Tuple)
    settle!(first(moves))
    return settle_all!(Base.tail(moves))
end

resume_all!(::Tuple{}) = nothing
function resume_all!(moves::Tuple)
    resume!(first(moves))
    return resume_all!(Base.tail(moves))
end

check_tuned_all(::Tuple{}) = nothing
function check_tuned_all(moves::Tuple)
    check_tuned(first(moves))
    return check_tuned_all(Base.tail(moves))
end

# One sample of the observable `o` at position `p` of its tuple, on `v = observing(s)`: `observe!` sees the system
# with the observer stream of position p in place of the generator of `s` (`OBSERVER_BASE` in system.jl), so what an
# observable draws leaves the chain as it is, and is the same on every executor and for every order and number of the
# observables.
@inline function sample!(o, v::System, p::Int)
    w = v.state
    set_observer_position!(w, p)
    set_observer_next!(w, observer_base(w))
    observe!(o, v)
    set_observer_stop!(w, max(observer_stop(w), observer_next(w)))
    return nothing
end

# The end of a sample time of `s`: the next sample draws after every block this one drew.
@inline end_observation!(w) = set_observer_base!(w, observer_stop(w))

# Each observable takes the sample on `v = observing(s)` if it observes the current sector (`observes`). Unrolled over
# the tuple by index: a recursion on `Base.tail` builds a new tuple of the remaining observables at every level, and
# copies the histograms among them.
@generated function observe_all!(observables::Tuple, s::System, current::Sector.T)
    fieldcount(observables) == 0 && return :(nothing)
    calls = (:(observes(observables[$i], current) && sample!(observables[$i], s, $i)) for i in 1:fieldcount(observables))
    return :($(calls...); end_observation!(s.state); nothing)
end

# The steps of `thermalise!` and `measure!` after their entry: `steps` moves picked by
# `cumulative = cumulative_weights(moves)`, each observable sampled every `every` steps, the move sizes
# tuned when `tune`. After each step `refit_cells!` stores again a worldline that a step spilled from a full
# cell, so that the queries do not scan until the next call; every loop that steps a system does the same.
# It makes no check and allocates nothing; the host loop of the chains of a batch runs this loop.
# `call` says how a step is reached: across the boundary of `advance!`, or with its body inlined.
function sweep!(
        s::System, moves::Tuple, cumulative::Tuple, steps::Int, observables::Tuple, every::Int, tune::Bool,
        call::StepCall = AcrossBoundary(),
    )
    v = observing(s)
    for step in 1:steps
        take_step!(call, s, moves, cumulative, tune)
        step % every == 0 && observe_all!(observables, v, sector(s))
    end
    return nothing
end

# One step of `sweep!`. It is a compilation boundary: the moves of one tuple are compiled once
# per system and shared by every loop over that tuple, whatever the observables and whichever
# of `thermalise!`, its probe and `measure!` runs it, and the loop itself is a few calls.
@noinline function advance!(s::System, moves::Tuple, cumulative::Tuple, tune::Bool, call::StepCall = AcrossBoundary())
    select_and_step!(moves, cumulative, uniform(s.choices), s, tune, Solo(s), call)
    refit_cells!(s)
    return nothing
end

check_move(::AbstractMove, ::SystemFacts) = nothing
function check_move(::EndReshape, f::SystemFacts)
    f.open_time || throw(ArgumentError("EndReshape requires an OpenTime system"))
    return nothing
end
function refuse_open_time_move(name::String, f::SystemFacts)
    f.open_time && throw(ArgumentError("$name is not supported on OpenTime systems: open imaginary-time paths have no permutations, winding or worms"))
    return nothing
end
check_move(::Permute, f::SystemFacts) = refuse_open_time_move("Permute", f)
function check_move(::Wind, f::SystemFacts)
    refuse_open_time_move("Wind", f)
    has_periodic_axis(f.cell) || throw(ArgumentError("Wind requires at least one periodic axis, got $(f.cell)"))
    return nothing
end
function check_move(move::OpenClose, f::SystemFacts)
    refuse_open_time_move("OpenClose", f)
    check_tail(move.tail, f.dim, f.cell)
    return nothing
end
check_move(::AdvanceRecede, f::SystemFacts) = refuse_open_time_move("AdvanceRecede", f)
check_move(::Swap, f::SystemFacts) = refuse_open_time_move("Swap", f)

check_moves_all(::Tuple{}, ::SystemFacts) = nothing
function check_moves_all(moves::Tuple, f::SystemFacts)
    check_move(first(moves), f)
    return check_moves_all(Base.tail(moves), f)
end

"""
    check_thermalise(s, moves::Tuple)

The boundary checks of [`thermalise!`](@ref), without a step: `moves` must be non-empty, hold at most one
[`OpenClose`](@ref), be defined for `s` (for example [`EventChainDisplace`](@ref) needs a
supported potential and interaction), act in the current sector, and change N when the ensemble is
[`GrandCanonical`](@ref). Throws an `ArgumentError` otherwise and returns the cumulative weights of the
moves. The checks read the facts of `s` (`SystemFacts`), so only the first line is compiled for each type
of system, and a table of the combinations that the package refuses can be read without compiling a sweep.
"""
check_thermalise(s::System, moves::Tuple) = check_thermalise(SystemFacts(s), moves)
function check_thermalise(f::SystemFacts, moves::Tuple)
    cumulative = cumulative_weights(moves)
    check_moves_all(moves, f)
    check_sector(f.sector, moves)
    check_ensemble(f, moves)
    return cumulative
end

# The cumulative weights of `moves`, after the checks that `measure!` makes before it runs.
check_measure(s::System, moves::Tuple, observables::Tuple) = check_measure(SystemFacts(s), moves, observables)
function check_measure(f::SystemFacts, moves::Tuple, observables::Tuple)
    cumulative = cumulative_weights(moves)
    check_moves_all(moves, f)
    check_all(observables, f, WormFacts(moves))
    check_sector(f.sector, moves)
    check_tuned_all(moves)
    return cumulative
end

"""
    thermalise!(s, moves::Tuple; steps)

Apply `steps` moves, each chosen with probability proportional to its weight (the `weight`
keyword of every move constructor, 1 by default), tuning move sizes as they go, and leave
every move at its tuned size. A further call resumes the tuning where the
previous one stopped, so several calls make the same chain as one call of the same total
length. A [`GrandCanonical`](@ref) system needs [`OpenClose`](@ref) among the moves, which
alone changes N; otherwise this throws an `ArgumentError`. Returns `nothing`.

The second half of the steps also sets the [`sampling_interval`](@ref) of `s`, the default
spacing of the samples of [`measure!`](@ref): it reads the autocorrelation time of the
energy there, sampled every four sweeps in closed configurations, which draws no random
number, so the chain is the same as without it. Fewer than 64 samples leave the interval
as it was.
"""
function thermalise!(s::System, moves::Tuple; steps::Integer)
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    check_thermalise(s, moves)
    fit_cells!(s)
    resume_all!(moves)
    return thermalise_sweeps!(s, moves, Int(steps))
end

"""
    thermalise_sweeps!(s, moves::Tuple, steps::Int)

The steps of [`thermalise!`](@ref) after its entry, with the probe of the sampling interval: the loop
that `test/quality/allocations.jl` proves allocation-free. It is the boundary that checks what the loop
assumes: `thermalise!` validates `moves` against `s` (the moves, the sector and the ensemble), resumes the
tuning and gives the cell list room (`fit_cells!`, which allocates when the grid grows; the loop places the
worldlines again when a step spills one, without growing the arrays). Call this only with
arguments that `thermalise!` accepts and after those two steps; otherwise the result is undefined (a move
that does not apply to `s` samples a wrong distribution). It throws an `ArgumentError` only for `moves`
that are empty or hold more than one [`OpenClose`](@ref). Returns `nothing`.
"""
function thermalise_sweeps!(s::System, moves::Tuple, steps::Int)
    cumulative = cumulative_weights(moves)
    probed = steps ÷ 2
    sweep!(s, moves, cumulative, steps - probed, (), typemax(Int), true)
    sweep_length = sweep_steps(nparticles(s), s.M)
    probe = ThermodynamicEnergy(empty!(s.probe))
    sweep!(s, moves, cumulative, probed, (probe,), 4sweep_length, true)
    settle_all!(moves)
    set_sampling_interval!(s, probe, probed, sweep_length)
    return nothing
end

# Largest change of βμ in one round: ⟨N⟩ grows as e^{βμ} where it is small, so a factor e² per
# round, and where the measured variance is near zero the Newton step would not be finite.
const MAX_BETA_MU_STEP = 2.0

# The next μ from the round at `μ` that measured ⟨N⟩ = `N` and the slope ∂⟨N⟩/∂μ = β⟨δN²⟩:
# the Newton step, capped, and bisection of the bracket [lo, hi] of the target when the
# step leaves it.
function next_chemical_potential(μ::Float64, N::Float64, slope::Float64, target::Float64, β::Float64, lo::Float64, hi::Float64)
    cap = MAX_BETA_MU_STEP / β
    step = slope > 0 ? clamp((target - N) / slope, -cap, cap) : copysign(cap, target - N)
    next = μ + step
    return (isfinite(lo) && isfinite(hi) && !(lo < next < hi)) ? (lo + hi) / 2 : next
end

"""
    tune_chemical_potential!(s, moves::Tuple; target, steps, every = sampling_interval(s), tolerance = 1.0,
                             max_rounds = 30)

Set the chemical potential of the [`GrandCanonical`](@ref) system `s` so that ⟨N⟩ = `target`,
and return it; [`chemical_potential`](@ref) reads it afterwards. Each round
[`thermalise!`](@ref)s `steps` moves at the current μ, measures [`ParticleNumber`](@ref)
over `steps` moves with one sample per `every` (by default the [`sampling_interval`](@ref) of `s`
when the call starts), and stops when |⟨N⟩ - target| is at most
`tolerance` standard errors of the estimate, which must be on its `plateau` ([`estimate`](@ref):
at least 200 effective samples and no excess of the coarse levels; a necessary condition, not a
guarantee of the error, which cannot see a mode slower than the round). Otherwise μ moves by the Newton step (target - ⟨N⟩)/(β⟨δN²⟩),
which is 1/∂⟨N⟩/∂μ of [`Compressibility`](@ref), with |Δβμ| at most 2, and by bisection of
the bracket of the target when the step would leave the bracket the rounds have found.

μ is changed between rounds, never during one, and the samples of a round are discarded
when μ moves, so each round is a chain of fixed μ, which satisfies detailed balance. `moves`
are tuned in every round, as in `thermalise!`, and left tuned; a further `thermalise!` at
the returned μ is the usual start of a measurement, in which μ is frozen as the move sizes
are. [`measure!`](@ref) refuses to add samples at the new μ to an observable that holds samples
of another μ, so build the observables anew after the call. The run is reproducible: it draws
from the generator of `s` alone. The result is within a few standard errors of ⟨N⟩ of the
target, so a longer `steps` gives a closer μ.
Throws an `ArgumentError` unless `0 < target < capacity`, `steps` holds at least two
samples, `tolerance` is positive and `max_rounds` at least one, and an `ErrorException`
when no round converged; μ then keeps its last value.
"""
function tune_chemical_potential!(
        s::System, moves::Tuple; target::Real, steps::Integer, every::Integer = sampling_interval(s), tolerance::Real = 1.0, max_rounds::Integer = 30
    )
    fixed_particle_number(s) && throw(ArgumentError("a canonical system has no chemical potential to tune"))
    0 < target < capacity(s) || throw(ArgumentError("target must lie in (0, capacity) = (0, $(capacity(s))), got $target"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    steps >= 2every || throw(ArgumentError("steps must hold at least two samples, 2 × every = $(2every)"))
    tolerance > 0 || throw(ArgumentError("tolerance must be positive"))
    max_rounds >= 1 || throw(ArgumentError("max_rounds must be at least one"))
    lo, hi = -Inf, Inf
    for _ in 1:Int(max_rounds)
        μ = chemical_potential(s)
        thermalise!(s, moves; steps)
        n = ParticleNumber(s)
        measure!(s, moves, (n,); steps, every)
        e, p = estimate(n), distribution(n).mean
        N = e.mean
        abs(N - target) <= tolerance * e.error && e.plateau && return μ
        N < target ? (lo = max(lo, μ)) : (hi = min(hi, μ))
        lo < hi || ((N < target) ? (hi = Inf) : (lo = -Inf))
        slope = s.β * (sum(k^2 * p[k + 1] for k in 0:capacity(s)) - N^2)
        set_chemical_potential!(s, next_chemical_potential(μ, N, slope, Float64(target), s.β, lo, hi))
    end
    error("⟨N⟩ did not reach $target within $max_rounds rounds; μ = $(chemical_potential(s)) is the last value tried")
end

"""
    sampling_interval(s::System) -> Int

Steps between two samples of [`measure!`](@ref) when its `every` is not given. It starts at
one sweep, the steps in which the default moves propose every bead once on average, and
[`thermalise!`](@ref) sets it to the spacing that minimises the error of a mean per unit of
run time: for an observable whose samples decorrelate as e^{-t/τ} over τ steps and cost c
steps each, a run of T steps sampled every k steps has a variance of the mean ∝
(k/T) coth(k/2τ) and a cost ∝ T (1 + c/k), whose product (1 + c/k) k coth(k/2τ) is least at
k ≈ (6cτ²)^{1/3} for c ≪ τ (docs/derivations.md §16). τ is that of the energy measured by
`thermalise!`, and c is one sweep, the cost of an observable that reads the whole
configuration.
"""
sampling_interval(s::System) = state_interval(s.state)

# The interval from the energy that thermalise! sampled over its last `probed` steps: those
# steps over 2 n_eff are its integrated autocorrelation time τ in steps.
function set_sampling_interval!(s::System, probe::ThermodynamicEnergy, probed::Int, sweep_length::Int)
    sample_count(probe) >= 64 || return nothing
    n_eff = estimate(probe).effective_samples
    n_eff > 0 || return nothing
    set_state_interval!(s.state, optimal_interval(Float64(sweep_length), probed / (2n_eff)))
    return nothing
end

# The k ≥ 1 that minimises (1 + c/k) k coth(k/2τ), the variance of a mean times the run time
# for samples every k steps that cost c steps each, of a series with autocorrelation e^{-t/τ}.
# The product falls as 2τ c/k for k ≪ τ and grows as k for k ≫ τ, with a single minimum below
# c + 20τ, which a ternary search over the integers finds.
function optimal_interval(c::Float64, τ::Float64)
    cost(k) = (k + c) * coth(k / (2τ))
    lo, hi = 1, max(3, ceil(Int, c + 20τ))
    while hi - lo > 2
        a, b = lo + (hi - lo) ÷ 3, hi - (hi - lo) ÷ 3
        cost(a) <= cost(b) ? (hi = b) : (lo = a)
    end
    return argmin(cost, lo:hi)
end

"""
    measure!(s, moves::Tuple, observables; steps, every = sampling_interval(s))
    measure!(s, moves::Tuple, observables, rule::Until; steps, every = sampling_interval(s))

Apply `steps` moves with frozen move sizes, each chosen with probability proportional to its
weight, and take one sample of every observable after each `every` moves. By default
`every` is the [`sampling_interval`](@ref) that [`thermalise!`](@ref) chose for `s`. The count of
`every` moves starts at each call, so calls whose `steps` are multiples of `every` take the samples
of one call of the same total, and give the same estimates, errors and diagnostics; the last
`steps % every` moves of a call are not sampled. `observables` is a
tuple or a named tuple, so results can be read by name; each must have been built for a
system of the same shape as `s`. Pass `()` to advance the chain without observing. The observables
hold the samples of one system: this throws an `ArgumentError` for observables that hold samples of
another system or the chains of a pool. Samples added without a system's stream (by
[`observe!`](@ref PathIntegralMonteCarlo.observe!), [`measure_sweeps!`](@ref PathIntegralMonteCarlo.measure_sweeps!)
or by hand, stream 0 unless the accumulator was built with another) are taken to be those of `s`. Measure each system into observables of its own and
[`pool!`](@ref PathIntegralMonteCarlo.pool!) them, or measure [`Replicas`](@ref).

Observables of closed configurations take their samples in the Z sector only: while a worm
is open ([`sector`](@ref)) their scheduled sample is skipped. The G-sector estimators, those
whose constructor takes the moves, such as [`GreensFunction`](@ref), take every scheduled
sample, in both sectors, and must have been built with `moves`. Moves that do not act in the
current sector ([`Permute`](@ref) in the G sector, [`AdvanceRecede`](@ref) and [`Swap`](@ref)
in the Z sector) leave the configuration unchanged and are not counted as attempts.
[`Displace`](@ref), [`Reshape`](@ref) and [`OpenClose`](@ref) act in both. If no move acts
in the current sector, the run would change nothing, and this throws. It also throws an
`ArgumentError` when the sector weight of a thermalised [`OpenClose`](@ref) has not settled,
because a measurement with that weight could stay in one sector throughout; the message says
how to continue. Returns `nothing`; the results are in `observables`.

An observable that draws random numbers (the worm ends of [`GreensFunction`](@ref), [`CondensateFraction`](@ref),
[`OneBodyDensityMatrix`](@ref) and [`RegionDensityMatrix`](@ref), or one of your own) draws them from the
generator `observe!` is handed: the observer stream of the position of the observable in the tuple, keyed by the
seed of the system, from a counter that `s` keeps and its state file stores. The moves never see these numbers, so
the chain is the same whatever is measured, and a batch executor gives each chain the stream of its replica, so it
observes what `SerialEx` observes.

With a stopping rule [`Until`](@ref) as fourth argument, `steps` is the most the call
measures, and it stops earlier at the first check where the rule's condition holds.
"""
function measure!(s::System, moves::Tuple, observables::Tuple; steps::Integer, every::Integer = sampling_interval(s))
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    check_measure(s, moves, observables)
    select_stream!(observables, chain_label(s))
    fit_cells!(s)
    return measure_sweeps!(s, moves, observables, Int(steps), Int(every))
end

"""
    measure_sweeps!(s, moves::Tuple, observables::Tuple, steps::Int, every::Int)
    measure_sweeps!(s, moves::Tuple, observables, rule::Until, steps::Int, every::Int)

The steps of [`measure!`](@ref) after its entry: `steps` moves at their frozen sizes with a sample of
every observable each `every` steps, pushed to the first chain of every accumulator as it stands (`measure!` makes
that the chain of the stream of `s`), and with a rule, in chunks that stop at the first check where
the rule holds. This is the loop that `test/quality/allocations.jl` proves allocation-free (the stopping rule
`rule.done` is the caller's and is read between chunks). It is the boundary that checks what the loop
assumes: `measure!` validates `moves` and `observables` against `s` (the moves, the observables, the sector
and that every move is tuned) and gives the cell list room (`fit_cells!`, which allocates when the grid
grows; the loop places the worldlines again when a step spills one, without growing the arrays). Call this only with arguments that `measure!` accepts (`every ≥ 1` among them: `every = 0`
is a `DivideError`) and after the fit;
otherwise the result is undefined (for example an unsupported interaction or an untuned move). It throws an `ArgumentError` only for `moves` that are empty or hold more than one
[`OpenClose`](@ref). Returns `nothing`.
"""
measure_sweeps!(s::System, moves::Tuple, observables::Tuple, steps::Int, every::Int) =
    sweep!(s, moves, cumulative_weights(moves), steps, observables, every, false)

measure!(s::System, moves::Tuple, observables::NamedTuple; steps::Integer, every::Integer = sampling_interval(s)) =
    measure!(s, moves, values(observables); steps, every)

"""
    Until(done; chunk, min_steps)

A stopping rule for [`measure!`](@ref): measure in chunks of `chunk` steps and stop at the
first check where the condition `done(observables)` holds. The first check comes once
`min_steps` steps have been measured in the call, then one after every chunk, and one after
the last, shortened chunk when the call reaches its `steps`. `done` is called with the
observables as passed to `measure!` (a tuple or a named tuple), between chunks only, so the
Monte Carlo path within a chunk is that of a plain `measure!`. It must return a `Bool`,
depend on the observables alone and change nothing: whether a run stopped on it is
`done(observables)` afterwards. The `do` block syntax passes it first:

```julia
rule = Until(chunk = 10_000, min_steps = 50_000) do obs
    e = estimate(obs.E)
    e.plateau && e.error < 0.01 * abs(e.mean)
end
measure!(s, moves, (; E), rule; steps = 10^7)
```

`chunk` must be positive and `min_steps` non-negative, or this throws an `ArgumentError`.
In `measure!`, `chunk` is rounded up to a multiple of `every`, so that the samples are spaced
by `every` steps across chunk boundaries and the chain and its samples are those of one plain
`measure!` call of the same length. The same rule can be passed to any number of calls.

Stopping the first time an estimated error falls below a target selects runs whose error is
underestimated. A condition on the error alone reaches it early on runs too short for their
autocorrelation time, whose error is far too small (see [`estimate`](@ref)); the condition
should also require `plateau` (at least 200 effective samples and no excess of the coarse levels
or of the chain means, see [`estimate`](@ref)); it is necessary and not sufficient, and cannot see a
mode slower than the run. The measurement below used the floor of 200 effective samples alone, not
`plateau`, whose two further conditions were not part of it: it covers the floor, and says nothing of how
stopping on `plateau` selects. With the floor alone, what is left was
measured on one particle in a harmonic trap stopped at a 10 % energy error, where the stop
falls at 200 to 400 effective samples, over 4000 seeds: the pulls (mean - exact)/error at
the stop have a variance of 1.07 and 67 % of them lie within one error, as for chains of a
fixed length at the median stopping point (1.08 and 66 %), and their mean is shifted by
+0.05 errors from that of the fixed length. Without the floor, checked from the second
sample on, 52 % lie within one error instead of 68 %.
"""
struct Until{F}
    done::F
    chunk::Int
    min_steps::Int
    function Until(done::F; chunk::Integer, min_steps::Integer) where {F}
        chunk >= 1 || throw(ArgumentError("chunk must be positive"))
        min_steps >= 0 || throw(ArgumentError("min_steps must be non-negative"))
        return new{F}(done, Int(chunk), Int(min_steps))
    end
end

function measure!(s::System, moves::Tuple, observables, rule::Until; steps::Integer, every::Integer = sampling_interval(s))
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    check_measure(s, moves, values(observables))
    select_stream!(values(observables), chain_label(s))
    fit_cells!(s)
    return measure_sweeps!(s, moves, observables, rule, Int(steps), Int(every))
end

function measure_sweeps!(s::System, moves::Tuple, observables, rule::Until, steps::Int, every::Int)
    cumulative = cumulative_weights(moves)
    chunk = cld(rule.chunk, every) * every
    measured = 0
    while measured < steps
        n = min(chunk, steps - measured)
        sweep!(s, moves, cumulative, n, values(observables), every, false)
        measured += n
        measured >= rule.min_steps && rule.done(observables) && return nothing
    end
    return nothing
end

"""
    to_sector!(s, moves::Tuple, target::Sector.T; max_steps = 10_000_000)

Apply moves with frozen sizes, as [`measure!`](@ref) does without observing, until `s` is in
the sector `target`, and return `nothing`. Nothing is done when it already is. This is how a run
is brought to an open worm before the head and the tail are read
([`worm_head`](@ref), [`worm_tail`](@ref)), or to a closed configuration before a move that
acts there alone is applied. Throws an `ArgumentError` when `s` is in the other sector and
`moves` holds no [`OpenClose`](@ref), which alone changes the sector, and an
`ErrorException` when `target` is not reached within `max_steps` moves.
"""
function to_sector!(s::System, moves::Tuple, target::Sector.T; max_steps::Integer = 10_000_000)
    max_steps >= 0 || throw(ArgumentError("max_steps must be non-negative"))
    is_open_time(s) && target != Sector.Z &&
        throw(ArgumentError("OpenTime systems stay in Sector.Z and cannot enter $target"))
    sector(s) == target && return nothing
    cumulative = cumulative_weights(moves)
    check_moves_all(moves, SystemFacts(s))
    any(m -> m isa OpenClose, moves) || throw(ArgumentError("only OpenClose changes the sector, and the moves hold none"))
    check_tuned_all(moves)
    fit_cells!(s)
    ctx = Solo(s)
    for _ in 1:Int(max_steps)
        select_and_step!(moves, cumulative, uniform(s.choices), s, false, ctx)
        refit_cells!(s)
        sector(s) == target && return nothing
    end
    error("the sector $target was not reached within $max_steps moves")
end

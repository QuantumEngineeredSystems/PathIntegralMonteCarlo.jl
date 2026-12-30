# 0169: Diagonal-operator imaginary-time correlators and exact finite-M fidelity susceptibility

Date: 2026-12-29
Status: Accepted
Related: ADR 0113, ADR 0118, ADR 0155

## Context

`DensityITCF` measures the Fourier density imaginary-time correlation function
$F(\mathbf{q}, k\tau)$, while `FreeEnergyDerivative` and `ParameterDerivative` measure
first-order parameter derivatives $\partial_\theta F$ and $\partial_\theta \langle O \rangle$
at fixed bead count $M$. Two closely related second-order imaginary-time diagnostics were
missing (issue #323 item 6):

1. A general imaginary-time correlation function $C_{AB}(k\tau)$ for arbitrary diagonal
   slice operators $A(R_j)$ and $B(R_j)$, together with its connected part
   $C_{AB}^{\mathrm{conn}}(k\tau)$, static susceptibility $\chi_{AB}$, and finite-$M$
   spectral and Matsubara frequency moments.
2. The quantum fidelity susceptibility $\chi_F(\theta)$ with respect to any supported
   `Parameter` (`Parameter.Potential`, `Parameter.Interaction`, `Parameter.InteractionTerm(k)`,
   `Parameter.ChemicalPotential`), exact at finite $M$ across `Primitive`, `TakahashiImada`,
   and `Chin` actions.

Both must satisfy the package constraints: concrete types with zero `Union`s, zero
allocations in `observe!`, `pool!` and replica/executor compatibility, trimmability under
`juliac --trim=safe`, and exact finite-$M$ verification against closed-form models.

## Decision

1. **Shared per-slice and per-link action-derivative decomposition (`src/correlators.jl`).**
   Decompose `action_parameter_derivative(s, parameter)` into slice-local terms `d_slice[j]`
   (external potential, primitive pair potentials, self-energy, coupled fourth-order force
   terms, and chemical potential) and link-local terms `d_link[j]` (exact pair propagators
   on link $j \to j + 1$), satisfying
   $\sum_{j=1}^M (d_{\mathrm{slice}}[j] + d_{\mathrm{link}}[j]) = \partial_\theta S(X; \theta)$
   to machine precision for every action, potential, interaction (including `InteractionSum`
   and `ScaledInteraction`), and ensemble.

2. **Built-in conjugate slice operator `ParameterOperator`.**
   Export `ParameterOperator(parameter::Parameter.T = Parameter.Interaction)` representing
   $O_j = \tau^{-1}(d_{\mathrm{slice}}[j] + d_{\mathrm{link}}[j])$. It is callable as
   `op(s, j) -> Float64`, conforms to the same slice-operator protocol as any user callable
   `op(s::System, j::Int) -> Real`, validates against `check_parameter_support`, and uses a
   single-pass bulk evaluator inside `OperatorITCF`.

3. **General diagonal correlator `OperatorITCF` and `frequency_moments`.**
   Export `OperatorITCF(s, op)` (auto-correlator, using an internal zero-size `SameOperator`
   sentinel as the second type parameter to avoid duplicate evaluation and `Union` fields)
   and `OperatorITCF(s, op_a, op_b)` (cross-correlator). Each closed-sector sample computes
   time-reversal-symmetrised lag averages
   $c_k = \frac{1}{2M}\sum_{j=1}^M (a_{j+k} b_j + a_j b_{j+k})$ for $k = 0, \dots, \lfloor M/2 \rfloor$
   together with slice means (split by odd/even slice parity under `Chin` so alternating
   slice weights do not bias the connected correlator) in a single `HistogramAccumulator`.
   Read-outs use delete-one-block `jackknife` for autocorrelation-corrected errors and
   $O(1/k)$ bias removal:
   - `distribution(o)` returns `(; axis, mean, error, slow_excess, chains, plateau, connected, connected_error)`, matching `StructureFactor`.
   - `estimate(o)` returns the static susceptibility $\chi_{AB} = \tau \sum_{k=0}^{M-1} C_{AB}^{\mathrm{conn}}(k\tau)$.
   - `frequency_moments(o)` returns `susceptibility`, `fidelity_integral`, `m0`, `m1`,
     `frequencies`, and `matsubara` (all jointly jackknifed). It refuses Chin-weighted
     `ParameterOperator` correlators (where alternating Simpson weights $c_{\mathrm{odd}} = 2/3,
     c_{\mathrm{even}} = 4/3$ scale even lags by $10/9$ and odd lags by $8/9$, which cancels
     in `estimate(o)` but makes `m1` diverge linearly with $M$), and uses the shifted chord
     $m_1 = -(C^{\mathrm{conn}}(2\tau) - C^{\mathrm{conn}}(\tau))/\tau$ for half-step-offset
     link-vs-slice or mixed-sum correlators so the continuum limit is unbiased.
   - `covariance(o; points)` returns the batch-means covariance of raw lag channels.

4. **Exact finite-$M$ `FidelitySusceptibility`.**
   Export `FidelitySusceptibility(s; parameter = Parameter.Interaction)`. Rather than storing
   $O(M)$ lag channels and computing $O(M^2)$ sums, `observe!` computes the exact
   Rao-Blackwellised half-ring overlap product $\overline{S_1 S_2}$ and total action
   derivative $D_{\mathrm{tot}} = \partial_\theta S$ in $O(M)$ time via a sliding window
   and pushes them into a 2-channel `HistogramAccumulator`. `estimate(o)` evaluates
   $\chi_F = \frac{1}{2}(\langle \overline{S_1 S_2} \rangle - \frac{1}{4}\langle D_{\mathrm{tot}} \rangle^2)$
   via `jackknife`:
   - Under `Primitive` and `TakahashiImada` with even $M = 2H$, pure slice-local or pure
     link-local derivatives match both $\mathrm{Tr}(T(\theta)^H T(\theta')^H)$ and trapezoidal
     quadrature $\tau^2 (\sum_{k=1}^{H-1} k C^{\mathrm{conn}}(k\tau) + \frac{H}{2} C^{\mathrm{conn}}(H\tau))$;
     when both slice-local and link-local derivatives vary with $\theta$ (`Parameter.Interaction`
     on a mixed `InteractionSum`), boundary slices are split half-and-half to match the
     Hermitian positive-definite Strang transfer operator $\mathrm{Tr}(T_{\mathrm{Strang}}(\theta)^H T_{\mathrm{Strang}}(\theta')^H)$
     so $\chi_F \ge 0$ strictly. Odd $M = 2H + 1$ splits the midpoint slice/link half-and-half.
   - Under `Chin`, slice-local terms split half-and-half at the two cut boundaries while
     link-local exact-propagator terms stay unsplit, matching the exact fourth-order operator
     product $\mathrm{Tr}(G(\theta)^{M/4} G(\theta')^{M/4})$ for $M \equiv 0 \pmod 4$ and
     $\mathrm{Tr}(G_{\mathrm{half}}(\theta)^\dagger G_{\mathrm{half}}(\theta'))$ for
     $M \equiv 2 \pmod 4$.
   - For `Parameter.ChemicalPotential`, this yields $\chi_F(\mu) = (\beta^2 / 8) \mathrm{Var}(N)$.
   - Both `FidelitySusceptibility` and `OperatorITCF(ParameterOperator)` refuse differentiating
     `HardRodInteraction`'s rod length (`has_finite_correlator_variance == false`), where $1/g$
     contact link derivatives give infinite variance for $S_1 S_2$ and lag-$0,1$ correlators
     (while `InteractionSum` common-strength scaling remains valid). For `ContactInteraction`,
     `FidelitySusceptibility` computes the interior bulk covariance $\chi_F^{\mathrm{bulk}}$
     below `a/√(2λτ) <= 0.02` (documenting the moving-core $|\delta|$ boundary cusp).

5. **Executor, pooling, and state I/O integration.**
   Both `OperatorITCF` and `FidelitySusceptibility` implement explicit `fresh`, `check_pool`,
   `add_pool!`, `load_chains!`, `store_chains!`, `select_stream!`, and state-IO hooks
   skipping user operator structs and scratch arrays. They run on all batch executors
   (`KernelEx`, `CheckerboardEx`, `TemperingBatch`) through the standard host-copy path
   (`kernel_observable == false`), matching `Pressure` and `SpecificHeat`.

## Alternatives not adopted

- **Computing `FidelitySusceptibility` as a wrapper around `OperatorITCF`.**
  `OperatorITCF` takes $O(M^2)$ per sample and stores $O(M)$ channels. Furthermore, under
  `Chin` the exact fourth-order fidelity splits boundary odd/even slice terms while keeping
  link-local exact-propagator terms unsplit, which depends on the slice/link separation
  rather than lag averages alone. The dedicated 2-channel sliding-window estimator runs in
  $O(M)$ time with minimal memory while sharing the exact same `fill_action_derivative_slices!`
  engine.
- **Refusing `FidelitySusceptibility` on odd $M$ or `Chin` with $M \equiv 2 \pmod 4$.**
  The midpoint half-slice split yields an exact, positive-weight discrete-$M$ fidelity for
  every $M \ge 1$ under `Primitive`/`TakahashiImada` and every even $M \ge 2$ under `Chin`,
  giving `FidelitySusceptibility` the exact same validity domain as `FreeEnergyDerivative`.
- **Using `Union{Nothing, OB}` for the optional second operator in `OperatorITCF`.**
  Violates the zero-`Union` rule. The zero-byte sentinel `SameOperator` provides static
  dispatch with zero storage and zero runtime branches.
- **Storing a single `Float64` mean channel under `Chin` in `OperatorITCF`.**
  Under `Chin`, $c_{\mathrm{odd}} = 2/3 \neq c_{\mathrm{even}} = 4/3$, so subtracting
  $\langle \bar{a} \rangle \langle \bar{b} \rangle$ introduces an $O(1)$ alternating even/odd
  lag bias for `ParameterOperator`. Storing separate odd and even slice means eliminates
  this bias identically while preserving $\sum_{k=0}^{M-1} C_{AB}^{\mathrm{conn}}(k\tau) = M \mathrm{Cov}(\bar{a}, \bar{b})$.

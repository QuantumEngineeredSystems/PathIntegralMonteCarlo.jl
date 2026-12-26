# Reference problems

Problems with an exact or published answer that anyone can rerun from the public API, with
the exact value computed in the repository (docs/architecture/decisions/0125-reference-problems.md).

Each problem has three parts and one results directory:

| Part | Where |
|---|---|
| exact solver, Base and standard libraries only | `test/helpers/<problem>.jl` |
| fast test: the solver against independent limits, and a chain or two against it | `test/scenarios/<problem>_reference.jl` |
| script that reproduces the full table, fixed seeds, one case per array-job task | `benchmark/reference_problems/<problem>.jl` |
| recorded output of the script, one TSV line per chain | `benchmark/reference_problems/results/<problem>_*.tsv` |

## Lieb-Liniger gas on a ring

`lieb_liniger.jl`: N bosons, H = -λ Σ ∂² + g Σ δ on a ring of length L, at density 1 and
λ = 1/2 (γ = g/(2λρ) = g). The exact canonical energy at inverse temperature β sums the Bethe
states (`ring_gas`), so the comparison needs no large-β assumption.

```bash
julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=table case=17 seed=17 out=table.tsv
julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=summary file=table.tsv
```

`mode=table` lists the 28 cases (N = 2, 4, 8, γ = 0.1 to 100, a ladder M = 32, 64, 128 for N > 2),
`mode=trotter` the τ ladder of N = 4, γ = 10, `mode=winding` the winding sectors at γ = 100, `mode=exact` the exact values. Output columns:
`N γ g L β M steps seed energy error n_eff exact ground pull moves`. The error includes
the autocorrelation (`estimate`); `mode=summary` pools chains of one case and fits
E(τ) = E∞ + a τ² over the ladder.
